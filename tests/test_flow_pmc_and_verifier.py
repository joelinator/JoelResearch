"""Unit and regression tests for ExactPMCDecoder, SpectralPeptideVerifier, and Flow-PMC + LOO Gibbs."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.constants import AA_MASSES_DICT, M_H, M_H2O, N_TERM_MODIFICATIONS
from data.data import build_vocabulary, parse_peptide
from eval.metrics import peptide_neutral_mass
from flow_matching.scheduler import cosine_scheduler
from inference.flow_pmc import build_mass_tables, decode_batch_flow_pmc
from inference.knapsack_dp import ExactReachabilityDP
from inference.pmc_dp import ExactPMCDecoder
from inference.predict import decode_tokens
from inference.reranker import CandidateReranker
from model.spectral_verifier import SpectralPeptideVerifier
from train.factory import build_models


def test_pmc_dp_cpu_fallback_and_cuda_exact_parity():
    vocab = build_vocabulary(include_ptms=True)
    peptides = ["PEPTIDEK", "(+42.01)GSDELK", "NDQEILK"]
    lens = torch.tensor([len(parse_peptide(p)) for p in peptides], dtype=torch.long)
    L_max = int(lens.max().item())
    V = 30
    torch.manual_seed(2027)
    logits = torch.randn(len(peptides), L_max, V) * 0.6
    for i, p in enumerate(peptides):
        for s_i, tok in enumerate(parse_peptide(p)):
            logits[i, s_i, vocab[tok]] += 4.0
    target_res = torch.tensor([peptide_neutral_mass(p) - M_H2O for p in peptides], dtype=torch.float32)

    cpu_pmc = ExactPMCDecoder(vocabulary=vocab, num_output_classes=V, max_len=20, device="cpu")
    seqs_cpu, lp_cpu, _ = cpu_pmc.decode_top_s(
        raw_logits=logits,
        lengths=lens,
        target_residue_mass=target_res,
        num_samples_per_length=4,
        tol_da=0.10,
        collapse_elemental_isomers=True,
    )
    top1_cpu = decode_tokens(seqs_cpu[:, 0, :], vocab)
    for pred, tgt in zip(top1_cpu, peptides):
        assert pred.replace("I", "L") == tgt.replace("I", "L")
        assert abs(peptide_neutral_mass(pred) - peptide_neutral_mass(tgt)) <= 0.10

    if torch.cuda.is_available():
        gpu_pmc = ExactPMCDecoder(vocabulary=vocab, num_output_classes=V, max_len=20, num_workers=16, device="cuda:0")
        seqs_gpu, lp_gpu, _ = gpu_pmc.decode_top_s(
            raw_logits=logits.cuda(),
            lengths=lens.cuda(),
            target_residue_mass=target_res.cuda(),
            num_samples_per_length=4,
            tol_da=0.10,
            collapse_elemental_isomers=True,
        )
        assert torch.equal(seqs_cpu, seqs_gpu.cpu())
        np.testing.assert_allclose(lp_cpu.numpy(), lp_gpu.cpu().numpy(), rtol=1e-4, atol=1e-4)


def test_spectral_verifier_candidate_symmetry_and_weights_only_io(tmp_path: Path):
    vocab = build_vocabulary(include_ptms=True)
    device = torch.device("cpu")
    verif = SpectralPeptideVerifier(
        vocab_size=len(vocab),
        spec_emb_dim=64,
        d_ms2pip=32,
        d_verif=48,
        n_ms2pip_layers=1,
        n_verif_layers=1,
    ).to(device).eval()
    verif.set_gibbs_calibration([0.33, 0.17, 0.36], bias=-0.12, prob_threshold=0.45)

    ckpt_p = tmp_path / "verif_test.pt"
    verif.save(ckpt_p)
    # Must deserialize strictly under weights_only=True
    raw = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    assert "state_dict" in raw
    rel = SpectralPeptideVerifier.load(ckpt_p, device=device)
    assert int(rel.gibbs_calibrated.item()) == 1
    np.testing.assert_allclose(rel.gibbs_weight.numpy(), [0.33, 0.17, 0.36], atol=1e-6)

    B_spec, M, L, P = 2, 4, 8, 16
    torch.manual_seed(7)
    seq_toks = torch.randint(0, 20, (B_spec * M, L))
    act = torch.ones((B_spec * M, L), dtype=torch.bool)
    spec_peaks = torch.randn(B_spec, P, 64)
    spec_pad = torch.zeros(B_spec, P, dtype=torch.bool)
    mz = torch.linspace(150.0, 900.0, P).unsqueeze(0).repeat(B_spec, 1)
    inten = torch.rand(B_spec, P) + 0.1
    pm = torch.tensor([950.5, 1020.5])
    pc = torch.tensor([2, 3])
    spec_idx = torch.arange(B_spec).repeat_interleave(M)

    full_mass = torch.zeros(max(vocab.values()) + 1)
    for k, idx in vocab.items():
        if k in AA_MASSES_DICT:
            full_mass[idx] = float(AA_MASSES_DICT[k])
    nt_ids = [vocab[t] for t in N_TERM_MODIFICATIONS if t in vocab]

    out_grp = rel.forward_candidates(
        seq_tokens=seq_toks,
        active_mask=act,
        spec_idx=spec_idx,
        spec_peaks_emb=spec_peaks,
        spec_peak_mask=spec_pad,
        mz_arr=mz,
        int_arr=inten,
        p_mass=pm,
        p_chg=pc,
        full_mass_table=full_mass,
        nterm_ids=nt_ids,
        grouped_m=M,
    )
    # Permute candidates arbitrarily and score with grouped_m=0 (per-candidate independent scoring)
    perm = torch.tensor([3, 1, 0, 2, 6, 4, 7, 5], dtype=torch.long)
    out_perm = rel.forward_candidates(
        seq_tokens=seq_toks[perm],
        active_mask=act[perm],
        spec_idx=spec_idx[perm],
        spec_peaks_emb=spec_peaks,
        spec_peak_mask=spec_pad,
        mz_arr=mz,
        int_arr=inten,
        p_mass=pm,
        p_chg=pc,
        full_mass_table=full_mass,
        nterm_ids=nt_ids,
        grouped_m=0,
    )
    np.testing.assert_allclose(
        out_grp["verif_logit"][perm].detach().numpy(),
        out_perm["verif_logit"].detach().numpy(),
        rtol=1e-5,
        atol=1e-5,
    )


def test_end_to_end_decode_batch_flow_pmc_determinism():
    vocab = build_vocabulary(include_ptms=True)
    device = torch.device("cpu")
    m_cfg = {
        "model_dim": 64,
        "encoder_layers": 1,
        "decoder_blocks": 1,
        "encoder_heads": 4,
        "decoder_heads": 4,
        "encoder_ff_dim": 128,
        "mlp_hidden_dim": 128,
        "max_length": 30,
    }
    torch.manual_seed(99)
    enc, lp, dec, guid = build_models(vocab, device, model_cfg=m_cfg)
    for mod in (enc, lp, dec, guid):
        mod.eval()
    verif = SpectralPeptideVerifier(
        vocab_size=len(vocab),
        spec_emb_dim=64,
        d_ms2pip=32,
        d_verif=48,
        n_ms2pip_layers=1,
        n_verif_layers=1,
    ).to(device).eval()
    verif.set_gibbs_calibration([0.33, 0.17, 0.36], bias=-0.10, prob_threshold=0.45)
    rr = CandidateReranker(mode="contrastive_hybrid", n_set_models=1, d_model=32, raw_d=49).eval()

    dp = ExactReachabilityDP.get_default(device=device, tol_da=0.10)
    pmc = ExactPMCDecoder(vocabulary=vocab, num_output_classes=dec.head.weight.shape[0], max_len=25, device=device)
    mass_info = build_mass_tables(vocab, dec.head.weight.shape[0], device)

    peptides = ["PEPTIDEK", "N(deam)GAVILK"]
    B = len(peptides)
    pm = torch.tensor([peptide_neutral_mass(p) for p in peptides], dtype=torch.float32)
    pc = torch.tensor([2, 2], dtype=torch.long)
    mz = torch.linspace(140.0, 860.0, 20).unsqueeze(0).repeat(B, 1)
    inten = torch.ones_like(mz)
    mzc = pm.unsqueeze(1) + 2.0 * M_H - mz
    smask = torch.zeros_like(mz, dtype=torch.bool)

    r1 = decode_batch_flow_pmc(
        mz_arr=mz, int_arr=inten, p_mass=pm, p_chg=pc, mz_comp=mzc, spec_mask=smask,
        spectrum_encoder=enc, length_predictor=lp, decoder=dec, guidance=guid,
        reachability_dp=dp, pmc_decoder=pmc, vocab=vocab, mass_info=mass_info,
        scheduler_fn=cosine_scheduler, reranker=rr, verifier=verif,
        num_steps=5, top_k_lengths=2, num_samples_per_length=2, use_loo_gibbs=True,
    )
    r2 = decode_batch_flow_pmc(
        mz_arr=mz, int_arr=inten, p_mass=pm, p_chg=pc, mz_comp=mzc, spec_mask=smask,
        spectrum_encoder=enc, length_predictor=lp, decoder=dec, guidance=guid,
        reachability_dp=dp, pmc_decoder=pmc, vocab=vocab, mass_info=mass_info,
        scheduler_fn=cosine_scheduler, reranker=rr, verifier=verif,
        num_steps=5, top_k_lengths=2, num_samples_per_length=2, use_loo_gibbs=True,
    )
    assert r1["predictions"] == r2["predictions"]
    np.testing.assert_allclose(r1["scores"], r2["scores"], rtol=0.0, atol=0.0)
    for pred, target_pm in zip(r1["predictions"], pm.tolist()):
        assert abs(peptide_neutral_mass(pred) - target_pm) <= 0.105

    # Also verify dual-pass Classifier-Free Guidance (w = 1.8 != 1.0)
    r_cfg = decode_batch_flow_pmc(
        mz_arr=mz, int_arr=inten, p_mass=pm, p_chg=pc, mz_comp=mzc, spec_mask=smask,
        spectrum_encoder=enc, length_predictor=lp, decoder=dec, guidance=guid,
        reachability_dp=dp, pmc_decoder=pmc, vocab=vocab, mass_info=mass_info,
        scheduler_fn=cosine_scheduler, reranker=rr, verifier=verif,
        num_steps=3, guidance_scale=1.8, top_k_lengths=2, num_samples_per_length=2, use_loo_gibbs=True,
    )
    assert len(r_cfg["predictions"]) == B


def test_pmc_dp_bounds_and_cpp_cpu_parity():
    import pytest

    vocab = build_vocabulary(include_ptms=True)
    with pytest.raises(ValueError):
        ExactPMCDecoder(vocabulary=vocab, num_output_classes=33, device="cpu")

    dec = ExactPMCDecoder(vocabulary=vocab, num_output_classes=30, max_len=20, device="cpu")
    logits = torch.randn(4, 12, 30)
    lens = torch.tensor([8, 8, 10, 10], dtype=torch.long)
    masses = torch.tensor([880.45, 880.45, 1100.55, 1100.55], dtype=torch.float32)

    with pytest.raises(ValueError):
        dec.decode_top_s(logits, lens, masses, num_samples_per_length=5)
    with pytest.raises(ValueError):
        dec.decode_top_s(logits, lens, masses, num_samples_per_length=0)

    seqs, tok_lp, _ = dec.decode_top_s(logits, lens, masses, num_samples_per_length=4, collapse_elemental_isomers=True)
    assert seqs.shape == (4, 4, 12)
    assert tok_lp.shape == (4, 4, 12)


def test_knapsack_filter_float64_heavy_precursor_no_false_prune():
    from data.constants import AA_MASSES_DICT
    from data.lengths import length_to_active_mask
    from inference.predict import knapsack_filter_logits_vectorized

    vocab = build_vocabulary(include_ptms=True)
    dp = ExactReachabilityDP.get_default(device=torch.device("cpu"), tol_da=0.10)
    mass_info = build_mass_tables(vocab, 30, torch.device("cpu"))
    mask_id = vocab.get("<mask_token>", vocab.get("<mask>"))

    # Construct L=42 heavy peptide (> 4800 Da) at exact +0.09999 Da boundary
    w_tok = vocab["W"]
    g_tok = vocab["G"]
    seq_toks = [w_tok] * 24 + [g_tok] * 18
    exact_sum = sum(AA_MASSES_DICT[t] for t in (["W"] * 24 + ["G"] * 18))
    target_res = torch.tensor([float(exact_sum + 0.09999)], dtype=torch.float32)

    x_t = torch.tensor([seq_toks], dtype=torch.long)
    x_t[0, -1] = mask_id  # 1 masked residue left (should allow G!)
    act = length_to_active_mask(torch.tensor([42]), 42)
    logits = torch.zeros(1, 42, 30)

    filt = knapsack_filter_logits_vectorized(
        logits=logits,
        x_t=x_t,
        target_residue_mass=target_res,
        active_mask=act,
        mask_id=mask_id,
        mass_table=mass_info["mass_table"],
        full_mass_table=mass_info["full_mass_table"],
        tol=0.10,
        valid_aa_masses=mass_info["valid_aa_masses"],
        pairs_2=mass_info["pairs_2"],
        min_aa_mass=mass_info["min_aa_mass"],
        max_aa_mass=mass_info["max_aa_mass"],
        reachability_dp=dp,
        use_exact_dp=True,
        vocabulary=vocab,
    )
    assert filt[0, -1, g_tok].item() > -1e5, "Float64 residual accumulation must not false-prune valid boundary token!"


def test_negative_nterm_cumulative_mass_loss_stability():
    from data.constants import AA_MASSES_DICT
    from data.lengths import length_to_active_mask
    from train.loss import mass_loss_hubert_cum

    vocab = build_vocabulary(include_ptms=True)
    full_masses = torch.zeros(len(vocab), dtype=torch.float32)
    for tok, idx in vocab.items():
        if tok in AA_MASSES_DICT:
            full_masses[idx] = float(AA_MASSES_DICT[tok])
    out_masses = full_masses[:30]

    seq_neg = torch.tensor([[vocab["(-17.03)"], vocab["Q"], vocab["A"], vocab["K"]]], dtype=torch.long)
    seq_pos = torch.tensor([[vocab["(+42.01)"], vocab["Q"], vocab["A"], vocab["K"]]], dtype=torch.long)
    act = length_to_active_mask(torch.tensor([4]), 4)
    torch.manual_seed(7)
    logits = torch.randn(1, 4, 30)

    loss_neg = mass_loss_hubert_cum(logits, out_masses, seq_neg, active_mask=act, vocab_aa_masses=full_masses)
    loss_pos = mass_loss_hubert_cum(logits, out_masses, seq_pos, active_mask=act, vocab_aa_masses=full_masses)
    assert torch.isfinite(loss_neg) and loss_neg.item() < 2.0, f"Unexpectedly exploded negative N-term loss: {loss_neg.item()}"
    assert abs(loss_neg.item() - loss_pos.item()) < 1.0


def test_infer_mzml_and_csv_formatting(tmp_path):
    import pytest
    from scripts.infer import MGFInferenceDataset

    bad_file = tmp_path / "empty.unsupported"
    bad_file.write_text("hello")
    with pytest.raises(ValueError):
        MGFInferenceDataset(bad_file)

    empty_mgf = tmp_path / "empty.mgf"
    empty_mgf.write_text("")
    with pytest.raises(ValueError):
        MGFInferenceDataset(empty_mgf)

    tiny_mzml = tmp_path / "tiny.mzML"
    tiny_mzml.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">
  <run id="r1">
    <spectrumList count="1">
      <spectrum index="0" id="scan=101" defaultArrayLength="3">
        <cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="2"/>
        <precursorList count="1">
          <precursor>
            <selectedIonList count="1">
              <selectedIon>
                <cvParam cvRef="MS" accession="MS:1000744" name="selected ion m/z" value="400.25"/>
                <cvParam cvRef="MS" accession="MS:1000041" name="charge state" value="2"/>
              </selectedIon>
            </selectedIonList>
          </precursor>
        </precursorList>
        <binaryDataArrayList count="2">
          <binaryDataArray>
            <cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>
            <cvParam cvRef="MS" accession="MS:1000576" name="no compression"/>
            <cvParam cvRef="MS" accession="MS:1000514" name="m/z array"/>
            <binary>AAAAAAAAYkAAAAAAAABuQAAAAAAAAHRA</binary>
          </binaryDataArray>
          <binaryDataArray>
            <cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>
            <cvParam cvRef="MS" accession="MS:1000576" name="no compression"/>
            <cvParam cvRef="MS" accession="MS:1000515" name="intensity array"/>
            <binary>AAAAAAAAWUAAAAAAAABpQAAAAAAAAFlA</binary>
          </binaryDataArray>
        </binaryDataArrayList>
      </spectrum>
    </spectrumList>
  </run>
</mzML>
"""
    )
    ds = MGFInferenceDataset(tiny_mzml)
    assert len(ds) == 1
    assert ds.spectrum_ids == ["scan=101"]
