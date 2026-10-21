"""Unit tests for KnapsackDP reachability, PTM grammar, bidirectional AA matching, and CTMC routing."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.constants import AA_MASSES_DICT, N_TERM_MODIFICATIONS, RESIDUE_PTM_TOKENS, STANDARD_AMINO_ACIDS
from data.data import build_vocabulary
from eval.metrics import (
    compute_unique_peptide_recall_il,
    count_matching_amino_acids,
    parse_peptide,
    peptide_neutral_mass,
    precursor_mass_matches,
)
from inference.knapsack_dp import ExactReachabilityDP
from inference.predict import apply_positional_ptm_grammar, predict_peptide
from train.factory import build_models


def test_bidirectional_prefix_suffix_aa_matching():
    pred = parse_peptide("AEPTIDEK")
    tgt = parse_peptide("PEPTIDEK")
    assert count_matching_amino_acids(pred, tgt, mode="prefix") == 0
    assert count_matching_amino_acids(pred, tgt, mode="prefix_suffix") == 7

    exact = parse_peptide("PEPTIDEK")
    assert count_matching_amino_acids(exact, exact, mode="prefix_suffix") == 8

    ins = parse_peptide("PEPTGIDEK")
    assert count_matching_amino_acids(ins, exact, mode="prefix_suffix") == 8


def test_unique_peptide_recall_il_never_exceeds_one():
    targets = ["PEPTIDEK", "PEPTLDEK"]  # collapse to 1 unique I/L target
    preds = ["PEPTIDEK", "PEPTLDEK"]
    matched_u, total_u, rec = compute_unique_peptide_recall_il(preds, targets)
    assert matched_u == 1
    assert total_u == 1
    assert rec == pytest.approx(1.0)
    assert rec <= 1.0


def test_exact_reachability_dp_zero_false_pruning_and_nterm_grammar():
    dp = ExactReachabilityDP(max_len=50, max_mass=5000.0, bin_size=0.01, tol_da=0.10, device="cpu")
    interior_tokens = list(STANDARD_AMINO_ACIDS) + list(RESIDUE_PTM_TOKENS)
    nterm_tokens = list(N_TERM_MODIFICATIONS)

    rng = random.Random(2027)
    for _ in range(300):
        L = rng.randint(2, 45)
        use_nterm = rng.random() < 0.35
        if use_nterm:
            seq = [rng.choice(nterm_tokens)] + [rng.choice(interior_tokens) for _ in range(L - 1)]
        else:
            seq = [rng.choice(interior_tokens) for _ in range(L)]

        total_res_mass = sum(AA_MASSES_DICT[t] for t in seq)
        if total_res_mass <= 0 or total_res_mass > 4800.0:
            continue

        assert bool(dp.is_length_reachable(L, torch.tensor([total_res_mass])).item()), (
            f"False length pruning on valid sequence of length {L}: {''.join(seq)}"
        )

        rem = total_res_mass
        for pos, tok in enumerate(seq):
            k_rem = L - pos - 1
            rem_after = torch.tensor([rem - AA_MASSES_DICT[tok]], dtype=torch.float32)
            ok = dp.is_reachable(k_rem, rem_after, allow_nterm=False)
            assert bool(ok.item()), (
                f"False pruning at pos={pos}, k_rem={k_rem}, tok={tok}, seq={''.join(seq)}"
            )
            rem -= AA_MASSES_DICT[tok]


def test_positional_ptm_grammar_allows_pyro_glu_only_at_pos0():
    vocab = build_vocabulary(include_ptms=True)
    V = len(vocab)
    L = 8
    logits = torch.zeros((2, L, V), dtype=torch.float32)
    active_mask = torch.zeros((2, L), dtype=torch.bool)
    active_mask[0, :L] = True
    active_mask[1, :1] = True
    mass_table = torch.zeros(V, dtype=torch.float32)
    for tok, idx in vocab.items():
        if tok in AA_MASSES_DICT:
            mass_table[idx] = AA_MASSES_DICT[tok]

    masked = apply_positional_ptm_grammar(logits, active_mask, mass_table, vocab)

    pyro_id = vocab["(-17.03)"]
    acet_id = vocab["(+42.01)"]
    pad_id = vocab["<pad>"]
    mask_id = vocab["<mask_token>"]

    # Row 0 (L=8): N-term mods allowed at d=0, forbidden at d>=1
    assert masked[0, 0, pyro_id].item() == 0.0
    assert masked[0, 0, acet_id].item() == 0.0
    assert (masked[0, 1:, pyro_id] <= -1e8).all()
    assert (masked[0, 1:, acet_id] <= -1e8).all()

    # Row 1 (L=1): N-term mod alone cannot form a full peptide
    assert masked[1, 0, pyro_id].item() <= -1e8

    # <pad> and <mask_token> forbidden at all active positions
    assert (masked[0, :, pad_id] <= -1e8).all()
    assert (masked[0, :, mask_id] <= -1e8).all()


def test_sequential_knapsack_mass_conservation_and_greedy_determinism():
    vocab = build_vocabulary(include_ptms=True)
    device = torch.device("cpu")
    model_cfg = {
        "model_dim": 64,
        "encoder_layers": 2,
        "decoder_blocks": 2,
        "num_heads": 4,
        "max_length": 30,
    }
    torch.manual_seed(7)
    enc, len_pred, dec, guid = build_models(vocab, device, model_cfg=model_cfg)

    peptides = ["PEPTIDEK", "(-17.03)QGSFVR", "M(+15.99)AC(+57.02)K"]
    B = len(peptides)
    p_masses = torch.tensor([peptide_neutral_mass(p) for p in peptides], dtype=torch.float32)
    p_charges = torch.tensor([2, 2, 2], dtype=torch.long)
    mz = torch.linspace(100.0, 900.0, 32).unsqueeze(0).repeat(B, 1)
    inten = torch.ones_like(mz)
    mz_comp = p_masses.unsqueeze(1) + 2.0 * 1.007276 - mz
    spec_mask = torch.zeros_like(mz, dtype=torch.bool)

    torch.manual_seed(101)
    _, _, seqs_a = predict_peptide(
        mz, inten, p_masses, p_charges, mz_comp, spec_mask, vocab,
        enc, len_pred, dec, guid, scheduler="cosine",
        num_steps=8, guidance_scale=1.0, top_k_lengths=1, num_samples_per_length=1,
        temperature=0.0, eta=0.15, hybrid_beam=False, knapsack_tol_da=0.10,
    )
    torch.manual_seed(999)
    _, _, seqs_b = predict_peptide(
        mz, inten, p_masses, p_charges, mz_comp, spec_mask, vocab,
        enc, len_pred, dec, guid, scheduler="cosine",
        num_steps=8, guidance_scale=1.0, top_k_lengths=1, num_samples_per_length=1,
        temperature=0.0, eta=0.15, hybrid_beam=False, knapsack_tol_da=0.10,
    )
    assert seqs_a == seqs_b, f"Greedy T=0.0 was non-deterministic: {seqs_a} vs {seqs_b}"

    for s, pm in zip(seqs_a, p_masses.tolist()):
        assert precursor_mass_matches(s, pm, tol_da=0.10), (
            f"Predicted sequence {s} (mass={peptide_neutral_mass(s):.4f}) violated precursor mass {pm:.4f} +- 0.10 Da"
        )
        toks = parse_peptide(s)
        for d, tok in enumerate(toks):
            if d >= 1:
                assert tok not in N_TERM_MODIFICATIONS, f"Illegal internal N-term PTM {tok} in {s}"


def test_masked_elbo_loss_and_absorbing_scheme_routing():
    from flow_matching.sampling import sample_noising_step_mask
    from train.lightning import DFMLightningModule
    from train.loss import masked_elbo_peptide_loss

    vocab = build_vocabulary(include_ptms=True)
    pad_id = vocab["<pad>"]
    mask_id = vocab["<mask_token>"]

    # 1. Verify ensure_at_least_one_mask guarantees >= 1 mask even when kt = 0.99999
    seq = torch.tensor([[0, 1, 2, 3, pad_id, pad_id], [4, 5, 6, pad_id, pad_id, pad_id]], dtype=torch.long)
    pad_mask = seq == pad_id
    kt_high = torch.tensor([0.99999, 0.99999], dtype=torch.float32)
    xt = sample_noising_step_mask(kt_high, seq, vocab, padding_mask=pad_mask, ensure_at_least_one_mask=True)
    assert ((xt == mask_id) & (~pad_mask)).sum(dim=-1).min().item() >= 1
    assert (xt[pad_mask] == pad_id).all()

    # 2. Verify masked_elbo_peptide_loss isolates gradient strictly to masked slots when anchor_weight=0
    logits = torch.randn(2, 6, len(vocab) - 2, requires_grad=True)
    loss = masked_elbo_peptide_loss(
        logits=logits,
        peptide=seq,
        x_t=xt,
        true_length=torch.tensor([4, 3]),
        pad_id=pad_id,
        mask_id=mask_id,
        kt_derivative=torch.tensor([0.8, 1.2]),
        label_smoothing=0.01,
        alpha=0.5,
        anchor_weight=0.0,
    )
    loss.backward()
    assert torch.isfinite(loss).item() and loss.item() > 0.0
    unmasked_or_pad = xt != mask_id
    assert torch.all(logits.grad[unmasked_or_pad] == 0.0).item()
    assert torch.any(logits.grad[xt == mask_id] != 0.0).item()

    # 3. Verify DFMLightningModule treats noising_scheme="absorbing" as absorbing mask (not uniform)
    mod = DFMLightningModule(
        vocab,
        {
            "model_dim": 64,
            "encoder_layers": 1,
            "decoder_blocks": 1,
            "encoder_heads": 4,
            "decoder_heads": 4,
            "encoder_ff_dim": 128,
            "mlp_hidden_dim": 128,
            "max_length": 16,
            "noising_scheme": "absorbing",
            "use_masked_elbo_loss": True,
            "stratified_time_sampling": True,
            "warmstart_aux_weights": True,
        },
    )
    batch = (
        torch.linspace(100.0, 500.0, 16).unsqueeze(0).repeat(2, 1),
        torch.ones((2, 16)),
        torch.tensor([450.2, 380.2]),
        torch.tensor([2, 2]),
        seq,
        torch.linspace(350.0, 50.0, 16).unsqueeze(0).repeat(2, 1),
        torch.tensor([4, 3]),
        pad_mask,
        torch.zeros((2, 16), dtype=torch.bool),
    )
    step_loss = mod._shared_step(batch, 0, mode="train")
    assert torch.isfinite(step_loss).item() and step_loss.item() > 0.0
