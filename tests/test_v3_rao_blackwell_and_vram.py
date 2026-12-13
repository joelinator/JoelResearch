"""Unit tests for DFlowNovo v3 Rao-Blackwellized CTMC ELBO and VRAM/Throughput optimizations."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from data.data import build_vocabulary
from data.massive_kb import MassIVEKBStreamingDataset, _fast_preprocess_peaks_np
from flow_matching.sampling import sample_rao_blackwell_mask_and_time, special_token_ids
from flow_matching.scheduler import cosine_scheduler, inverse_cosine_scheduler
from model.model import DFMPeptideDecoder, SpectrumEncoder, _mha_sdpa_forward
from train.lightning import DFMLightningModule
from train.loss import rao_blackwell_masked_elbo_loss


def test_inverse_cosine_scheduler_exactness():
    t = torch.linspace(0.001, 0.999, 500)
    kt, _ = cosine_scheduler(t)
    t_rec = inverse_cosine_scheduler(kt)
    assert torch.allclose(t, t_rec, atol=1e-5), f"Max inverse error: {(t - t_rec).abs().max().item()}"


def test_rao_blackwell_beta_time_unbiasedness_and_bounds():
    torch.manual_seed(42)
    vocab = build_vocabulary(include_ptms=True)
    pad_id, mask_id = special_token_ids(vocab)

    B, L_max = 256, 12
    lengths = torch.randint(1, L_max + 1, (B,))
    seq = torch.randint(0, 20, (B, L_max))
    pad_mask = torch.arange(L_max).unsqueeze(0) >= lengths.unsqueeze(1)
    seq[pad_mask] = pad_id

    xt, t_rb, m_counts = sample_rao_blackwell_mask_and_time(seq, lengths, vocab, padding_mask=pad_mask)
    actual_m = ((xt == mask_id) & (~pad_mask)).sum(dim=-1)
    assert torch.equal(actual_m, m_counts)
    assert (m_counts >= 1).all() and (m_counts <= lengths).all()
    assert (xt[pad_mask] == pad_id).all()
    assert (t_rb > 0.0).all() and (t_rb < 1.0).all()

    # Monte Carlo check of exact Rao-Blackwellized identity on a time-dependent test integrand f_d(t) = 1 + 0.5*t + 0.1*d
    L_fixed = 8
    N_mc = 40000
    seq_mc = torch.zeros((N_mc, L_fixed), dtype=torch.long)
    len_mc = torch.full((N_mc,), L_fixed, dtype=torch.long)
    xt_rb, t_mc, m_mc = sample_rao_blackwell_mask_and_time(seq_mc, len_mc, vocab)
    d_weights = 0.1 * torch.arange(L_fixed, dtype=torch.float32).unsqueeze(0)
    f_vals = (1.0 + 0.5 * t_mc.unsqueeze(1)) + d_weights
    is_m = (xt_rb == mask_id).float()
    rb_est = ((f_vals * is_m).sum(dim=-1) / m_mc.float()).mean().item()

    # Numerical quadrature of (1/L) * int_0^1 [k'(t)/(1-k(t))] * E[sum_{d in M} f_d(t)] dt
    # Note E[sum_{d in M} f_d(t)] = (1 - k(t)) * sum_{d=0}^{L-1} f_d(t), so [1/(L*(1-k))] cancels (1-k)!
    # Exact analytical integral over kappa in [k(0), 1]:
    t_grid = torch.linspace(1e-4, 1.0 - 1e-4, 10000)
    kt_g, dkt_g = cosine_scheduler(t_grid)
    mean_f_t = (1.0 + 0.5 * t_grid) + d_weights.mean().item()
    exact_int = torch.trapezoid(mean_f_t * dkt_g, t_grid).item()
    assert abs(rb_est - exact_int) < 0.015, f"RB={rb_est:.4f} vs Exact={exact_int:.4f}"


def test_sdpa_mha_parity_and_checkpoint_compatibility():
    torch.manual_seed(7)
    mha = torch.nn.MultiheadAttention(embed_dim=64, num_heads=4, dropout=0.0, batch_first=True).eval()
    q = torch.randn(4, 10, 64)
    k = torch.randn(4, 16, 64)
    k_pad = torch.zeros(4, 16, dtype=torch.bool)
    k_pad[:, 12:] = True

    ref_out, _ = mha(q, k, k, key_padding_mask=k_pad, need_weights=False)
    sdpa_out = _mha_sdpa_forward(mha, q, k, k, key_padding_mask=k_pad, training=False)
    assert torch.allclose(ref_out, sdpa_out, atol=1e-5), f"Diff: {(ref_out - sdpa_out).abs().max().item()}"

    ckpt_path = ROOT / "models/dfm_massive_kb_v2.ckpt"
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        vocab = ckpt["vocabulary"]
        mod = DFMLightningModule(vocab, ckpt["hyper_parameters"]["args"])
        missing, unexpected = mod.load_state_dict(ckpt["state_dict"], strict=True)
        assert len(missing) == 0 and len(unexpected) == 0


def test_gradient_checkpointing_parity():
    torch.manual_seed(11)
    vocab = build_vocabulary(include_ptms=True)
    enc_ref = SpectrumEncoder(model_dim=64, num_layers=2, nhead=4, dim_feedforward=128, dropout=0.0, gradient_checkpointing=False)
    enc_chk = SpectrumEncoder(model_dim=64, num_layers=2, nhead=4, dim_feedforward=128, dropout=0.0, gradient_checkpointing=True)
    enc_chk.load_state_dict(enc_ref.state_dict())

    dec_ref = DFMPeptideDecoder.from_vocabulary(vocab, spec_dim=64, emb_dim=64, mlp_hidden_dim=128, n_decoder_blocks=2, num_heads=4, dropout=0.0, gradient_checkpointing=False)
    dec_chk = DFMPeptideDecoder.from_vocabulary(vocab, spec_dim=64, emb_dim=64, mlp_hidden_dim=128, n_decoder_blocks=2, num_heads=4, dropout=0.0, gradient_checkpointing=True)
    dec_chk.load_state_dict(dec_ref.state_dict())

    mz1 = torch.rand(3, 20) * 500.0
    mz2 = 1000.0 - mz1
    inten = torch.rand(3, 20)
    smask = torch.zeros(3, 20, dtype=torch.bool)
    smask[:, 15:] = True
    seq = torch.randint(0, 20, (3, 7))
    pmask = torch.zeros(3, 7, dtype=torch.bool)
    pmask[0, 4:] = True
    t = torch.tensor([0.2, 0.5, 0.8])
    pm = torch.tensor([800.0, 900.0, 1000.0])
    pc = torch.tensor([2, 2, 3])
    ln = torch.tensor([4, 7, 7])

    _, peaks_r, _ = enc_ref(mz1, mz2, inten, smask)
    out_r = dec_ref(t, pm, pc, peaks_r, seq, ln, smask, pmask)
    out_r.sum().backward()

    _, peaks_c, _ = enc_chk(mz1, mz2, inten, smask)
    out_c = dec_chk(t, pm, pc, peaks_c, seq, ln, smask, pmask)
    out_c.sum().backward()

    assert torch.allclose(out_r, out_c, atol=1e-5)
    for (n, p1), (_, p2) in zip(dec_ref.named_parameters(), dec_chk.named_parameters()):
        if p1.grad is not None:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"Grad mismatch in {n}"


def test_fast_peak_preprocess_and_short_peptide_bucketed_streaming(tmp_path):
    vocab = build_vocabulary(include_ptms=True)
    mz_np = np.linspace(100.0, 900.0, 600, dtype=np.float32)
    int_np = np.random.RandomState(0).rand(600).astype(np.float32)
    mz_t, int_t, _ = _fast_preprocess_peaks_np(
        mz_np, int_np, precursor_mass=1200.0, charge=2, top_k=400, remove_precursor=True, is_train=False, dropout_prob=0.0
    )
    assert mz_t.shape == (400,)
    assert torch.all(int_t[:-1] >= int_t[1:]), "Peaks must be sorted descending by intensity"

    # Build synthetic shard including ultra-short L=3, L=5 peptides alongside L=12
    peptides = ["PEK_2", "ADEFK_2", "PEPTIDEK_2", "M(+15.99)PEPTIDER_3"] * 6
    mzs = [np.linspace(120.0, 800.0, 50 + i * 5, dtype=np.float32).tolist() for i in range(len(peptides))]
    ints = [np.linspace(1.0, 10.0, 50 + i * 5, dtype=np.float32).tolist() for i in range(len(peptides))]
    table = pa.table({"m/z": mzs, "int": ints, "peptide_charge": peptides})
    shard_p = tmp_path / "train_000.parquet"
    pq.write_table(table, shard_p)

    ds = MassIVEKBStreamingDataset(
        shard_files=[str(shard_p)],
        vocab=vocab,
        is_train=True,
        min_length=1,
        max_length=50,
        top_k=400,
        shuffle_buffer_size=8,
        bucket_batch_size=6,
        bucket_pool_multiplier=4,
    )
    batches = list(ds)
    assert len(batches) == 4
    seen_short = any((b[6] <= 6).any().item() for b in batches)
    assert seen_short, "Ultra-short peptides (L <= 6) must be retained when min_length=1!"

    # End-to-end DFMLightningModule step with use_rao_blackwell_elbo=True
    mod = DFMLightningModule(
        vocab,
        {
            "model_dim": 64,
            "encoder_layers": 2,
            "encoder_heads": 4,
            "encoder_ff_dim": 128,
            "decoder_blocks": 2,
            "decoder_heads": 4,
            "mlp_hidden_dim": 128,
            "min_length": 1,
            "max_length": 50,
            "noising_scheme": "mask",
            "use_rao_blackwell_elbo": True,
            "learning_rate": 3e-4,
            "weight_decay": 1e-4,
        },
    )
    loss = mod.training_step(batches[0], 0)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    opt_cfg = mod.configure_optimizers()
    opt_cfg["optimizer"].step()
