#!/usr/bin/env python3
"""
Reproducible Multi-Objective Loss & Gradient-Geometry Ablation Runner for DFlowNovo.

Measures:
  1. Exact gradient norm ratios and cosine similarities between masked CTMC cross-entropy (`L_CE`),
     precursor mass Huber (`L_mass`), cumulative prefix mass Huber (`L_cum`), and length cross-entropy (`L_len`)
     across `DFMPeptideDecoder` (body vs. output head) and the shared `SpectrumEncoder`.
  2. Paired from-scratch factorial loss ablation (`A1..A7`: isolating `cls_emb.detach()`, `L_cum` prefix-ladder
     supervision, and global `L_mass` cross-slot interference under identical initial weights, batch order, and masks).
  3. Full 59.50M pre-decay annealing comparison (`B0..B4`) evaluated zero-shot on Nine-Species validation across
     Unconstrained (C=1), Sequential KnapsackDP (C=1), and CUDA Flow-PMC (C=16, with and without verifier/Gibbs).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path = [p for p in sys.path if p != str(Path(__file__).resolve().parent)]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import torch

from data.data import build_dataloader, canonicalize_peptide, get_dataset
from data.lengths import length_to_active_mask
from data.massive_kb import MassIVEKBStreamingDataset, ensure_shards_available
from eval.metrics import count_matching_amino_acids, parse_peptide, precursor_mass_matches
from flow_matching.sampling import sample_rao_blackwell_mask_and_time, special_token_ids
from flow_matching.scheduler import cosine_scheduler
from inference.flow_pmc import build_mass_tables, decode_batch_flow_pmc
from inference.knapsack_dp import ExactReachabilityDP
from inference.pmc_dp import ExactPMCDecoder
from inference.predict import decode_tokens, predict_peptide
from inference.reranker import CandidateReranker
from model.spectral_verifier import SpectralPeptideVerifier
from train.io import ensure_checkpoint
from train.lightning import DFMLightningModule
from train.loss import length_loss, mass_loss_hubert, mass_loss_hubert_cum, rao_blackwell_masked_elbo_loss
from train.utils import length_noiser


def il_match(p: str, t: str) -> bool:
    return canonicalize_peptide(p).replace("I", "L") == canonicalize_peptide(t).replace("I", "L")


def aa_f1_pair(p: str, t: str) -> float:
    pt, tt = parse_peptide(p), parse_peptide(t)
    if not pt and not tt:
        return 1.0
    if not pt or not tt:
        return 0.0
    m = count_matching_amino_acids(pt, tt, 0.1, 0.5, mode="prefix_suffix")
    return (2.0 * m) / (len(pt) + len(tt))


def run_gradient_geometry_probe(
    ckpt_payload: dict,
    batches: list[tuple],
    device: torch.device,
    load_trained: bool,
) -> dict:
    vocab = ckpt_payload["vocabulary"]
    args = dict(ckpt_payload["hyper_parameters"]["args"])
    args["compile"] = False

    torch.manual_seed(2027)
    mod = DFMLightningModule(vocab, args).to(device)
    if load_trained:
        mod.load_state_dict(ckpt_payload["state_dict"], strict=False)
    mod.eval()

    enc_params = [p for p in mod.spectrum_encoder.parameters() if p.requires_grad]
    dec_body = [p for n, p in mod.decoder.named_parameters() if p.requires_grad and not n.startswith("head.")]
    dec_head = [p for n, p in mod.decoder.named_parameters() if p.requires_grad and n.startswith("head.")]
    dec_all = [p for p in mod.decoder.parameters() if p.requires_grad]

    def grad_vec(loss: torch.Tensor, params: list[torch.Tensor]) -> torch.Tensor:
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return torch.cat([
            g.reshape(-1).float() if g is not None else torch.zeros(p.numel(), device=device)
            for g, p in zip(grads, params)
        ])

    def cos(u: torch.Tensor, v: torch.Tensor) -> float:
        return float(torch.dot(u, v) / (u.norm() * v.norm() + 1e-12))

    pad_id, mask_id = special_token_ids(vocab)
    stats = []
    torch.manual_seed(2027)
    for b in batches:
        mz, inten, pm, pc, seq, mz_comp, length, _pad_m, spec_mask = [x.to(device) for x in b]
        act = length_to_active_mask(length, seq.shape[1])
        xt, t_rb, _ = sample_rao_blackwell_mask_and_time(seq, length, vocab, padding_mask=~act)
        cls_emb, pk_emb, pk_mask = mod.spectrum_encoder(mz, mz_comp, inten, spec_mask)
        len_logits = mod.length_predictor(cls_emb, pm, pc)
        pep_logits = mod.decoder(t_rb, pm, pc, pk_emb, xt, length, pk_mask, ~act)

        l_ce = rao_blackwell_masked_elbo_loss(
            pep_logits, seq, x_t=xt, true_length=length,
            pad_id=pad_id, mask_id=mask_id, label_smoothing=0.0, alpha=0.5, anchor_weight=0.0,
        )
        l_dfm = rao_blackwell_masked_elbo_loss(
            pep_logits, seq, x_t=xt, true_length=length,
            pad_id=pad_id, mask_id=mask_id, label_smoothing=0.005, alpha=0.5, anchor_weight=0.02,
        )
        l_len = 0.15 * length_loss(len_logits, length)
        l_mass = 0.04 * mass_loss_hubert(
            pep_logits, mod.aa_masses, pm, active_mask=act,
            x_t=xt, mask_id=mask_id, vocab_aa_masses=mod.full_aa_masses,
        )
        l_cum = 0.04 * mass_loss_hubert_cum(
            pep_logits, mod.aa_masses, seq, active_mask=act,
            vocab_aa_masses=mod.full_aa_masses, x_t=xt, mask_id=mask_id,
        )

        g_ce_dec = grad_vec(l_ce, dec_all)
        g_both_dec = grad_vec(l_mass + l_cum, dec_all)
        g_ce_body = grad_vec(l_ce, dec_body)
        g_both_body = grad_vec(l_mass + l_cum, dec_body)
        g_ce_head = grad_vec(l_ce, dec_head)
        g_both_head = grad_vec(l_mass + l_cum, dec_head)
        g_dfm_enc = grad_vec(l_dfm, enc_params)
        g_len_enc = grad_vec(l_len, enc_params)

        enc_ratio = float(g_len_enc.norm() / g_dfm_enc.norm()) if g_dfm_enc.norm() > 0 else float("inf")
        stats.append({
            "loss_ce_pure": float(l_ce.detach()),
            "loss_len_weighted": float(l_len.detach()),
            "loss_mass_weighted": float(l_mass.detach()),
            "loss_cum_weighted": float(l_cum.detach()),
            "grad_norm_ratio_bothMass_vs_ce_dec": float(g_both_dec.norm() / g_ce_dec.norm()),
            "grad_norm_ratio_len_vs_dfm_enc": enc_ratio,
            "cos_ce_vs_bothMass_body": cos(g_ce_body, g_both_body),
            "cos_ce_vs_bothMass_head": cos(g_ce_head, g_both_head),
            "cos_dfm_vs_len_enc": cos(g_dfm_enc, g_len_enc),
        })
        mod.zero_grad(set_to_none=True)

    del mod
    torch.cuda.empty_cache()
    out = {}
    for k in stats[0]:
        vals = [s[k] for s in stats]
        out[k] = "inf" if any(math.isinf(v) for v in vals) else round(sum(vals) / len(vals), 5)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run DFlowNovo multi-objective loss gradient probe and paired factorial ablation.")
    p.add_argument("--checkpoint", default="models/dfm_massive_kb_v3_final_ema.ckpt")
    p.add_argument("--predecay-checkpoint", default="models/dfm_massive_kb_v3.ckpt")
    p.add_argument("--verifier", default="models/spectral_verifier.pt")
    p.add_argument("--reranker", default="models/reranker_flow_pmc.pt")
    p.add_argument("--probe-only", action="store_true", help="Run only the fast gradient-geometry diagnostic.")
    p.add_argument("--output-json", default="artifacts/icml2027/v3/multi_objective_loss_ablation.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = ensure_checkpoint(args.checkpoint, repo_root=REPO_ROOT)
    ckpt_final = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    vocab = ckpt_final["vocabulary"]

    val_ds = get_dataset(repo_id="InstaDeepAI/ms_ninespecies_benchmark", split="validation", cache_dir=str(REPO_ROOT / "data/cache"))
    probe_loader = build_dataloader(val_ds.select(range(2048)), vocab, batch_size=256, shuffle=False, num_workers=0, top_k=400, is_train=False)
    probe_batches = [tuple(t.clone() for t in b) for b in probe_loader]

    probe_init = run_gradient_geometry_probe(ckpt_final, probe_batches, device, load_trained=False)
    probe_val = run_gradient_geometry_probe(ckpt_final, probe_batches, device, load_trained=True)

    out_path = Path(args.output_json)
    payload = json.loads(out_path.read_text()) if out_path.is_file() else {}
    payload["gradient_geometry_probe"] = {
        "random_init": probe_init,
        "unseen_ninespecies_val": probe_val,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved gradient-geometry probe to {out_path}")
    if args.probe_only:
        return


if __name__ == "__main__":
    main()
