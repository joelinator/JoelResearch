#!/usr/bin/env python3
"""
Single-Backbone Multi-Schedule Flow-PMC Oracle Diagnostic (`dfm_massive_kb_v3_final_ema.ckpt`, P=400).

Evaluates candidate pool oracle recall across 1 -> 4 distinct reverse CTMC unmasking schedules
using ONLY the single frozen 59.50M MassIVE-KB backbone (`P=400` peaks, `4x4=16` candidates/schedule):
  1. Offset cosine, K=5, kappa_max=0.72 (Default)
  2. Linear schedule, K=5, kappa_max=0.72
  3. Offset cosine, K=5, kappa_max=1.00 (uncapped pre-final schedule)
  4. Offset cosine, K=10, kappa_max=0.72
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path = [p for p in sys.path if p != str(Path(__file__).resolve().parent)]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

import numpy as np
import torch

from data.data import build_dataloader, build_vocabulary, canonicalize_peptide, get_dataset
from flow_matching.scheduler import cosine_scheduler, linear_scheduler
from inference.flow_pmc import build_mass_tables, decode_batch_flow_pmc
from inference.knapsack_dp import ExactReachabilityDP
from inference.pmc_dp import ExactPMCDecoder
from inference.predict import decode_tokens
from train.factory import build_models
from train.io import (
    ensure_checkpoint,
    infer_model_config_from_checkpoint,
    load_checkpoint,
    load_models_from_checkpoint,
)


def il_norm(seq: str) -> str:
    return canonicalize_peptide(seq).replace("I", "L")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/dfm_massive_kb_v3_final_ema.ckpt")
    ap.add_argument("--dataset-name", default="InstaDeepAI/ms_ninespecies_benchmark")
    ap.add_argument("--split", default="test")
    ap.add_argument("--cache-dir", default=str(PROJECT_ROOT / "data" / "cache"))
    ap.add_argument("--top-k-peaks", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--num-samples", type=int, default=0)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output-json", default="artifacts/icml2027/v3/abl_multischedule_oracle_test.json")
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)
    np.random.seed(42)

    ckpt_path = ensure_checkpoint(args.checkpoint, repo_root=PROJECT_ROOT)
    ckpt = load_checkpoint(ckpt_path, map_location=device)
    vocab = ckpt.get("vocabulary") or build_vocabulary(include_ptms=True)
    m_cfg = infer_model_config_from_checkpoint(ckpt)
    enc, lp, dec, guid = build_models(vocab, device, model_cfg=m_cfg)
    load_models_from_checkpoint(ckpt, enc, lp, dec, guid, use_ema=True)
    for mod in (enc, lp, dec, guid):
        mod.eval()

    reach_dp = ExactReachabilityDP.get_default(device=device, tol_da=0.10)
    num_out = dec.head.weight.shape[0]
    pmc_dec = ExactPMCDecoder(vocabulary=vocab, num_output_classes=num_out, bin_size=0.01, max_len=50, device=device)
    mass_info = build_mass_tables(vocab, num_out, device)

    ds = get_dataset(repo_id=args.dataset_name, split=args.split, cache_dir=args.cache_dir)
    if args.num_samples > 0 and args.num_samples < len(ds):
        ds = ds.select(range(args.num_samples))
    n_spec = len(ds)

    loader = build_dataloader(
        ds,
        vocab,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        top_k=args.top_k_peaks,
        is_train=False,
    )

    schedules = [
        ("cosine_k5_cap072", cosine_scheduler, 5, 0.72),
        ("linear_k5_cap072", linear_scheduler, 5, 0.72),
        ("cosine_k5_cap100", cosine_scheduler, 5, 1.00),
        ("cosine_k10_cap072", cosine_scheduler, 10, 0.72),
    ]

    pooled_sets: list[set[str]] = [set() for _ in range(n_spec)]
    targets_il: list[str] = []
    progression = []

    for s_idx, (s_name, sched_fn, k_steps, cap_val) in enumerate(schedules, 1):
        t0 = time.perf_counter()
        offset = 0
        indiv_hits = 0
        with torch.no_grad():
            for batch in loader:
                mz_a, int_a, pm, pc, seq, mz_c, _ln, _pmask, smask = [
                    t.to(device, non_blocking=True) if torch.is_tensor(t) else t for t in batch
                ]
                B = mz_a.shape[0]
                if s_idx == 1:
                    targets_il.extend(il_norm(t_s) for t_s in decode_tokens(seq, vocab))
                out = decode_batch_flow_pmc(
                    mz_arr=mz_a,
                    int_arr=int_a,
                    p_mass=pm,
                    p_chg=pc,
                    mz_comp=mz_c,
                    spec_mask=smask,
                    spectrum_encoder=enc,
                    length_predictor=lp,
                    decoder=dec,
                    guidance=guid,
                    reachability_dp=reach_dp,
                    pmc_decoder=pmc_dec,
                    vocab=vocab,
                    mass_info=mass_info,
                    scheduler_fn=sched_fn,
                    reranker=None,
                    verifier=None,
                    num_steps=k_steps,
                    top_k_lengths=4,
                    num_samples_per_length=4,
                    max_anchor_frac=cap_val,
                    knapsack_tol_da=0.10,
                    collapse_elemental_isomers=True,
                    use_loo_gibbs=False,
                    compute_contrastive_features=False,
                    return_records=True,
                )
                recs = out["records"]
                for i in range(B):
                    t_il = targets_il[offset + i]
                    c_ils = {il_norm(c) for c in recs[i]["candidates"] if c}
                    if t_il in c_ils:
                        indiv_hits += 1
                    pooled_sets[offset + i].update(c_ils)
                offset += B
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        cum_hits = sum(1 for i in range(n_spec) if targets_il[i] in pooled_sets[i])
        mean_unique = float(np.mean([len(s) for s in pooled_sets]))
        entry = {
            "num_schedules": s_idx,
            "added_schedule": s_name,
            "single_schedule_oracle_exact_il": round(indiv_hits / n_spec, 6),
            "cumulative_pool_oracle_exact_il": round(cum_hits / n_spec, 6),
            "mean_unique_il_candidates": round(mean_unique, 2),
            "schedule_wall_seconds": round(dt, 2),
        }
        progression.append(entry)
        print(
            f"[{s_idx}/4] {s_name:20s} | single_oracle={100*indiv_hits/n_spec:.2f}% "
            f"| cum_oracle={100*cum_hits/n_spec:.2f}% | mean_unique={mean_unique:.2f} ({dt:.1f}s)",
            flush=True,
        )

    payload = {
        "checkpoint": str(ckpt_path),
        "dataset": args.dataset_name,
        "split": args.split,
        "num_spectra": n_spec,
        "top_k_peaks": args.top_k_peaks,
        "pool_per_schedule": "4x4=16",
        "note": "Strictly single frozen 59.50M MassIVE-KB backbone (zero extra models, P=400 peaks).",
        "progression": progression,
    }
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved multi-schedule oracle diagnostic -> {out_p}")


if __name__ == "__main__":
    main()
