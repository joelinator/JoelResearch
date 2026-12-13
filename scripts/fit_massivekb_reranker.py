#!/usr/bin/env python3
"""
Leak-Free MassIVE-KB-Only Contrastive Hybrid Reranker Fitting Script for DFlowNovo v3.

Fits `CandidateReranker(mode="contrastive_hybrid")` (Set-Transformer + Multi-Depth Pointwise HistGBDT
+ Pairwise Round-Robin Tournament HistGBDT, exported to pure PyTorch tensors for `weights_only=True`)
EXCLUSIVELY on held-out human MassIVE-KB spectra:
  - Training: `test_001.parquet .. test_006.parquet` (23,133 spectra; multi-scale 4x4=16 & 3x2=6 views)
  - Validation: `test_007.parquet` (3,905 spectra)
Completely disjoint from:
  1. MassIVE-KB backbone training shards (`train_000..train_255.parquet`),
  2. MassIVE-KB live training validation shard (`test_000.parquet`), and
  3. ALL Nine-Species splits (`validation` and `test` — ZERO Nine-Species exposure!).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.constants import M_H, M_H2O
from data.data import build_vocabulary, canonicalize_peptide, spectrum_collate
from data.massive_kb import ensure_shards_available, load_and_preprocess_shards
from inference.knapsack_dp import ExactReachabilityDP
from inference.predict import decode_tokens, predict_peptide
from inference.reranker import (
    CONTRASTIVE_FEATURE_NAMES,
    FEATURE_NAMES,
    CandidateReranker,
    extract_candidate_features,
    extract_contrastive_features_from_records,
)
from train.factory import build_models
from train.io import (
    infer_model_config_from_checkpoint,
    load_checkpoint,
    load_models_from_checkpoint,
    resolve_default_checkpoint,
)


def collect_massivekb_candidates(
    loader: DataLoader,
    vocabulary: dict[str, int],
    spectrum_encoder,
    length_predictor,
    decoder,
    guidance,
    device: torch.device,
    reachability_dp: ExactReachabilityDP,
    num_steps: int = 5,
    top_k_lengths: int = 4,
    num_samples_per_length: int = 4,
    temperature: float = 0.7,
    eta: float = 0.15,
    guidance_scale: float = 1.0,
    knapsack_tol_da: float = 0.10,
    trypsin_prior: bool = False,
    ms1_jitter_ppm: float = 3.5,
) -> list[dict]:
    records: list[dict] = []
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    t0 = time.perf_counter()
    jitter_gen = torch.Generator(device="cpu").manual_seed(2027)

    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            (
                mz_array,
                intensity_array,
                precursor_mass,
                precursor_charge,
                sequence,
                mz_complementary,
                _length,
                _padded_mask,
                spectrum_mask,
            ) = batch

            if ms1_jitter_ppm > 0.0:
                ppm_noise = torch.randn(precursor_mass.shape, generator=jitter_gen, dtype=torch.float32) * float(ms1_jitter_ppm)
                precursor_mass = precursor_mass.float() * (1.0 + ppm_noise * 1e-6)
                mz_complementary = precursor_mass.unsqueeze(1) + 2.0 * M_H - mz_array.float()

            mz_array = mz_array.to(device, non_blocking=True)
            intensity_array = intensity_array.to(device, non_blocking=True)
            precursor_mass = precursor_mass.to(device, non_blocking=True)
            precursor_charge = precursor_charge.to(device, non_blocking=True)
            mz_complementary = mz_complementary.to(device, non_blocking=True)
            spectrum_mask = spectrum_mask.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _, _, _, _, cand_data = predict_peptide(
                    mz_array=mz_array,
                    intensity_array=intensity_array,
                    precursor_mass=precursor_mass,
                    precursor_charge=precursor_charge,
                    mz_complementary=mz_complementary,
                    spectrum_mask=spectrum_mask,
                    vocabulary=vocabulary,
                    spectrum_encoder=spectrum_encoder,
                    length_predictor=length_predictor,
                    decoder=decoder,
                    guidance=guidance,
                    scheduler="cosine",
                    num_steps=num_steps,
                    noising_scheme="mask",
                    eta=eta,
                    guidance_scale=guidance_scale,
                    top_k_lengths=top_k_lengths,
                    num_samples_per_length=num_samples_per_length,
                    temperature=temperature,
                    trypsin_prior=trypsin_prior,
                    hybrid_beam=True,
                    knapsack_tol_da=knapsack_tol_da,
                    reachability_dp=reachability_dp,
                    use_knapsack_filter=True,
                    use_exact_dp_knapsack=True,
                    use_sequential_knapsack=True,
                    enforce_ptm_grammar=True,
                    use_composite_ladders=True,
                    return_scores=True,
                    return_all_candidates=True,
                    compute_contrastive_features=True,
                )

            batch_targets = [canonicalize_peptide(s) for s in decode_tokens(sequence, vocabulary)]
            B = len(batch_targets)
            batch_cand_seqs = cand_data["sequences"]
            batch_cand_lengths = cand_data["cand_lengths"]
            batch_cand_length_lp = cand_data["cand_length_log_probs"]
            batch_mean_log_prob = cand_data["mean_log_prob"]
            batch_delta_m = cand_data["delta_m"]
            batch_frag_score = cand_data["frag_score"]
            batch_expl = cand_data.get("explained_intensity", torch.zeros_like(batch_frag_score))
            batch_cov = cand_data.get("theo_coverage", torch.zeros_like(batch_frag_score))
            batch_ladd = cand_data.get("ladder_score", torch.zeros_like(batch_frag_score))
            batch_bal = cand_data.get("ion_balance", torch.zeros_like(batch_frag_score))
            batch_unm = cand_data.get("unmatched_penalty", torch.zeros_like(batch_frag_score))
            batch_term_bonus = cand_data["terminal_bonus"]
            batch_cfeats = cand_data["contrastive_features"]
            p_masses = precursor_mass.detach().cpu().tolist()

            for i in range(B):
                p_m = float(p_masses[i])
                tgt_residue_mass = max(1.0, p_m - M_H2O)
                c_dm = [float(v) for v in batch_delta_m[i].tolist()]
                c_ppm = [(abs(dm) / tgt_residue_mass) * 1e6 for dm in c_dm]
                records.append(
                    {
                        "target": batch_targets[i],
                        "precursor_mass": p_m,
                        "candidates": [canonicalize_peptide(s) for s in batch_cand_seqs[i]],
                        "cand_lengths": [int(v) for v in batch_cand_lengths[i].tolist()],
                        "cand_length_log_prob": [float(v) for v in batch_cand_length_lp[i].tolist()],
                        "mean_log_prob": [float(v) for v in batch_mean_log_prob[i].tolist()],
                        "delta_m": c_dm,
                        "ppm_error": c_ppm,
                        "frag_score": [float(v) for v in batch_frag_score[i].tolist()],
                        "explained_intensity": [float(v) for v in batch_expl[i].tolist()],
                        "ladder_score": [float(v) for v in batch_ladd[i].tolist()],
                        "theo_coverage": [float(v) for v in batch_cov[i].tolist()],
                        "ion_balance": [float(v) for v in batch_bal[i].tolist()],
                        "unmatched_penalty": [float(v) for v in batch_unm[i].tolist()],
                        "term_bonus": [float(v) for v in batch_term_bonus[i].tolist()],
                        "contrastive_features": batch_cfeats[i].numpy(),
                    }
                )

            if (b_idx + 1) % 10 == 0 or (b_idx + 1) == len(loader):
                dt = time.perf_counter() - t0
                print(f"  Decoded {len(records):,} spectra ({len(records)/max(dt,1e-6):.1f} spec/s)...", flush=True)

    return records


def parse_args():
    parser = argparse.ArgumentParser(description="Fit Contrastive Hybrid Reranker exclusively on held-out MassIVE-KB shards.")
    parser.add_argument("--checkpoint", type=str, default=resolve_default_checkpoint(PROJECT_ROOT))
    parser.add_argument("--data-dir", type=str, default="/dev/shm/massive_kb")
    parser.add_argument("--save-reranker", type=str, default="models/listnet_reranker.pt")
    parser.add_argument("--output-json", type=str, default="artifacts/icml2027/v3/massivekb_reranker_v3_contrastive_no_trypsin.json")
    parser.add_argument("--mode", choices=["contrastive_hybrid", "linear", "mlp"], default="contrastive_hybrid")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--top-k-peaks", type=int, default=0, help="0 = infer from checkpoint hyper_parameters (fallback 400).")
    parser.add_argument("--num-steps", type=int, default=5)
    parser.add_argument("--top-k-lengths", type=int, default=4)
    parser.add_argument("--num-samples-per-length", type=int, default=4)
    parser.add_argument("--multi-scale-beam", action=argparse.BooleanOptionalAction, default=True, help="Also include 3x2=6 Hybrid-6 view during training/validation.")
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--eta", type=float, default=0.15)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--trypsin-prior", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--ms1-jitter-ppm", type=float, default=3.5, help="Realistic Orbitrap MS1 precursor mass jitter (ppm) to bridge 0-ppm MassIVE-KB theoretical precursors.")
    parser.add_argument("--fixed-blend-weights", type=str, default="", help="Optional comma-separated convex blend weights w_set,w_pw,w_pair (e.g. '0.50,0.40,0.10').")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    all_test_shards = ensure_shards_available("test", 8, args.data_dir)
    rerank_train_files = [p for p in all_test_shards if any(f"test_{i:03d}" in p for i in range(1, 7))]
    rerank_val_files = [p for p in all_test_shards if "test_007" in p]

    print(f"[MassIVE-KB Reranker] Loading model from {args.checkpoint}...")
    ckpt = load_checkpoint(str(args.checkpoint), map_location=device)
    vocabulary = ckpt.get("vocabulary") or build_vocabulary(include_ptms=True)
    m_cfg = infer_model_config_from_checkpoint(ckpt)
    spectrum_encoder, length_predictor, decoder, guidance = build_models(vocabulary, device, model_cfg=m_cfg)
    load_models_from_checkpoint(ckpt, spectrum_encoder, length_predictor, decoder, guidance, use_ema=True)
    spectrum_encoder.eval()
    length_predictor.eval()
    decoder.eval()
    guidance.eval()
    reach_dp = ExactReachabilityDP.get_default(device=device, tol_da=0.10)

    ckpt_args = ckpt.get("hyper_parameters", {}).get("args", {}) if isinstance(ckpt.get("hyper_parameters"), dict) else {}
    top_k_peaks = int(args.top_k_peaks) if args.top_k_peaks > 0 else int(ckpt_args.get("top_k_peaks", 400))
    min_len = int(ckpt_args.get("min_length", 1) or 1)
    print(f"[MassIVE-KB Reranker] Using top_k_peaks={top_k_peaks}, min_length={min_len}, steps={args.num_steps}", flush=True)

    train_ds = load_and_preprocess_shards(rerank_train_files, vocabulary, is_train=False, min_length=min_len, max_length=50, top_k=top_k_peaks)
    val_ds = load_and_preprocess_shards(rerank_val_files, vocabulary, is_train=False, min_length=min_len, max_length=50, top_k=top_k_peaks)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
        collate_fn=lambda b: spectrum_collate(b, vocab=vocabulary),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
        collate_fn=lambda b: spectrum_collate(b, vocab=vocabulary),
    )

    m_primary = args.top_k_lengths * args.num_samples_per_length
    print(f"[MassIVE-KB Reranker] Generating {args.top_k_lengths}x{args.num_samples_per_length}={m_primary} candidates on {len(train_ds):,} train & {len(val_ds):,} val spectra...")
    torch.manual_seed(42)
    train_records = collect_massivekb_candidates(
        train_loader, vocabulary, spectrum_encoder, length_predictor, decoder, guidance,
        device=device, reachability_dp=reach_dp, num_steps=args.num_steps,
        top_k_lengths=args.top_k_lengths, num_samples_per_length=args.num_samples_per_length,
        temperature=args.temperature, eta=args.eta, guidance_scale=args.guidance_scale,
        trypsin_prior=args.trypsin_prior, ms1_jitter_ppm=args.ms1_jitter_ppm,
    )
    torch.manual_seed(42)
    val_records = collect_massivekb_candidates(
        val_loader, vocabulary, spectrum_encoder, length_predictor, decoder, guidance,
        device=device, reachability_dp=reach_dp, num_steps=args.num_steps,
        top_k_lengths=args.top_k_lengths, num_samples_per_length=args.num_samples_per_length,
        temperature=args.temperature, eta=args.eta, guidance_scale=args.guidance_scale,
        trypsin_prior=args.trypsin_prior, ms1_jitter_ppm=args.ms1_jitter_ppm,
    )

    extra_tr_views = []
    extra_va_views = []
    if args.mode == "contrastive_hybrid":
        X_train, y_train = extract_contrastive_features_from_records(train_records)
        X_val, y_val = extract_contrastive_features_from_records(val_records)
        if args.multi_scale_beam and (args.top_k_lengths, args.num_samples_per_length) != (3, 2):
            print("[MassIVE-KB Reranker] Generating auxiliary 3x2=6 (Hybrid-6) candidate view for multi-scale beam calibration...")
            torch.manual_seed(42)
            tr_h6 = collect_massivekb_candidates(
                train_loader, vocabulary, spectrum_encoder, length_predictor, decoder, guidance,
                device=device, reachability_dp=reach_dp, num_steps=args.num_steps,
                top_k_lengths=3, num_samples_per_length=2,
                temperature=args.temperature, eta=args.eta, guidance_scale=args.guidance_scale,
                trypsin_prior=args.trypsin_prior, ms1_jitter_ppm=args.ms1_jitter_ppm,
            )
            torch.manual_seed(42)
            va_h6 = collect_massivekb_candidates(
                val_loader, vocabulary, spectrum_encoder, length_predictor, decoder, guidance,
                device=device, reachability_dp=reach_dp, num_steps=args.num_steps,
                top_k_lengths=3, num_samples_per_length=2,
                temperature=args.temperature, eta=args.eta, guidance_scale=args.guidance_scale,
                trypsin_prior=args.trypsin_prior, ms1_jitter_ppm=args.ms1_jitter_ppm,
            )
            extra_tr_views.append(extract_contrastive_features_from_records(tr_h6))
            extra_va_views.append(extract_contrastive_features_from_records(va_h6))
    else:
        X_train, y_train = extract_candidate_features(train_records)
        X_val, y_val = extract_candidate_features(val_records)

    greedy_val = float(np.mean(y_val[:, 0]))
    oracle_val = float(np.mean(y_val.any(axis=-1)))
    print(f"  [Val test_007] Greedy Cand-0 Exact(I/L): {greedy_val*100:.2f}% | Oracle Top-{m_primary}: {oracle_val*100:.2f}%")

    train_pep_set = {canonicalize_peptide(r["target"]).replace("I", "L") for r in train_records}
    disjoint_mask = np.array(
        [canonicalize_peptide(r["target"]).replace("I", "L") not in train_pep_set for r in val_records],
        dtype=bool,
    )
    fixed_bw = [float(x) for x in args.fixed_blend_weights.split(",") if x.strip()] if args.fixed_blend_weights.strip() else None

    if args.mode == "contrastive_hybrid":
        reranker = CandidateReranker(mode="contrastive_hybrid")
        res = reranker.fit_contrastive_hybrid(
            features=X_train,
            match_il=y_train,
            val_features=X_val,
            val_match_il=y_val,
            extra_train_views=extra_tr_views,
            extra_val_views=extra_va_views,
            fixed_blend_weights=fixed_bw,
            device=str(device),
        )
        h6_val_acc = None
        if extra_va_views:
            xv6, yv6 = extra_va_views[0]
            p6 = reranker.rerank(xv6)
            h6_val_acc = float(np.mean(yv6[np.arange(len(yv6)), p6]))
            print(f"  [Val test_007] Contrastive Hybrid Exact(I/L) @ Hybrid-6 : {h6_val_acc*100:.2f}% (Oracle@6={yv6.any(-1).mean()*100:.2f}%)")
        val_preds_all = reranker.rerank(X_val)
        disj_greedy = float(np.mean(y_val[disjoint_mask, 0])) if disjoint_mask.any() else 0.0
        disj_rerank = float(np.mean(y_val[disjoint_mask, val_preds_all[disjoint_mask]])) if disjoint_mask.any() else 0.0
        disj_oracle = float(np.mean(y_val[disjoint_mask].any(axis=-1))) if disjoint_mask.any() else 0.0
        print(
            f"  [Val test_007] Contrastive Hybrid Exact(I/L) @ Hybrid-{m_primary}: {res['val_exact_il']*100:.2f}% "
            f"(train={res['train_exact_il']*100:.2f}%, blend={res['blend_weights']})"
        )
        print(
            f"  [Val test_007 Peptide-Disjoint Subset N={int(disjoint_mask.sum()):,}] "
            f"Greedy={disj_greedy*100:.2f}% -> Reranker={disj_rerank*100:.2f}% (Oracle={disj_oracle*100:.2f}%)"
        )
        reranker.save(args.save_reranker)
        # Verify weights_only=True reload bit-for-bit!
        reloaded = CandidateReranker.load(args.save_reranker, device="cpu")
        rel_preds = reloaded.rerank(X_val)
        rel_acc = float(np.mean(y_val[np.arange(len(y_val)), rel_preds]))
        print(f"  [Reload Check weights_only=True] Exact(I/L) = {rel_acc*100:.2f}% (diff={abs(rel_acc - res['val_exact_il']):.6f})")

        summary = {
            "checkpoint": args.checkpoint,
            "training_corpus": "MassIVE-KB held-out shards test_001..test_006 (ZERO Nine-Species exposure)",
            "validation_corpus": "MassIVE-KB held-out shard test_007",
            "num_train_spectra": len(train_records),
            "num_val_spectra": len(val_records),
            "num_val_peptide_disjoint_spectra": int(disjoint_mask.sum()),
            "ms1_jitter_ppm": float(args.ms1_jitter_ppm),
            "num_steps": args.num_steps,
            "primary_candidates": m_primary,
            "trypsin_prior": args.trypsin_prior,
            "val_greedy_cand0_exact_il": greedy_val,
            "val_oracle_primary_exact_il": oracle_val,
            "selected_mode": "contrastive_hybrid",
            "selected_val_exact_il": res["val_exact_il"],
            "val_peptide_disjoint_greedy_exact_il": disj_greedy,
            "val_peptide_disjoint_reranker_exact_il": disj_rerank,
            "val_peptide_disjoint_oracle_exact_il": disj_oracle,
            "val_hybrid6_exact_il": h6_val_acc,
            "blend_weights": res["blend_weights"],
            "feature_names": CONTRASTIVE_FEATURE_NAMES,
            "saved_reranker": args.save_reranker,
        }
    else:
        reranker = CandidateReranker(mode=args.mode)
        res = reranker.fit_listnet(X_train, y_train, X_val, y_val, epochs=250, lr=0.01, weight_decay=1e-4, device=str(device))
        reranker.save(args.save_reranker)
        summary = {
            "checkpoint": args.checkpoint,
            "selected_mode": args.mode,
            "selected_val_exact_il": res["val_exact_il"],
            "feature_names": FEATURE_NAMES,
            "saved_reranker": args.save_reranker,
        }

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[MassIVE-KB Reranker] Saved reranker -> {args.save_reranker}")


if __name__ == "__main__":
    main()
