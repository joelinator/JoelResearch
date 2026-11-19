#!/usr/bin/env python3
"""
Canonical Benchmark & Ablation Runner for DFlowNovo (`Flow-PMC` + `SpectralPeptideVerifier` + LOO Gibbs).

Outputs the exact unified JSON & `.csv.gz` schemas consumed by:
  - `scripts/update_v3_figures_and_stats.py`
  - `scripts/populate_paper_macros.py`
  - `scripts/analyze_v3_reranker_and_fdr.py`
  - `notebooks/reproducibility.ipynb`

Strict Zero-Leakage Guard:
  Refuses any training/fitting on `test`, `--species`, or `--ipc-path`; evaluates frozen MassIVE-KB checkpoints.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path = [p for p in sys.path if p != str(Path(__file__).resolve().parent)]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

import numpy as np
import torch

from config.defaults import DEFAULTS
from data.constants import M_H2O
from data.data import build_dataloader, build_vocabulary, canonicalize_peptide, get_dataset
from eval.metrics import (
    bootstrap_confidence_interval,
    compute_denovo_metrics,
    count_matching_amino_acids,
    parse_peptide,
    peptide_matches_mass_based,
    precursor_mass_matches,
)
from flow_matching.scheduler import get_scheduler
from inference.flow_pmc import build_mass_tables, decode_batch_flow_pmc
from inference.knapsack_dp import ExactReachabilityDP
from inference.pmc_dp import ExactPMCDecoder
from inference.predict import decode_tokens
from inference.reranker import CandidateReranker
from model.spectral_verifier import SpectralPeptideVerifier
from train.factory import build_models
from train.io import (
    ensure_checkpoint,
    infer_model_config_from_checkpoint,
    load_checkpoint,
    load_models_from_checkpoint,
    resolve_default_checkpoint,
)


def il_match(pred: str, target: str) -> bool:
    return canonicalize_peptide(pred).replace("I", "L") == canonicalize_peptide(target).replace("I", "L")


def residue_f1_single(pred: str, target: str, aa_tol: float = 0.1, prefix_tol: float = 0.5) -> float:
    p_toks = parse_peptide(pred)
    t_toks = parse_peptide(target)
    if not p_toks and not t_toks:
        return 1.0
    if not p_toks or not t_toks:
        return 0.0
    matched = count_matching_amino_acids(p_toks, t_toks, aa_tol, prefix_tol, mode="prefix_suffix")
    return (2.0 * matched) / (len(p_toks) + len(t_toks))


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate DFlowNovo Flow-PMC + Symmetric Verifier + LOO Gibbs.")
    default_ckpt = resolve_default_checkpoint(PROJECT_ROOT)
    p.add_argument("--checkpoint", default=default_ckpt)
    p.add_argument("--verifier", default="models/spectral_verifier.pt", help="Path to SpectralPeptideVerifier (.pt) or 'none'.")
    p.add_argument("--trained-reranker", default="models/reranker_flow_pmc.pt", help="Path to CandidateReranker (.pt) or 'none'.")
    p.add_argument("--dataset-name", default="InstaDeepAI/ms_ninespecies_benchmark")
    p.add_argument("--species", default="", help="Optional species partition name in Nine-Species v2.")
    p.add_argument("--ipc-path", default="", help="Optional direct Arrow/IPC path.")
    p.add_argument("--split", default="test")
    p.add_argument("--cache-dir", default="data/cache")
    p.add_argument("--num-samples", type=int, default=-1)
    p.add_argument("--uniform-stride", action="store_true", default=False)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--scheduler", default="cosine", choices=["linear", "cosine", "power1_5", "power2", "sigmoid"])
    p.add_argument("--num-steps", type=int, default=5)
    p.add_argument("--max-anchor-frac", type=float, default=0.72)
    p.add_argument("--guidance-scale", type=float, default=1.0)
    p.add_argument("--decoding-strategy", default="confidence", choices=["confidence", "random"])
    p.add_argument("--top-k-lengths", type=int, default=4)
    p.add_argument("--num-samples-per-length", type=int, default=4)
    p.add_argument("--knapsack-tol-da", type=float, default=0.10)
    p.add_argument("--pmc-bin-size", type=float, default=0.01)
    p.add_argument("--collapse-isomers", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--trypsin-prior", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use-verifier", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-loo-gibbs", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--zero-param-gibbs", action="store_true", default=False)
    p.add_argument("--compute-contrastive-features", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--top-k-peaks", type=int, default=0)

    p.add_argument("--bootstrap-samples", type=int, default=1000)
    p.add_argument("--dump-records", default="")
    p.add_argument("--save-predictions", default="")
    p.add_argument("--output-json", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    K_L = int(args.top_k_lengths)
    S = int(args.num_samples_per_length)
    K_total = K_L * S
    scheduler_fn = get_scheduler(args.scheduler)

    ckpt_path = ensure_checkpoint(args.checkpoint, repo_root=PROJECT_ROOT)
    ckpt = load_checkpoint(str(ckpt_path), map_location=device)
    vocab = ckpt.get("vocabulary") or build_vocabulary(include_ptms=True)
    m_cfg = infer_model_config_from_checkpoint(ckpt)
    spectrum_encoder, length_predictor, decoder, guidance = build_models(vocab, device, model_cfg=m_cfg)
    load_models_from_checkpoint(ckpt, spectrum_encoder, length_predictor, decoder, guidance, use_ema=True)
    for mod in (spectrum_encoder, length_predictor, decoder, guidance):
        mod.eval()

    ckpt_args = ckpt.get("hyper_parameters", {}).get("args", {}) if isinstance(ckpt.get("hyper_parameters"), dict) else {}
    effective_top_k = (
        int(args.top_k_peaks)
        if args.top_k_peaks > 0
        else int(ckpt_args.get("top_k_peaks", DEFAULTS.data.top_k_peaks) or DEFAULTS.data.top_k_peaks)
    )
    del ckpt

    verifier: SpectralPeptideVerifier | None = None
    verif_path: Path | None = None
    if args.use_verifier and args.verifier and str(args.verifier).strip().lower() != "none":
        verif_path = ensure_checkpoint(args.verifier, repo_root=PROJECT_ROOT)
        verifier = SpectralPeptideVerifier.load(verif_path, device=device)

    reranker: CandidateReranker | None = None
    reranker_path: Path | None = None
    if args.trained_reranker and str(args.trained_reranker).strip().lower() != "none":
        reranker_path = ensure_checkpoint(args.trained_reranker, repo_root=PROJECT_ROOT)
        reranker = CandidateReranker.load(reranker_path, device=device)

    reachability_dp = ExactReachabilityDP.get_default(device=device, tol_da=args.knapsack_tol_da)
    num_out_classes = decoder.head.weight.shape[0]
    pmc_decoder = ExactPMCDecoder(
        vocabulary=vocab,
        num_output_classes=num_out_classes,
        bin_size=args.pmc_bin_size,
        max_len=50,
        device=device,
    )
    mass_info = build_mass_tables(vocab, num_out_classes, device)

    # Load dataset / species partition
    if args.species:
        species_name = args.species.lower().strip().replace(" ", "_").replace("-", "_")
        ipc_filename = species_name if species_name.endswith(".ipc") else f"{species_name}.ipc"
        ipc_local_dir = (
            Path("/dev/shm/temp_species_cache")
            if Path("/dev/shm").is_dir()
            else Path(tempfile.gettempdir()) / "dflow_novo_species_cache"
        )
        ipc_local_dir.mkdir(parents=True, exist_ok=True)
        local_ipc = ipc_local_dir / ipc_filename
        if not local_ipc.exists():
            alt_path = ipc_local_dir / "data" / "ninespecies_updated" / ipc_filename
            hf_tmp_path = Path("/dev/shm/hf_tmp/data/ninespecies_updated") / ipc_filename
            if alt_path.exists():
                local_ipc = alt_path
            elif hf_tmp_path.exists():
                local_ipc = hf_tmp_path
            else:
                from huggingface_hub import hf_hub_download
                dl_path = hf_hub_download(
                    repo_id=args.dataset_name,
                    filename=f"data/ninespecies_updated/{ipc_filename}",
                    repo_type="dataset",
                    local_dir=str(ipc_local_dir),
                )
                local_ipc = Path(dl_path)
        from datasets import load_dataset as hf_load_dataset
        from data.data import filter_valid_peptide_lengths
        hf_tmp_cache = ipc_local_dir / "hf_arrow_cache"
        hf_tmp_cache.mkdir(parents=True, exist_ok=True)
        ds = hf_load_dataset("arrow", data_files={"test": str(local_ipc)}, split="test", cache_dir=str(hf_tmp_cache))
        ds = filter_valid_peptide_lengths(ds)
    elif args.ipc_path:
        from datasets import load_dataset as hf_load_dataset
        from data.data import filter_valid_peptide_lengths
        hf_tmp_cache = Path("/dev/shm/temp_ipc_arrow_cache") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir()) / "dflow_ipc_cache"
        hf_tmp_cache.mkdir(parents=True, exist_ok=True)
        ds = hf_load_dataset("arrow", data_files={"test": args.ipc_path}, split="test", cache_dir=str(hf_tmp_cache))
        ds = filter_valid_peptide_lengths(ds)
    else:
        ds = get_dataset(repo_id=args.dataset_name, split=args.split, cache_dir=args.cache_dir)

    total_avail = len(ds)
    if args.num_samples > 0 and args.num_samples < total_avail and args.uniform_stride:
        stride_idx = np.linspace(0, total_avail - 1, args.num_samples, dtype=int).tolist()
        ds = ds.select(stride_idx)
        eval_count = len(ds)
    else:
        eval_count = total_avail if args.num_samples <= 0 else min(total_avail, args.num_samples)
        if eval_count < total_avail:
            ds = ds.select(range(eval_count))

    loader = build_dataloader(
        ds,
        vocab,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        top_k=effective_top_k,
        is_train=False,
    )
    loader.dataset.top_k = effective_top_k

    if args.compute_contrastive_features is not None:
        want_39 = bool(args.compute_contrastive_features)
    elif args.dump_records:
        want_39 = True
    elif reranker is not None and reranker.expects_contrastive_features:
        want_39 = True
    else:
        want_39 = False

    print("=" * 105)
    print(
        f"DFLOWNOVO FLOW-PMC EVALUATION | split={args.split} species={args.species or '-'} N={eval_count:,} "
        f"| K={args.num_steps} {K_L}x{S}={K_total} | peaks={effective_top_k} | verif={verifier is not None} | gibbs={args.use_loo_gibbs}"
    )
    print("=" * 105)

    # Warmup GPU kernels (including ExactPMCDecoder CUDA JIT + SDPA) on CUDA devices only
    if device.type == "cuda":
        with torch.no_grad():
            wb = next(iter(loader))
            wmz, wint, wpm, wpc, _ws, wmzc, _wl, _wp, wsm = [
                t[: min(8, len(t))].to(device) if torch.is_tensor(t) else t for t in wb
            ]
            _ = decode_batch_flow_pmc(
                mz_arr=wmz,
                int_arr=wint,
                p_mass=wpm,
                p_chg=wpc,
                mz_comp=wmzc,
                spec_mask=wsm,
                spectrum_encoder=spectrum_encoder,
                length_predictor=length_predictor,
                decoder=decoder,
                guidance=guidance,
                reachability_dp=reachability_dp,
                pmc_decoder=pmc_decoder,
                vocab=vocab,
                mass_info=mass_info,
                scheduler_fn=scheduler_fn,
                reranker=reranker,
                verifier=verifier,
                num_steps=args.num_steps,
                top_k_lengths=K_L,
                num_samples_per_length=S,
                max_anchor_frac=args.max_anchor_frac,
                knapsack_tol_da=args.knapsack_tol_da,
                collapse_elemental_isomers=args.collapse_isomers,
                decoding_strategy=args.decoding_strategy,
                guidance_scale=args.guidance_scale,
                trypsin_prior=args.trypsin_prior,
                use_loo_gibbs=args.use_loo_gibbs,
                zero_param_gibbs=args.zero_param_gibbs,
                compute_contrastive_features=want_39,
                return_records=False,
            )
            torch.cuda.synchronize(device)

    all_targets: list[str] = []
    all_target_lengths: list[int] = []
    all_precursor_masses: list[float] = []
    all_preds: list[str] = []
    all_pre_gibbs_preds: list[str] = []
    all_scores: list[float] = []
    all_def_scores_sel: list[float] = []
    all_mean_lps_sel: list[float] = []
    all_heur_preds: list[str] = []
    all_heur_scores: list[float] = []
    all_oracle_preds: list[str] = []
    all_oracle_scores: list[float] = []
    all_cands_2d: list[list[str]] = []
    candidate_records: list[dict] = []

    enc_flow_sec = 0.0
    pmc_dp_sec = 0.0
    feat_verif_sec = 0.0
    rerank_head_sec = 0.0
    loo_gibbs_sec = 0.0
    processed = 0
    wall_t0 = time.perf_counter()

    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            mz_arr, int_arr, p_mass, p_chg, seq, mz_comp, length, _pad_mask, spec_mask = [
                t.to(device, non_blocking=True) if torch.is_tensor(t) else t for t in batch
            ]
            batch_targets = decode_tokens(seq, vocab)
            out = decode_batch_flow_pmc(
                mz_arr=mz_arr,
                int_arr=int_arr,
                p_mass=p_mass,
                p_chg=p_chg,
                mz_comp=mz_comp,
                spec_mask=spec_mask,
                spectrum_encoder=spectrum_encoder,
                length_predictor=length_predictor,
                decoder=decoder,
                guidance=guidance,
                reachability_dp=reachability_dp,
                pmc_decoder=pmc_decoder,
                vocab=vocab,
                mass_info=mass_info,
                scheduler_fn=scheduler_fn,
                reranker=reranker,
                verifier=verifier,
                num_steps=args.num_steps,
                top_k_lengths=K_L,
                num_samples_per_length=S,
                max_anchor_frac=args.max_anchor_frac,
                knapsack_tol_da=args.knapsack_tol_da,
                collapse_elemental_isomers=args.collapse_isomers,
                decoding_strategy=args.decoding_strategy,
                guidance_scale=args.guidance_scale,
                trypsin_prior=args.trypsin_prior,
                use_loo_gibbs=args.use_loo_gibbs,
                zero_param_gibbs=args.zero_param_gibbs,
                compute_contrastive_features=want_39,
                return_records=bool(args.dump_records),
                targets=batch_targets,
            )

            tm = out["timings"]
            enc_flow_sec += tm["encoder_and_flow_sec"]
            pmc_dp_sec += tm["pmc_dp_sec"]
            feat_verif_sec += tm["feat_and_verif_sec"]
            rerank_head_sec += tm["reranker_head_sec"]
            loo_gibbs_sec += tm["loo_gibbs_sec"]

            B = len(batch_targets)
            all_targets.extend(batch_targets)
            all_target_lengths.extend(int(x) for x in length.cpu().tolist())
            all_precursor_masses.extend(float(x) for x in p_mass.cpu().tolist())
            all_preds.extend(out["predictions"])
            all_pre_gibbs_preds.extend(out["pre_gibbs_predictions"])
            all_scores.extend(float(x) for x in out["scores"].tolist())
            all_cands_2d.extend(out["candidates_2d"])

            def_2d = out["default_score_2d"]
            mlp_2d = out["total_lp_2d"] / np.maximum(
                1.0,
                np.array([[max(1, len(parse_peptide(c))) for c in row] for row in out["candidates_2d"]], dtype=np.float32),
            )
            for i in range(B):
                c_row = out["candidates_2d"][i]
                pre_p = out["pre_gibbs_predictions"][i]
                j_sel = c_row.index(pre_p) if pre_p in c_row else 0
                all_def_scores_sel.append(float(def_2d[i, j_sel]))
                all_mean_lps_sel.append(float(mlp_2d[i, j_sel]))

                j_heur = int(def_2d[i].argmax())
                all_heur_preds.append(c_row[j_heur])
                all_heur_scores.append(float(def_2d[i, j_heur]))

                tgt_s = batch_targets[i]
                j_orac = next((j for j, cs in enumerate(c_row) if il_match(cs, tgt_s)), -1)
                if j_orac < 0:
                    j_orac = max(range(len(c_row)), key=lambda j: residue_f1_single(c_row[j], tgt_s))
                all_oracle_preds.append(c_row[j_orac])
                all_oracle_scores.append(float(def_2d[i, j_orac]))

            if out["records"] is not None:
                candidate_records.extend(out["records"])

            processed += B
            if (b_idx + 1) % 25 == 0 or processed >= eval_count:
                e2e_so_far = enc_flow_sec + pmc_dp_sec + feat_verif_sec + rerank_head_sec + loo_gibbs_sec
                print(
                    f"  [{processed:,}/{eval_count:,}] Flow+PMC={processed/max(1e-6, enc_flow_sec+pmc_dp_sec):.1f} spec/s | "
                    f"End-to-End={processed/max(1e-6, e2e_so_far):.1f} spec/s (wall={time.perf_counter()-wall_t0:.1f}s)",
                    flush=True,
                )

    if args.dump_records and candidate_records:
        dump_p = Path(args.dump_records)
        dump_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(candidate_records, dump_p)
        print(f"Dumped {len(candidate_records):,} candidate records -> {dump_p}")

    gpu_decode_seconds = enc_flow_sec + pmc_dp_sec
    rerank_and_gibbs_seconds = rerank_head_sec + loo_gibbs_sec
    total_inference_seconds = gpu_decode_seconds + feat_verif_sec + rerank_and_gibbs_seconds
    n_total = len(all_targets)

    def _eval_entry(name: str, plist: list[str], slist: list[float], do_boot: bool) -> dict:
        p_lens = [len(parse_peptide(s)) for s in plist]
        m = compute_denovo_metrics(
            predictions=plist,
            targets=all_targets,
            predicted_lengths=p_lens,
            target_lengths=all_target_lengths,
            scores=slist,
            precursor_masses=all_precursor_masses,
            precursor_tol_da=args.knapsack_tol_da,
        )
        ex_flags = [il_match(p_s, t_s) for p_s, t_s in zip(plist, all_targets)]
        ci = bootstrap_confidence_interval(ex_flags, n_boot=args.bootstrap_samples, seed=42) if (do_boot and args.bootstrap_samples > 0) else None
        return {
            "name": name,
            "metrics": m.to_dict(),
            "bootstrap_95ci_peptide_acc_il": ci,
        }, ex_flags, p_lens

    rerank_results = []
    heur_entry, _, _ = _eval_entry(
        f"Hybrid-{K_total} Default Scorer (Heuristic Weights)", all_heur_preds, all_heur_scores, do_boot=(reranker is None)
    )
    rerank_results.append(heur_entry)

    if reranker is not None:
        if args.use_loo_gibbs and all_pre_gibbs_preds != all_preds:
            pre_entry, _, _ = _eval_entry("Pre-Gibbs Meta-Verifier Reranker", all_pre_gibbs_preds, all_scores, do_boot=False)
            rerank_results.append(pre_entry)
        # Keep compatible substring `"Frozen Val-Trained ListNet"` so `populate_paper_macros.py` works seamlessly!
        main_entry, main_ex_flags, main_p_lens = _eval_entry(
            "Frozen Val-Trained ListNet Reranker (Flow-PMC + Verifier + LOO Gibbs)",
            all_preds,
            all_scores,
            do_boot=True,
        )
        rerank_results.append(main_entry)
    else:
        main_entry = heur_entry
        main_ex_flags = [il_match(p_s, t_s) for p_s, t_s in zip(all_heur_preds, all_targets)]
        main_p_lens = [len(parse_peptide(s)) for s in all_heur_preds]
        all_preds = all_heur_preds
        all_scores = all_heur_scores

    orac_entry, _, _ = _eval_entry(f"Oracle ({K_total}-Candidate Upper Bound)", all_oracle_preds, all_oracle_scores, do_boot=False)
    rerank_results.append(orac_entry)

    oracle_exact_il = float(np.mean([any(il_match(c, t) for c in row) for row, t in zip(all_cands_2d, all_targets)]))

    summary = {
        "checkpoint": str(ckpt_path),
        "verifier": str(verif_path) if verif_path is not None else None,
        "dataset": args.dataset_name,
        "split": args.split,
        "species": args.species or None,
        "num_spectra": n_total,
        "config": {
            "pipeline": "flow_pmc_verifier_gibbs" if verifier is not None else "flow_pmc",
            "scheduler": args.scheduler,
            "num_steps": args.num_steps,
            "max_anchor_frac": args.max_anchor_frac,
            "guidance_scale": args.guidance_scale,
            "decoding_strategy": args.decoding_strategy,
            "top_k_lengths": K_L,
            "num_samples_per_length": S,
            "knapsack_tol_da": args.knapsack_tol_da,
            "collapse_elemental_isomers": args.collapse_isomers,
            "trypsin_prior": args.trypsin_prior,
            "use_verifier": verifier is not None,
            "use_loo_gibbs": args.use_loo_gibbs,
            "top_k_peaks": effective_top_k,
            "trained_reranker": str(reranker_path) if reranker_path is not None else None,
        },
        "timing": {
            "encoder_and_flow_seconds": enc_flow_sec,
            "pmc_dp_seconds": pmc_dp_sec,
            "gpu_decode_seconds": gpu_decode_seconds,
            "feature_extract_seconds": feat_verif_sec,
            "reranker_head_seconds": rerank_head_sec,
            "loo_gibbs_seconds": loo_gibbs_sec,
            "rerank_score_seconds": rerank_and_gibbs_seconds,
            "total_inference_seconds": total_inference_seconds,
            "gpu_throughput_spec_per_s": n_total / max(1e-6, gpu_decode_seconds),
            "end_to_end_throughput_spec_per_s": n_total / max(1e-6, total_inference_seconds),
        },
        "oracle_exact_il": oracle_exact_il,
        "rerank_results": rerank_results,
    }

    m_main = main_entry["metrics"]
    print("-" * 105)
    print(
        f"PRIMARY RESULT: Pep Acc (I/L) = {m_main['exact_peptide_accuracy_il']*100:.2f}% | "
        f"Mass Match = {m_main['mass_peptide_accuracy']*100:.2f}% | "
        f"AA F1 = {m_main['aa_f1']*100:.2f}% | Prec<=0.1Da = {m_main['precursor_mass_accuracy']*100:.2f}% | "
        f"AUC = {m_main['auc_exact_il']:.4f} | Cov@90 = {m_main['coverage_at_90']*100:.2f}% | "
        f"Cov@95 = {m_main['coverage_at_95']*100:.2f}% | Oracle = {oracle_exact_il*100:.2f}% | "
        f"Speed = {summary['timing']['end_to_end_throughput_spec_per_s']:.1f} spec/s"
    )

    if args.save_predictions:
        import pandas as pd
        pred_p = Path(args.save_predictions)
        pred_p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "target": all_targets,
                "prediction": all_preds,
                "score": all_scores,
                "default_score": all_def_scores_sel,
                "mean_log_prob": all_mean_lps_sel,
                "exact_match_il": main_ex_flags,
                "mass_match": [
                    peptide_matches_mass_based(p_s, t_s, DEFAULTS.eval.aa_mass_tolerance, DEFAULTS.eval.prefix_mass_tolerance)
                    for p_s, t_s in zip(all_preds, all_targets)
                ],
                "precursor_mass_ok": [
                    precursor_mass_matches(p_s, pm, tol_da=args.knapsack_tol_da)
                    for p_s, pm in zip(all_preds, all_precursor_masses)
                ],
                "precursor_mass": all_precursor_masses,
                "target_length": all_target_lengths,
                "pred_length": main_p_lens,
            }
        ).to_csv(pred_p, index=False)
        print(f"Saved per-spectrum CSV -> {pred_p}")

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved summary JSON -> {out_p}")


if __name__ == "__main__":
    main()
