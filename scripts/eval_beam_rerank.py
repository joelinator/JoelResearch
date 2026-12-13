#!/usr/bin/env python3
"""Leak-free multi-candidate hybrid beam decoding and ListNet reranking evaluation for DFlowNovo."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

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
from inference.knapsack_dp import ExactReachabilityDP
from inference.predict import decode_tokens, predict_peptide
from inference.reranker import (
    CONTRASTIVE_FEATURE_NAMES,
    CandidateReranker,
    extract_candidate_features,
    extract_contrastive_features_from_records,
)
from train.factory import build_models
from train.io import (
    ensure_checkpoint,
    infer_model_config_from_checkpoint,
    load_checkpoint,
    load_models_from_checkpoint,
    resolve_default_checkpoint,
)


def il_match(pred: str, target: str) -> bool:
    """Check canonicalized isobaric I/L equality."""
    return canonicalize_peptide(pred).replace("I", "L") == canonicalize_peptide(target).replace("I", "L")


def residue_f1_single(pred: str, target: str, aa_tol: float = 0.1, prefix_tol: float = 0.5) -> float:
    """Per-spectrum bidirectional residue F1 used only to select the true oracle candidate."""
    p_toks = parse_peptide(pred)
    t_toks = parse_peptide(target)
    if not p_toks and not t_toks:
        return 1.0
    if not p_toks or not t_toks:
        return 0.0
    matched = count_matching_amino_acids(p_toks, t_toks, aa_tol, prefix_tol, mode="prefix_suffix")
    return (2.0 * matched) / (len(p_toks) + len(t_toks))


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-Candidate Hybrid Beam & Contrastive Reranking Evaluation.")
    default_ckpt = resolve_default_checkpoint(PROJECT_ROOT)
    parser.add_argument(
        "--checkpoint",
        default=default_ckpt,
        help=f"Path to model checkpoint (default: {default_ckpt}).",
    )
    parser.add_argument(
        "--dataset-name",
        default="InstaDeepAI/ms_ninespecies_benchmark",
        help="Dataset repository name.",
    )
    parser.add_argument(
        "--species",
        default="",
        help="Optional individual species name from Nine-Species benchmark.",
    )
    parser.add_argument(
        "--ipc-path",
        default="",
        help="Optional direct path to an Arrow/IPC dataset file.",
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Dataset split ('validation' for calibration, 'test' for held-out evaluation).",
    )
    parser.add_argument(
        "--scheduler",
        default="cosine",
        choices=["linear", "cosine", "power1_5", "power2", "sigmoid"],
        help="Noise scheduler for flow matching integration (default: cosine).",
    )
    parser.add_argument(
        "--cache-dir",
        default="data/cache",
        help="Cache directory for datasets.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=-1,
        help="Number of spectra to evaluate (-1 for full split).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Inference batch size (default: 512).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader worker count.",
    )
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Computation device.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for multi-trajectory stochastic sampling (default: 42).",
    )
    parser.add_argument(
        "--top-k-lengths",
        type=int,
        default=DEFAULTS.eval.top_k_lengths,
        help="Number of candidate lengths from length predictor (default: 4).",
    )
    parser.add_argument(
        "--num-samples-per-length",
        type=int,
        default=DEFAULTS.eval.num_samples_per_length,
        help="Number of trajectories per length (default: 4). Total candidates = K * S = 16.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature for stochastic paths (default: 0.7).",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=DEFAULTS.eval.inference_steps,
        help="Flow matching reverse integration steps (default: 5).",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=1.0,
        help="Classifier-free guidance scale (default: 1.0).",
    )
    parser.add_argument(
        "--knapsack-tol-da",
        type=float,
        default=0.10,
        help="Dynamic knapsack DP mass tolerance in Da (default: 0.10).",
    )
    parser.add_argument(
        "--hybrid-beam",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use hybrid 16-candidate beam (1 greedy T=0.0 + S-1 stochastic T=0.7 per length across Top-4 lengths).",
    )
    parser.add_argument(
        "--eta",
        type=float,
        default=0.15,
        help="Detailed balance re-masking parameter (default: 0.15).",
    )
    parser.add_argument(
        "--decoding-strategy",
        default="confidence",
        choices=["confidence", "random"],
        help="Unmasking strategy (default: confidence).",
    )
    parser.add_argument(
        "--trypsin-prior",
        action=argparse.BooleanOptionalAction,
        default=DEFAULTS.eval.trypsin_prior,
        help="Enable C-terminal K/R cleavage prior in candidate features (default: False, protease-agnostic).",
    )
    parser.add_argument(
        "--use-knapsack-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable dynamic KnapsackDP filter (default: True).",
    )
    parser.add_argument(
        "--use-sequential-knapsack",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable sequential within-step KnapsackDP updates (default: True).",
    )
    parser.add_argument(
        "--use-post-mass-snap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable terminal 1/2-token precursor mass snapping fallback (default: True).",
    )
    parser.add_argument(
        "--compute-contrastive-features",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Extract 39-dim contrastive features during decoding (default: auto from reranker/dump-records).",
    )
    parser.add_argument(
        "--enforce-ptm-grammar",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce position-aware N-terminal PTM grammar (default: True).",
    )
    parser.add_argument(
        "--fit-reranker",
        action="store_true",
        default=False,
        help="Fit ListNet reranker weights (strictly forbidden when --split test).",
    )
    parser.add_argument(
        "--save-reranker",
        default="",
        help="Optional path to save validation-trained reranker weights (.pt).",
    )
    parser.add_argument(
        "--trained-reranker",
        default="models/listnet_reranker.pt",
        help="Path to frozen validation-trained reranker weights (.pt).",
    )
    parser.add_argument(
        "--output-json",
        default="/dev/shm/beam_rerank_eval.json",
        help="Output path for evaluation JSON.",
    )
    parser.add_argument(
        "--save-predictions",
        default="",
        help="Optional CSV path to save per-spectrum predictions for the primary evaluated model.",
    )
    parser.add_argument(
        "--dump-records",
        default="",
        help="Optional path to dump candidate records (.pt).",
    )
    parser.add_argument(
        "--load-records",
        default="",
        help="Optional path to load pre-computed candidate records (.pt) for fast offline reranker analysis.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=1000,
        help="Bootstrap resamples for 95%% confidence intervals (0 to skip).",
    )
    parser.add_argument(
        "--top-k-peaks",
        type=int,
        default=0,
        help="Peak budget per spectrum (0 = infer from checkpoint hyper_parameters, fallback DEFAULTS.data.top_k_peaks).",
    )
    parser.add_argument(
        "--uniform-stride",
        action="store_true",
        default=False,
        help="When --num-samples > 0, subsample deterministically via uniform linspace stride across the dataset.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.fit_reranker and (
        bool(args.species)
        or bool(args.ipc_path)
        or "test" in args.split.strip().lower()
        or ("ninespecies" in args.dataset_name.lower() and args.split.strip().lower() != "validation")
    ):
        raise ValueError(
            "Data leakage guard: refusing to fit candidate reranker on any held-out 'test' split, "
            "--species partition, or --ipc-path slice! "
            "Fit strictly on held-out MassIVE-KB validation shards (scripts/fit_massivekb_reranker.py) "
            "or '--split validation --fit-reranker --save-reranker models/listnet_reranker.pt', "
            "then evaluate frozen weights on '--split test --trained-reranker models/listnet_reranker.pt'."
        )

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    print("\n" + "=" * 95)
    print("DFLOWNOVO MULTI-CANDIDATE HYBRID BEAM & RERANKING EVALUATION")
    print("=" * 95)
    print(f"Checkpoint:       {args.checkpoint}")
    print(f"Split:            {args.split} | Scheduler: {args.scheduler} | Steps: {args.num_steps} | CFG: {args.guidance_scale}")
    print(f"Candidates:       K={args.top_k_lengths} x S={args.num_samples_per_length} = {args.top_k_lengths * args.num_samples_per_length} (hybrid_beam={args.hybrid_beam}, T={args.temperature}, eta={args.eta})")
    print(f"Knapsack Filter:  {args.use_knapsack_filter} (tol={args.knapsack_tol_da} Da, seq={args.use_sequential_knapsack}, ptm_grammar={args.enforce_ptm_grammar})")
    print(f"Trypsin Prior:    {args.trypsin_prior} | Fit Reranker: {args.fit_reranker}")

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path

    reranker_path: Path | None = None
    if args.trained_reranker and str(args.trained_reranker).strip().lower() != "none" and not args.fit_reranker:
        reranker_path = Path(args.trained_reranker)
        if not reranker_path.is_absolute():
            reranker_path = PROJECT_ROOT / reranker_path
        if not reranker_path.is_file():
            reranker_path = ensure_checkpoint(args.trained_reranker, repo_root=PROJECT_ROOT)

    if args.load_records and Path(args.load_records).is_file():
        print(f"\n[1-3/4] Loading pre-computed candidate records from {args.load_records}...")
        candidate_records = torch.load(args.load_records, map_location="cpu", weights_only=False)
        if not args.trypsin_prior:
            term_col = CONTRASTIVE_FEATURE_NAMES.index("term_bonus")
            for r in candidate_records:
                m_cnt = len(r["candidates"])
                r["default_score"] = [
                    float(r["default_score"][j] - r["term_bonus"][j]) for j in range(m_cnt)
                ]
                r["term_bonus"] = [0.0] * m_cnt
                if "contrastive_features" in r and r["contrastive_features"] is not None:
                    if torch.is_tensor(r["contrastive_features"]):
                        r["contrastive_features"] = r["contrastive_features"].clone()
                        r["contrastive_features"][:, term_col] = 0.0
                    else:
                        cf_arr = np.array(r["contrastive_features"], dtype=np.float32, copy=True)
                        cf_arr[:, term_col] = 0.0
                        r["contrastive_features"] = cf_arr
        all_targets = [r["target"] for r in candidate_records]
        all_target_lengths = [int(r["target_length"]) for r in candidate_records]
        all_precursor_masses = [float(r["precursor_mass"]) for r in candidate_records]
        gpu_infer_seconds = 0.0
        wall_time = 0.0
        n_total = len(candidate_records)
        overall_oracle_il = sum(r["oracle_il"] for r in candidate_records) / n_total * 100.0
    else:
        if not ckpt_path.is_file():
            ckpt_path = ensure_checkpoint(args.checkpoint, repo_root=PROJECT_ROOT)

        print(f"\n[1/4] Loading checkpoint from {ckpt_path}...")
        ckpt = load_checkpoint(str(ckpt_path), map_location=device)
        vocab = ckpt.get("vocabulary") or build_vocabulary(include_ptms=True)
        m_cfg = infer_model_config_from_checkpoint(ckpt)
        spectrum_encoder, length_predictor, decoder, guidance = build_models(vocab, device, model_cfg=m_cfg)
        load_models_from_checkpoint(ckpt, spectrum_encoder, length_predictor, decoder, guidance, use_ema=True)

        spectrum_encoder.eval()
        length_predictor.eval()
        decoder.eval()
        guidance.eval()

        reachability_dp = (
            ExactReachabilityDP.get_default(device=device, tol_da=args.knapsack_tol_da)
            if args.use_knapsack_filter
            else None
        )

        if args.species:
            species_name = args.species.lower().strip().replace(" ", "_").replace("-", "_")
            ipc_filename = species_name if species_name.endswith(".ipc") else f"{species_name}.ipc"
            species_name = ipc_filename[:-4]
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
            print(f"\n[2/4] Loading species dataset: {species_name} from {local_ipc}...")
            from datasets import load_dataset as hf_load_dataset
            from data.data import filter_valid_peptide_lengths
            ds = hf_load_dataset("arrow", data_files={"test": str(local_ipc)}, split="test")
            ds = filter_valid_peptide_lengths(ds)
        elif args.ipc_path:
            print(f"\n[2/4] Loading dataset from IPC file: {args.ipc_path}...")
            from datasets import load_dataset as hf_load_dataset
            from data.data import filter_valid_peptide_lengths
            ds = hf_load_dataset("arrow", data_files={"test": args.ipc_path}, split="test")
            ds = filter_valid_peptide_lengths(ds)
        else:
            print(f"\n[2/4] Loading dataset: {args.dataset_name} ({args.split} split)...")
            ds = get_dataset(repo_id=args.dataset_name, split=args.split, cache_dir=args.cache_dir)

        total_available = len(ds)
        if args.num_samples > 0 and args.num_samples < total_available and args.uniform_stride:
            stride_idx = np.linspace(0, total_available - 1, args.num_samples, dtype=int).tolist()
            ds = ds.select(stride_idx)
            eval_count = len(ds)
            print(f"  Dataset contains {total_available:,} spectra; uniform-stride selected {eval_count:,} spectra.")
        else:
            eval_count = total_available if args.num_samples <= 0 else min(total_available, args.num_samples)
            print(f"  Dataset contains {total_available:,} spectra; evaluating {eval_count:,} spectra.")

        loader = build_dataloader(
            ds,
            vocab,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        ckpt_args = ckpt.get("hyper_parameters", {}).get("args", {}) if isinstance(ckpt.get("hyper_parameters"), dict) else {}
        effective_top_k = int(args.top_k_peaks) if args.top_k_peaks > 0 else int(ckpt_args.get("top_k_peaks", DEFAULTS.data.top_k_peaks) or DEFAULTS.data.top_k_peaks)
        loader.dataset.top_k = effective_top_k
        print(f"  Using spectral peak budget: top_k_peaks={effective_top_k}")

        if args.compute_contrastive_features is not None:
            want_contrastive = bool(args.compute_contrastive_features)
        elif args.dump_records:
            want_contrastive = True
        elif reranker_path is not None and reranker_path.is_file():
            rr_peek = CandidateReranker.load(reranker_path, device="cpu")
            want_contrastive = bool(rr_peek.expects_contrastive_features)
        else:
            want_contrastive = False

        print(f"\n[3/4] Running multi-candidate inference across {eval_count:,} spectra...")
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        amp_dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16
        )

        all_targets = []
        all_target_lengths = []
        all_precursor_masses = []
        candidate_records = []

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        gpu_infer_seconds = 0.0
        processed_count = 0

        with torch.no_grad():
            for b_idx, batch in enumerate(loader):
                if processed_count >= eval_count:
                    break

                (
                    mz_arr,
                    int_arr,
                    p_mass,
                    p_chg,
                    seq,
                    mz_comp,
                    length,
                    _pad_mask,
                    spec_mask,
                ) = tuple(t.to(device) if torch.is_tensor(t) else t for t in batch)

                b_size = mz_arr.shape[0]
                if processed_count + b_size > eval_count:
                    rem = eval_count - processed_count
                    mz_arr = mz_arr[:rem]
                    int_arr = int_arr[:rem]
                    p_mass = p_mass[:rem]
                    p_chg = p_chg[:rem]
                    seq = seq[:rem]
                    mz_comp = mz_comp[:rem]
                    length = length[:rem]
                    spec_mask = spec_mask[:rem]
                    b_size = rem

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                b_t0 = time.perf_counter()

                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    (
                        _sel_xt,
                        _sel_lens,
                        sel_seqs,
                        _sel_scs,
                        cand_data,
                    ) = predict_peptide(
                        mz_array=mz_arr,
                        intensity_array=int_arr,
                        precursor_mass=p_mass,
                        precursor_charge=p_chg,
                        mz_complementary=mz_comp,
                        spectrum_mask=spec_mask,
                        vocabulary=vocab,
                        spectrum_encoder=spectrum_encoder,
                        length_predictor=length_predictor,
                        decoder=decoder,
                        guidance=guidance,
                        scheduler=args.scheduler,
                        num_steps=args.num_steps,
                        guidance_scale=args.guidance_scale,
                        top_k_lengths=args.top_k_lengths,
                        num_samples_per_length=args.num_samples_per_length,
                        temperature=args.temperature,
                        eta=args.eta,
                        decoding_strategy=args.decoding_strategy,
                        trypsin_prior=args.trypsin_prior,
                        hybrid_beam=args.hybrid_beam,
                        knapsack_tol_da=args.knapsack_tol_da,
                        reachability_dp=reachability_dp,
                        use_knapsack_filter=args.use_knapsack_filter,
                        use_exact_dp_knapsack=args.use_knapsack_filter,
                        use_sequential_knapsack=args.use_sequential_knapsack,
                        use_post_mass_snap=args.use_post_mass_snap,
                        enforce_ptm_grammar=args.enforce_ptm_grammar,
                        use_composite_ladders=True,
                        return_scores=True,
                        return_all_candidates=True,
                        compute_contrastive_features=want_contrastive,
                    )

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                gpu_infer_seconds += time.perf_counter() - b_t0

                batch_targets = decode_tokens(seq, vocab)
                all_targets.extend(batch_targets)
                all_target_lengths.extend(int(v) for v in length.tolist())
                all_precursor_masses.extend(float(v) for v in p_mass.tolist())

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
                batch_default_scores = cand_data["scores"]
                batch_cfeats = cand_data.get("contrastive_features")

                for i in range(b_size):
                    tgt = batch_targets[i]
                    t_len = int(length[i].item())
                    c_seqs = batch_cand_seqs[i]
                    c_lens = [int(v) for v in batch_cand_lengths[i].tolist()]
                    c_len_lp = [float(v) for v in batch_cand_length_lp[i].tolist()]
                    c_mean_lp = [float(v) for v in batch_mean_log_prob[i].tolist()]
                    c_dm = [float(v) for v in batch_delta_m[i].tolist()]
                    c_frag = [float(v) for v in batch_frag_score[i].tolist()]
                    c_expl = [float(v) for v in batch_expl[i].tolist()]
                    c_cov = [float(v) for v in batch_cov[i].tolist()]
                    c_ladd = [float(v) for v in batch_ladd[i].tolist()]
                    c_bal = [float(v) for v in batch_bal[i].tolist()]
                    c_unm = [float(v) for v in batch_unm[i].tolist()]
                    c_term = [float(v) for v in batch_term_bonus[i].tolist()]
                    c_def_sc = [float(v) for v in batch_default_scores[i].tolist()]

                    p_m = float(p_mass[i].item())
                    tgt_residue_mass = max(1.0, p_m - M_H2O)
                    c_ppm = [(abs(dm) / tgt_residue_mass) * 1e6 for dm in c_dm]

                    oracle_il = any(il_match(cs, tgt) for cs in c_seqs)
                    rec_item = {
                        "target": tgt,
                        "target_length": t_len,
                        "precursor_mass": p_m,
                        "candidates": c_seqs,
                        "cand_lengths": c_lens,
                        "cand_length_log_prob": c_len_lp,
                        "mean_log_prob": c_mean_lp,
                        "delta_m": c_dm,
                        "ppm_error": c_ppm,
                        "frag_score": c_frag,
                        "explained_intensity": c_expl,
                        "theo_coverage": c_cov,
                        "ladder_score": c_ladd,
                        "ion_balance": c_bal,
                        "unmatched_penalty": c_unm,
                        "term_bonus": c_term,
                        "default_score": c_def_sc,
                        "baseline_prediction": sel_seqs[i],
                        "oracle_il": oracle_il,
                    }
                    if batch_cfeats is not None:
                        rec_item["contrastive_features"] = batch_cfeats[i].numpy()
                    candidate_records.append(rec_item)

                processed_count += b_size
                rate = processed_count / max(gpu_infer_seconds, 1e-4)
                if (b_idx + 1) % 20 == 0 or processed_count >= eval_count:
                    cur_oracle = sum(r["oracle_il"] for r in candidate_records) / len(candidate_records) * 100.0
                    cur_base = sum(il_match(r["baseline_prediction"], r["target"]) for r in candidate_records) / len(candidate_records) * 100.0
                    print(
                        f"   [{processed_count:,}/{eval_count:,}] ({rate:.1f} spec/s GPU) | "
                        f"Default Scorer Exact(I/L): {cur_base:.2f}% | Oracle Ceiling: {cur_oracle:.2f}%",
                        flush=True,
                    )

        wall_time = time.perf_counter() - t0
        n_total = len(candidate_records)
        overall_oracle_il = sum(r["oracle_il"] for r in candidate_records) / n_total * 100.0
    m_cand_total = len(candidate_records[0]["candidates"]) if candidate_records else (args.top_k_lengths * args.num_samples_per_length)
    print("\n" + "=" * 95)
    print(f"CANDIDATE GENERATION COMPLETED ({n_total:,} spectra | GPU: {gpu_infer_seconds:.2f}s [{n_total/max(gpu_infer_seconds,1e-6):.1f} spec/s] | Wall: {wall_time:.2f}s)")
    print(f"  >>> {m_cand_total}-CANDIDATE ORACLE EXACT MATCH (I/L) CEILING: {overall_oracle_il:.2f}% <<<")
    print("=" * 95)

    if args.dump_records:
        dump_p = Path(args.dump_records)
        dump_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(candidate_records, dump_p)
        print(f"Saved {len(candidate_records)} candidate records to {dump_p}")

    has_cfeats = bool(candidate_records and ("contrastive_features" in candidate_records[0]) and (candidate_records[0]["contrastive_features"] is not None))
    rerank_t0 = time.perf_counter()
    features_16, match_il = extract_candidate_features(candidate_records)
    features_39 = extract_contrastive_features_from_records(candidate_records)[0] if has_cfeats else None
    feat_extract_seconds = time.perf_counter() - rerank_t0

    trained_rerankers: dict[str, CandidateReranker] = {}

    if args.fit_reranker:
        split_idx = int(n_total * 0.8)
        if has_cfeats and features_39 is not None:
            tr_feat, val_feat = features_39[:split_idx], features_39[split_idx:]
            tr_il, val_il = match_il[:split_idx], match_il[split_idx:]
            hyb_reranker = CandidateReranker(mode="contrastive_hybrid")
            hyb_stats = hyb_reranker.fit_contrastive_hybrid(
                features=tr_feat,
                match_il=tr_il,
                val_features=val_feat,
                val_match_il=val_il,
                device=str(device),
            )
            hyb_reranker.to(device)
            trained_rerankers["Validation-Trained Linear ListNet Reranker"] = hyb_reranker
            print(f"\nFit Contrastive Hybrid Reranker on {split_idx:,} train / {n_total - split_idx:,} holdout spectra:")
            print(f"  Train Exact(I/L): {hyb_stats['train_exact_il']*100:.2f}% | Holdout Exact(I/L): {hyb_stats['val_exact_il']*100:.2f}%")
            save_model = hyb_reranker
        else:
            tr_feat, val_feat = features_16[:split_idx], features_16[split_idx:]
            tr_il, val_il = match_il[:split_idx], match_il[split_idx:]
            lin_reranker = CandidateReranker(mode="linear")
            lin_stats = lin_reranker.fit_listnet(
                features=tr_feat,
                match_il=tr_il,
                val_features=val_feat,
                val_match_il=val_il,
                epochs=150,
                lr=0.02,
            )
            trained_rerankers["Validation-Trained Linear ListNet Reranker"] = lin_reranker
            print(f"\nFit Linear ListNet Reranker on {split_idx:,} train / {n_total - split_idx:,} holdout spectra:")
            print(f"  Train Exact(I/L): {lin_stats['train_exact_il']*100:.2f}% | Holdout Exact(I/L): {lin_stats['val_exact_il']*100:.2f}%")
            save_model = lin_reranker
        for fname, fweight in save_model.get_feature_weights().items():
            print(f"   {fname:<25}: {fweight:+.4f}")

        if args.save_reranker:
            save_p = Path(args.save_reranker)
            if not save_p.is_absolute():
                save_p = PROJECT_ROOT / save_p
            save_model.save(save_p)
            print(f"  [Saved] Frozen Reranker -> {save_p}")
    elif reranker_path is not None and reranker_path.is_file():
        print(f"\n[4/4] Loading frozen validation-trained reranker from {reranker_path}...")
        trained_rerankers["Frozen Val-Trained ListNet Reranker"] = CandidateReranker.load(reranker_path, device=device)

    rerank_configs = []
    if args.hybrid_beam:
        rerank_configs.append({
            "name": "Greedy Candidate 0 (Single Trajectory T=0.0)",
            "select_fn": lambda r, idx: 0,
            "score_fn": lambda r, idx, best_idx: float(r["default_score"][best_idx]),
        })
    rerank_configs.append({
        "name": f"Hybrid-{m_cand_total} Default Scorer (Heuristic Weights)",
        "select_fn": lambda r, idx: int(np.argmax(r["default_score"])),
        "score_fn": lambda r, idx, best_idx: float(r["default_score"][best_idx]),
    })

    rerank_score_seconds = 0.0
    for r_name, r_model in trained_rerankers.items():
        s_t0 = time.perf_counter()
        if r_model.expects_contrastive_features:
            if features_39 is None:
                raise RuntimeError(
                    "Loaded contrastive_hybrid reranker, but candidate_records lacks 'contrastive_features'. "
                    "Re-run inference without legacy --load-records or use a legacy 16-feature reranker."
                )
            sc_mat = r_model.score_numpy(features_39)
        else:
            sc_mat = r_model.score_numpy(features_16)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rerank_score_seconds = time.perf_counter() - s_t0
        rerank_configs.append({
            "name": r_name,
            "select_fn": (lambda sm: lambda r, idx: int(np.argmax(sm[idx])))(sc_mat),
            "score_fn": (lambda sm: lambda r, idx, best_idx: float(sm[idx, best_idx]))(sc_mat),
            "score_matrix": sc_mat,
            "model_obj": r_model,
        })

    # True 6-candidate Oracle (exact I/L match if present, else highest bidirectional residue F1)
    def select_oracle_idx(r: dict, idx: int) -> int:
        tgt = r["target"]
        for m_i, cs in enumerate(r["candidates"]):
            if il_match(cs, tgt):
                return m_i
        best_m = 0
        best_f1 = -1.0
        for m_i, cs in enumerate(r["candidates"]):
            f1 = residue_f1_single(cs, tgt)
            if f1 > best_f1:
                best_f1 = f1
                best_m = m_i
        return best_m

    rerank_configs.append({
        "name": f"Oracle ({m_cand_total}-Candidate Upper Bound)",
        "select_fn": select_oracle_idx,
        "score_fn": lambda r, idx, best_idx: float(r["default_score"][best_idx]),
    })

    total_inference_seconds = gpu_infer_seconds + feat_extract_seconds + rerank_score_seconds
    effective_throughput = n_total / max(total_inference_seconds, 1e-6)

    evaluation_summary = {
        "checkpoint": str(ckpt_path),
        "dataset": args.dataset_name,
        "split": args.split,
        "species": args.species or None,
        "num_spectra": n_total,
        "config": {
            "scheduler": args.scheduler,
            "num_steps": args.num_steps,
            "guidance_scale": args.guidance_scale,
            "top_k_lengths": args.top_k_lengths,
            "num_samples_per_length": args.num_samples_per_length,
            "temperature": args.temperature,
            "eta": args.eta,
            "decoding_strategy": args.decoding_strategy,
            "knapsack_tol_da": args.knapsack_tol_da,
            "hybrid_beam": args.hybrid_beam,
            "trypsin_prior": args.trypsin_prior,
            "use_knapsack_filter": args.use_knapsack_filter,
            "use_sequential_knapsack": args.use_sequential_knapsack,
            "enforce_ptm_grammar": args.enforce_ptm_grammar,
            "trained_reranker": str(reranker_path) if (reranker_path and reranker_path.is_file() and not args.fit_reranker) else None,
            "fit_reranker": args.fit_reranker,
        },
        "timing": {
            "gpu_decode_seconds": gpu_infer_seconds,
            "feature_extract_seconds": feat_extract_seconds,
            "rerank_score_seconds": rerank_score_seconds,
            "total_inference_seconds": total_inference_seconds,
            "gpu_throughput_spec_per_s": n_total / max(gpu_infer_seconds, 1e-6),
            "end_to_end_throughput_spec_per_s": effective_throughput,
        },
        "oracle_exact_il": overall_oracle_il / 100.0,
        "rerank_results": [],
    }

    print(
        f"\n{'Method':<48} | {'Pep Acc (I/L)':<13} | {'AA F1':<8} | "
        f"{'PrecMass<=0.1':<13} | {'AUC(I/L)':<8} | {'Cov@80%P':<8} | {'LenAcc':<7}"
    )
    print("-" * 120)

    primary_cfg_name = (
        "Frozen Val-Trained ListNet Reranker"
        if any(c["name"] == "Frozen Val-Trained ListNet Reranker" for c in rerank_configs)
        else (
            "Validation-Trained Linear ListNet Reranker"
            if any(c["name"] == "Validation-Trained Linear ListNet Reranker" for c in rerank_configs)
            else f"Hybrid-{m_cand_total} Default Scorer (Heuristic Weights)"
        )
    )
    primary_csv_rows = None

    for cfg in rerank_configs:
        preds: list[str] = []
        p_lens: list[int] = []
        scores_arr: list[float] = []
        mean_lps: list[float] = []
        def_scores: list[float] = []

        for idx, r in enumerate(candidate_records):
            best_idx = cfg["select_fn"](r, idx)
            pred_seq = r["candidates"][best_idx]
            preds.append(pred_seq)
            p_lens.append(len(parse_peptide(pred_seq)))
            scores_arr.append(cfg["score_fn"](r, idx, best_idx))
            mean_lps.append(float(r["mean_log_prob"][best_idx]))
            def_scores.append(float(r["default_score"][best_idx]))

        # Use spectrum-level confidence ranking score:
        # Note default_score is calibrated across spectra (length_lp + mean_lp + beta*frag + prior - alpha*dm),
        # whereas raw linear ListNet score can also rank across spectra; evaluate both and record AUC!
        metrics = compute_denovo_metrics(
            predictions=preds,
            targets=all_targets,
            predicted_lengths=p_lens,
            target_lengths=all_target_lengths,
            scores=scores_arr,
            precursor_masses=all_precursor_masses,
            precursor_tol_da=args.knapsack_tol_da,
        )
        metrics_def_conf = compute_denovo_metrics(
            predictions=preds,
            targets=all_targets,
            predicted_lengths=p_lens,
            target_lengths=all_target_lengths,
            scores=def_scores,
            precursor_masses=all_precursor_masses,
            precursor_tol_da=args.knapsack_tol_da,
        )

        exact_il_flags = [il_match(p, t) for p, t in zip(preds, all_targets)]
        ci_info = None
        if args.bootstrap_samples > 0 and cfg["name"] == primary_cfg_name:
            ci_info = bootstrap_confidence_interval(
                exact_il_flags, n_boot=args.bootstrap_samples, seed=42
            )

        res_entry = {
            "name": cfg["name"],
            "metrics": metrics.to_dict(),
            "default_conf_auc_exact_il": metrics_def_conf.auc_exact_il,
            "default_conf_coverage_at_80": metrics_def_conf.coverage_at_80,
            "default_conf_coverage_at_90": metrics_def_conf.coverage_at_90,
            "bootstrap_95ci_peptide_acc_il": ci_info,
        }
        if "model_obj" in cfg:
            res_entry["linear_weights"] = cfg["model_obj"].get_feature_weights()
        evaluation_summary["rerank_results"].append(res_entry)

        print(
            f"{cfg['name']:<48} | "
            f"{metrics.exact_peptide_accuracy_il*100:>12.2f}% | "
            f"{metrics.aa_f1*100:>7.2f}% | "
            f"{metrics.precursor_mass_accuracy*100:>12.2f}% | "
            f"{metrics.auc_exact_il:>8.4f} | "
            f"{metrics.coverage_at_80*100:>7.2f}% | "
            f"{metrics.length_accuracy*100:>6.2f}%"
        )
        if ci_info is not None:
            print(
                f"   >>> 95% Bootstrap CI ({args.bootstrap_samples} resamples): "
                f"{ci_info['mean']*100:.2f}% [{ci_info['ci_low']*100:.2f}%, {ci_info['ci_high']*100:.2f}%] (SE={ci_info['se']*100:.2f}%)"
            )

        if cfg["name"] == primary_cfg_name and args.save_predictions:
            primary_csv_rows = {
                "target": all_targets,
                "prediction": preds,
                "score": scores_arr,
                "default_score": def_scores,
                "mean_log_prob": mean_lps,
                "exact_match_il": exact_il_flags,
                "mass_match": [
                    peptide_matches_mass_based(p, t, DEFAULTS.eval.aa_mass_tolerance, DEFAULTS.eval.prefix_mass_tolerance)
                    for p, t in zip(preds, all_targets)
                ],
                "precursor_mass_ok": [
                    precursor_mass_matches(p, pm, tol_da=args.knapsack_tol_da)
                    for p, pm in zip(preds, all_precursor_masses)
                ],
                "precursor_mass": all_precursor_masses,
                "target_length": all_target_lengths,
                "pred_length": p_lens,
            }

    if primary_csv_rows is not None and args.save_predictions:
        import pandas as pd
        pred_path = Path(args.save_predictions)
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(primary_csv_rows).to_csv(pred_path, index=False)
        print(f"\nSaved per-spectrum predictions for '{primary_cfg_name}' to {pred_path}")

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(evaluation_summary, indent=2) + "\n")
    print(f"Saved evaluation JSON to {out_path}")


if __name__ == "__main__":
    main()
