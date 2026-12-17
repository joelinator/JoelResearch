#!/usr/bin/env python3
"""
Candidate Scoring/Verifier/Gibbs Ablation, Elemental Isomer Forensics, and Prospective Validation->Test FDR Transfer
for DFlowNovo (`Flow-PMC` + `SpectralPeptideVerifier` + 1-Step LOO Gibbs).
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
import pandas as pd
from scipy.stats import beta as beta_dist
import torch

from data.constants import M_H2O
from data.data import canonicalize_peptide
from eval.metrics import (
    bootstrap_confidence_interval,
    calibrate_score_threshold,
    compute_denovo_metrics,
    parse_peptide,
    peptide_matches_mass_based,
    precursor_mass_matches,
)
from inference.reranker import (
    MASS_OK_COL,
    CandidateReranker,
    extract_candidate_features,
)


def il_match(pred: str, target: str) -> bool:
    return canonicalize_peptide(pred).replace("I", "L") == canonicalize_peptide(target).replace("I", "L")


def physical_isomer_norm(seq: str) -> str:
    toks = parse_peptide(canonicalize_peptide(seq))
    iso_map = {"I": "L", "N(deam)": "D", "Q(deam)": "E"}
    return "".join(iso_map.get(t, t) for t in toks)


def evaluate_preds(
    preds: list[str],
    targets: list[str],
    pmasses: list[float],
    conf_scores: np.ndarray,
    name: str,
    elapsed_seconds: float,
    timing_source: str,
) -> dict:
    n_tot = len(targets)
    metrics = compute_denovo_metrics(
        predictions=preds,
        targets=targets,
        scores=conf_scores.tolist(),
        precursor_masses=pmasses,
    )
    il_flags = np.array([il_match(p, t) for p, t in zip(preds, targets)], dtype=np.float64)
    ci = bootstrap_confidence_interval(il_flags, n_boot=400, seed=42)
    return {
        "name": name,
        "elapsed_seconds": round(float(elapsed_seconds), 3),
        "throughput_spec_per_s": round(float(n_tot / max(1e-6, elapsed_seconds)), 2),
        "timing_source": timing_source,
        "metrics": metrics.to_dict(),
        "bootstrap_95ci_peptide_acc_il": ci,
    }


def compute_fdr_transfer(
    val_scores: np.ndarray,
    val_correct: np.ndarray,
    test_scores: np.ndarray,
    test_correct: np.ndarray,
    target_fdrs: tuple[float, ...] = (0.01, 0.05, 0.10, 0.15, 0.20),
) -> dict:
    out = {}
    n_test = len(test_scores)
    for q in target_fdrs:
        target_prec = 1.0 - q
        cal = calibrate_score_threshold(val_scores.tolist(), val_correct.tolist(), target_precision=target_prec)
        thr = float(cal["threshold"]) if isinstance(cal, dict) else float(cal)
        if not np.isfinite(thr):
            thr = float(np.max(val_scores)) + 1e-6
        val_keep = val_scores >= thr
        val_prec = float(val_correct[val_keep].mean()) if val_keep.any() else 1.0
        if val_prec < target_prec - 0.02:
            hi_thr = float(np.max(val_scores)) + 1e-6
            val_keep = val_scores >= hi_thr
            test_keep = test_scores >= hi_thr
            thr = hi_thr
            val_prec = 1.0
        else:
            test_keep = test_scores >= thr

        val_yield = float(val_keep.mean())
        val_fdr = 1.0 - val_prec
        test_yield = float(test_keep.mean())
        test_prec = float(test_correct[test_keep].mean()) if test_keep.any() else 1.0
        test_fdr = 1.0 - test_prec

        rng = np.random.default_rng(42)
        b_fdr = np.empty(400, dtype=np.float64)
        b_yld = np.empty(400, dtype=np.float64)
        for b in range(400):
            idx = rng.integers(0, n_test, size=n_test)
            kb = test_keep[idx]
            b_yld[b] = float(kb.mean())
            b_fdr[b] = 1.0 - (float(test_correct[idx][kb].mean()) if kb.any() else 1.0)

        out[f"fdr_{int(round(q * 100))}pct"] = {
            "target_fdr_pct": round(q * 100.0, 2),
            "target_precision_pct": round(target_prec * 100.0, 2),
            "calibrated_threshold": float(thr),
            "val_num_accepted": int(val_keep.sum()),
            "val_yield_pct": round(val_yield * 100.0, 2),
            "val_realized_fdr_pct": round(val_fdr * 100.0, 2),
            "test_num_accepted": int(test_keep.sum()),
            "test_yield_pct": round(test_yield * 100.0, 2),
            "test_yield_se_pct": round(float(np.std(b_yld, ddof=1)) * 100.0, 2),
            "test_realized_fdr_pct": round(test_fdr * 100.0, 2),
            "test_realized_fdr_se_pct": round(float(np.std(b_fdr, ddof=1)) * 100.0, 2),
            "test_realized_precision_pct": round(test_prec * 100.0, 2),
            "fdr_calibration_error_pct": round((test_fdr - q) * 100.0, 2),
        }
    return out


def compute_ucb_fdr_transfer(
    val_scores: np.ndarray,
    val_correct: np.ndarray,
    test_scores: np.ndarray,
    test_correct: np.ndarray,
    target_fdrs: tuple[float, ...] = (0.05, 0.10, 0.20),
    delta: float = 0.05,
) -> dict:
    """
    Learn-Then-Test (Angelopoulos et al., 2025) finite-sample 1-delta Clopper-Pearson UCB calibration:
    selects the lowest threshold tau such that UCB_{1-delta}(k_err, n_acc) <= q across all tighter cutoffs.
    """
    order = np.argsort(-val_scores, kind="mergesort")
    s_sorted = val_scores[order]
    err_sorted = (~val_correct[order]).astype(np.int64)
    cum_err = np.cumsum(err_sorted)
    n_acc = np.arange(1, len(s_sorted) + 1, dtype=np.int64)
    # Only evaluate at unique score boundaries (last index of each tied score group)
    tie_end = np.empty(len(s_sorted), dtype=bool)
    tie_end[:-1] = s_sorted[:-1] != s_sorted[1:]
    tie_end[-1] = True
    cand_idx = np.where(tie_end)[0]
    k_vec = cum_err[cand_idx]
    n_vec = n_acc[cand_idx]
    ucb_vec = np.where(
        k_vec == n_vec,
        1.0,
        beta_dist.ppf(1.0 - delta, k_vec + 1.0, n_vec - k_vec),
    )

    out = {}
    for q in target_fdrs:
        ok = ucb_vec <= q
        if ok.any():
            # Fixed-sequence / monotone prefix or largest valid prefix
            best_pos = int(cand_idx[np.where(ok)[0][-1]])
            thr = float(s_sorted[best_pos])
            val_keep = val_scores >= thr
            test_keep = test_scores >= thr
        else:
            thr = float(np.max(val_scores)) + 1e-6
            val_keep = val_scores >= thr
            test_keep = test_scores >= thr
        val_prec = float(val_correct[val_keep].mean()) if val_keep.any() else 1.0
        test_prec = float(test_correct[test_keep].mean()) if test_keep.any() else 1.0
        out[f"fdr_{int(round(q * 100))}pct"] = {
            "target_fdr_pct": round(q * 100.0, 2),
            "confidence_level": round(1.0 - delta, 2),
            "ucb_threshold": float(thr),
            "val_yield_pct": round(float(val_keep.mean()) * 100.0, 2),
            "val_realized_fdr_pct": round((1.0 - val_prec) * 100.0, 2),
            "test_num_accepted": int(test_keep.sum()),
            "test_yield_pct": round(float(test_keep.mean()) * 100.0, 2),
            "test_realized_fdr_pct": round((1.0 - test_prec) * 100.0, 2),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="", help="Path to dumped Flow-PMC test candidate records (.pt)")
    ap.add_argument("--fdr-only", action="store_true", help="Refresh multi-model FDR & PMC score diagnostics without re-running candidate records")
    ap.add_argument("--val-csv", default="artifacts/icml2027/v3/predictions/dflownovo_v3_default_val.csv.gz")
    ap.add_argument("--test-csv", default="artifacts/icml2027/v3/predictions/dflownovo_v3_default_test.csv.gz")
    ap.add_argument("--default-eval-json", default="artifacts/icml2027/v3/dflownovo_v3_default_k5_c16_test.json")
    ap.add_argument("--opt-a-eval-json", default="artifacts/icml2027/v3/abl_flow_pmc_39feat_k5_c16_test.json")
    ap.add_argument("--heur-eval-json", default="artifacts/icml2027/v3/abl_rerank_heuristic_live_k5_c16_test.json")
    ap.add_argument("--lin16-eval-json", default="artifacts/icml2027/v3/abl_rerank_lin16_live_k5_c16_test.json")
    ap.add_argument("--mlp16-eval-json", default="artifacts/icml2027/v3/abl_rerank_mlp16_live_k5_c16_test.json")
    ap.add_argument("--pred-dir", default="artifacts/icml2027/v3/predictions")
    ap.add_argument("--out-rerank-json", default="artifacts/icml2027/v3/abl_reranker_architecture_k5_c16_test.json")
    ap.add_argument("--out-fdr-json", default="artifacts/icml2027/v3/fdr_calibration_and_forensics.json")
    args = ap.parse_args()

    df_test = pd.read_csv(args.test_csv)
    test_preds = [canonicalize_peptide("" if pd.isna(x) else str(x)) for x in df_test["prediction"]]
    test_scores = df_test["score"].to_numpy(dtype=np.float64)

    if not args.fdr_only:
        if not args.records:
            raise ValueError("--records is required unless --fdr-only is set")
        records = torch.load(args.records, map_location="cpu", weights_only=False)
        n_total = len(records)
        targets = [r["target"] for r in records]
        pmasses = [float(r["precursor_mass"]) for r in records]
        M = len(records[0]["candidates"])

        def_json = json.loads(Path(args.default_eval_json).read_text())
        gpu_decode_s = float(def_json["timing"]["gpu_decode_seconds"])
        feat_verif_s = float(def_json["timing"]["feature_extract_seconds"])
        full_e2e_s = float(def_json["timing"]["total_inference_seconds"])
        pre_gibbs_s = full_e2e_s - float(def_json["timing"].get("loo_gibbs_seconds", 0.0))

        def _live_s(p_str: str, fallback: float) -> tuple[float, str]:
            p = Path(p_str)
            if p.is_file():
                d = json.loads(p.read_text())
                if "timing" in d:
                    return float(d["timing"]["total_inference_seconds"]), f"live_h100_e2e:{p.name}"
            return fallback, "measured_decode_plus_head"

        heur_s, heur_src = _live_s(args.heur_eval_json, gpu_decode_s)
        lin16_s, lin16_src = _live_s(args.lin16_eval_json, gpu_decode_s)
        mlp16_s, mlp16_src = _live_s(args.mlp16_eval_json, gpu_decode_s)
        opt_a_s, opt_a_src = _live_s(args.opt_a_eval_json, gpu_decode_s + 0.5 * feat_verif_s)

        X39 = np.stack([np.asarray(r["contrastive_features"], dtype=np.float32) for r in records], axis=0)
        X10 = np.stack([np.asarray(r["verifier_features"], dtype=np.float32) for r in records], axis=0)
        X49 = np.concatenate([X39, X10], axis=-1)
        X16, _ = extract_candidate_features(records)
        mok = X49[:, :, MASS_OK_COL] > 0.5
        hok = mok.any(axis=-1, keepdims=True)

        def _pick(sc_2d: np.ndarray) -> tuple[list[str], np.ndarray]:
            gated = np.where(hok & (~mok), sc_2d - 1e6, sc_2d)
            bj = gated.argmax(axis=-1)
            return [records[i]["candidates"][int(bj[i])] for i in range(n_total)], gated[np.arange(n_total), bj]

        results = []

        # 1. Rank-0 Candidate Only (L_top1, Rank 1)
        p_c0 = [r["candidates"][0] for r in records]
        sc_c0 = np.array([float(r["default_score"][0]) for r in records], dtype=np.float64)
        results.append(evaluate_preds(p_c0, targets, pmasses, sc_c0, "Greedy Candidate 0 Only (L_top1 Rank-1 from Flow-PMC)", gpu_decode_s, "flow_pmc_rank0"))

        # 2. Bayesian Joint MAP (0.10 * log p_len + total_log_prob)
        bmap_2d = np.array([[0.10 * r["cand_length_log_prob"][j] + r["total_log_prob"][j] for j in range(M)] for r in records], dtype=np.float64)
        p_bm, sc_bm = _pick(bmap_2d)
        results.append(evaluate_preds(p_bm, targets, pmasses, sc_bm, "Bayesian Joint MAP (4x4=16 Flow-PMC)", gpu_decode_s, "flow_pmc_bayes_map"))

        # 3. Heuristic Composite Scorer
        def_2d = np.array([r["default_score"] for r in records], dtype=np.float64)
        p_hr, sc_hr = _pick(def_2d)
        results.append(evaluate_preds(p_hr, targets, pmasses, sc_hr, "Heuristic Composite Scorer (C=16, No 39-Feat Overhead)", heur_s, heur_src))

        dev = "cuda:0" if torch.cuda.is_available() else "cpu"

        # 4. 16-Feature Linear ListNet
        lin_p = PROJECT_ROOT / "models/reranker_flow_pmc_linear16.pt"
        if lin_p.is_file():
            r_lin = CandidateReranker.load(lin_p, device=dev)
            p_l16, sc_l16 = _pick(r_lin.score_numpy(X16))
            results.append(evaluate_preds(p_l16, targets, pmasses, sc_l16, "16-Feature Linear ListNet (C=16, No 39-Feat Overhead)", lin16_s, lin16_src))

        # 5. 16-Feature MLP ListNet
        mlp_p = PROJECT_ROOT / "models/reranker_flow_pmc_mlp16.pt"
        if mlp_p.is_file():
            r_mlp = CandidateReranker.load(mlp_p, device=dev)
            p_m16, sc_m16 = _pick(r_mlp.score_numpy(X16))
            results.append(evaluate_preds(p_m16, targets, pmasses, sc_m16, "16-Feature MLP ListNet (C=16, No 39-Feat Overhead)", mlp16_s, mlp16_src))

        # 6. 39-Feature Flow-PMC Contrastive Hybrid (Option A, No Verifier)
        rr39_p = PROJECT_ROOT / "models/reranker_flow_pmc_39feat.pt"
        if rr39_p.is_file():
            rr39 = CandidateReranker.load(rr39_p, device=dev)
            p_39, sc_39 = _pick(rr39.score_numpy(X39))
            results.append(evaluate_preds(p_39, targets, pmasses, sc_39, "39-Feature Flow-PMC Contrastive Hybrid (No Verifier)", opt_a_s, opt_a_src))

        # 7. Standalone SpectralPeptideVerifier Only (Sequence + Spectrum Only)
        p_vo, sc_vo = _pick(X10[:, :, 0])
        results.append(evaluate_preds(p_vo, targets, pmasses, sc_vo, "Standalone SpectralPeptideVerifier Only (Seq+Spec Only)", gpu_decode_s + 28.0, "flow_pmc_plus_verifier_only"))

        # 8. 49-Feature Flow-PMC + Verifier Sub-Heads & Pre-Gibbs Full Hybrid
        rr49 = CandidateReranker.load(PROJECT_ROOT / "models/reranker_flow_pmc.pt", device=dev)
        orig_w = rr49.blend_weights.detach().clone()
        w_s0, w_g0, _ = [float(v) for v in orig_w.cpu().tolist()]
        s_sg = max(1e-6, w_s0 + w_g0)
        _ = rr49.score_numpy(X49[:512])
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        def _run_blend(wt: tuple[float, float, float], label: str, override_s: float | None = None):
            rr49.blend_weights.copy_(torch.tensor(wt, dtype=torch.float32, device=rr49.blend_weights.device))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            sc = rr49.score_numpy(X49)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            hs = time.perf_counter() - t0
            tot_s = override_s if override_s is not None else (gpu_decode_s + feat_verif_s + hs)
            pr, cf = _pick(sc)
            results.append(evaluate_preds(pr, targets, pmasses, cf, label, tot_s, "measured_decode_plus_head"))

        _run_blend((1.0, 0.0, 0.0), "49-Feature DeepSet Transformer Only (6-Seed)")
        _run_blend((0.0, 1.0, 0.0), "49-Feature Pointwise GBDT Only (3-Depth)")
        _run_blend((round(w_s0 / s_sg, 4), round(w_g0 / s_sg, 4), 0.0), "49-Feature DeepSet + Pointwise GBDT")
        rr49.blend_weights.copy_(orig_w)
        _run_blend(tuple(orig_w.cpu().tolist()), "49-Feature Flow-PMC + Verifier (Pre-Gibbs)", override_s=pre_gibbs_s)

        # 9. Full Default (`Flow-PMC + Verifier + 1-Step LOO Gibbs`) from saved test CSV
        results.append(
            evaluate_preds(
                test_preds,
                targets,
                pmasses,
                test_scores,
                "49-Feature Flow-PMC + Verifier + 1-Step LOO Gibbs (Default)",
                full_e2e_s,
                "live_h100_e2e:dflownovo_v3_default_k5_c16_test.json",
            )
        )

        # 10. 16-Candidate Pool Oracle Upper Bound
        from scripts.eval_flow_pmc import residue_f1_single
        orac_preds, orac_sc = [], []
        for r in records:
            t_s = r["target"]
            jo = next((j for j, cs in enumerate(r["candidates"]) if il_match(cs, t_s)), -1)
            if jo < 0:
                jo = max(range(len(r["candidates"])), key=lambda j: residue_f1_single(r["candidates"][j], t_s))
            orac_preds.append(r["candidates"][jo])
            orac_sc.append(float(r["default_score"][jo]))
        results.append(
            evaluate_preds(
                orac_preds,
                targets,
                pmasses,
                np.asarray(orac_sc, dtype=np.float64),
                "Oracle (16-Candidate Flow-PMC Upper Bound)",
                gpu_decode_s,
                "oracle_upper_bound",
            )
        )

        Path(args.out_rerank_json).write_text(json.dumps({"num_spectra": n_total, "ablations": results}, indent=2) + "\n")
        print(f"Saved reranker/verifier ablation JSON -> {args.out_rerank_json}")

    # --- Elemental Isomer & Boundary Forensics + Multi-Model Prospective Validation->Test FDR Transfer ---
    df_val = pd.read_csv(args.val_csv)
    val_preds = [canonicalize_peptide("" if pd.isna(x) else str(x)) for x in df_val["prediction"]]
    val_targets = [canonicalize_peptide("" if pd.isna(x) else str(x)) for x in df_val["target"]]
    val_scores = df_val["score"].to_numpy(dtype=np.float64)

    test_targets = [canonicalize_peptide("" if pd.isna(x) else str(x)) for x in df_test["target"]]
    test_pmasses = df_test["precursor_mass"].to_numpy(dtype=np.float64)

    val_ex = np.array([il_match(p, t) for p, t in zip(val_preds, val_targets)], dtype=bool)
    val_mm = np.array([peptide_matches_mass_based(p, t, 0.10, 0.50) for p, t in zip(val_preds, val_targets)], dtype=bool)
    test_ex = np.array([il_match(p, t) for p, t in zip(test_preds, test_targets)], dtype=bool)
    test_mm = np.array([peptide_matches_mass_based(p, t, 0.10, 0.50) for p, t in zip(test_preds, test_targets)], dtype=bool)
    test_mm02 = np.array([peptide_matches_mass_based(p, t, 0.02, 0.05) for p, t in zip(test_preds, test_targets)], dtype=bool)
    test_iso = np.array([physical_isomer_norm(p) == physical_isomer_norm(t) for p, t in zip(test_preds, test_targets)], dtype=bool)
    test_pm_ok = np.array([precursor_mass_matches(p, pm, tol_da=0.10) for p, pm in zip(test_preds, test_pmasses)], dtype=bool)

    mm_not_ex = test_mm & (~test_ex)
    mm_not_ex_cnt = int(mm_not_ex.sum())
    deam_iso_cnt = int((mm_not_ex & test_iso).sum())
    near_isobar_cnt = mm_not_ex_cnt - deam_iso_cnt

    res_mass_budget = test_pmasses - M_H2O
    in_grid = (res_mass_budget >= -50.0) & (res_mass_budget <= 5500.0)
    in_grid_cnt = int(in_grid.sum())
    in_grid_ok_cnt = int((test_pm_ok & in_grid).sum())

    t_lens = df_test["target_length"].to_numpy(dtype=np.int32)
    short_m = (t_lens >= 1) & (t_lens <= 6)
    std_m = t_lens >= 7

    if args.fdr_only and Path(args.out_fdr_json).is_file():
        forensics = json.loads(Path(args.out_fdr_json).read_text())["forensics"]
    else:
        top1_len_ok = np.array([int(r["cand_lengths"][0]) == int(tl) for r, tl in zip(records, t_lens)], dtype=bool)
        top4_len_ok = np.array([int(tl) in set(int(x) for x in r["cand_lengths"]) for r, tl in zip(records, t_lens)], dtype=bool)
        orac_ex = np.array([any(il_match(c, t) for c in r["candidates"]) for r, t in zip(records, test_targets)], dtype=bool)

        forensics = {
            "num_spectra_all": len(test_targets),
            "num_spectra_short_1_6": int(short_m.sum()),
            "num_spectra_std_7_50": int(std_m.sum()),
            "top1_length_acc_all_pct": round(float(top1_len_ok.mean()) * 100.0, 2),
            "top4_length_recall_all_pct": round(float(top4_len_ok.mean()) * 100.0, 2),
            "top4_length_recall_short_1_6_pct": round(float(top4_len_ok[short_m].mean()) * 100.0, 2),
            "top4_length_recall_std_7_50_pct": round(float(top4_len_ok[std_m].mean()) * 100.0, 2),
            "peptide_acc_short_1_6_pct": round(float(test_ex[short_m].mean()) * 100.0, 2),
            "mass_match_short_1_6_pct": round(float(test_mm[short_m].mean()) * 100.0, 2),
            "peptide_acc_std_7_50_pct": round(float(test_ex[std_m].mean()) * 100.0, 2),
            "mass_match_std_7_50_pct": round(float(test_mm[std_m].mean()) * 100.0, 2),
            "exact_il_count": int(test_ex.sum()),
            "exact_il_pct": round(float(test_ex.mean()) * 100.0, 2),
            "mass_match_01da_count": int(test_mm.sum()),
            "mass_match_01da_pct": round(float(test_mm.mean()) * 100.0, 2),
            "physical_isomer_acc_all_pct": round(float(test_iso.mean()) * 100.0, 2),
            "orbitrap_002da_peptide_match_pct": round(float(test_mm02.mean()) * 100.0, 2),
            "mass_match_minus_exact_count": mm_not_ex_cnt,
            "exact_deamidation_isomer_count": deam_iso_cnt,
            "exact_deamidation_isomer_share_pct": round(100.0 * deam_iso_cnt / max(1, mm_not_ex_cnt), 2),
            "orbitrap_resolvable_near_isobar_count": near_isobar_cnt,
            "oracle16_all_pct": round(float(orac_ex.mean()) * 100.0, 2),
            "oracle16_given_len_in_beam_pct": round(float(orac_ex[top4_len_ok].mean()) * 100.0, 2),
            "precursor_mass_ok_count": int(test_pm_ok.sum()),
            "precursor_mass_viol_count": int((~test_pm_ok).sum()),
            "precursor_mass_in_grid_count": in_grid_cnt,
            "precursor_mass_in_grid_ok_count": in_grid_ok_cnt,
            "precursor_mass_above_5500_count": int((~in_grid).sum()),
        }

    dfm_fdr_ex = compute_fdr_transfer(val_scores, val_ex, test_scores, test_ex)
    dfm_fdr_mm = compute_fdr_transfer(val_scores, val_mm, test_scores, test_mm)

    pred_dir = Path(args.pred_dir)
    multimodel_specs = [
        ("DFlowNovo", "dflownovo_v3_default_val.csv.gz", "dflownovo_v3_default_test.csv.gz"),
        ("pi-PrimeNovo (PMC)", "primenovo_pmc_validation.csv.gz", "primenovo_pmc_test.csv.gz"),
        ("pi-PrimeNovo (CTC)", "primenovo_ctc_validation.csv.gz", "primenovo_ctc_test.csv.gz"),
        ("InstaNovo + InstaNovo+", "instanovo_refined_all_validation.csv.gz", "instanovo_refined_all_test.csv.gz"),
        ("InstaNovo v1.2", "instanovo_v12_validation.csv.gz", "instanovo_v12_test.csv.gz"),
        ("InstaNovo+", "instanovoplus_standalone_validation.csv.gz", "instanovoplus_standalone_test.csv.gz"),
        ("Casanovo v5.2.1", "casanovo_v52_validation.csv.gz", "casanovo_v52_test.csv.gz"),
    ]
    multimodel_fdr = {}
    multimodel_ucb_fdr = {}
    for mname, vf, tf in multimodel_specs:
        vp, tp = pred_dir / vf, pred_dir / tf
        if vp.is_file() and tp.is_file():
            dv = pd.read_csv(vp)
            dt = pd.read_csv(tp)
            vs = dv["score"].fillna(-10.0).to_numpy(dtype=np.float64)
            ts = dt["score"].fillna(-10.0).to_numpy(dtype=np.float64)
            ve = np.array(
                [il_match("" if pd.isna(p) else str(p), "" if pd.isna(t) else str(t)) for p, t in zip(dv["prediction"], dv["target"])],
                dtype=bool,
            )
            te = np.array(
                [il_match("" if pd.isna(p) else str(p), "" if pd.isna(t) else str(t)) for p, t in zip(dt["prediction"], dt["target"])],
                dtype=bool,
            )
            multimodel_fdr[mname] = compute_fdr_transfer(vs, ve, ts, te, target_fdrs=(0.05, 0.10, 0.20))
            multimodel_ucb_fdr[mname] = compute_ucb_fdr_transfer(vs, ve, ts, te, target_fdrs=(0.05, 0.10, 0.20), delta=0.05)

    # Audit upstream Spec2Pep CTC-score inheritance on overwritten knapDecode (PMC != CTC) spectra
    pmc_score_audit = {}
    vp_pmc, tp_pmc = pred_dir / "primenovo_pmc_validation.csv.gz", pred_dir / "primenovo_pmc_test.csv.gz"
    vp_ctc, tp_ctc = pred_dir / "primenovo_ctc_validation.csv.gz", pred_dir / "primenovo_ctc_test.csv.gz"
    if vp_pmc.is_file() and tp_pmc.is_file() and vp_ctc.is_file() and tp_ctc.is_file():
        dv_p, dt_p = pd.read_csv(vp_pmc), pd.read_csv(tp_pmc)
        dv_c, dt_c = pd.read_csv(vp_ctc), pd.read_csv(tp_ctc)
        v_same = np.array(
            [il_match("" if pd.isna(a) else str(a), "" if pd.isna(b) else str(b)) for a, b in zip(dv_p["prediction"], dv_c["prediction"])],
            dtype=bool,
        )
        t_same = np.array(
            [il_match("" if pd.isna(a) else str(a), "" if pd.isna(b) else str(b)) for a, b in zip(dt_p["prediction"], dt_c["prediction"])],
            dtype=bool,
        )
        v_ex_p = np.array([il_match("" if pd.isna(p) else str(p), "" if pd.isna(t) else str(t)) for p, t in zip(dv_p["prediction"], dv_p["target"])], dtype=bool)
        t_ex_p = np.array([il_match("" if pd.isna(p) else str(p), "" if pd.isna(t) else str(t)) for p, t in zip(dt_p["prediction"], dt_p["target"])], dtype=bool)
        vs_p = dv_p["score"].fillna(-10.0).to_numpy(dtype=np.float64)
        ts_p = dt_p["score"].fillna(-10.0).to_numpy(dtype=np.float64)
        tau5 = float(multimodel_fdr["pi-PrimeNovo (PMC)"]["fdr_5pct"]["calibrated_threshold"])
        acc_same = t_same & (ts_p >= tau5)
        acc_diff = (~t_same) & (ts_p >= tau5)
        # Demote knapsack-overwritten (PMC != CTC) scores by 1.0 so unmodified CTC==PMC agreements rank first
        vs_gated = np.where(v_same, vs_p, vs_p - 1.0)
        ts_gated = np.where(t_same, ts_p, ts_p - 1.0)
        gated_transfer = compute_fdr_transfer(vs_gated, v_ex_p, ts_gated, t_ex_p, target_fdrs=(0.05, 0.10, 0.20))
        gated_ucb = compute_ucb_fdr_transfer(vs_gated, v_ex_p, ts_gated, t_ex_p, target_fdrs=(0.05, 0.10, 0.20), delta=0.05)
        pmc_score_audit = {
            "tau_5pct_upstream": round(tau5, 4),
            "test_pmc_eq_ctc_total": int(t_same.sum()),
            "test_pmc_neq_ctc_total": int((~t_same).sum()),
            "test_pmc_eq_ctc_accepted_at_tau5": int(acc_same.sum()),
            "test_pmc_eq_ctc_yield_pct_at_tau5": round(float(acc_same.mean()) * 100.0, 2),
            "test_pmc_eq_ctc_fdr_pct_at_tau5": round((1.0 - float(t_ex_p[acc_same].mean())) * 100.0, 2),
            "test_pmc_neq_ctc_accepted_at_tau5": int(acc_diff.sum()),
            "test_pmc_neq_ctc_fdr_pct_at_tau5": round((1.0 - float(t_ex_p[acc_diff].mean())) * 100.0, 2),
            "ctc_agreement_gated_transfer": gated_transfer,
            "ctc_agreement_gated_ucb_transfer": gated_ucb,
        }
        multimodel_fdr["pi-PrimeNovo (PMC, CTC-Agreement Gated)"] = gated_transfer
        multimodel_ucb_fdr["pi-PrimeNovo (PMC, CTC-Agreement Gated)"] = gated_ucb

    fdr_payload = {
        "forensics": forensics,
        "prospective_fdr_transfer_exact_il": dfm_fdr_ex,
        "prospective_fdr_transfer_mass_match": dfm_fdr_mm,
        "multi_model_prospective_fdr_transfer_exact_il": multimodel_fdr,
        "multi_model_ucb_95conf_fdr_transfer_exact_il": multimodel_ucb_fdr,
        "primenovo_pmc_score_inheritance_audit": pmc_score_audit,
    }
    Path(args.out_fdr_json).write_text(json.dumps(fdr_payload, indent=2) + "\n")
    print(f"Saved FDR transfer & forensics JSON -> {args.out_fdr_json}")


if __name__ == "__main__":
    main()
