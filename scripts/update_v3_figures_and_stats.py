#!/usr/bin/env python3
"""Generate clean Type-1 vector figures (fig7, fig8) and statistical_tests_and_summary.json from persistent v3 .csv.gz files."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd

from data.data import canonicalize_peptide
from eval.metrics import (
    bootstrap_confidence_interval,
    count_matching_amino_acids,
    mcnemar_paired_test,
    parse_peptide,
    peptide_matches_mass_based,
    precursor_mass_matches,
)

FIG_BINS = [
    ("7--10", 7, 10),
    ("11--14", 11, 14),
    ("15--18", 15, 18),
    ("19--22", 19, 22),
    ("23--30", 23, 30),
    ("31--50", 31, 50),
]
ALL_BINS = [("1--6", 1, 6)] + FIG_BINS + [("31--40", 31, 40), ("41--50", 41, 50)]
FIG_BIN_NAMES = [x[0] for x in FIG_BINS]

# Plot order & Okabe-Ito colorblind-safe styles across all 7 models
PLOT_MODELS = [
    ("DFlowNovo", "dflownovo_v3_default_test.csv.gz", "c0", "solid, line width=1.35pt", "*", "\\textbf{DFlowNovo (75.6M)}", "\\textbf{DFlowNovo}"),
    ("pi-PrimeNovo (PMC)", "primenovo_pmc_test.csv.gz", "c1", "solid, line width=1.10pt", "square*", "$\\pi$-PrimeNovo PMC (32.5M)", "$\\pi$-PrimeNovo PMC"),
    ("pi-PrimeNovo (CTC)", "primenovo_ctc_test.csv.gz", "c6", "densely dashdotted, line width=1.00pt", "star", "$\\pi$-PrimeNovo CTC (32.5M)", "$\\pi$-PrimeNovo CTC"),
    ("InstaNovo + InstaNovo+", "instanovo_refined_all_test.csv.gz", "c2", "dashdotted, line width=1.15pt", "diamond*", "InstaNovo + InstaNovo+ (267.2M)", "InstaNovo + InstaNovo+"),
    ("InstaNovo v1.2", "instanovo_v12_test.csv.gz", "c3", "dashed, line width=1.05pt", "triangle*", "InstaNovo v1.2 (94.6M)", "InstaNovo v1.2"),
    ("InstaNovo+", "instanovoplus_standalone_test.csv.gz", "c4", "densely dotted, line width=1.15pt", "pentagon*", "InstaNovo+ (172.6M)", "InstaNovo+"),
    ("Casanovo v5.2.1", "casanovo_v52_test.csv.gz", "c5", "densely dashed, line width=1.00pt", "oplus*", "Casanovo v5.2.1 (47.9M)", "Casanovo v5.2.1"),
]


def il_eq(p: str, t: str) -> bool:
    return canonicalize_peptide(p).replace("I", "L") == canonicalize_peptide(t).replace("I", "L")


def physical_isomer_norm(seq: str) -> str:
    toks = parse_peptide(canonicalize_peptide(seq))
    iso_map = {"I": "L", "N(deam)": "D", "Q(deam)": "E"}
    return "".join(iso_map.get(t, t) for t in toks)


def _worker_aa_chunk(args: tuple[list[str], list[str], float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    preds, targets, aa_tol = args
    n = len(preds)
    matched = np.zeros(n, dtype=np.int32)
    n_pred = np.zeros(n, dtype=np.int32)
    n_tgt = np.zeros(n, dtype=np.int32)
    for i, (pr, tg) in enumerate(zip(preds, targets)):
        pt = parse_peptide(pr)
        tt = parse_peptide(tg)
        matched[i] = count_matching_amino_acids(pt, tt, aa_tol, 0.5, mode="prefix_suffix")
        n_pred[i] = len(pt)
        n_tgt[i] = len(tt)
    return matched, n_pred, n_tgt


def compute_aa_arrays_parallel(
    preds: list[str], targets: list[str], aa_tol: float = 0.10, workers: int = 8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(preds)
    chunk_sz = max(2000, math.ceil(n / workers))
    chunks = [
        (preds[i : i + chunk_sz], targets[i : i + chunk_sz], aa_tol)
        for i in range(0, n, chunk_sz)
    ]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_worker_aa_chunk, chunks))
    return (
        np.concatenate([p[0] for p in parts]),
        np.concatenate([p[1] for p in parts]),
        np.concatenate([p[2] for p in parts]),
    )


def paired_mcnemar_with_diff_ci(a_ok: np.ndarray, b_ok: np.ndarray) -> dict:
    base = mcnemar_paired_test(a_ok.tolist(), b_ok.tolist())
    n = max(1, len(a_ok))
    b_only = int(base["discordant_a_not_b"])
    c_only = int(base["discordant_b_not_a"])
    base["b_a_only"] = b_only
    base["c_b_only"] = c_only
    base["chi2"] = float(base["chi2_stat"])
    diff = (b_only - c_only) / n
    # Exact paired multinomial variance of (I_A - I_B): Var = ((b + c)/N - ((b - c)/N)^2) / N
    var_diff = max(0.0, ((b_only + c_only) / n - diff * diff) / n)
    se_diff = math.sqrt(var_diff)
    base["diff_pct"] = round(diff * 100.0, 2)
    base["paired_se_pct"] = round(se_diff * 100.0, 3)
    base["paired_ci95_pct"] = [
        round((diff - 1.96 * se_diff) * 100.0, 2),
        round((diff + 1.96 * se_diff) * 100.0, 2),
    ]
    return base


def compile_tex(tex_path: Path):
    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
        cwd=str(tex_path.parent),
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    for ext in [".aux", ".log"]:
        p = tex_path.with_suffix(ext)
        if p.exists():
            p.unlink()


def main():
    pred_dir = PROJECT_ROOT / "artifacts/icml2027/v3/predictions"
    rng = np.random.default_rng(42)

    loaded: dict[str, dict] = {}
    for mkey, fname, color, lstyle, mark, leg_len, leg_pc in PLOT_MODELS:
        fpath = pred_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing persistent prediction CSV: {fpath}")
        print(f"Loading & scoring {mkey} from {fpath.name}...")
        df = pd.read_csv(fpath)
        preds = [canonicalize_peptide("" if pd.isna(x) else str(x)) for x in df["prediction"]]
        targets = [canonicalize_peptide("" if pd.isna(x) else str(x)) for x in df["target"]]
        scores = df["score"].fillna(-10.0).to_numpy(dtype=np.float64)
        t_lens = df["target_length"].to_numpy(dtype=np.int32)
        exact_arr = np.array([il_eq(p, t) for p, t in zip(preds, targets)], dtype=bool)
        mass_arr = np.array([peptide_matches_mass_based(p, t) for p, t in zip(preds, targets)], dtype=bool)
        iso_arr = np.array([physical_isomer_norm(p) == physical_isomer_norm(t) for p, t in zip(preds, targets)], dtype=bool)
        pmass_ok = df["precursor_mass_ok"].to_numpy(dtype=bool)
        m_arr, np_arr, nt_arr = compute_aa_arrays_parallel(preds, targets, aa_tol=0.10)
        m_02, np_02, nt_02 = compute_aa_arrays_parallel(preds, targets, aa_tol=0.02)

        loaded[mkey] = {
            "preds": preds,
            "targets": targets,
            "scores": scores,
            "t_lens": t_lens,
            "exact": exact_arr,
            "mass": mass_arr,
            "iso": iso_arr,
            "pmass_ok": pmass_ok,
            "m": m_arr,
            "np": np_arr,
            "nt": nt_arr,
            "m02": m_02,
            "np02": np_02,
            "nt02": nt_02,
            "color": color,
            "lstyle": lstyle,
            "mark": mark,
            "leg_len": leg_len,
            "leg_pc": leg_pc,
        }

    n_tot = len(loaded["DFlowNovo"]["targets"])
    dfm_d = loaded["DFlowNovo"]

    models_summary: dict[str, dict] = {}
    length_stratified: dict[str, dict] = {}
    precision_coverage: dict[str, dict] = {}
    shared_failure_aa_f1: dict[str, dict] = {}

    fig7_pep_blocks: list[str] = []
    fig7_aa_blocks: list[str] = []
    fig8_res_blocks: list[str] = []
    fig8_pep_blocks: list[str] = []

    grid_idx = np.unique(np.linspace(max(0, int(0.005 * n_tot)), n_tot - 1, 220, dtype=int))

    for mkey, *_ in PLOT_MODELS:
        d = loaded[mkey]
        ex = d["exact"]
        mm = d["mass"]
        iso = d["iso"]
        pm_ok = d["pmass_ok"]
        m_arr, np_arr, nt_arr = d["m"], d["np"], d["nt"]
        m02, np02, nt02 = d["m02"], d["np02"], d["nt02"]
        sc = d["scores"]
        tl = d["t_lens"]

        pep_ci = bootstrap_confidence_interval(ex.astype(np.float64), n_boot=1000, seed=42)
        mm_ci = bootstrap_confidence_interval(mm.astype(np.float64), n_boot=500, seed=42)
        boot_f1 = np.empty(500, dtype=np.float64)
        for b in range(500):
            idx = rng.integers(0, n_tot, size=n_tot)
            boot_f1[b] = (2.0 * m_arr[idx].sum() / max(1.0, np_arr[idx].sum() + nt_arr[idx].sum())) * 100.0
        f1_pt = (2.0 * m_arr.sum() / max(1.0, np_arr.sum() + nt_arr.sum())) * 100.0
        f1_02 = (2.0 * m02.sum() / max(1.0, np02.sum() + nt02.sum())) * 100.0
        nonex = ~ex
        nonex_f1 = (2.0 * m_arr[nonex].sum() / max(1.0, np_arr[nonex].sum() + nt_arr[nonex].sum())) * 100.0

        mid_mask = (tl >= 15) & (tl <= 30)
        mid_pep = float(ex[mid_mask].mean()) * 100.0
        mid_aa = (2.0 * m_arr[mid_mask].sum() / max(1.0, np_arr[mid_mask].sum() + nt_arr[mid_mask].sum())) * 100.0

        models_summary[mkey] = {
            "peptide_acc_il_pct": round(pep_ci["mean"] * 100.0, 2),
            "peptide_acc_se_pct": round(pep_ci["se"] * 100.0, 2),
            "peptide_acc_ci95": [round(pep_ci["ci_low"] * 100.0, 2), round(pep_ci["ci_high"] * 100.0, 2)],
            "mass_match_pct": round(float(mm.mean()) * 100.0, 2),
            "mass_match_se_pct": round(mm_ci["se"] * 100.0, 2),
            "physical_isomer_acc_pct": round(float(iso.mean()) * 100.0, 2),
            "aa_f1_pct": round(float(f1_pt), 2),
            "aa_f1_se_pct": round(float(np.std(boot_f1, ddof=1)), 2),
            "aa_f1_ci95": [round(float(np.quantile(boot_f1, 0.025)), 2), round(float(np.quantile(boot_f1, 0.975)), 2)],
            "aa_f1_002da_pct": round(float(f1_02), 2),
            "non_exact_aa_f1_pct": round(float(nonex_f1), 2),
            "mid_15_30_peptide_acc_il_pct": round(mid_pep, 2),
            "mid_15_30_aa_f1_pct": round(mid_aa, 2),
            "precursor_mass_ok_pct": round(float(pm_ok.mean()) * 100.0, 2),
        }

        if mkey != "DFlowNovo":
            both_fail = (~dfm_d["exact"]) & (~ex)
            dfm_sf_f1 = (
                2.0 * dfm_d["m"][both_fail].sum() / max(1.0, dfm_d["np"][both_fail].sum() + dfm_d["nt"][both_fail].sum())
            ) * 100.0
            oth_sf_f1 = (
                2.0 * m_arr[both_fail].sum() / max(1.0, np_arr[both_fail].sum() + nt_arr[both_fail].sum())
            ) * 100.0
            shared_failure_aa_f1[mkey] = {
                "shared_non_exact_count": int(both_fail.sum()),
                "dflownovo_aa_f1_pct": round(float(dfm_sf_f1), 2),
                "baseline_aa_f1_pct": round(float(oth_sf_f1), 2),
                "dflownovo_advantage_pct": round(float(dfm_sf_f1 - oth_sf_f1), 2),
            }

        # Length-stratified metrics across all 7 bins (1--6 .. 31--50)
        m_bins: dict[str, dict] = {}
        pep_pts, pep_lo_pts, pep_hi_pts = [], [], []
        aa_pts, aa_lo_pts, aa_hi_pts = [], [], []

        for b_label, l_min, l_max in ALL_BINS:
            mask = (tl >= l_min) & (tl <= l_max)
            cnt = int(mask.sum())
            sub_ex = ex[mask].astype(np.float64)
            sub_mm = mm[mask].astype(np.float64)
            sub_m, sub_np, sub_nt = m_arr[mask], np_arr[mask], nt_arr[mask]

            ci_p = bootstrap_confidence_interval(sub_ex, n_boot=400, seed=42)
            pm, pl, ph = ci_p["mean"] * 100.0, ci_p["ci_low"] * 100.0, ci_p["ci_high"] * 100.0
            mm_pct = float(sub_mm.mean()) * 100.0

            f1_val = (2.0 * sub_m.sum() / max(1.0, sub_np.sum() + sub_nt.sum())) * 100.0
            bf = np.empty(400, dtype=np.float64)
            for b in range(400):
                b_idx = rng.integers(0, cnt, size=cnt)
                bf[b] = (2.0 * sub_m[b_idx].sum() / max(1.0, sub_np[b_idx].sum() + sub_nt[b_idx].sum())) * 100.0
            fl, fh = float(np.quantile(bf, 0.025)), float(np.quantile(bf, 0.975))

            m_bins[b_label] = {
                "count": cnt,
                "peptide_acc_il": round(pm, 2),
                "peptide_acc_ci95": [round(pl, 2), round(ph, 2)],
                "mass_match": round(mm_pct, 2),
                "aa_f1": round(f1_val, 2),
                "aa_f1_ci95": [round(fl, 2), round(fh, 2)],
            }
            if b_label in FIG_BIN_NAMES:
                x_i = FIG_BIN_NAMES.index(b_label)
                pep_pts.append(f"({x_i},{pm:.2f})")
                pep_lo_pts.append(f"({x_i},{pl:.2f})")
                pep_hi_pts.append(f"({x_i},{ph:.2f})")
                aa_pts.append(f"({x_i},{f1_val:.2f})")
                aa_lo_pts.append(f"({x_i},{fl:.2f})")
                aa_hi_pts.append(f"({x_i},{fh:.2f})")

        length_stratified[mkey] = m_bins

        poly_pep = " ".join(pep_hi_pts + list(reversed(pep_lo_pts)))
        poly_aa = " ".join(aa_hi_pts + list(reversed(aa_lo_pts)))
        col, lst, mrk, leg_l, leg_p = d["color"], d["lstyle"], d["mark"], d["leg_len"], d["leg_pc"]
        fig7_pep_blocks.append(
            f"\\addplot[fill={col}, fill opacity=0.11, draw=none, forget plot] coordinates {{{poly_pep}}} -- cycle;\n"
            f"\\addplot[color={col}, {lst}, mark={mrk}, mark size=1.6pt, mark options={{solid}}] coordinates {{{' '.join(pep_pts)}}};\n"
            f"\\addlegendentry{{{leg_l}}}"
        )
        fig7_aa_blocks.append(
            f"\\addplot[fill={col}, fill opacity=0.11, draw=none, forget plot] coordinates {{{poly_aa}}} -- cycle;\n"
            f"\\addplot[color={col}, {lst}, mark={mrk}, mark size=1.6pt, mark options={{solid}}] coordinates {{{' '.join(aa_pts)}}};"
        )

        # Precision-coverage curves
        order = np.argsort(-sc, kind="mergesort")
        cov = np.arange(1, n_tot + 1, dtype=np.float64) / n_tot
        pep_prec = np.cumsum(ex[order]) / np.arange(1, n_tot + 1, dtype=np.float64)
        auc_pep = float(np.trapezoid(pep_prec, cov) if hasattr(np, "trapezoid") else np.trapz(pep_prec, cov))
        res_prec = np.cumsum(m_arr[order], dtype=np.float64) / np.maximum(1.0, np.cumsum(np_arr[order], dtype=np.float64))
        aa_rec = np.cumsum(m_arr[order], dtype=np.float64) / max(1.0, float(nt_arr.sum()))
        auc_res = float(np.trapezoid(res_prec, cov) if hasattr(np, "trapezoid") else np.trapz(res_prec, cov))
        idx_50 = min(n_tot - 1, int(round(0.50 * n_tot)) - 1)

        precision_coverage[mkey] = {
            "auc_peptide_il": round(auc_pep, 6),
            "auc_residue": round(auc_res, 6),
            "peptide_prec_at_50cov": round(float(pep_prec[idx_50]) * 100.0, 2),
            "residue_prec_at_50cov": round(float(res_prec[idx_50]) * 100.0, 2),
            "curve_cov_pct": [round(float(cov[g] * 100.0), 3) for g in grid_idx],
            "curve_pep_prec_pct": [round(float(pep_prec[g] * 100.0), 3) for g in grid_idx],
            "curve_res_prec_pct": [round(float(res_prec[g] * 100.0), 3) for g in grid_idx],
            "curve_aa_recall_pct": [round(float(aa_rec[g] * 100.0), 3) for g in grid_idx],
            "curve_aa_prec_pct": [round(float(res_prec[g] * 100.0), 3) for g in grid_idx],
        }
        res_coords = " ".join(f"({cov[g]*100.0:.2f},{res_prec[g]*100.0:.2f})" for g in grid_idx)
        pep_coords = " ".join(f"({cov[g]*100.0:.2f},{pep_prec[g]*100.0:.2f})" for g in grid_idx)
        fig8_res_blocks.append(
            f"\\addplot[color={col}, {lst}] coordinates {{{res_coords}}};\n"
            f"\\addlegendentry{{{leg_p} ({auc_res:.3f})}}"
        )
        fig8_pep_blocks.append(
            f"\\addplot[color={col}, {lst}] coordinates {{{pep_coords}}};\n"
            f"\\addlegendentry{{{leg_p} ({auc_pep:.3f})}}"
        )

    # Paired McNemar tests across ALL 6 external baselines + internal unconfounded KnapsackDP rows
    mcnemar_tests: dict[str, dict] = {}
    for mkey, *_ in PLOT_MODELS:
        if mkey == "DFlowNovo":
            continue
        safe = mkey.replace(" ", "_").replace("+", "Plus").replace("(", "").replace(")", "").replace("-", "_")
        mcnemar_tests[f"DFlowNovo_vs_{safe}_exact_il"] = paired_mcnemar_with_diff_ci(dfm_d["exact"], loaded[mkey]["exact"])
        mcnemar_tests[f"DFlowNovo_vs_{safe}_mass_match"] = paired_mcnemar_with_diff_ci(dfm_d["mass"], loaded[mkey]["mass"])

    # Load internal C=1 CSVs for unconfounded McNemar tests
    internal_csvs = {
        "par_nosnap": pred_dir / "v3_par_knap_nosnap_k5_test.csv.gz",
        "par_snap": pred_dir / "v3_par_knap_snap_k5_test.csv.gz",
        "seq_nosnap": pred_dir / "v3_seq_knap_nosnap_k5_test.csv.gz",
        "seq_snap": pred_dir / "v3_seq_knap_k5_test.csv.gz",
    }
    prec_masses_ref = pd.read_csv(pred_dir / "dflownovo_v3_default_test.csv.gz")["precursor_mass"].to_numpy(dtype=np.float64)
    int_loaded = {}
    for ik, ip in internal_csvs.items():
        if ip.is_file():
            idf = pd.read_csv(ip)
            ipreds = [canonicalize_peptide("" if pd.isna(x) else str(x)) for x in idf["prediction"]]
            itgts = [canonicalize_peptide("" if pd.isna(x) else str(x)) for x in idf["target"]]
            if "precursor_mass_ok" in idf.columns:
                pm_ok_arr = idf["precursor_mass_ok"].to_numpy(dtype=bool)
            else:
                pm_ok_arr = np.array(
                    [precursor_mass_matches(p, float(pm), tol_da=0.10) for p, pm in zip(ipreds, prec_masses_ref)],
                    dtype=bool,
                )
            int_loaded[ik] = {
                "exact": np.array([il_eq(p, t) for p, t in zip(ipreds, itgts)], dtype=bool),
                "pmass_ok": pm_ok_arr,
            }

    if "seq_snap" in int_loaded:
        mcnemar_tests["DFlowNovo_C16_vs_SeqGreedy_C1_exact_il"] = paired_mcnemar_with_diff_ci(
            dfm_d["exact"], int_loaded["seq_snap"]["exact"]
        )
    if "seq_nosnap" in int_loaded and "par_nosnap" in int_loaded:
        mcnemar_tests["SeqKnap_NoSnap_vs_ParKnap_NoSnap_exact_il"] = paired_mcnemar_with_diff_ci(
            int_loaded["seq_nosnap"]["exact"], int_loaded["par_nosnap"]["exact"]
        )
        mcnemar_tests["SeqKnap_NoSnap_vs_ParKnap_NoSnap_pmass_ok"] = paired_mcnemar_with_diff_ci(
            int_loaded["seq_nosnap"]["pmass_ok"], int_loaded["par_nosnap"]["pmass_ok"]
        )
    if "seq_snap" in int_loaded and "par_snap" in int_loaded:
        mcnemar_tests["SeqKnap_Snap_vs_ParKnap_Snap_exact_il"] = paired_mcnemar_with_diff_ci(
            int_loaded["seq_snap"]["exact"], int_loaded["par_snap"]["exact"]
        )
        mcnemar_tests["SeqKnap_Snap_vs_ParKnap_Snap_pmass_ok"] = paired_mcnemar_with_diff_ci(
            int_loaded["seq_snap"]["pmass_ok"], int_loaded["par_snap"]["pmass_ok"]
        )

    # Write clean, 100% reproducible fig7_length_stratified_accuracy.tex
    fig7_tex = f"""\\documentclass[tikz,border=2pt]{{standalone}}
\\usepackage[T1]{{fontenc}}
\\usepackage{{helvet}}
\\usepackage{{courier}}
\\renewcommand{{\\familydefault}}{{\\sfdefault}}
\\usepackage{{amsmath,amssymb}}
\\usepackage{{pgfplots}}
\\usetikzlibrary{{calc,plotmarks}}
\\pgfplotsset{{compat=1.18}}
\\definecolor{{c0}}{{HTML}}{{0072B2}}
\\definecolor{{c1}}{{HTML}}{{D55E00}}
\\definecolor{{c2}}{{HTML}}{{009E73}}
\\definecolor{{c3}}{{HTML}}{{CC79A7}}
\\definecolor{{c4}}{{HTML}}{{E69F00}}
\\definecolor{{c5}}{{HTML}}{{56B4E9}}
\\definecolor{{c6}}{{HTML}}{{4D4D4D}}
\\begin{{document}}
\\begin{{tikzpicture}}
\\begin{{axis}}[
    name=plotA,
    width=3.35in,
    height=2.22in,
    xmin=-0.25, xmax=5.25,
    ymin=0, ymax=100,
    xtick={{0,1,2,3,4,5}},
    xticklabels={{7--10,11--14,15--18,19--22,23--30,31--50}},
    xlabel={{Ground-Truth Peptide Length ($L$)}},
    ylabel={{Peptide Accuracy (I/L, \\%)}},
    label style={{font=\\footnotesize}},
    tick label style={{font=\\scriptsize}},
    grid=major,
    grid style={{dashed, gray!35, line width=0.4pt}},
    axis lines*=left,
    legend columns=4,
    legend style={{
        at={{(1.12,1.10)}},
        anchor=south,
        font=\\scriptsize,
        draw=gray!45,
        fill=white,
        column sep=4pt,
        /tikz/every even column/.append style={{column sep=6pt}}
    }},
]
{chr(10).join(fig7_pep_blocks)}
\\end{{axis}}
\\node[font=\\small\\bfseries, anchor=south east] at ([xshift=-4pt, yshift=2pt]plotA.north west) {{(a)}};

\\begin{{axis}}[
    name=plotB,
    at={{($(plotA.east)+(0.62in,0)$)}},
    anchor=west,
    width=3.35in,
    height=2.22in,
    xmin=-0.25, xmax=5.25,
    ymin=30, ymax=100,
    xtick={{0,1,2,3,4,5}},
    xticklabels={{7--10,11--14,15--18,19--22,23--30,31--50}},
    xlabel={{Ground-Truth Peptide Length ($L$)}},
    ylabel={{Amino Acid F1 (\\%)}},
    label style={{font=\\footnotesize}},
    tick label style={{font=\\scriptsize}},
    grid=major,
    grid style={{dashed, gray!35, line width=0.4pt}},
    axis lines*=left,
]
{chr(10).join(fig7_aa_blocks)}
\\end{{axis}}
\\node[font=\\small\\bfseries, anchor=south east] at ([xshift=-4pt, yshift=2pt]plotB.north west) {{(b)}};
\\end{{tikzpicture}}
\\end{{document}}
"""
    fig7_path = PROJECT_ROOT / "arxiv_paper/figures/fig7_length_stratified_accuracy.tex"
    fig7_path.write_text(fig7_tex)
    compile_tex(fig7_path)
    print(f"Compiled {fig7_path.with_suffix('.pdf')}")

    # Write clean, 100% reproducible fig8_precision_coverage_curves.tex with 90% and 95% precision (10%/5% FDR) reference lines
    fig8_tex = f"""\\documentclass[tikz,border=2pt]{{standalone}}
\\usepackage[T1]{{fontenc}}
\\usepackage{{helvet}}
\\usepackage{{courier}}
\\renewcommand{{\\familydefault}}{{\\sfdefault}}
\\usepackage{{amsmath,amssymb}}
\\usepackage{{pgfplots}}
\\usetikzlibrary{{calc,plotmarks}}
\\pgfplotsset{{compat=1.18}}
\\definecolor{{c0}}{{HTML}}{{0072B2}}
\\definecolor{{c1}}{{HTML}}{{D55E00}}
\\definecolor{{c2}}{{HTML}}{{009E73}}
\\definecolor{{c3}}{{HTML}}{{CC79A7}}
\\definecolor{{c4}}{{HTML}}{{E69F00}}
\\definecolor{{c5}}{{HTML}}{{56B4E9}}
\\definecolor{{c6}}{{HTML}}{{4D4D4D}}
\\begin{{document}}
\\begin{{tikzpicture}}
\\begin{{axis}}[
    name=pcA,
    width=3.35in,
    height=2.28in,
    xmin=0, xmax=100,
    ymin=55, ymax=101,
    ytick={{60,70,80,90,95,100}},
    xlabel={{Spectrum Coverage (\\%)}},
    ylabel={{Amino Acid Precision (\\%)}},
    label style={{font=\\footnotesize}},
    tick label style={{font=\\scriptsize}},
    grid=major,
    grid style={{dashed, gray!35, line width=0.4pt}},
    axis lines*=left,
    legend pos=south west,
    legend style={{
        font=\\scriptsize,
        draw=gray!45,
        fill=white,
        fill opacity=0.93,
        text opacity=1,
        cells={{anchor=west}},
        inner sep=1.8pt
    }},
]
\\addplot[color=black!45, densely dashed, line width=0.55pt, forget plot] coordinates {{(0,95) (100,95)}};
\\addplot[color=black!35, dotted, line width=0.55pt, forget plot] coordinates {{(0,90) (100,90)}};
{chr(10).join(fig8_res_blocks)}
\\end{{axis}}
\\node[font=\\small\\bfseries, anchor=south east] at ([xshift=-4pt, yshift=2pt]pcA.north west) {{(a)}};

\\begin{{axis}}[
    name=pcB,
    at={{($(pcA.east)+(0.62in,0)$)}},
    anchor=west,
    width=3.35in,
    height=2.28in,
    xmin=0, xmax=100,
    ymin=35, ymax=101,
    ytick={{40,60,80,90,95,100}},
    xlabel={{Spectrum Coverage (\\%)}},
    ylabel={{Peptide Precision (I/L, \\%)}},
    label style={{font=\\footnotesize}},
    tick label style={{font=\\scriptsize}},
    grid=major,
    grid style={{dashed, gray!35, line width=0.4pt}},
    axis lines*=left,
    legend pos=south west,
    legend style={{
        font=\\scriptsize,
        draw=gray!45,
        fill=white,
        fill opacity=0.93,
        text opacity=1,
        cells={{anchor=west}},
        inner sep=1.8pt
    }},
]
\\addplot[color=black!45, densely dashed, line width=0.55pt, forget plot] coordinates {{(0,95) (100,95)}};
\\addplot[color=black!35, dotted, line width=0.55pt, forget plot] coordinates {{(0,90) (100,90)}};
\\node[font=\\tiny, text=black!65, anchor=south east] at (axis cs:99.2,95.2) {{5\\% FDR}};
\\node[font=\\tiny, text=black!65, anchor=north east] at (axis cs:99.2,89.6) {{10\\% FDR}};
{chr(10).join(fig8_pep_blocks)}
\\end{{axis}}
\\node[font=\\small\\bfseries, anchor=south east] at ([xshift=-4pt, yshift=2pt]pcB.north west) {{(b)}};
\\end{{tikzpicture}}
\\end{{document}}
"""
    fig8_path = PROJECT_ROOT / "arxiv_paper/figures/fig8_precision_coverage_curves.tex"
    fig8_path.write_text(fig8_tex)
    compile_tex(fig8_path)
    print(f"Compiled {fig8_path.with_suffix('.pdf')}")

    if shutil.which("pdftoppm") is not None:
        docs_fig = PROJECT_ROOT / "docs/figures"
        docs_fig.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["pdftoppm", "-png", "-r", "220", "-singlefile", str(fig7_path.with_suffix(".pdf")), str(docs_fig / "fig_length_stratified_accuracy")],
            check=True,
        )
        subprocess.run(
            ["pdftoppm", "-png", "-r", "220", "-singlefile", str(fig8_path.with_suffix(".pdf")), str(docs_fig / "fig_precision_coverage_curves")],
            check=True,
        )
        print("Exported PNG figures to docs/figures/")

    casa_preds = loaded["Casanovo v5.2.1"]["preds"]
    casa_ex = loaded["Casanovo v5.2.1"]["exact"]
    casa_nonempty = np.array([len(p) > 0 for p in casa_preds], dtype=bool)
    casanovo_charge_domain = {
        "supported_z1_to_z4_count": int(casa_nonempty.sum()),
        "dropped_z5plus_empty_count": int((~casa_nonempty).sum()),
        "supported_z1_to_z4_peptide_acc_il_pct": round(float(casa_ex[casa_nonempty].mean()) * 100.0, 2),
        "overall_peptide_acc_il_pct": round(float(casa_ex.mean()) * 100.0, 2),
    }

    out_stats = {
        "num_test_spectra": n_tot,
        "models_summary": models_summary,
        "casanovo_charge_domain": casanovo_charge_domain,
        "shared_failure_subset_aa_f1": shared_failure_aa_f1,
        "length_stratified": length_stratified,
        "precision_coverage": precision_coverage,
        "mcnemar_paired_tests": mcnemar_tests,
    }
    out_path = PROJECT_ROOT / "artifacts/icml2027/v3/statistical_tests_and_summary.json"
    out_path.write_text(json.dumps(out_stats, indent=2) + "\n")
    print(f"Wrote clean v3 statistical summary -> {out_path}")


if __name__ == "__main__":
    main()
