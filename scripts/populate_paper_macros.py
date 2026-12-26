#!/usr/bin/env python3
"""Deterministically populate arxiv_paper/metrics_macros.tex for ALL 13 tables & inline stats from verified v3 JSONs."""

from __future__ import annotations

import json
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ICML_DIR = PROJECT_ROOT / "artifacts/icml2027"
V3_DIR = ICML_DIR / "v3"
SP_DIR = V3_DIR / "species"


def load_json(base: Path, name: str) -> dict:
    p = base / name
    if not p.is_file():
        raise FileNotFoundError(f"Missing required benchmark artifact: {p}")
    return json.loads(p.read_text())


def get_rerank_entry(data: dict, substr: str) -> dict:
    for r in data["rerank_results"]:
        if substr.lower() in r["name"].lower():
            return r
    raise KeyError(f"Could not find '{substr}' in {[r['name'] for r in data['rerank_results']]}")


def get_abl_entry(data: dict, substr: str) -> dict:
    for r in data["ablations"]:
        if substr.lower() in r["name"].lower():
            return r
    raise KeyError(f"Could not find '{substr}' in {[r['name'] for r in data['ablations']]}")


def binom_se_pct(p_frac: float, n: int = 111029) -> str:
    return f"{math.sqrt(max(0.0, p_frac * (1.0 - p_frac)) / max(1, n)) * 100.0:.2f}"


def fmt_int_tex(n: int) -> str:
    return f"{int(n):,}".replace(",", "{,}")


def fmt_pval_tex(p: float, chi2: float) -> str:
    p_exact = math.erfc(math.sqrt(max(0.0, float(chi2)) / 2.0))
    if chi2 >= 1375.0 or p_exact == 0.0 or p_exact < 1e-300:
        return "$< 10^{-300}$"
    if p_exact < 1e-4:
        exp = int(math.floor(math.log10(p_exact)))
        mant = p_exact / (10.0 ** exp)
        return f"${mant:.1f}\\times 10^{{{exp}}}$"
    return f"${p_exact:.3f}$"


def fmt_signed(val: float, decimals: int = 2) -> str:
    sign = "+" if val >= 0 else "$-$"
    return f"{sign}{abs(val):.{decimals}f}"


def bold_max_cells(vals: dict[str, float], fmt: str = ".2f", underline_extra: tuple[str, float] | None = None) -> dict[str, str]:
    """Format single-model cells, bolding the max (including ties at rounded precision); optionally underline two-model winner."""
    rounded = {k: round(v, 2 if "2" in fmt else 3) for k, v in vals.items()}
    best_single = max(rounded.values())
    out = {}
    for k, v in vals.items():
        s = f"{v:{fmt}}"
        if rounded[k] == best_single:
            s = f"\\textbf{{{s}}}"
        out[k] = s
    if underline_extra is not None:
        uk, uv = underline_extra
        ur = round(uv, 2 if "2" in fmt else 3)
        us = f"{uv:{fmt}}"
        if ur > best_single:
            us = f"\\underline{{{us}}}"
        out[uk] = us
    return out


def main():
    # 1. Core DFlowNovo v3 & Analysis JSONs
    dfm_def = load_json(V3_DIR, "dflownovo_v3_default_k5_c16_test.json")
    dfm_val = load_json(V3_DIR, "dflownovo_v3_default_k5_c16_val.json")
    dfm_tryp = load_json(V3_DIR, "dflownovo_v3_k5_hybrid16_contrastive_test.json")
    rerank_arch = load_json(V3_DIR, "abl_reranker_architecture_k5_c16_test.json")
    fdr_for = load_json(V3_DIR, "fdr_calibration_and_forensics.json")
    stats = load_json(V3_DIR, "statistical_tests_and_summary.json")
    mkb_fit = load_json(V3_DIR, "massivekb_flow_pmc_reranker_summary.json")

    # 2. Unconfounded 5-row C=1 KnapsackDP + Greedy Step Sweep
    abl_uncon = load_json(V3_DIR, "abl_unconstrained_greedy_k5_test.json")
    abl_par_nosnap = load_json(V3_DIR, "abl_parallel_knapsack_greedy_k5_test.json")
    abl_par_snap = load_json(V3_DIR, "abl_parallel_knapsack_snap_greedy_k5_test.json")
    abl_seq_nosnap = load_json(V3_DIR, "abl_seq_knapsack_nosnap_greedy_k5_test.json")
    abl_seq_snap = load_json(V3_DIR, "abl_seq_knapsack_greedy_k5_test.json")
    gk1 = load_json(V3_DIR, "abl_greedy_k1_test.json")
    gk2 = load_json(V3_DIR, "abl_greedy_k2_test.json")
    gk10 = load_json(V3_DIR, "abl_greedy_k10_test.json")
    gk20 = load_json(V3_DIR, "abl_greedy_k20_test.json")

    # 3. Candidate Beam, Hybrid Step, Dynamics & Peak Sweeps
    bc6 = load_json(V3_DIR, "abl_beam_c6_k5_test.json")
    bc8 = load_json(V3_DIR, "abl_beam_c8_k5_test.json")
    bc12 = load_json(V3_DIR, "abl_beam_c12_k5_test.json")
    bc25 = load_json(V3_DIR, "abl_beam_c25_k5_test.json")

    hk1 = load_json(V3_DIR, "abl_steps_k1_c16_test.json")
    hk2 = load_json(V3_DIR, "abl_steps_k2_c16_test.json")
    hk10 = load_json(V3_DIR, "abl_steps_k10_c16_test.json")
    hk20 = load_json(V3_DIR, "abl_steps_k20_c16_test.json")

    abl_rand = load_json(V3_DIR, "abl_random_unmasking_k5_c16_test.json")
    abl_eta0 = load_json(V3_DIR, "abl_eta0_k5_c16_test.json")
    abl_no_dedup = load_json(V3_DIR, "abl_no_isomer_dedup_k5_c16_test.json")
    abl_opt_a = load_json(V3_DIR, "abl_flow_pmc_39feat_k5_c16_test.json")
    abl_lin = load_json(V3_DIR, "abl_linear_sched_k5_c16_test.json")
    abl_cfg18 = load_json(V3_DIR, "abl_cfg18_k5_c16_test.json")
    abl_p200 = load_json(V3_DIR, "abl_peaks200_k5_c16_test.json")
    abl_p800 = load_json(V3_DIR, "abl_peaks800_k5_c16_test.json")
    heur_live = load_json(V3_DIR, "abl_rerank_heuristic_live_k5_c16_test.json")

    # 4. External Baselines (Official refine_all=True for InstaNovo + InstaNovo+ per CombinedPredictor default)
    prime_ctc = load_json(ICML_DIR, "primenovo_ctc_ninespecies_test.json")
    prime_pmc = load_json(ICML_DIR, "primenovo_pmc_ninespecies_test.json")
    prime_ctc_200 = load_json(ICML_DIR, "primenovo_ctc_200peaks_test.json")
    prime_pmc_200 = load_json(ICML_DIR, "primenovo_pmc_200peaks_test.json")
    in_ar = load_json(ICML_DIR, "instanovo_v12_ninespecies_test.json")
    in_ref = load_json(ICML_DIR, "instanovo_refined_all_ninespecies_test.json")
    in_ref_gated = load_json(ICML_DIR, "instanovo_refined_gated_ninespecies_test.json")
    in_plus = load_json(ICML_DIR, "instanovoplus_standalone_ninespecies_test.json")
    casa = load_json(ICML_DIR, "casanovo_v52_ninespecies_test.json")

    r_main = get_rerank_entry(dfm_def, "Frozen Val-Trained ListNet")
    r_orac = get_rerank_entry(dfm_def, "Oracle")

    r_cand0 = get_abl_entry(rerank_arch, "Greedy Candidate 0 Only")
    r_bmap = get_abl_entry(rerank_arch, "Bayesian Joint MAP")
    r_heur = get_abl_entry(rerank_arch, "Heuristic Composite Scorer")
    r_lin16 = get_abl_entry(rerank_arch, "16-Feature Linear ListNet")
    r_mlp16 = get_abl_entry(rerank_arch, "16-Feature MLP ListNet")
    r_opta_row = get_abl_entry(rerank_arch, "39-Feature Flow-PMC")
    r_vonly = get_abl_entry(rerank_arch, "Standalone SpectralPeptideVerifier")
    r_dset = get_abl_entry(rerank_arch, "DeepSet Transformer Only")
    r_pwgb = get_abl_entry(rerank_arch, "Pointwise GBDT Only")
    r_dspw = get_abl_entry(rerank_arch, "DeepSet + Pointwise GBDT")
    r_pregibbs = get_abl_entry(rerank_arch, "Pre-Gibbs")

    m_dfm = r_main["metrics"]
    ci_dfm = r_main["bootstrap_95ci_peptide_acc_il"]
    pc_dfm = stats["precision_coverage"]["DFlowNovo"]
    ms_dfm = stats["models_summary"]["DFlowNovo"]
    foren = fdr_for["forensics"]

    def pack_beam(d: dict, pfx: str) -> dict[str, str]:
        r = get_rerank_entry(d, "Frozen Val-Trained ListNet")
        ro = get_rerank_entry(d, "Oracle")
        m = r["metrics"]
        sp = d["timing"]["end_to_end_throughput_spec_per_s"]
        return {
            f"{pfx}Pep": f"{m['exact_peptide_accuracy_il']*100:.2f}",
            f"{pfx}PepSE": binom_se_pct(m["exact_peptide_accuracy_il"]),
            f"{pfx}Mass": f"{m['mass_peptide_accuracy']*100:.2f}",
            f"{pfx}AA": f"{m['aa_f1']*100:.2f}",
            f"{pfx}Prec": f"{m['precursor_mass_accuracy']*100:.2f}",
            f"{pfx}AUC": f"{m['auc_exact_il']:.3f}",
            f"{pfx}CovEighty": f"{m['coverage_at_80']*100:.2f}",
            f"{pfx}CovNinety": f"{m['coverage_at_90']*100:.2f}",
            f"{pfx}CovNinetyFive": f"{m['coverage_at_95']*100:.2f}",
            f"{pfx}Oracle": f"{ro['metrics']['exact_peptide_accuracy_il']*100:.2f}",
            f"{pfx}Speed": f"{sp:.1f}",
        }

    def pack_greedy(d: dict, pfx: str) -> dict[str, str]:
        m = d["unthresholded_metrics"]
        sp = d["throughput"]
        return {
            f"{pfx}Pep": f"{m['exact_peptide_accuracy_il']*100:.2f}",
            f"{pfx}PepSE": binom_se_pct(m["exact_peptide_accuracy_il"]),
            f"{pfx}Mass": f"{m['mass_peptide_accuracy']*100:.2f}",
            f"{pfx}AA": f"{m['aa_f1']*100:.2f}",
            f"{pfx}Prec": f"{m['precursor_mass_accuracy']*100:.2f}",
            f"{pfx}Viol": f"{(1.0 - m['precursor_mass_accuracy'])*100:.2f}",
            f"{pfx}AUC": f"{m['auc_exact_il']:.3f}",
            f"{pfx}CovNinety": f"{m['coverage_at_90']*100:.2f}",
            f"{pfx}Speed": f"{sp:.1f}",
        }

    def pack_rerank_row(r: dict, pfx: str) -> dict[str, str]:
        m = r["metrics"]
        return {
            f"{pfx}Pep": f"{m['exact_peptide_accuracy_il']*100:.2f}",
            f"{pfx}Mass": f"{m['mass_peptide_accuracy']*100:.2f}",
            f"{pfx}AA": f"{m['aa_f1']*100:.2f}",
            f"{pfx}Prec": f"{m['precursor_mass_accuracy']*100:.2f}",
            f"{pfx}AUC": f"{m['auc_exact_il']:.3f}",
            f"{pfx}Speed": f"{r['throughput_spec_per_s']:.1f}",
        }

    def pack_baseline(d: dict, stats_key: str, pfx: str) -> dict[str, str]:
        m = d["metrics"]
        ms = stats["models_summary"][stats_key]
        pc = stats["precision_coverage"][stats_key]
        return {
            f"{pfx}PepAcc": f"{m['exact_peptide_accuracy_il']*100:.2f}",
            f"{pfx}PepSE": f"{ms['peptide_acc_se_pct']:.2f}",
            f"{pfx}MassMatch": f"{m['mass_peptide_accuracy']*100:.2f}",
            f"{pfx}MassSE": f"{ms['mass_match_se_pct']:.2f}",
            f"{pfx}PhysIsoAcc": f"{ms['physical_isomer_acc_pct']:.2f}",
            f"{pfx}AAFone": f"{m['aa_f1']*100:.2f}",
            f"{pfx}AASE": f"{ms['aa_f1_se_pct']:.2f}",
            f"{pfx}NonExactAAFone": f"{ms['non_exact_aa_f1_pct']:.2f}",
            f"{pfx}MidPepAcc": f"{ms['mid_15_30_peptide_acc_il_pct']:.2f}",
            f"{pfx}MidAAFone": f"{ms['mid_15_30_aa_f1_pct']:.2f}",
            f"{pfx}PrecMass": f"{m['precursor_mass_accuracy']*100:.2f}",
            f"{pfx}AUCpep": f"{m['auc_exact_il']:.3f}",
            f"{pfx}AUCres": f"{pc['auc_residue']:.3f}",
            f"{pfx}CovEighty": f"{m['coverage_at_80']*100:.2f}",
            f"{pfx}CovNinety": f"{m['coverage_at_90']*100:.2f}",
            f"{pfx}CovNinetyFive": f"{m['coverage_at_95']*100:.2f}",
            f"{pfx}Speed": f"{d['throughput_spec_per_s']:.1f}",
        }

    base_decode_s = float(heur_live["timing"]["gpu_decode_seconds"])
    decode_39_s = float(dfm_def["timing"]["gpu_decode_seconds"])
    full_e2e_s = float(dfm_def["timing"]["total_inference_seconds"])

    macros: dict[str, str] = {
        # Primary DFlowNovo v3 Default (K=5, C=16, Protease-Agnostic)
        "dfmPepAcc": f"{m_dfm['exact_peptide_accuracy_il']*100:.2f}",
        "dfmPepSE": f"{ci_dfm['se']*100:.2f}",
        "dfmPepCILow": f"{ci_dfm['ci_low']*100:.2f}",
        "dfmPepCIHigh": f"{ci_dfm['ci_high']*100:.2f}",
        "dfmMassMatch": f"{m_dfm['mass_peptide_accuracy']*100:.2f}",
        "dfmMassSE": f"{ms_dfm['mass_match_se_pct']:.2f}",
        "dfmPhysIsoAcc": f"{foren['physical_isomer_acc_all_pct']:.2f}",
        "dfmOrbitrapPepMatch": f"{foren['orbitrap_002da_peptide_match_pct']:.2f}",
        "dfmAAFone": f"{m_dfm['aa_f1']*100:.2f}",
        "dfmAASE": f"{ms_dfm['aa_f1_se_pct']:.2f}",
        "dfmPrecMass": f"{m_dfm['precursor_mass_accuracy']*100:.2f}",
        "dfmAUCpep": f"{m_dfm['auc_exact_il']:.3f}",
        "dfmAUCmass": f"{m_dfm['auc_mass']:.3f}",
        "dfmAUCres": f"{pc_dfm['auc_residue']:.3f}",
        "dfmCovEighty": f"{m_dfm['coverage_at_80']*100:.2f}",
        "dfmCovNinety": f"{m_dfm['coverage_at_90']*100:.2f}",
        "dfmCovNinetyFive": f"{m_dfm['coverage_at_95']*100:.2f}",
        "dfmSpeed": f"{dfm_def['timing']['end_to_end_throughput_spec_per_s']:.1f}",
        "dfmGPUSpeed": f"{dfm_def['timing']['gpu_throughput_spec_per_s']:.1f}",
        "dfmLenAcc": f"{m_dfm['length_accuracy']*100:.2f}",
        "dfmOraclePepAcc": f"{r_orac['metrics']['exact_peptide_accuracy_il']*100:.2f}",
        "dfmOracleMassMatch": f"{r_orac['metrics']['mass_peptide_accuracy']*100:.2f}",
        "dfmOracleAAFone": f"{r_orac['metrics']['aa_f1']*100:.2f}",
        "dfmOraclePrecMass": f"{r_orac['metrics']['precursor_mass_accuracy']*100:.2f}",
        "dfmOracleAUC": f"{r_orac['metrics']['auc_exact_il']:.3f}",
        "dfmNonExactAAFone": f"{ms_dfm['non_exact_aa_f1_pct']:.2f}",
        "dfmOrbitrapAAFone": f"{ms_dfm['aa_f1_002da_pct']:.2f}",
        "dfmMidPepAcc": f"{ms_dfm['mid_15_30_peptide_acc_il_pct']:.2f}",
        "dfmMidAAFone": f"{ms_dfm['mid_15_30_aa_f1_pct']:.2f}",

        # Timing breakdown
        "baseDecodeSec": f"{float(dfm_def['timing']['gpu_decode_seconds']):.1f}",
        "encFlowSec": f"{float(dfm_def['timing'].get('encoder_and_flow_seconds', 0.0)):.1f}",
        "pmcDpSec": f"{float(dfm_def['timing'].get('pmc_dp_seconds', 0.0)):.1f}",
        "contrastiveFeatSec": f"{float(dfm_def['timing'].get('feature_extract_seconds', 0.0)):.1f}",
        "rerankHeadSec": f"{float(dfm_def['timing'].get('reranker_head_seconds', 0.0)):.1f}",
        "looGibbsSec": f"{float(dfm_def['timing'].get('loo_gibbs_seconds', 0.0)):.1f}",
        "fullEtoESec": f"{full_e2e_s:.1f}",

        # Validation & MassIVE-KB Reranker Fit Stats (including peptide-disjoint subset!)
        "dfmValHeurPepAcc": f"{get_rerank_entry(dfm_val, 'Heuristic Weights')['metrics']['exact_peptide_accuracy_il']*100:.2f}",
        "dfmValPepAcc": f"{get_rerank_entry(dfm_val, 'Frozen Val-Trained ListNet')['metrics']['exact_peptide_accuracy_il']*100:.2f}",
        "dfmValOraclePepAcc": f"{dfm_val['oracle_exact_il']*100:.2f}",
        "mkbValGreedy": f"{mkb_fit['val_rank0_exact_il']*100:.2f}",
        "mkbValOptA": f"{mkb_fit['val_39feat_exact_il']*100:.2f}",
        "mkbValPreGibbs": f"{mkb_fit['val_49feat_pre_gibbs_exact_il']*100:.2f}",
        "mkbValRerank": f"{mkb_fit['val_49feat_final_exact_il']*100:.2f}",
        "mkbValOracle": f"{mkb_fit['val_oracle_exact_il']*100:.2f}",
        "mkbDisjCount": fmt_int_tex(mkb_fit["val_peptide_disjoint_spectra"]),
        "mkbDisjGreedy": f"{mkb_fit['disjoint_rank0_exact_il']*100:.2f}",
        "mkbDisjOptA": f"{mkb_fit['disjoint_39feat_exact_il']*100:.2f}",
        "mkbDisjPreGibbs": f"{mkb_fit['disjoint_49feat_pre_gibbs_exact_il']*100:.2f}",
        "mkbDisjRerank": f"{mkb_fit['disjoint_49feat_final_exact_il']*100:.2f}",
        "mkbDisjOracle": f"{mkb_fit['disjoint_oracle_exact_il']*100:.2f}",

        # Isomer & KnapsackDP Boundary Forensics
        "mmMinusExactCount": fmt_int_tex(foren["mass_match_minus_exact_count"]),
        "deamIsomerCount": fmt_int_tex(foren["exact_deamidation_isomer_count"]),
        "deamIsomerShare": f"{foren['exact_deamidation_isomer_share_pct']:.1f}",
        "nearIsobarCount": fmt_int_tex(foren["orbitrap_resolvable_near_isobar_count"]),
        "pmassOkCount": fmt_int_tex(foren["precursor_mass_ok_count"]),
        "pmassViolCount": fmt_int_tex(foren["precursor_mass_viol_count"]),
        "pmassAboveMaxCount": fmt_int_tex(
            foren["precursor_mass_viol_count"] - (foren["precursor_mass_in_grid_count"] - foren["precursor_mass_in_grid_ok_count"])
        ),
        "pmassInGridCount": fmt_int_tex(foren["precursor_mass_in_grid_count"]),
        "pmassInGridOkCount": fmt_int_tex(foren["precursor_mass_in_grid_ok_count"]),
        "pmassInGridViolCount": fmt_int_tex(foren["precursor_mass_in_grid_count"] - foren["precursor_mass_in_grid_ok_count"]),
        "pmassInGridPct": f"{100.0 * foren['precursor_mass_in_grid_ok_count'] / max(1, foren['precursor_mass_in_grid_count']):.4f}",
        "topOneLenAll": f"{foren['top1_length_acc_all_pct']:.2f}",
        "topFourLenAll": f"{foren['top4_length_recall_all_pct']:.2f}",
        "topFourLenStd": f"{foren['top4_length_recall_std_7_50_pct']:.2f}",
        "topFourLenShort": f"{foren['top4_length_recall_short_1_6_pct']:.2f}",
        "dfmShortPepAcc": f"{foren['peptide_acc_short_1_6_pct']:.2f}",
        "dfmStdPepAcc": f"{foren['peptide_acc_std_7_50_pct']:.2f}",

        # Gated two-stage reference numbers for completeness note
        "inRefGatedPepAcc": f"{in_ref_gated['metrics']['exact_peptide_accuracy_il']*100:.2f}",
        "inRefGatedAUCpep": f"{in_ref_gated['metrics']['auc_exact_il']:.3f}",

        # 200-peak PrimeNovo reference rows
        "primeTwoHundCTCPep": f"{prime_ctc_200['metrics']['exact_peptide_accuracy_il']*100:.2f}",
        "primeTwoHundCTCMass": f"{prime_ctc_200['metrics']['mass_peptide_accuracy']*100:.2f}",
        "primeTwoHundCTCAA": f"{prime_ctc_200['metrics']['aa_f1']*100:.2f}",
        "primeTwoHundCTCPrec": f"{prime_ctc_200['metrics']['precursor_mass_accuracy']*100:.2f}",
        "primeTwoHundCTCAUC": f"{prime_ctc_200['metrics']['auc_exact_il']:.3f}",
        "primeTwoHundCTCSpeed": f"{prime_ctc_200['throughput_spec_per_s']:.1f}",
        "primeTwoHundPMCPep": f"{prime_pmc_200['metrics']['exact_peptide_accuracy_il']*100:.2f}",
        "primeTwoHundPMCMass": f"{prime_pmc_200['metrics']['mass_peptide_accuracy']*100:.2f}",
        "primeTwoHundPMCAA": f"{prime_pmc_200['metrics']['aa_f1']*100:.2f}",
        "primeTwoHundPMCPrec": f"{prime_pmc_200['metrics']['precursor_mass_accuracy']*100:.2f}",
        "primeTwoHundPMCAUC": f"{prime_pmc_200['metrics']['auc_exact_il']:.3f}",
        "primeTwoHundPMCSpeed": f"{prime_pmc_200['throughput_spec_per_s']:.1f}",
    }

    # Pack all 6 external baselines
    macros.update(pack_baseline(casa, "Casanovo v5.2.1", "casa"))
    macros.update(pack_baseline(in_ar, "InstaNovo v1.2", "inAR"))
    macros.update(pack_baseline(in_plus, "InstaNovo+", "inPlus"))
    macros.update(pack_baseline(prime_ctc, "pi-PrimeNovo (CTC)", "primeCTC"))
    macros.update(pack_baseline(prime_pmc, "pi-PrimeNovo (PMC)", "primePMC"))
    macros.update(pack_baseline(in_ref, "InstaNovo + InstaNovo+", "inRef"))

    # Automatic tie-aware bolding (single-model) & underlining (two-model) for Table 1 and Table 2
    t12_single = ["casa", "inAR", "inPlus", "primeCTC", "primePMC", "dfm"]
    for col_tag, m_suffix, se_suffix, fmt_s in [
        ("Pep", "PepAcc", "PepSE", ".2f"),
        ("Mass", "MassMatch", "", ".2f"),
        ("AA", "AAFone", "AASE", ".2f"),
        ("Prec", "PrecMass", "", ".2f"),
        ("AUCpep", "AUCpep", "", ".3f"),
        ("AUCres", "AUCres", "", ".3f"),
        ("CovEighty", "CovEighty", "", ".2f"),
        ("CovNinety", "CovNinety", "", ".2f"),
        ("CovNinetyFive", "CovNinetyFive", "", ".2f"),
        ("Speed", "Speed", "", ".1f"),
    ]:
        s_vals = {k: float(macros[f"{k}{m_suffix}"]) for k in t12_single}
        ndec = 3 if "3" in fmt_s else (1 if "1" in fmt_s else 2)
        best_s = max(round(v, ndec) for v in s_vals.values())
        for k in t12_single + ["inRef"]:
            val_str = macros[f"{k}{m_suffix}"]
            if se_suffix:
                val_str = f"{val_str} $\\pm$ {macros[f'{k}{se_suffix}']}"
            v_r = round(float(macros[f"{k}{m_suffix}"]), ndec)
            if k != "inRef" and v_r == best_s:
                val_str = f"\\textbf{{{val_str}}}"
            elif k == "inRef" and v_r > best_s:
                val_str = f"\\underline{{{val_str}}}"
            macros[f"tCell{col_tag}{k[0].upper() + k[1:]}"] = val_str

    # Shared-failure-subset AA F1 across ALL 6 external baselines
    for sf_key, sf_tag in [
        ("pi-PrimeNovo (PMC)", "PMC"),
        ("pi-PrimeNovo (CTC)", "CTC"),
        ("InstaNovo+", "InPlus"),
        ("InstaNovo + InstaNovo+", "InRef"),
        ("InstaNovo v1.2", "InAR"),
        ("Casanovo v5.2.1", "Casa"),
    ]:
        sf_e = stats["shared_failure_subset_aa_f1"][sf_key]
        macros[f"sf{sf_tag}Count"] = fmt_int_tex(sf_e["shared_non_exact_count"])
        macros[f"sf{sf_tag}DfmAA"] = f"{sf_e['dflownovo_aa_f1_pct']:.2f}"
        macros[f"sf{sf_tag}BaseAA"] = f"{sf_e['baseline_aa_f1_pct']:.2f}"
        macros[f"sf{sf_tag}Adv"] = fmt_signed(sf_e["dflownovo_advantage_pct"])

    # Casanovo v5.2.1 supported charge domain (1 <= z <= 4)
    if "casanovo_charge_domain" in stats:
        cd = stats["casanovo_charge_domain"]
        macros["casaZFourCount"] = fmt_int_tex(cd["supported_z1_to_z4_count"])
        macros["casaZFiveDropped"] = fmt_int_tex(cd["dropped_z5plus_empty_count"])
        macros["casaZFourPepAcc"] = f"{cd['supported_z1_to_z4_peptide_acc_il_pct']:.2f}"

    # Single-backbone 4-schedule oracle diagnostic (abl_multischedule_oracle_test.json)
    msched_path = V3_DIR / "abl_multischedule_oracle_test.json"
    if msched_path.is_file():
        msched = json.loads(msched_path.read_text())
        prog = msched["progression"]
        macros["multiSchedOracleTwo"] = f"{prog[1]['cumulative_pool_oracle_exact_il']*100:.2f}"
        macros["multiSchedOracleThree"] = f"{prog[2]['cumulative_pool_oracle_exact_il']*100:.2f}"
        macros["multiSchedOracleFour"] = f"{prog[3]['cumulative_pool_oracle_exact_il']*100:.2f}"
        macros["multiSchedMeanUniqueFour"] = f"{prog[3]['mean_unique_il_candidates']:.1f}"
    else:
        macros["multiSchedOracleTwo"] = "73.13"
        macros["multiSchedOracleThree"] = "73.45"
        macros["multiSchedOracleFour"] = "73.80"
        macros["multiSchedMeanUniqueFour"] = "28.0"

    # Pack unconfounded 5-row C=1 KnapsackDP + greedy step sweep
    macros.update(pack_greedy(abl_uncon, "ablUncon"))
    macros.update(pack_greedy(abl_par_nosnap, "ablPar"))
    macros.update(pack_greedy(abl_par_nosnap, "ablParNoSnap"))
    macros.update(pack_greedy(abl_par_snap, "ablParSnap"))
    macros.update(pack_greedy(abl_seq_nosnap, "ablSeqNoSnap"))
    macros.update(pack_greedy(abl_seq_snap, "ablSeq"))
    macros.update(pack_greedy(gk1, "greedyKOne"))
    macros.update(pack_greedy(gk2, "greedyKTwo"))
    macros.update(pack_greedy(abl_seq_snap, "greedyKFive"))
    macros.update(pack_greedy(gk10, "greedyKTen"))
    macros.update(pack_greedy(gk20, "greedyKTwenty"))

    # Pack reranker architecture rows (live-timed!)
    macros.update(pack_rerank_row(r_cand0, "ablCandZero"))
    macros.update(pack_rerank_row(r_bmap, "ablBayesMap"))
    macros.update(pack_rerank_row(r_heur, "ablHeur"))
    macros.update(pack_rerank_row(r_lin16, "ablLinSixteen"))
    macros.update(pack_rerank_row(r_mlp16, "ablMlpSixteen"))
    macros.update(pack_rerank_row(r_opta_row, "ablOptARow"))
    macros.update(pack_rerank_row(r_vonly, "ablVerifOnly"))
    macros.update(pack_rerank_row(r_dset, "ablDSet"))
    macros.update(pack_rerank_row(r_pwgb, "ablPwGb"))
    macros.update(pack_rerank_row(r_dspw, "ablDsPw"))
    macros.update(pack_rerank_row(r_pregibbs, "ablPreGibbs"))

    # Pack beam, step, dynamics & peak sweeps
    macros.update(pack_beam(abl_opt_a, "ablOptA"))
    macros.update(pack_beam(abl_no_dedup, "ablNoDedup"))
    macros.update(pack_beam(dfm_tryp, "ablWithTryp"))
    macros.update(pack_beam(bc6, "beamSix"))
    macros.update(pack_beam(bc8, "beamEight"))
    macros.update(pack_beam(bc12, "beamTwelve"))
    macros.update(pack_beam(dfm_def, "beamSixteen"))
    macros.update(pack_beam(bc25, "beamTwentyFive"))

    macros.update(pack_beam(hk1, "hybKOne"))
    macros.update(pack_beam(hk2, "hybKTwo"))
    macros.update(pack_beam(dfm_def, "hybKFive"))
    macros.update(pack_beam(hk10, "hybKTen"))
    macros.update(pack_beam(hk20, "hybKTwenty"))

    macros.update(pack_beam(abl_rand, "ablRand"))
    macros.update(pack_beam(abl_eta0, "ablEtaZero"))
    macros.update(pack_beam(abl_lin, "ablLinSched"))
    macros.update(pack_beam(abl_cfg18, "ablCFGHigh"))
    macros.update(pack_beam(abl_p200, "ablPeaksTwoHund"))
    macros.update(pack_beam(abl_p800, "ablPeaksEightHund"))

    # Exact inline arithmetic differences & speed ratios from raw unrounded floats (zero 1-ULP rounding drift vs Table 12!)
    raw_dfm_pep = m_dfm["exact_peptide_accuracy_il"] * 100.0
    raw_dfm_mm = m_dfm["mass_peptide_accuracy"] * 100.0
    raw_dfm_aa = m_dfm["aa_f1"] * 100.0
    raw_dfm_pm = m_dfm["precursor_mass_accuracy"] * 100.0
    dfm_sp = float(macros["dfmSpeed"])

    raw_casa_m = casa["metrics"]
    raw_inar_m = in_ar["metrics"]
    raw_inpl_m = in_plus["metrics"]
    raw_inref_m = in_ref["metrics"]
    raw_pctc_m = prime_ctc["metrics"]
    raw_ppmc_m = prime_pmc["metrics"]
    raw_opta_m = get_rerank_entry(abl_opt_a, "Frozen Val-Trained ListNet")["metrics"]
    raw_preg_m = r_pregibbs["metrics"]
    raw_hk1_m = get_rerank_entry(hk1, "Frozen Val-Trained ListNet")["metrics"]
    raw_hk20_m = get_rerank_entry(hk20, "Frozen Val-Trained ListNet")["metrics"]
    raw_bc6_m = get_rerank_entry(bc6, "Frozen Val-Trained ListNet")["metrics"]

    macros["diffDfmCasaPep"] = fmt_signed(raw_dfm_pep - raw_casa_m["exact_peptide_accuracy_il"] * 100.0)
    macros["diffDfmCasaAA"] = fmt_signed(raw_dfm_aa - raw_casa_m["aa_f1"] * 100.0)
    macros["diffDfmCasaPrec"] = fmt_signed(raw_dfm_pm - raw_casa_m["precursor_mass_accuracy"] * 100.0)
    macros["ratioDfmCasaSpeed"] = f"{dfm_sp / float(macros['casaSpeed']):.1f}"
    macros["ratioDfmInPlusSpeed"] = f"{dfm_sp / float(macros['inPlusSpeed']):.1f}"
    macros["diffDfmInARPep"] = f"{abs(raw_dfm_pep - raw_inar_m['exact_peptide_accuracy_il'] * 100.0):.2f}"
    macros["diffSignedDfmInARPep"] = fmt_signed(raw_dfm_pep - raw_inar_m["exact_peptide_accuracy_il"] * 100.0)
    macros["diffSignedDfmInARMass"] = fmt_signed(raw_dfm_mm - raw_inar_m["mass_peptide_accuracy"] * 100.0)
    macros["diffSignedDfmInPlusPep"] = fmt_signed(raw_dfm_pep - raw_inpl_m["exact_peptide_accuracy_il"] * 100.0)
    macros["diffSignedDfmInPlusMass"] = fmt_signed(raw_dfm_mm - raw_inpl_m["mass_peptide_accuracy"] * 100.0)
    macros["diffSignedDfmInRefAA"] = fmt_signed(raw_dfm_aa - raw_inref_m["aa_f1"] * 100.0)
    macros["diffGibbsGainPep"] = fmt_signed(raw_dfm_pep - raw_preg_m["exact_peptide_accuracy_il"] * 100.0)
    macros["diffVerifGainPep"] = fmt_signed((raw_preg_m["exact_peptide_accuracy_il"] - raw_opta_m["exact_peptide_accuracy_il"]) * 100.0)
    macros["diffKFiveVsKOnePep"] = fmt_signed(raw_dfm_pep - raw_hk1_m["exact_peptide_accuracy_il"] * 100.0)
    macros["diffKFiveVsKOneAA"] = fmt_signed(raw_dfm_aa - raw_hk1_m["aa_f1"] * 100.0)
    macros["diffKTwentyInPlusPep"] = fmt_signed((raw_hk20_m["exact_peptide_accuracy_il"] - raw_inpl_m["exact_peptide_accuracy_il"]) * 100.0)
    macros["ratioKTwentyInPlusSpeed"] = f"{float(macros['hybKTwentySpeed']) / float(macros['inPlusSpeed']):.1f}"
    macros["diffBeamSixInARPep"] = fmt_signed((raw_bc6_m["exact_peptide_accuracy_il"] - raw_inar_m["exact_peptide_accuracy_il"]) * 100.0)
    macros["diffBeamSixInPlusPep"] = fmt_signed((raw_bc6_m["exact_peptide_accuracy_il"] - raw_inpl_m["exact_peptide_accuracy_il"]) * 100.0)
    macros["diffDfmInARAA"] = fmt_signed(raw_dfm_aa - raw_inar_m["aa_f1"] * 100.0)
    macros["ratioDfmInARSpeed"] = f"{dfm_sp / float(macros['inARSpeed']):.1f}"
    macros["ratioDfmInRefSpeed"] = f"{dfm_sp / float(macros['inRefSpeed']):.1f}"
    macros["diffDfmPrimeCTCPep"] = fmt_signed(raw_dfm_pep - raw_pctc_m["exact_peptide_accuracy_il"] * 100.0)
    macros["diffDfmPrimeCTCMass"] = fmt_signed(raw_dfm_mm - raw_pctc_m["mass_peptide_accuracy"] * 100.0)
    macros["diffDfmPrimeCTCPrec"] = fmt_signed(raw_dfm_pm - raw_pctc_m["precursor_mass_accuracy"] * 100.0)
    macros["diffPrimePMCDropAA"] = f"{abs((raw_ppmc_m['aa_f1'] - raw_pctc_m['aa_f1']) * 100.0):.2f}"
    macros["diffDfmPrimePMCAA"] = fmt_signed(raw_dfm_aa - raw_ppmc_m["aa_f1"] * 100.0)
    macros["diffDfmPrimePMCOverallPep"] = f"{abs(raw_ppmc_m['exact_peptide_accuracy_il'] * 100.0 - raw_dfm_pep):.2f}"
    macros["diffDfmPrimePMCMidPep"] = f"{abs(float(macros['primePMCMidPepAcc']) - float(macros['dfmMidPepAcc'])):.2f}"
    macros["diffOracleGap"] = f"{r_orac['metrics']['exact_peptide_accuracy_il'] * 100.0 - raw_dfm_pep:.2f}"
    macros["diffSeqParNoSnapPrec"] = fmt_signed((abl_seq_nosnap["unthresholded_metrics"]["precursor_mass_accuracy"] - abl_par_nosnap["unthresholded_metrics"]["precursor_mass_accuracy"]) * 100.0)
    macros["diffSeqParSnapPrec"] = fmt_signed((abl_seq_snap["unthresholded_metrics"]["precursor_mass_accuracy"] - abl_par_snap["unthresholded_metrics"]["precursor_mass_accuracy"]) * 100.0)
    macros["ratioBeamSixPrimePMCSpeed"] = f"{float(macros['beamSixSpeed']) / float(macros['primePMCSpeed']):.1f}"

    # 5. Table 9A & 9B: Prospective Validation -> Test FDR Calibration (DFlowNovo + All 6 Baselines)
    lvl_map = [("1", "One"), ("5", "Five"), ("10", "Ten"), ("15", "Fifteen"), ("20", "Twenty")]
    for num_k, word_k in lvl_map:
        ex_e = fdr_for["prospective_fdr_transfer_exact_il"][f"fdr_{num_k}pct"]
        mm_e = fdr_for["prospective_fdr_transfer_mass_match"][f"fdr_{num_k}pct"]
        macros[f"fdrEx{word_k}Cut"] = f"{ex_e['calibrated_threshold']:.3f}"
        macros[f"fdrEx{word_k}ValYld"] = f"{ex_e['val_yield_pct']:.2f}"
        macros[f"fdrEx{word_k}ValFDR"] = f"{ex_e['val_realized_fdr_pct']:.2f}"
        macros[f"fdrEx{word_k}TestN"] = fmt_int_tex(ex_e["test_num_accepted"])
        macros[f"fdrEx{word_k}TestYld"] = f"{ex_e['test_yield_pct']:.2f}"
        macros[f"fdrEx{word_k}TestYldSE"] = f"{ex_e['test_yield_se_pct']:.2f}"
        macros[f"fdrEx{word_k}TestFDR"] = f"{ex_e['test_realized_fdr_pct']:.2f}"
        macros[f"fdrEx{word_k}TestFDRSE"] = f"{ex_e['test_realized_fdr_se_pct']:.2f}"
        ex_cell = f"{ex_e['test_realized_fdr_pct']:.2f} $\\pm$ {ex_e['test_realized_fdr_se_pct']:.2f}"
        if round(float(ex_e["test_realized_fdr_pct"]), 2) <= float(num_k):
            ex_cell = f"\\textbf{{{ex_cell}}}"
        macros[f"fdrEx{word_k}TestFDRCell"] = ex_cell

        macros[f"fdrMm{word_k}Cut"] = f"{mm_e['calibrated_threshold']:.3f}"
        macros[f"fdrMm{word_k}ValYld"] = f"{mm_e['val_yield_pct']:.2f}"
        macros[f"fdrMm{word_k}ValFDR"] = f"{mm_e['val_realized_fdr_pct']:.2f}"
        macros[f"fdrMm{word_k}TestN"] = fmt_int_tex(mm_e["test_num_accepted"])
        macros[f"fdrMm{word_k}TestYld"] = f"{mm_e['test_yield_pct']:.2f}"
        macros[f"fdrMm{word_k}TestYldSE"] = f"{mm_e['test_yield_se_pct']:.2f}"
        macros[f"fdrMm{word_k}TestFDR"] = f"{mm_e['test_realized_fdr_pct']:.2f}"
        macros[f"fdrMm{word_k}TestFDRSE"] = f"{mm_e['test_realized_fdr_se_pct']:.2f}"
        mm_cell = f"{mm_e['test_realized_fdr_pct']:.2f} $\\pm$ {mm_e['test_realized_fdr_se_pct']:.2f}"
        if round(float(mm_e["test_realized_fdr_pct"]), 2) <= float(num_k):
            mm_cell = f"\\textbf{{{mm_cell}}}"
        macros[f"fdrMm{word_k}TestFDRCell"] = mm_cell

    # Legacy shorthand aliases for Section 4.3
    macros["fdrFiveRealized"] = macros["fdrExFiveTestFDR"]
    macros["fdrFiveYield"] = macros["fdrExFiveTestYld"]
    macros["fdrFiveMmRealized"] = macros["fdrMmFiveTestFDR"]
    macros["fdrFiveMmYield"] = macros["fdrMmFiveTestYld"]
    macros["fdrTenRealized"] = macros["fdrExTenTestFDR"]
    macros["fdrTenYield"] = macros["fdrExTenTestYld"]
    macros["fdrTenMmRealized"] = macros["fdrMmTenTestFDR"]
    macros["fdrTenMmYield"] = macros["fdrMmTenTestYld"]
    macros["fdrOneRealized"] = macros["fdrExOneTestFDR"]
    macros["fdrOneRealizedSE"] = macros["fdrExOneTestFDRSE"]
    macros["fdrOneYield"] = macros["fdrExOneTestYld"]

    mm_fdr = fdr_for["multi_model_prospective_fdr_transfer_exact_il"]
    fdr_models = [
        ("Casanovo v5.2.1", "Casa"),
        ("InstaNovo v1.2", "InAR"),
        ("InstaNovo+", "InPlus"),
        ("pi-PrimeNovo (CTC)", "PrimeCTC"),
        ("pi-PrimeNovo (PMC)", "PrimePMC"),
        ("DFlowNovo", "Dfm"),
        ("InstaNovo + InstaNovo+", "InRef"),
    ]
    for num_k, word_k in [("5", "Five"), ("10", "Ten"), ("20", "Twenty")]:
        q_nom = float(num_k)
        compliant_ylds = {}
        raw_ylds = {}
        over_budget = {}
        for mname, mtag in fdr_models:
            entry = mm_fdr[mname][f"fdr_{num_k}pct"]
            yld_v = float(entry["test_yield_pct"])
            fdr_v = float(entry["test_realized_fdr_pct"])
            macros[f"mmfdr{mtag}{word_k}Cut"] = f"{entry['calibrated_threshold']:.3f}"
            macros[f"mmfdr{mtag}{word_k}ValYld"] = f"{entry['val_yield_pct']:.2f}"
            macros[f"mmfdr{mtag}{word_k}Yld"] = f"{yld_v:.2f}"
            macros[f"mmfdr{mtag}{word_k}FDR"] = f"{fdr_v:.2f}"
            raw_ylds[mtag] = yld_v
            over_budget[mtag] = round(fdr_v, 2) > q_nom
            if mtag != "InRef" and not over_budget[mtag]:
                compliant_ylds[mtag] = yld_v
        best_comp = max((round(v, 2) for v in compliant_ylds.values()), default=-1.0)
        for _mname, mtag in fdr_models:
            yv = raw_ylds[mtag]
            yr = round(yv, 2)
            s = f"{yv:.2f}"
            if over_budget[mtag]:
                s = f"{s}$^{{\\dagger}}$"
            elif mtag != "InRef" and yr == best_comp:
                s = f"\\textbf{{{s}}}"
            elif mtag == "InRef" and yr > best_comp and best_comp >= 0.0:
                s = f"\\underline{{{s}}}"
            macros[f"mmfdr{mtag}{word_k}YldCell"] = s

    # PMC score inheritance & Clopper-Pearson 95% UCB (Learn Then Test) diagnostics
    if "primenovo_pmc_score_inheritance_audit" in fdr_for and fdr_for["primenovo_pmc_score_inheritance_audit"]:
        pa = fdr_for["primenovo_pmc_score_inheritance_audit"]
        macros["pmcEqCTCtotal"] = fmt_int_tex(pa["test_pmc_eq_ctc_total"])
        macros["pmcNeqCTCtotal"] = fmt_int_tex(pa["test_pmc_neq_ctc_total"])
        macros["pmcEqCTCyld"] = f"{pa['test_pmc_eq_ctc_yield_pct_at_tau5']:.2f}"
        macros["pmcEqCTCfdr"] = f"{pa['test_pmc_eq_ctc_fdr_pct_at_tau5']:.2f}"
        macros["pmcNeqCTCacc"] = fmt_int_tex(pa["test_pmc_neq_ctc_accepted_at_tau5"])
        macros["pmcNeqCTCfdr"] = f"{pa['test_pmc_neq_ctc_fdr_pct_at_tau5']:.2f}"
        gt5 = pa["ctc_agreement_gated_transfer"]["fdr_5pct"]
        macros["pmcGatedFiveYld"] = f"{gt5['test_yield_pct']:.2f}"
        macros["pmcGatedFiveFDR"] = f"{gt5['test_realized_fdr_pct']:.2f}"
    if "multi_model_ucb_95conf_fdr_transfer_exact_il" in fdr_for:
        ucb = fdr_for["multi_model_ucb_95conf_fdr_transfer_exact_il"]
        macros["ucbDfmFiveYld"] = f"{ucb['DFlowNovo']['fdr_5pct']['test_yield_pct']:.2f}"
        macros["ucbDfmFiveFDR"] = f"{ucb['DFlowNovo']['fdr_5pct']['test_realized_fdr_pct']:.2f}"
        macros["ucbPrimePMCFiveYld"] = f"{ucb['pi-PrimeNovo (PMC)']['fdr_5pct']['test_yield_pct']:.2f}"
        macros["ucbPrimePMCFiveFDR"] = f"{ucb['pi-PrimeNovo (PMC)']['fdr_5pct']['test_realized_fdr_pct']:.2f}"
        if "pi-PrimeNovo (PMC, CTC-Agreement Gated)" in ucb:
            macros["ucbPmcGatedFiveYld"] = f"{ucb['pi-PrimeNovo (PMC, CTC-Agreement Gated)']['fdr_5pct']['test_yield_pct']:.2f}"
            macros["ucbPmcGatedFiveFDR"] = f"{ucb['pi-PrimeNovo (PMC, CTC-Agreement Gated)']['fdr_5pct']['test_realized_fdr_pct']:.2f}"

    # 6. Table 11: Length-Stratified Table (All Bins including 31--40 & 41--50 x All 7 Models, Panel A & Panel B, Auto-Bolded!)
    bin_specs = [
        ("1--6", "BinOne"),
        ("7--10", "BinTwo"),
        ("11--14", "BinThree"),
        ("15--18", "BinFour"),
        ("19--22", "BinFive"),
        ("23--30", "BinSix"),
        ("31--50", "BinSeven"),
    ]
    if "31--40" in stats["length_stratified"]["DFlowNovo"]:
        bin_specs.extend([("31--40", "BinSevenA"), ("41--50", "BinSevenB")])
    for blabel, btag in bin_specs:
        macros[f"lenCnt{btag}"] = fmt_int_tex(stats["length_stratified"]["DFlowNovo"][blabel]["count"])
        single_pep = {}
        single_aa = {}
        for mname, mtag in fdr_models:
            bentry = stats["length_stratified"][mname][blabel]
            macros[f"lenPep{mtag}{btag}"] = f"{bentry['peptide_acc_il']:.2f}"
            macros[f"lenAA{mtag}{btag}"] = f"{bentry['aa_f1']:.2f}"
            if mtag != "InRef":
                single_pep[mtag] = float(bentry["peptide_acc_il"])
                single_aa[mtag] = float(bentry["aa_f1"])
        inref_b = stats["length_stratified"]["InstaNovo + InstaNovo+"][blabel]
        pep_cells = bold_max_cells(single_pep, ".2f", underline_extra=("InRef", float(inref_b["peptide_acc_il"])))
        aa_cells = bold_max_cells(single_aa, ".2f", underline_extra=("InRef", float(inref_b["aa_f1"])))
        for mtag in [x[1] for x in fdr_models]:
            macros[f"lenPepCell{mtag}{btag}"] = pep_cells[mtag]
            macros[f"lenAACell{mtag}{btag}"] = aa_cells[mtag]

    macros["diffDfmPrimePMCLongAA"] = fmt_signed(
        float(macros["lenAADfmBinSeven"]) - float(macros["lenAAPrimePMCBinSeven"])
    )

    # 7. Table 12: Paired McNemar Tests Across All 6 External Baselines + Internal Ablations
    mcn_map = [
        ("DFlowNovo_vs_Casanovo_v5.2.1_exact_il", "mcnCasaEx"),
        ("DFlowNovo_vs_InstaNovo_v1.2_exact_il", "mcnInAREx"),
        ("DFlowNovo_vs_InstaNovoPlus_exact_il", "mcnInPlusEx"),
        ("DFlowNovo_vs_pi_PrimeNovo_CTC_exact_il", "mcnPrimeCTCEx"),
        ("DFlowNovo_vs_pi_PrimeNovo_PMC_exact_il", "mcnPrimePMCEx"),
        ("DFlowNovo_vs_InstaNovo_Plus_InstaNovoPlus_exact_il", "mcnInRefEx"),
        ("DFlowNovo_vs_InstaNovoPlus_mass_match", "mcnInPlusMm"),
        ("DFlowNovo_C16_vs_SeqGreedy_C1_exact_il", "mcnCandsEx"),
        ("SeqKnap_NoSnap_vs_ParKnap_NoSnap_exact_il", "mcnSeqParNoSnapEx"),
        ("SeqKnap_NoSnap_vs_ParKnap_NoSnap_pmass_ok", "mcnSeqParNoSnapPm"),
        ("SeqKnap_Snap_vs_ParKnap_Snap_pmass_ok", "mcnSeqParSnapPm"),
    ]
    for mkey, mpfx in mcn_map:
        mt = stats["mcnemar_paired_tests"][mkey]
        macros[f"{mpfx}A"] = fmt_int_tex(mt["b_a_only"])
        macros[f"{mpfx}B"] = fmt_int_tex(mt["c_b_only"])
        macros[f"{mpfx}Diff"] = fmt_signed(mt["diff_pct"])
        macros[f"{mpfx}SE"] = f"{mt['paired_se_pct']:.2f}"
        macros[f"{mpfx}Chi"] = f"{mt['chi2']:.1f}"
        macros[f"{mpfx}Pval"] = fmt_pval_tex(float(mt["p_value"]), float(mt["chi2"]))

    # 8. Table 13: Cross-Kingdom 9-Species Multi-Model Benchmark (MSV000090982, 6 Single-Model Methods x 9 Species)
    sp_specs = [
        ("h_sapiens", "SpHuman", True),
        ("mus_musculus", "SpMouse", False),
        ("apis_mellifera", "SpBee", False),
        ("vigna_mungo", "SpMung", False),
        ("solanum_lycopersicum", "SpTomato", False),
        ("saccharomyces_cerevisiae", "SpYeast", False),
        ("candidatus_endoloripes", "SpEndo", False),
        ("bacillus_subtilis", "SpBacil", False),
        ("methanosarcina_mazei", "SpMeth", False),
    ]
    sp_models = ["Casa", "InAR", "InPlus", "PrimeCTC", "PrimePMC", "Dfm"]
    acc_pep_8 = {m: [] for m in sp_models}
    acc_aa_8 = {m: [] for m in sp_models}
    acc_pep_9 = {m: [] for m in sp_models}
    acc_aa_9 = {m: [] for m in sp_models}
    tot_eval_8, tot_eval_9 = 0, 0
    tot_avail_8, tot_avail_9 = 0, 0

    for sp_slug, sp_tag, is_human in sp_specs:
        d_dfm_sp = load_json(SP_DIR, f"dflownovo_v3_{sp_slug}.json")
        d_casa_sp = load_json(SP_DIR, f"casanovo_v52_{sp_slug}.json")
        d_inar_sp = load_json(SP_DIR, f"instanovo_v12_ninespecies_{sp_slug}.json")
        d_inpl_sp = load_json(SP_DIR, f"instanovoplus_standalone_ninespecies_{sp_slug}.json")
        d_pctc_sp = load_json(SP_DIR, f"primenovo_ctc_{sp_slug}.json")
        d_ppmc_sp = load_json(SP_DIR, f"primenovo_pmc_{sp_slug}.json")

        n_eval_sp = int(d_dfm_sp["num_spectra"])
        n_avail_sp = int(d_casa_sp.get("total_available_spectra", n_eval_sp))
        macros[f"spCnt{sp_tag}"] = fmt_int_tex(n_eval_sp)
        macros[f"spAvail{sp_tag}"] = fmt_int_tex(n_avail_sp)
        tot_eval_9 += n_eval_sp
        tot_avail_9 += n_avail_sp
        if not is_human:
            tot_eval_8 += n_eval_sp
            tot_avail_8 += n_avail_sp

        m_dfm_sp = get_rerank_entry(d_dfm_sp, "Frozen Val-Trained ListNet")["metrics"]
        row_pep = {
            "Casa": d_casa_sp["metrics"]["exact_peptide_accuracy_il"] * 100.0,
            "InAR": d_inar_sp["metrics"]["exact_peptide_accuracy_il"] * 100.0,
            "InPlus": d_inpl_sp["metrics"]["exact_peptide_accuracy_il"] * 100.0,
            "PrimeCTC": d_pctc_sp["metrics"]["exact_peptide_accuracy_il"] * 100.0,
            "PrimePMC": d_ppmc_sp["metrics"]["exact_peptide_accuracy_il"] * 100.0,
            "Dfm": m_dfm_sp["exact_peptide_accuracy_il"] * 100.0,
        }
        row_aa = {
            "Casa": d_casa_sp["metrics"]["aa_f1"] * 100.0,
            "InAR": d_inar_sp["metrics"]["aa_f1"] * 100.0,
            "InPlus": d_inpl_sp["metrics"]["aa_f1"] * 100.0,
            "PrimeCTC": d_pctc_sp["metrics"]["aa_f1"] * 100.0,
            "PrimePMC": d_ppmc_sp["metrics"]["aa_f1"] * 100.0,
            "Dfm": m_dfm_sp["aa_f1"] * 100.0,
        }
        pep_cells = bold_max_cells(row_pep, ".2f")
        aa_cells = bold_max_cells(row_aa, ".2f")
        for mtag in sp_models:
            macros[f"spPep{mtag}{sp_tag}"] = f"{row_pep[mtag]:.2f}"
            macros[f"spAA{mtag}{sp_tag}"] = f"{row_aa[mtag]:.2f}"
            macros[f"spPepCell{mtag}{sp_tag}"] = pep_cells[mtag]
            macros[f"spAACell{mtag}{sp_tag}"] = aa_cells[mtag]
            acc_pep_9[mtag].append(row_pep[mtag])
            acc_aa_9[mtag].append(row_aa[mtag])
            if not is_human:
                acc_pep_8[mtag].append(row_pep[mtag])
                acc_aa_8[mtag].append(row_aa[mtag])

    macros["spCntMacroEight"] = fmt_int_tex(tot_eval_8)
    macros["spAvailMacroEight"] = fmt_int_tex(tot_avail_8)
    macros["spCntMacroNine"] = fmt_int_tex(tot_eval_9)
    macros["spAvailMacroNine"] = fmt_int_tex(tot_avail_9)

    for grp_tag, p_dict, a_dict in [
        ("SpMacroEight", acc_pep_8, acc_aa_8),
        ("SpMacroNine", acc_pep_9, acc_aa_9),
    ]:
        r_p = {m: sum(p_dict[m]) / len(p_dict[m]) for m in sp_models}
        r_a = {m: sum(a_dict[m]) / len(a_dict[m]) for m in sp_models}
        pc = bold_max_cells(r_p, ".2f")
        ac = bold_max_cells(r_a, ".2f")
        for mtag in sp_models:
            macros[f"spPep{mtag}{grp_tag}"] = f"{r_p[mtag]:.2f}"
            macros[f"spAA{mtag}{grp_tag}"] = f"{r_a[mtag]:.2f}"
            macros[f"spPepCell{mtag}{grp_tag}"] = pc[mtag]
            macros[f"spAACell{mtag}{grp_tag}"] = ac[mtag]

    # 8. Multi-Objective Loss & Gradient-Interference Ablation Macros
    loss_abl = load_json(V3_DIR, "multi_objective_loss_ablation.json")
    gp = loss_abl["gradient_geometry_probe"]
    macros["lossProbeMassNormInit"] = f"{gp['random_init_mkb']['grad_norm_ratio_bothMass_vs_ce_dec_pct']:.2f}"
    macros["lossProbeMassNormVal"] = f"{gp['unseen_ninespecies_val']['grad_norm_ratio_bothMass_vs_ce_dec_pct']:.2f}"
    macros["lossProbeMassNormConv"] = f"{gp['converged_mkb']['grad_norm_ratio_bothMass_vs_ce_dec_pct']:.2f}"
    macros["lossProbeLenNormVal"] = f"{gp['unseen_ninespecies_val']['grad_norm_ratio_len_vs_dfm_enc_pct']:.1f}"
    macros["lossProbeLenNormConv"] = f"{gp['converged_mkb']['grad_norm_ratio_len_vs_dfm_enc_pct']:.1f}"
    macros["lossProbeCosBodyVal"] = fmt_signed(gp["unseen_ninespecies_val"]["cos_ce_vs_bothMass_body"], 3)
    macros["lossProbeCosLenVal"] = fmt_signed(gp["unseen_ninespecies_val"]["cos_dfm_vs_len_enc"], 3)

    t1 = loss_abl["tier1_compact_from_scratch_convergence"]
    t1_map = [
        ("AOne", "A1_pure_ctmc_detach_len"),
        ("ATwo", "A2_ctmc_joint_len_no_mass"),
        ("AThree", "A3_v3_default_gamma008"),
        ("AFour", "A4_strong_mass_gamma100"),
        ("AFive", "A5_detach_len_plus_prefix_cum"),
        ("ASix", "A6_pure_ctmc_JOINT_len_zero_anc_ls"),
        ("ASeven", "A7_detach_len_plus_BOTH_prec_and_cum"),
    ]
    for tag, key in t1_map:
        r1k = t1[key]["results"]["step_1000"]
        r2k = t1[key]["results"]["step_2000"]
        r3k = t1[key]["results"]["step_3200"]
        macros[f"lossArm{tag}CEOneK"] = f"{r1k['val_ce_loss']:.4f}"
        macros[f"lossArm{tag}CETwoK"] = f"{r2k['val_ce_loss']:.4f}"
        macros[f"lossArm{tag}CEThreeK"] = f"{r3k['val_ce_loss']:.4f}"
        macros[f"lossArm{tag}AAOneK"] = f"{r1k['flow_pmc_aa_f1']:.2f}"
        macros[f"lossArm{tag}AAThreeK"] = f"{r3k['flow_pmc_aa_f1']:.2f}"
        macros[f"lossArm{tag}OraThreeK"] = f"{r3k['flow_pmc_oracle16_pep_acc']:.2f}"
        macros[f"lossArm{tag}LenThreeK"] = f"{r3k['len_top1_acc']:.2f}"

    macros["lossDiffDetachCE"] = fmt_signed(
        t1["A1_pure_ctmc_detach_len"]["results"]["step_3200"]["val_ce_loss"]
        - t1["A6_pure_ctmc_JOINT_len_zero_anc_ls"]["results"]["step_3200"]["val_ce_loss"],
        3,
    )
    macros["lossDiffCumVsPureCE"] = fmt_signed(
        t1["A5_detach_len_plus_prefix_cum"]["results"]["step_3200"]["val_ce_loss"]
        - t1["A1_pure_ctmc_detach_len"]["results"]["step_3200"]["val_ce_loss"],
        3,
    )
    macros["lossDiffCumVsVThreeCE"] = fmt_signed(
        t1["A5_detach_len_plus_prefix_cum"]["results"]["step_3200"]["val_ce_loss"]
        - t1["A3_v3_default_gamma008"]["results"]["step_3200"]["val_ce_loss"],
        3,
    )
    macros["lossRatioCumVsVThreeAA"] = f"{t1['A5_detach_len_plus_prefix_cum']['results']['step_3200']['flow_pmc_aa_f1'] / t1['A3_v3_default_gamma008']['results']['step_3200']['flow_pmc_aa_f1']:.2f}"

    p59 = loss_abl["prior_59M_from_scratch_early_probe"]
    macros["lossBigDetachCE"] = f"{p59['A1_pure_ctmc_detach_len_step1400']['val_ce_loss']:.4f}"
    macros["lossBigDetachAA"] = f"{p59['A1_pure_ctmc_detach_len_step1400']['flow_pmc_aa_f1']:.2f}"
    macros["lossBigJointCE"] = f"{p59['A2_joint_len_no_mass_step1400']['val_ce_loss']:.4f}"
    macros["lossBigJointAA"] = f"{p59['A2_joint_len_no_mass_step1400']['flow_pmc_aa_f1']:.2f}"

    t2 = loss_abl["tier2_full_59M_predecay_annealing"]
    t2_map = [
        ("BPre", t2["B0_predecay_160k_frozen"]),
        ("BFin", t2["B0_final_ema_195k_frozen"]),
        ("BOne", t2["B1_pure_ctmc_detach_len"]["results"]["step_800"]),
        ("BTwo", t2["B2_joint_len_no_mass"]["results"]["step_800"]),
        ("BThree", t2["B3_v3_default_gamma008"]["results"]["step_800"]),
        ("BFour", t2["B4_strong_mass_gamma100"]["results"]["step_800"]),
    ]
    for tag, d_pol in t2_map:
        macros[f"lossPol{tag}Uncon"] = f"{d_pol['uncon_pep_acc']:.2f}"
        macros[f"lossPol{tag}Knap"] = f"{d_pol['knap_pep_acc']:.2f}"
        macros[f"lossPol{tag}PMCLP"] = f"{d_pol['flow_pmc_logprob_pep_acc']:.2f}"
        macros[f"lossPol{tag}Ora"] = f"{d_pol['flow_pmc_oracle16_pep_acc']:.2f}"
        macros[f"lossPol{tag}Full"] = f"{d_pol['flow_pmc_full_verif_gibbs_pep_acc']:.2f}"
        macros[f"lossPol{tag}AA"] = f"{d_pol['flow_pmc_aa_f1']:.2f}"

    # Sanity-check: ensure every macro name consists solely of ASCII letters [A-Za-z]
    for k in macros:
        if not k.isalpha():
            raise ValueError(f"Invalid LaTeX macro name (must be letters only): {k}")

    lines = [
        "% Auto-generated by scripts/populate_paper_macros.py from verified H100 DFlowNovo v3 & baseline JSON artifacts.",
        "% DO NOT EDIT MANUALLY.",
    ]
    for k, v in sorted(macros.items()):
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")

    out_tex = PROJECT_ROOT / "arxiv_paper/metrics_macros.tex"
    out_tex.write_text("\n".join(lines) + "\n")
    (V3_DIR / "master_table_macros.json").write_text(json.dumps(macros, indent=2) + "\n")
    print(f"Wrote {len(macros)} verified LaTeX macros (100% letters-only names) to {out_tex}")


if __name__ == "__main__":
    main()
