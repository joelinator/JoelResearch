"""
Evaluation metrics for de novo peptide sequencing.

Matches the standard Proteomics benchmark conventions (InstaNovo/Casanovo):
- Isobaric Leucine (L) and Isoleucine (I) have the exact same monoisotopic mass (113.084 Da)
  under low-energy CID fragmentation, so standard benchmarks treat them as equivalent.
- Amino acid precision and recall align predicted vs target prefix mass ladders within tolerance.

TODO: Add support for multi-pass decharging if evaluating on cross-linked peptides in the future.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from data.constants import AA_MASSES_DICT, M_H2O
from data.data import canonicalize_peptide, parse_peptide

M_ISO_C13 = 1.003354835
# In DFlowNovo, carbamidomethylated Cysteine is canonicalized to "C(cam)" (160.0306482 Da),
# whereas external models (e.g., InstaNovo / InstaNovo+) distinguish unmodified "C" (103.0091845 Da) from "C(cam)".
EVAL_RESIDUE_MASSES = {**AA_MASSES_DICT, "C": 103.0091845}


def _residue_mass(amino_acid: str) -> float:
    return EVAL_RESIDUE_MASSES.get(amino_acid, 0.0)


def peptide_neutral_mass(sequence: str | list[str]) -> float:
    """Calculate theoretical neutral precursor mass (sum of residues + H2O) in Da."""
    tokens = parse_peptide(sequence) if isinstance(sequence, str) else list(sequence)
    if not tokens:
        return 0.0
    return float(sum(_residue_mass(aa) for aa in tokens) + M_H2O)


def precursor_mass_matches(
    predicted: str | list[str],
    precursor_mass: float,
    tol_da: float = 0.10,
    tol_ppm: float | None = None,
    max_isotope: int = 0,
) -> bool:
    """
    Check whether a predicted peptide's theoretical neutral mass satisfies precursor mass conservation.

    Supports both fixed Dalton tolerance (e.g. +/- 0.10 Da) and relative PPM tolerance (e.g. 20 ppm),
    with optional 13C monoisotopic peak-picking offsets k in [-max_isotope, +max_isotope].
    """
    tokens = parse_peptide(predicted) if isinstance(predicted, str) else list(predicted)
    if not tokens:
        return False
    calc_mass = float(sum(_residue_mass(aa) for aa in tokens) + M_H2O)
    isotopes = range(-max_isotope, max_isotope + 1)
    min_err_da = min(abs(calc_mass - (precursor_mass - iso * M_ISO_C13)) for iso in isotopes)
    if tol_ppm is not None:
        ppm_err = (min_err_da / max(precursor_mass, 1.0)) * 1e6
        return ppm_err <= tol_ppm
    return min_err_da <= tol_da


def _prefix_mass(sequence: str | list[str], end: int) -> float:
    tokens = parse_peptide(sequence) if isinstance(sequence, str) else sequence
    return sum(_residue_mass(amino_acid) for amino_acid in tokens[:end])


def amino_acid_pair_matches(
    pred_aa: str,
    true_aa: str,
    pred_prefix_mass: float,
    true_prefix_mass: float,
    aa_mass_tolerance: float = 0.1,
    prefix_mass_tolerance: float = 0.5,
) -> bool:
    """InstaNovo AA match: residue mass and prefix mass within tolerance."""
    if abs(_residue_mass(pred_aa) - _residue_mass(true_aa)) >= aa_mass_tolerance:
        return False
    return abs(pred_prefix_mass - true_prefix_mass) < prefix_mass_tolerance


def count_matching_amino_acids(
    predicted: str | list[str],
    target: str | list[str],
    aa_mass_tolerance: float = 0.1,
    prefix_mass_tolerance: float = 0.5,
    mode: str = "prefix_suffix",
) -> int:
    """
    Count mass-consistent amino-acid matches following standard proteomics conventions
    (Casanovo / InstaNovo / spectrum_utils bidirectional prefix-and-suffix alignment).

    Aligns both N-terminal (b-ion prefix) and C-terminal (y-ion suffix) cumulative mass ladders
    within `prefix_mass_tolerance` (0.5 Da) and individual residue mass within `aa_mass_tolerance`,
    strictly preventing double-counting across prefix and suffix sweeps.
    """
    pred_tokens = parse_peptide(predicted) if isinstance(predicted, str) else list(predicted)
    true_tokens = parse_peptide(target) if isinstance(target, str) else list(target)
    n, m = len(pred_tokens), len(true_tokens)
    if n == 0 or m == 0:
        return 0

    if pred_tokens == true_tokens:
        return n

    pred_masses = np.array([_residue_mass(aa) for aa in pred_tokens], dtype=np.float64)
    true_masses = np.array([_residue_mass(aa) for aa in true_tokens], dtype=np.float64)

    if mode == "prefix":
        pred_prefixes = np.cumsum(pred_masses)
        true_prefixes = np.cumsum(true_masses)
        dp = np.zeros((n + 1, m + 1), dtype=np.int32)
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                best = max(dp[i - 1, j], dp[i, j - 1])
                if (
                    abs(pred_masses[i - 1] - true_masses[j - 1]) < aa_mass_tolerance
                    and abs(pred_prefixes[i - 1] - true_prefixes[j - 1]) < prefix_mass_tolerance
                ):
                    best = max(best, dp[i - 1, j - 1] + 1)
                dp[i, j] = best
        return int(dp[n, m])

    # Bidirectional prefix + suffix two-pointer sweep (O(n + m))
    i1, i2 = 0, 0
    cum1, cum2 = 0.0, 0.0
    stop_i1, stop_i2 = -1, -1
    matches = 0

    while i1 < n and i2 < m:
        m1 = pred_masses[i1]
        m2 = true_masses[i2]
        if abs((cum1 + m1) - (cum2 + m2)) < prefix_mass_tolerance:
            if abs(m1 - m2) < aa_mass_tolerance:
                matches += 1
                stop_i1 = i1
                stop_i2 = i2
            cum1 += m1
            cum2 += m2
            i1 += 1
            i2 += 1
        elif (cum2 + m2) > (cum1 + m1):
            cum1 += m1
            i1 += 1
        else:
            cum2 += m2
            i2 += 1

    if n == m and matches == n:
        return n

    # C-terminal suffix sweep on strictly unmatched remainder (i1 > stop_i1 and i2 > stop_i2)
    i1, i2 = n - 1, m - 1
    cum1, cum2 = 0.0, 0.0
    while i1 > stop_i1 and i2 > stop_i2:
        m1 = pred_masses[i1]
        m2 = true_masses[i2]
        if abs((cum1 + m1) - (cum2 + m2)) < prefix_mass_tolerance:
            if abs(m1 - m2) < aa_mass_tolerance:
                matches += 1
            cum1 += m1
            cum2 += m2
            i1 -= 1
            i2 -= 1
        elif (cum2 + m2) > (cum1 + m1):
            cum1 += m1
            i1 -= 1
        else:
            cum2 += m2
            i2 -= 1

    return int(matches)


def peptide_matches_mass_based(
    predicted: str | list[str],
    target: str | list[str],
    aa_mass_tolerance: float = 0.1,
    prefix_mass_tolerance: float = 0.5,
) -> bool:
    """Peptide match: equal length and every aligned residue matches by mass."""
    pred_tokens = parse_peptide(predicted) if isinstance(predicted, str) else list(predicted)
    true_tokens = parse_peptide(target) if isinstance(target, str) else list(target)
    if len(pred_tokens) != len(true_tokens):
        return False
    if pred_tokens == true_tokens:
        return True

    pred_masses = np.array([_residue_mass(aa) for aa in pred_tokens], dtype=np.float64)
    true_masses = np.array([_residue_mass(aa) for aa in true_tokens], dtype=np.float64)
    pred_prefixes = np.cumsum(pred_masses)
    true_prefixes = np.cumsum(true_masses)

    for index in range(len(pred_tokens)):
        if abs(pred_masses[index] - true_masses[index]) >= aa_mass_tolerance:
            return False
        if abs(pred_prefixes[index] - true_prefixes[index]) >= prefix_mass_tolerance:
            return False
    return True


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _integrate_trapz(y: np.ndarray, x: np.ndarray) -> float:
    """Computes trapezoidal integral compatible across NumPy 1.x and 2.x."""
    if len(x) < 2:
        return 0.0
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    if trapz_fn is not None:
        return float(trapz_fn(y, x))
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0))


def compute_precision_coverage_curve(
    is_correct: np.ndarray,
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """
    Computes Precision-Coverage Curve, Full AUC, and Partial AUCs.

    Args:
        is_correct: 1D boolean array indicating correctness (length N)
        scores: 1D float array of confidence scores (length N)

    Returns:
        coverages: array of coverage values in [0, 1]
        precisions: array of precision values (C_above / N_above)
        thresholds: sorted score cutoffs
        auc: Full Area Under Precision-Coverage Curve
        pauc80: Partial Area where Precision >= 0.80
        pauc50: Partial Area where Precision >= 0.50
    """
    if len(scores) == 0:
        return (
            np.array([0.0]),
            np.array([0.0]),
            np.array([0.0]),
            0.0,
            0.0,
            0.0,
        )

    # Sort descending by score
    order = np.argsort(-scores)
    sorted_correct = is_correct[order]
    thresholds = scores[order]

    cum_correct = np.cumsum(sorted_correct)
    cum_preds = np.arange(1, len(scores) + 1)

    precisions = cum_correct / cum_preds
    coverages = cum_preds / len(scores)

    # Ensure curve starts at coverage 0 with precision at top cutoff
    cov_points = np.concatenate(([0.0], coverages))
    prec_points = np.concatenate(([precisions[0]], precisions))

    auc = _integrate_trapz(prec_points, cov_points)

    # Partial AUC @ Precision >= 0.80
    mask80 = prec_points >= 0.80
    if np.any(mask80):
        cov_80 = cov_points[mask80]
        prec_80 = prec_points[mask80]
        pauc80 = _integrate_trapz(prec_80, cov_80)
    else:
        pauc80 = 0.0

    # Partial AUC @ Precision >= 0.50
    mask50 = prec_points >= 0.50
    if np.any(mask50):
        cov_50 = cov_points[mask50]
        prec_50 = prec_points[mask50]
        pauc50 = _integrate_trapz(prec_50, cov_50)
    else:
        pauc50 = 0.0
    return coverages, precisions, thresholds, auc, pauc80, pauc50


def compute_precision_recall_curve(
    is_correct: np.ndarray,
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """
    Computes Peptide-level Precision-Recall Curve (Precision vs. Peptide Recall),
    Area Under PR Curve (PR-AUC), and Partial PR-AUCs.

    Args:
        is_correct: 1D boolean array indicating correctness (length N)
        scores: 1D float array of confidence scores (length N)

    Returns:
        recalls: array of peptide recall values (cum_correct / N_total)
        precisions: array of precision values (cum_correct / cum_preds)
        thresholds: sorted score cutoffs
        pr_auc: Full Area Under Precision-Recall Curve
        p_pr_auc80: Partial Area where Precision >= 0.80
        p_pr_auc50: Partial Area where Precision >= 0.50
    """
    if len(scores) == 0:
        return (
            np.array([0.0]),
            np.array([0.0]),
            np.array([0.0]),
            0.0,
            0.0,
            0.0,
        )

    # Sort descending by score
    order = np.argsort(-scores)
    sorted_correct = is_correct[order]
    thresholds = scores[order]

    cum_correct = np.cumsum(sorted_correct)
    cum_preds = np.arange(1, len(scores) + 1)

    precisions = cum_correct / cum_preds
    recalls = cum_correct / len(scores)

    # In PR curves, the curve starts at recall 0 with precision at top cutoff
    rec_points = np.concatenate(([0.0], recalls))
    prec_points = np.concatenate(([precisions[0]], precisions))

    pr_auc = _integrate_trapz(prec_points, rec_points)

    # Partial PR-AUC @ Precision >= 0.80
    mask80 = prec_points >= 0.80
    if np.any(mask80):
        rec_80 = rec_points[mask80]
        prec_80 = prec_points[mask80]
        p_pr_auc80 = _integrate_trapz(prec_80, rec_80)
    else:
        p_pr_auc80 = 0.0

    # Partial PR-AUC @ Precision >= 0.50
    mask50 = prec_points >= 0.50
    if np.any(mask50):
        rec_50 = rec_points[mask50]
        prec_50 = prec_points[mask50]
        p_pr_auc50 = _integrate_trapz(prec_50, rec_50)
    else:
        p_pr_auc50 = 0.0

    return recalls, precisions, thresholds, pr_auc, p_pr_auc80, p_pr_auc50


def calibrate_score_threshold(
    scores: np.ndarray | list[float],
    is_correct: np.ndarray | list[bool],
    target_precision: float = 0.80,
    strategy: str = "target_precision",
    min_samples: int = 10,
) -> dict[str, float]:
    """
    Calibrates confidence score threshold on a validation subset.

    Args:
        scores: array of confidence scores
        is_correct: array of correctness booleans
        target_precision: target precision level (e.g. 0.80 or 0.90)
        strategy: 'target_precision' (highest coverage achieving target precision)
                  or 'max_f1' (threshold maximizing F1 score)
        min_samples: minimum number of accepted predictions required

    Returns:
        dict with keys: threshold, precision, recall, f1, coverage, num_accepted
    """
    scores_arr = np.asarray(scores, dtype=np.float64)
    correct_arr = np.asarray(is_correct, dtype=bool)
    n_total = len(scores_arr)

    if n_total == 0:
        return {
            "threshold": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "coverage": 0.0,
            "num_accepted": 0,
        }

    order = np.argsort(-scores_arr)
    sorted_correct = correct_arr[order]
    sorted_scores = scores_arr[order]

    cum_correct = np.cumsum(sorted_correct)
    cum_preds = np.arange(1, n_total + 1)

    precisions = cum_correct / cum_preds
    recalls = cum_correct / n_total
    f1s = np.zeros_like(precisions)
    denom = precisions + recalls
    valid_f1 = denom > 0
    f1s[valid_f1] = 2.0 * precisions[valid_f1] * recalls[valid_f1] / denom[valid_f1]

    if strategy == "target_precision":
        # Find lowest threshold (highest coverage) where precision >= target_precision
        valid_indices = np.where((precisions >= target_precision) & (cum_preds >= min_samples))[0]
        if len(valid_indices) > 0:
            best_idx = valid_indices[-1]  # largest coverage satisfying target precision
        else:
            # Fall back to max F1 if target precision cannot be met
            best_idx = int(np.argmax(f1s))
    else:  # max_f1
        best_idx = int(np.argmax(f1s))

    return {
        "threshold": float(sorted_scores[best_idx]),
        "precision": float(precisions[best_idx]),
        "recall": float(recalls[best_idx]),
        "f1": float(f1s[best_idx]),
        "coverage": float(cum_preds[best_idx] / n_total),
        "num_accepted": int(cum_preds[best_idx]),
    }


@dataclass
class DenovoMetrics:
    num_samples: int
    # Amino acid level
    aa_precision: float
    aa_recall: float
    aa_f1: float
    aa_error_rate: float
    length_accuracy: float

    # Exact Match Level (Strict String Equality)
    exact_peptide_accuracy: float
    peptide_precision_exact: float
    peptide_recall_exact: float
    peptide_f1_exact: float

    # Mass-Based Match Level (Residue + Prefix Mass Alignment)
    mass_peptide_accuracy: float
    peptide_precision_mass: float
    peptide_recall_mass: float
    peptide_f1_mass: float

    # Exact Match Level (I/L Conflated Equality - Standard Benchmark)
    exact_peptide_accuracy_il: float = 0.0
    peptide_precision_exact_il: float = 0.0
    peptide_recall_exact_il: float = 0.0
    peptide_f1_exact_il: float = 0.0

    # Thresholding & Coverage
    score_threshold: float | None = None
    num_predicted_above_threshold: int | None = None
    coverage: float = 1.0

    # Area Under Precision-Coverage Curve (AUPCC)
    auc_exact: float = 0.0
    pauc80_exact: float = 0.0
    pauc50_exact: float = 0.0
    auc_exact_il: float = 0.0
    pauc80_exact_il: float = 0.0
    pauc50_exact_il: float = 0.0
    auc_mass: float = 0.0
    pauc80_mass: float = 0.0
    pauc50_mass: float = 0.0

    # Area Under Precision-Recall Curve (PR-AUC)
    pr_auc_exact: float = 0.0
    p_pr_auc80_exact: float = 0.0
    pr_auc_exact_il: float = 0.0
    p_pr_auc80_exact_il: float = 0.0
    pr_auc_mass: float = 0.0
    p_pr_auc80_mass: float = 0.0

    # Fixed-Precision Coverage Benchmarks
    coverage_at_80: float = 0.0
    coverage_at_90: float = 0.0
    coverage_at_95: float = 0.0
    average_precision: float = 0.0

    # Precursor Mass Conservation & Unique Peptide Recall
    precursor_mass_accuracy: float = 0.0
    precursor_isotope_accuracy: float = 0.0
    precursor_ppm20_accuracy: float = 0.0
    unique_peptide_recall_il: float = 0.0

    # Backward compatibility properties
    @property
    def peptide_precision(self) -> float:
        return self.peptide_precision_mass

    @property
    def peptide_recall(self) -> float:
        return self.peptide_recall_mass

    @property
    def peptide_f1(self) -> float:
        return self.peptide_f1_mass

    def to_dict(self) -> dict[str, float | int | None]:
        return {
            "num_samples": self.num_samples,
            "score_threshold": self.score_threshold,
            "num_predicted_above_threshold": self.num_predicted_above_threshold,
            "coverage": self.coverage,
            # Amino acid metrics
            "aa_precision": self.aa_precision,
            "aa_recall": self.aa_recall,
            "aa_f1": self.aa_f1,
            "aa_error_rate": self.aa_error_rate,
            "length_accuracy": self.length_accuracy,
            # Exact sequence metrics
            "exact_peptide_accuracy": self.exact_peptide_accuracy,
            "exact_peptide_accuracy_il": self.exact_peptide_accuracy_il,
            "peptide_precision_exact": self.peptide_precision_exact,
            "peptide_recall_exact": self.peptide_recall_exact,
            "peptide_f1_exact": self.peptide_f1_exact,
            "peptide_precision_exact_il": self.peptide_precision_exact_il,
            "peptide_recall_exact_il": self.peptide_recall_exact_il,
            "peptide_f1_exact_il": self.peptide_f1_exact_il,
            # Mass-based isobaric sequence metrics
            "mass_peptide_accuracy": self.mass_peptide_accuracy,
            "peptide_precision_mass": self.peptide_precision_mass,
            "peptide_recall_mass": self.peptide_recall_mass,
            "peptide_f1_mass": self.peptide_f1_mass,
            # Precursor mass conservation & unique recall
            "precursor_mass_accuracy": self.precursor_mass_accuracy,
            "precursor_isotope_accuracy": self.precursor_isotope_accuracy,
            "precursor_ppm20_accuracy": self.precursor_ppm20_accuracy,
            "unique_peptide_recall_il": self.unique_peptide_recall_il,
            # Precision-Coverage (AUPCC)
            "auc_exact": self.auc_exact,
            "pauc80_exact": self.pauc80_exact,
            "pauc50_exact": self.pauc50_exact,
            "auc_exact_il": self.auc_exact_il,
            "pauc80_exact_il": self.pauc80_exact_il,
            "pauc50_exact_il": self.pauc50_exact_il,
            "auc_mass": self.auc_mass,
            "pauc80_mass": self.pauc80_mass,
            "pauc50_mass": self.pauc50_mass,
            # Precision-Recall (PR-AUC)
            "pr_auc_exact": self.pr_auc_exact,
            "p_pr_auc80_exact": self.p_pr_auc80_exact,
            "pr_auc_exact_il": self.pr_auc_exact_il,
            "p_pr_auc80_exact_il": self.p_pr_auc80_exact_il,
            "pr_auc_mass": self.pr_auc_mass,
            "p_pr_auc80_mass": self.p_pr_auc80_mass,
            # Legacy / compatibility keys
            "coverage_at_80": self.coverage_at_80,
            "coverage_at_90": self.coverage_at_90,
            "coverage_at_95": self.coverage_at_95,
            "average_precision": self.average_precision,
            "peptide_precision": self.peptide_precision_mass,
            "peptide_recall": self.peptide_recall_mass,
            "peptide_f1": self.peptide_f1_mass,
        }


def compute_unique_peptide_recall_il(predictions: list[str], targets: list[str]) -> tuple[int, int, float]:
    """
    Compute canonicalized I/L unique peptide recall guaranteed to reside in [0.0, 1.0].

    Returns:
        (num_unique_recovered_il, num_unique_targets_il, unique_recall_il)
    """
    unique_targets_il: set[str] = set()
    recovered_targets_il: set[str] = set()
    for pred, tgt in zip(predictions, targets):
        tgt_il = canonicalize_peptide(tgt).replace("I", "L")
        pred_il = canonicalize_peptide(pred).replace("I", "L")
        if tgt_il:
            unique_targets_il.add(tgt_il)
            if pred_il == tgt_il:
                recovered_targets_il.add(tgt_il)
    n_tgt = len(unique_targets_il)
    n_rec = len(recovered_targets_il)
    return n_rec, n_tgt, _safe_div(n_rec, n_tgt)


def bootstrap_confidence_interval(
    values: np.ndarray | list[float] | list[bool],
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Non-parametric bootstrap mean, SE, and percentile confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[b] = float(np.mean(arr[idx]))
    alpha = (1.0 - ci) / 2.0
    return {
        "mean": float(np.mean(arr)),
        "se": float(np.std(boot_means, ddof=1)),
        "ci_low": float(np.quantile(boot_means, alpha)),
        "ci_high": float(np.quantile(boot_means, 1.0 - alpha)),
    }


def compute_denovo_metrics(
    predictions: list[str],
    targets: list[str],
    predicted_lengths: list[int] | None = None,
    target_lengths: list[int] | None = None,
    scores: list[float] | np.ndarray | None = None,
    score_threshold: float | None = None,
    aa_mass_tolerance: float = 0.1,
    prefix_mass_tolerance: float = 0.5,
    precursor_masses: list[float] | np.ndarray | None = None,
    precursor_tol_da: float = 0.10,
    aa_match_mode: str = "prefix_suffix",
) -> DenovoMetrics:
    """
    Corpus-level metrics following InstaNovo & Proteomics benchmarks.

    Distinguishes:
    1. Exact Match: pred_seq == target_seq
    2. Mass-Based Match: length matches and all amino acids align within mass tolerance
    3. Score Thresholding: filters predictions where score >= score_threshold
    4. Precision-Coverage Curves: Full AUC and PAUC (Precision >= 0.80)
    """
    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have the same length.")

    num_samples = len(predictions)
    if num_samples == 0:
        return DenovoMetrics(
            num_samples=0,
            aa_precision=0.0,
            aa_recall=0.0,
            aa_f1=0.0,
            aa_error_rate=1.0,
            length_accuracy=0.0,
            exact_peptide_accuracy=0.0,
            peptide_precision_exact=0.0,
            peptide_recall_exact=0.0,
            peptide_f1_exact=0.0,
            mass_peptide_accuracy=0.0,
            peptide_precision_mass=0.0,
            peptide_recall_mass=0.0,
            peptide_f1_mass=0.0,
        )

    if predicted_lengths is None:
        predicted_lengths = [len(parse_peptide(p) if isinstance(p, str) else p) for p in predictions]
    if target_lengths is None:
        target_lengths = [len(parse_peptide(t) if isinstance(t, str) else t) for t in targets]

    aa_matches = 0
    aa_pred_total = 0
    aa_gold_total = 0
    length_correct = 0

    is_exact_list: list[bool] = []
    is_exact_il_list: list[bool] = []
    is_mass_list: list[bool] = []

    for index, (predicted, target) in enumerate(zip(predictions, targets)):
        pred_toks = parse_peptide(predicted) if isinstance(predicted, str) else list(predicted)
        tgt_toks = parse_peptide(target) if isinstance(target, str) else list(target)

        aa_matches += count_matching_amino_acids(
            pred_toks,
            tgt_toks,
            aa_mass_tolerance,
            prefix_mass_tolerance,
            mode=aa_match_mode,
        )
        aa_pred_total += len(pred_toks)
        aa_gold_total += len(tgt_toks)

        pred_canonical = "".join(pred_toks)
        tgt_canonical = "".join(tgt_toks)
        exact_match = (pred_canonical == tgt_canonical)
        exact_match_il = (pred_canonical.replace("I", "L") == tgt_canonical.replace("I", "L"))
        mass_match = peptide_matches_mass_based(
            pred_toks,
            tgt_toks,
            aa_mass_tolerance,
            prefix_mass_tolerance,
        )

        is_exact_list.append(exact_match)
        is_exact_il_list.append(exact_match_il)
        is_mass_list.append(mass_match)

        if predicted_lengths is not None and target_lengths is not None:
            if predicted_lengths[index] == target_lengths[index]:
                length_correct += 1

    is_exact = np.array(is_exact_list, dtype=bool)
    is_exact_il = np.array(is_exact_il_list, dtype=bool)
    is_mass = np.array(is_mass_list, dtype=bool)

    aa_precision = _safe_div(aa_matches, aa_pred_total)
    aa_recall = _safe_div(aa_matches, aa_gold_total)
    aa_f1 = _safe_div(2 * aa_precision * aa_recall, aa_precision + aa_recall)
    aa_error_rate = 1.0 - aa_recall
    length_accuracy = _safe_div(length_correct, num_samples) if predicted_lengths else 0.0

    # Unthresholded accuracies
    exact_acc = float(np.mean(is_exact))
    exact_acc_il = float(np.mean(is_exact_il))
    mass_acc = float(np.mean(is_mass))

    # Curve analysis if scores are available
    auc_exact = 0.0
    pauc80_exact = 0.0
    pauc50_exact = 0.0
    auc_exact_il = 0.0
    pauc80_exact_il = 0.0
    pauc50_exact_il = 0.0
    auc_mass = 0.0
    pauc80_mass = 0.0
    pauc50_mass = 0.0

    pr_auc_exact = 0.0
    p_pr_auc80_exact = 0.0
    pr_auc_exact_il = 0.0
    p_pr_auc80_exact_il = 0.0
    pr_auc_mass = 0.0
    p_pr_auc80_mass = 0.0

    cov_80 = 0.0
    cov_90 = 0.0
    cov_95 = 0.0
    avg_prec = 0.0

    if scores is not None:
        if hasattr(scores, "detach"):
            scores = scores.detach().cpu().numpy()
        scores_arr = np.asarray(scores, dtype=np.float64)
        order = np.argsort(-scores_arr)
        sorted_exact = is_exact_il[order]
        cum_corr = np.cumsum(sorted_exact)
        cum_preds = np.arange(1, len(scores_arr) + 1)
        precs = cum_corr / cum_preds
        total_gold = max(1, int(cum_corr[-1]))
        recs = cum_corr / total_gold

        # Coverage @ 80%, 90%, 95% precision
        m80 = np.where(precs >= 0.80)[0]
        if len(m80) > 0:
            cov_80 = float((m80[-1] + 1) / len(scores_arr))
        m90 = np.where(precs >= 0.90)[0]
        if len(m90) > 0:
            cov_90 = float((m90[-1] + 1) / len(scores_arr))
        m95 = np.where(precs >= 0.95)[0]
        if len(m95) > 0:
            cov_95 = float((m95[-1] + 1) / len(scores_arr))

        # Average Precision (AP)
        rec_diffs = np.diff(np.concatenate(([0.0], recs)))
        avg_prec = float(np.sum(rec_diffs * precs))

        # Precision-Coverage Curves
        _, _, _, auc_exact, pauc80_exact, pauc50_exact = compute_precision_coverage_curve(
            is_exact, scores_arr
        )
        _, _, _, auc_exact_il, pauc80_exact_il, pauc50_exact_il = compute_precision_coverage_curve(
            is_exact_il, scores_arr
        )
        _, _, _, auc_mass, pauc80_mass, pauc50_mass = compute_precision_coverage_curve(
            is_mass, scores_arr
        )
        # Precision-Recall Curves (Peptide Recall on x-axis, Precision on y-axis)
        _, _, _, pr_auc_exact, p_pr_auc80_exact, _ = compute_precision_recall_curve(
            is_exact, scores_arr
        )
        _, _, _, pr_auc_exact_il, p_pr_auc80_exact_il, _ = compute_precision_recall_curve(
            is_exact_il, scores_arr
        )
        _, _, _, pr_auc_mass, p_pr_auc80_mass, _ = compute_precision_recall_curve(
            is_mass, scores_arr
        )

    # Thresholded evaluation
    if scores is not None and score_threshold is not None:
        scores_arr = np.asarray(scores, dtype=np.float64)
        mask = scores_arr >= score_threshold
        num_above = int(np.sum(mask))
        coverage = _safe_div(num_above, num_samples)

        exact_above = int(np.sum(is_exact[mask]))
        exact_il_above = int(np.sum(is_exact_il[mask]))
        mass_above = int(np.sum(is_mass[mask]))

        # Precision = correct above / predictions above
        pep_prec_exact = _safe_div(exact_above, num_above)
        pep_prec_exact_il = _safe_div(exact_il_above, num_above)
        pep_prec_mass = _safe_div(mass_above, num_above)

        # Recall = correct above / total ground truth targets
        pep_rec_exact = _safe_div(exact_above, num_samples)
        pep_rec_exact_il = _safe_div(exact_il_above, num_samples)
        pep_rec_mass = _safe_div(mass_above, num_samples)

        pep_f1_exact = _safe_div(2 * pep_prec_exact * pep_rec_exact, pep_prec_exact + pep_rec_exact)
        pep_f1_exact_il = _safe_div(2 * pep_prec_exact_il * pep_rec_exact_il, pep_prec_exact_il + pep_rec_exact_il)
        pep_f1_mass = _safe_div(2 * pep_prec_mass * pep_rec_mass, pep_prec_mass + pep_rec_mass)
    else:
        # Default unthresholded (coverage = 100%)
        num_above = num_samples
        coverage = 1.0
        pep_prec_exact = exact_acc
        pep_rec_exact = exact_acc
        pep_f1_exact = exact_acc

        pep_prec_exact_il = exact_acc_il
        pep_rec_exact_il = exact_acc_il
        pep_f1_exact_il = exact_acc_il

        pep_prec_mass = mass_acc
        pep_rec_mass = mass_acc
        pep_f1_mass = mass_acc

    _, _, unique_rec_il = compute_unique_peptide_recall_il(predictions, targets)

    prec_mass_acc = 0.0
    prec_iso_acc = 0.0
    prec_ppm20_acc = 0.0
    if precursor_masses is not None and len(precursor_masses) == num_samples:
        pm_arr = np.asarray(precursor_masses, dtype=np.float64)
        strict_ok = 0
        iso_ok = 0
        ppm20_ok = 0
        for p_seq, p_m in zip(predictions, pm_arr):
            if precursor_mass_matches(p_seq, float(p_m), tol_da=precursor_tol_da, max_isotope=0):
                strict_ok += 1
            if precursor_mass_matches(p_seq, float(p_m), tol_da=precursor_tol_da, max_isotope=1):
                iso_ok += 1
            if precursor_mass_matches(p_seq, float(p_m), tol_ppm=20.0, max_isotope=1):
                ppm20_ok += 1
        prec_mass_acc = strict_ok / num_samples
        prec_iso_acc = iso_ok / num_samples
        prec_ppm20_acc = ppm20_ok / num_samples

    return DenovoMetrics(
        num_samples=num_samples,
        aa_precision=aa_precision,
        aa_recall=aa_recall,
        aa_f1=aa_f1,
        aa_error_rate=aa_error_rate,
        length_accuracy=length_accuracy,
        exact_peptide_accuracy=exact_acc,
        peptide_precision_exact=pep_prec_exact,
        peptide_recall_exact=pep_rec_exact,
        peptide_f1_exact=pep_f1_exact,
        exact_peptide_accuracy_il=exact_acc_il,
        peptide_precision_exact_il=pep_prec_exact_il,
        peptide_recall_exact_il=pep_rec_exact_il,
        peptide_f1_exact_il=pep_f1_exact_il,
        mass_peptide_accuracy=mass_acc,
        peptide_precision_mass=pep_prec_mass,
        peptide_recall_mass=pep_rec_mass,
        peptide_f1_mass=pep_f1_mass,
        score_threshold=score_threshold,
        num_predicted_above_threshold=num_above,
        coverage=coverage,
        auc_exact=auc_exact,
        pauc80_exact=pauc80_exact,
        pauc50_exact=pauc50_exact,
        auc_exact_il=auc_exact_il,
        pauc80_exact_il=pauc80_exact_il,
        pauc50_exact_il=pauc50_exact_il,
        auc_mass=auc_mass,
        pauc80_mass=pauc80_mass,
        pauc50_mass=pauc50_mass,
        pr_auc_exact=pr_auc_exact,
        p_pr_auc80_exact=p_pr_auc80_exact,
        pr_auc_exact_il=pr_auc_exact_il,
        p_pr_auc80_exact_il=p_pr_auc80_exact_il,
        pr_auc_mass=pr_auc_mass,
        p_pr_auc80_mass=p_pr_auc80_mass,
        coverage_at_80=cov_80,
        coverage_at_90=cov_90,
        coverage_at_95=cov_95,
        average_precision=avg_prec,
        precursor_mass_accuracy=prec_mass_acc,
        precursor_isotope_accuracy=prec_iso_acc,
        precursor_ppm20_accuracy=prec_ppm20_acc,
        unique_peptide_recall_il=unique_rec_il,
    )


def format_metrics(metrics: DenovoMetrics) -> str:
    vals = metrics.to_dict()
    thresh_str = f"thresh={vals['score_threshold']:.3f} cov={vals['coverage']:.3f} " if vals['score_threshold'] is not None else ""
    pauc_str = f"auc_exact={vals['auc_exact']:.4f} pauc80_exact={vals['pauc80_exact']:.4f} " if vals['auc_exact'] > 0 else ""
    cov_str = f"cov@80={vals['coverage_at_80']:.3f} cov@90={vals['coverage_at_90']:.3f} " if vals['coverage_at_80'] > 0 else ""
    return (
        f"n={vals['num_samples']} {thresh_str}"
        f"Exact[acc={vals['exact_peptide_accuracy']:.4f} P={vals['peptide_precision_exact']:.4f} R={vals['peptide_recall_exact']:.4f}] "
        f"Mass[acc={vals['mass_peptide_accuracy']:.4f} P={vals['peptide_precision_mass']:.4f} R={vals['peptide_recall_mass']:.4f}] "
        f"AA[P={vals['aa_precision']:.4f} R={vals['aa_recall']:.4f} F1={vals['aa_f1']:.4f}] "
        f"{pauc_str}"
        f"{cov_str}"
        f"len_acc={vals['length_accuracy']:.4f}"
    )


def mcnemar_paired_test(
    correct_a: np.ndarray | list[bool],
    correct_b: np.ndarray | list[bool],
) -> dict[str, float | bool]:
    """
    McNemar's test with Edwards continuity correction for comparing two model predictions on identical spectra.

    Discordant pairs:
        b: Model A correct, Model B incorrect
        c: Model A incorrect, Model B correct

    Returns:
        dict with: discordant_a_not_b, discordant_b_not_a, chi2_stat, p_value, significant_at_05, significant_at_01
    """
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if len(a) != len(b):
        raise ValueError(f"Lengths must match: len(a)={len(a)}, len(b)={len(b)}")

    n_b = int(np.sum(a & ~b))
    n_c = int(np.sum(~a & b))

    if n_b + n_c == 0:
        return {
            "discordant_a_not_b": 0,
            "discordant_b_not_a": 0,
            "chi2_stat": 0.0,
            "p_value": 1.0,
            "significant_at_05": False,
            "significant_at_01": False,
        }

    # Edwards continuity correction
    chi2 = float((abs(n_b - n_c) - 1.0) ** 2 / (n_b + n_c))
    try:
        from scipy.stats import chi2 as chi2_dist
        p_val = float(1.0 - chi2_dist.cdf(chi2, df=1))
    except ImportError:
        import math
        p_val = float(math.erfc(math.sqrt(chi2) / math.sqrt(2.0)))

    return {
        "discordant_a_not_b": n_b,
        "discordant_b_not_a": n_c,
        "chi2_stat": chi2,
        "p_value": p_val,
        "significant_at_05": p_val < 0.05,
        "significant_at_01": p_val < 0.01,
    }


def stratified_performance_breakdown(
    predictions: list[str],
    targets: list[str],
    lengths: list[int] | np.ndarray,
    charges: list[int] | np.ndarray | None = None,
) -> dict[str, dict[str, float | int]]:
    """
    Stratifies de novo performance by:
    1. Length: Short (<= 10), Medium (11-16), Long (> 16)
    2. Precursor charge: +2, +3, >= +4 (if available)
    3. PTM status: Unmodified vs Modified
    """
    preds = list(predictions)
    tgts = list(targets)
    lens = np.asarray(lengths, dtype=int)
    results: dict[str, dict[str, float | int]] = {}

    # 1. By Length
    length_strata = {
        "short_<=10": lens <= 10,
        "medium_11-16": (lens >= 11) & (lens <= 16),
        "long_>16": lens > 16,
    }
    for name, mask in length_strata.items():
        if np.any(mask):
            sub_preds = [preds[i] for i in np.where(mask)[0]]
            sub_tgts = [tgts[i] for i in np.where(mask)[0]]
            metrics = compute_denovo_metrics(sub_preds, sub_tgts)
            results[f"length_{name}"] = {
                "count": int(np.sum(mask)),
                "exact_acc": float(metrics.exact_peptide_accuracy_il),
                "aa_f1": float(metrics.aa_f1),
            }

    # 2. By Charge
    if charges is not None:
        chgs = np.asarray(charges, dtype=int)
        charge_strata = {
            "charge_2": chgs == 2,
            "charge_3": chgs == 3,
            "charge_4+": chgs >= 4,
        }
        for name, mask in charge_strata.items():
            if np.any(mask):
                sub_preds = [preds[i] for i in np.where(mask)[0]]
                sub_tgts = [tgts[i] for i in np.where(mask)[0]]
                metrics = compute_denovo_metrics(sub_preds, sub_tgts)
                results[name] = {
                    "count": int(np.sum(mask)),
                    "exact_acc": float(metrics.exact_peptide_accuracy_il),
                    "aa_f1": float(metrics.aa_f1),
                }

    # 3. By PTM Presence
    has_ptm = np.array(["(" in t or "[" in t for t in targets], dtype=bool)
    for name, mask in [("unmodified", ~has_ptm), ("modified_ptm", has_ptm)]:
        if np.any(mask):
            sub_preds = [preds[i] for i in np.where(mask)[0]]
            sub_tgts = [tgts[i] for i in np.where(mask)[0]]
            metrics = compute_denovo_metrics(sub_preds, sub_tgts)
            results[f"ptm_{name}"] = {
                "count": int(np.sum(mask)),
                "exact_acc": float(metrics.exact_peptide_accuracy_il),
                "aa_f1": float(metrics.aa_f1),
            }

    return results
