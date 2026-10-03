"""
Inference routines for DFlowNovo peptide decoding.

NOTE: The hybrid beam here (1 greedy T=0.0 sample + 1 stochastic T=0.7 sample per length)
works way better than pure greedy or pure random sampling. Greedy nails the high-confidence
peaks while stochastic gives us enough diversity to find the right sequence when peaks are missing.

TODO: clean up the ladder scoring helper, it is plenty fast right now but could be even cleaner.
"""

from __future__ import annotations

from collections import Counter
import math

import numpy as np
import torch
import torch.nn.functional as F

from data.constants import AA_MASSES_DICT, M_H, M_H2O, N_TERM_MODIFICATIONS
from data.data import canonicalize_peptide, invert_vocabulary, parse_peptide
from data.lengths import apply_length_padding, class_to_length, clamp_length, length_to_active_mask
from flow_matching.sampling import (
    inference_sample_mask,
    inference_sample_uniform,
    sample_uniform_noise,
)
from flow_matching.scheduler import get_scheduler, inverse_cosine_scheduler
from inference.knapsack_dp import ExactReachabilityDP

M_C13_DIFF = 1.003355


def decode_tokens(
    token_ids: torch.Tensor,
    vocab: dict[str, int],
    canonicalize_alkylated_c: bool = True,
) -> list[str]:
    """Convert token indices to amino-acid strings (strips <pad> and <mask_token>)."""
    index_to_token = invert_vocabulary(vocab)
    pad_id = vocab["<pad>"]
    mask_id = vocab.get("<mask_token>", vocab.get("<mask>"))
    map_c_to_cam = (
        canonicalize_alkylated_c
        and ("C(cam)" in vocab)
        and ("C" in vocab)
        and abs(AA_MASSES_DICT.get("C", 0.0) - AA_MASSES_DICT.get("C(cam)", -1.0)) < 1e-4
    )
    sequences = []

    for row in token_ids.tolist():
        residues = []
        for token_id in row:
            if token_id in (pad_id, mask_id):
                continue
            tok = index_to_token.get(token_id, "?")
            if map_c_to_cam and tok == "C":
                tok = "C(cam)"
            residues.append(tok)
        sequences.append("".join(residues))
    return sequences


def _initialize_noisy_sequence(
    batch_size: int,
    seq_len: int,
    vocab: dict[str, int],
    device: torch.device,
    scheme: str,
    length: torch.Tensor,
) -> torch.Tensor:
    """
    Initialize x_t at t=0.

    Active positions (0 .. length-1) start noisy; the padding tail is `<pad>`.
    """
    pad_id = vocab["<pad>"]
    mask_id = vocab.get("<mask_token>", vocab.get("<mask" + ">"))
    active_mask = length_to_active_mask(length, seq_len)
    scheme_norm = "mask" if str(scheme).lower() in ("mask", "absorbing") else str(scheme).lower()

    if scheme_norm == "mask":
        noisy = torch.full(
            (batch_size, seq_len),
            mask_id,
            dtype=torch.long,
            device=device,
        )
    else:
        noisy = sample_uniform_noise(vocab, (batch_size, seq_len), device=device)

    x_t = torch.where(active_mask, noisy, torch.tensor(pad_id, device=device))
    return x_t


def compute_fragment_matching_scores(
    x_t: torch.Tensor,
    active_mask: torch.Tensor,
    mz_array_exp: torch.Tensor,
    intensity_array_exp: torch.Tensor,
    spectrum_mask_exp: torch.Tensor,
    vocabulary: dict[str, int],
    tolerance_ppm: float = 20.0,
    tolerance_da: float = 0.05,
    use_composite_ladders: bool = False,
    return_components: bool = False,
    precursor_charge: torch.Tensor | None = None,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """
    Compute the explained spectral intensity and ion-ladder continuity fraction
    for each candidate sequence by matching theoretical b- and y-ions against
    experimental spectrum peaks.

    Args:
        x_t: Candidate token sequences of shape (B_total, L).
        active_mask: Boolean tensor of shape (B_total, L) indicating active residues.
        mz_array_exp: Experimental peak m/z values of shape (B_total, S).
        intensity_array_exp: Peak intensities of shape (B_total, S).
        spectrum_mask_exp: True for padded/missing spectrum peaks (B_total, S).
        vocabulary: Token dictionary.
        tolerance_ppm: Mass tolerance in parts-per-million (default: 20.0).
        tolerance_da: Absolute mass tolerance in Daltons (default: 0.05).
        use_composite_ladders: If True, combines explained intensity, consecutive b/y ladders,
            theoretical coverage, ion balance, and high-intensity unexplained peak penalty.
        return_components: If True, returns a dictionary of per-component matching tensors.
        precursor_charge: Optional precursor charge tensor of shape (B_total,). When provided,
            gates doubly charged b2+/y2+ ion matching on precursor_charge >= 2; defaults to None
            to preserve bitwise feature compatibility with frozen reranker checkpoints.

    Returns:
        score: Tensor of shape (B_total,) in [0, 1].
    """
    device = x_t.device
    mass_table = torch.zeros(max(vocabulary.values()) + 1, device=device, dtype=torch.float32)
    for tok, idx in vocabulary.items():
        if tok in AA_MASSES_DICT:
            mass_table[idx] = AA_MASSES_DICT[tok]

    # Token masses: (B_total, L)
    token_mass = mass_table[x_t] * active_mask.float()
    lengths = active_mask.sum(dim=-1).clamp(min=1)

    # b-ions: cumulative prefix sum + M_H (1.007276 Da)
    b_ions = token_mass.cumsum(dim=1) + M_H  # (B_total, L)

    # y-ions: total peptide mass - b_ions + 2*M_H + M_H2O
    total_mass = token_mass.sum(dim=-1, keepdim=True)
    y_ions = total_mass - (b_ions - M_H) + M_H2O + M_H  # (B_total, L)

    # Valid fragment ions exclude index L-1 (intact peptide) AND index 0 when position 0
    # carries an N-terminal modification (+42.01, +43.01, -17.03), which attaches to residue 1.
    nterm_ids = [idx for tok, idx in vocabulary.items() if tok in N_TERM_MODIFICATIONS]
    has_nterm = torch.zeros(x_t.size(0), dtype=torch.bool, device=device)
    if x_t.size(1) > 0 and nterm_ids:
        for nid in nterm_ids:
            has_nterm |= (x_t[:, 0] == nid) & active_mask[:, 0]
    first_bond_idx = has_nterm.long().unsqueeze(1)
    positions = torch.arange(x_t.size(1), device=device).unsqueeze(0)
    valid_fragment = (positions >= first_bond_idx) & (positions < (lengths.unsqueeze(1) - 1))  # (B_total, L)

    # Singly charged primary b- and y-ions
    ion_list = [b_ions, y_ions]
    valid_list = [valid_fragment, valid_fragment]

    # Neutral losses: -H2O (18.01056 Da), -NH3 (17.02655 Da), -CO (27.994915 Da, a-ions)
    b_h2o = b_ions - M_H2O
    b_nh3 = b_ions - 17.02655
    a_ions = b_ions - 27.994915
    y_h2o = y_ions - M_H2O
    y_nh3 = y_ions - 17.02655
    # Doubly charged ions (gated by z >= 2 when precursor_charge is provided)
    b2 = (b_ions + M_H) / 2.0
    y2 = (y_ions + M_H) / 2.0
    valid_z2 = (
        valid_fragment & (precursor_charge.view(-1, 1) >= 2)
        if precursor_charge is not None
        else valid_fragment
    )

    ion_list.extend([b_h2o, b_nh3, a_ions, y_h2o, y_nh3, b2, y2])
    valid_list.extend([valid_fragment] * 5 + [valid_z2, valid_z2])

    # Collect theoretical ions: (B_total, 9*L)
    theo_ions = torch.cat(ion_list, dim=1)
    theo_valid = torch.cat(valid_list, dim=1)
    theo_ions = theo_ions.masked_fill(~theo_valid, -1e9)

    # Mask padded spectrum peaks
    valid_peaks = ~spectrum_mask_exp  # (B_total, S)
    exp_intensity = intensity_array_exp * valid_peaks.float()
    total_spec_intensity = exp_intensity.sum(dim=-1).clamp(min=1e-7)

    # Pairwise matching between experimental peaks and theoretical ions
    exp_mz = mz_array_exp.unsqueeze(-1)  # (B_total, S, 1)
    theo_mz = theo_ions.unsqueeze(1)     # (B_total, 1, 9*L)

    diff = (exp_mz - theo_mz).abs()      # (B_total, S, 9*L)
    tol = torch.maximum(theo_mz * (tolerance_ppm * 1e-6), torch.tensor(tolerance_da, device=device))
    matched = (diff <= tol) & theo_valid.unsqueeze(1) & valid_peaks.unsqueeze(-1)  # (B_total, S, 9*L)

    peak_is_matched = matched.any(dim=-1)  # (B_total, S)
    matched_intensity = (exp_intensity * peak_is_matched.float()).sum(dim=-1)
    explained_intensity = (matched_intensity / total_spec_intensity).clamp(0.0, 1.0)

    if not use_composite_ladders:
        if return_components:
            zeros = torch.zeros_like(explained_intensity)
            return {
                "frag_score": explained_intensity,
                "explained_intensity": explained_intensity,
                "theo_coverage": zeros,
                "ladder_score": zeros,
                "ion_balance": zeros,
                "unmatched_penalty": zeros,
                "cleavage_coverage": zeros,
                "bracket_coverage": zeros,
            }
        return explained_intensity

    # Multi-feature fragment scoring: consecutive ion ladders, theoretical coverage, ion balance
    theo_is_matched = matched.any(dim=1)  # (B_total, 9*L)
    L_seq = x_t.size(1)
    b_matched = theo_is_matched[:, :L_seq] & valid_fragment  # (B_total, L)
    y_matched = theo_is_matched[:, L_seq:2*L_seq] & valid_fragment  # (B_total, L)

    # 1. Consecutive ion ladder series (contiguous sequence evidence)
    n_bonds = (lengths - 1 - has_nterm.long()).clamp(min=1).float()
    max_pairs = (lengths - 2 - has_nterm.long()).clamp(min=1).float()
    adj_valid = valid_fragment[:, :-1] & valid_fragment[:, 1:]
    b_ladder_ratio = (b_matched[:, :-1] & b_matched[:, 1:] & adj_valid).float().sum(dim=-1) / max_pairs
    y_ladder_ratio = (y_matched[:, :-1] & y_matched[:, 1:] & adj_valid).float().sum(dim=-1) / max_pairs
    ladder_score = ((b_ladder_ratio + y_ladder_ratio) / 2.0).clamp(0.0, 1.0)

    # 2. Vectorized Cleavage Site Complementary Coverage:
    # Note: y_ions[:, k] = total_mass - (b_ions[:, k] - M_H) + M_H2O + M_H is ALREADY aligned
    # with b_ions[:, k] across the exact same backbone cleavage bond k!
    cleavage_hit = (b_matched | y_matched) & valid_fragment
    cleavage_coverage = (cleavage_hit.float().sum(dim=-1) / n_bonds).clamp(0.0, 1.0)

    # 3. Vectorized Bracket Continuity:
    # Amino acid is physically bracketed if adjacent cleavage bonds k-1 and k are both observed
    bracket_hit = cleavage_hit[:, :-1] & cleavage_hit[:, 1:] & adj_valid
    bracket_coverage = (bracket_hit.float().sum(dim=-1) / max_pairs).clamp(0.0, 1.0)

    # 4. Theoretical ion coverage (fraction of theoretical primary b and y observed)
    total_theo = (2.0 * n_bonds).clamp(min=1.0)
    theo_coverage = ((b_matched.sum(dim=-1) + y_matched.sum(dim=-1)).float() / total_theo).clamp(0.0, 1.0)

    # 5. Ion type balance (observing both b and y series)
    n_b = b_matched.sum(dim=-1).float()
    n_y = y_matched.sum(dim=-1).float()
    ion_balance = (1.0 - (n_b - n_y).abs() / (n_b + n_y + 1e-6)).clamp(0.0, 1.0)

    # 6. Unmatched high-intensity peaks penalty
    top_k = min(5, exp_intensity.size(-1))
    unmatched_peaks_int = exp_intensity * (~peak_is_matched).float()
    top_unmatched = unmatched_peaks_int.topk(k=top_k, dim=-1).values.sum(dim=-1) / total_spec_intensity
    unmatched_penalty = top_unmatched.clamp(0.0, 1.0)

    composite_score = (
        0.35 * explained_intensity
        + 0.25 * cleavage_coverage
        + 0.20 * bracket_coverage
        + 0.10 * theo_coverage
        + 0.10 * ladder_score
        - 0.05 * unmatched_penalty
    ).clamp(0.0, 1.0)

    if return_components:
        return {
            "frag_score": composite_score,
            "explained_intensity": explained_intensity,
            "theo_coverage": theo_coverage,
            "ladder_score": ladder_score,
            "ion_balance": ion_balance,
            "unmatched_penalty": unmatched_penalty,
            "cleavage_coverage": cleavage_coverage,
            "bracket_coverage": bracket_coverage,
        }

    return composite_score


def compute_terminal_prior(
    x_t: torch.Tensor,
    cand_lengths: torch.Tensor,
    vocabulary: dict[str, int],
    enzyme: str | None = "trypsin",
    mz_array_exp: torch.Tensor | None = None,
    spectrum_mask_exp: torch.Tensor | None = None,
    tolerance_da: float = 0.05,
) -> torch.Tensor:
    """
    Compute dataset- and evidence-conditioned C-terminal cleavage prior.

    If enzyme == 'trypsin':
      - C-terminal residue must be Lysine (K) or Arginine (R).
      - If experimental y1 peak is observed in mz_array (y1(K) ~ 147.11 Da, y1(R) ~ 175.12 Da),
        awards an evidence bonus of 0.25.
      - If y1 peak is not observed, awards a baseline prior of 0.08.
    If enzyme is None or non-tryptic:
      - Returns 0.0 (no bias towards K/R).
    """
    total_samples = x_t.shape[0]
    device = x_t.device
    if enzyme is None or enzyme.lower() in ("none", "unspecific", "nonspecific"):
        return torch.zeros(total_samples, device=device)

    last_pos = (cand_lengths - 1).clamp(min=0)
    last_tokens = x_t.gather(dim=-1, index=last_pos.unsqueeze(-1)).squeeze(-1)
    k_id = vocabulary.get("K", -1)
    r_id = vocabulary.get("R", -1)
    is_tryptic_terminus = (last_tokens == k_id) | (last_tokens == r_id)

    if enzyme.lower() == "trypsin":
        if mz_array_exp is not None and spectrum_mask_exp is not None:
            # Physical y1 theoretical masses (Da)
            y1_k = 147.1128
            y1_r = 175.1189
            # Check for y1 peak in unmasked peaks
            valid_peaks = ~spectrum_mask_exp
            mz = mz_array_exp
            has_y1_k = (((mz - y1_k).abs() <= tolerance_da) & valid_peaks).any(dim=-1)
            has_y1_r = (((mz - y1_r).abs() <= tolerance_da) & valid_peaks).any(dim=-1)
            has_y1_evidence = ((last_tokens == k_id) & has_y1_k) | ((last_tokens == r_id) & has_y1_r)
            bonus = torch.where(has_y1_evidence, 0.25, torch.where(is_tryptic_terminus, 0.08, 0.0))
            return bonus.float()
        else:
            return is_tryptic_terminus.float() * 0.15

    return torch.zeros(total_samples, device=device)


def _build_positional_vocab_masks(
    num_classes: int,
    mass_table: torch.Tensor,
    vocabulary: dict[str, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Construct (valid_interior, valid_pos0_long) boolean masks of shape (1, 1, V):
      - `valid_interior`: standard amino acids and residue-level PTMs (strictly > 0 Da;
        excludes <pad>, <mask_token>, and N-terminal modifications).
      - `valid_pos0_long`: `valid_interior` plus N-terminal modifications (+42.01, +43.01, -17.03),
        permitted exclusively at sequence position d = 0 when peptide length L >= 2.
    """
    device = mass_table.device
    if vocabulary is None:
        valid_int = (mass_table[:num_classes] > 50.0).view(1, 1, num_classes)
        valid_p0 = (mass_table[:num_classes] != 0.0).view(1, 1, num_classes)
        return valid_int, valid_p0

    nterm_set = set(N_TERM_MODIFICATIONS)
    special_set = {"<pad>", "<mask_token>", "<mask>"}
    valid_int = torch.zeros(num_classes, dtype=torch.bool, device=device)
    valid_p0 = torch.zeros(num_classes, dtype=torch.bool, device=device)
    for tok, idx in vocabulary.items():
        if idx < 0 or idx >= num_classes or tok in special_set:
            continue
        m = float(mass_table[idx].item())
        if tok in nterm_set:
            if m != 0.0:
                valid_p0[idx] = True
        elif m > 0.0:
            valid_int[idx] = True
            valid_p0[idx] = True
    return valid_int.view(1, 1, num_classes), valid_p0.view(1, 1, num_classes)


def apply_positional_ptm_grammar(
    logits: torch.Tensor,
    active_mask: torch.Tensor,
    mass_table: torch.Tensor,
    vocabulary: dict[str, int] | None = None,
) -> torch.Tensor:
    """Enforce positional chemical grammar: forbid special tokens everywhere and N-term mods at d >= 1."""
    B_tot, L, V = logits.shape
    valid_int, valid_p0_long = _build_positional_vocab_masks(V, mass_table, vocabulary)
    eff_len = active_mask.sum(dim=-1, keepdim=True)  # (B_tot, 1)
    pos0_allowed = torch.where(eff_len.unsqueeze(-1) >= 2, valid_p0_long, valid_int)  # (B_tot, 1, V)
    if L == 1:
        allowed = pos0_allowed
    else:
        allowed = torch.cat([pos0_allowed, valid_int.expand(B_tot, L - 1, V)], dim=1)
    masked = logits.masked_fill(~allowed, -1e9)
    return torch.where(active_mask.unsqueeze(-1), masked, logits)


def knapsack_filter_logits_vectorized(
    logits: torch.Tensor,
    x_t: torch.Tensor,
    target_residue_mass: torch.Tensor,
    active_mask: torch.Tensor,
    mask_id: int,
    mass_table: torch.Tensor,
    full_mass_table: torch.Tensor,
    tol: float = 0.10,
    valid_aa_masses: torch.Tensor | None = None,
    pairs_2: torch.Tensor | None = None,
    min_aa_mass: float = 57.021464,
    max_aa_mass: float = 186.079313,
    reachability_dp: ExactReachabilityDP | None = None,
    use_exact_dp: bool = True,
    guidance_penalty: float | None = None,
    noising_scheme: str = "mask",
    vocabulary: dict[str, int] | None = None,
) -> torch.Tensor:
    """
    Position-aware, quantization-drift-compensated dynamic precursor mass-budget (KnapsackDP)
    logit filter for discrete flow matching.
    """
    B_tot, L, V = logits.shape
    valid_int, valid_p0_long = _build_positional_vocab_masks(V, mass_table, vocabulary)
    eff_len = active_mask.sum(dim=-1, keepdim=True).clamp(min=1)  # (B_tot, 1)
    pos0_vocab = torch.where(eff_len.unsqueeze(-1) >= 2, valid_p0_long, valid_int)  # (B_tot, 1, V)
    gram_allowed = pos0_vocab if L == 1 else torch.cat([pos0_vocab, valid_int.expand(B_tot, L - 1, V)], dim=1)

    if noising_scheme == "uniform":
        if reachability_dp is None:
            reachability_dp = ExactReachabilityDP.get_default(device=logits.device, tol_da=tol)
        else:
            reachability_dp = reachability_dp.to(logits.device)

        k_rem = (eff_len - 1).clamp(min=0).view(-1, 1, 1)
        R_cand = target_residue_mass.view(-1, 1, 1) - mass_table[:V].view(1, 1, -1)
        reach_0 = reachability_dp.is_reachable(k_rem, R_cand, allow_nterm=False) & pos0_vocab
        if L == 1:
            valid_tokens = reach_0
        else:
            reach_int = reachability_dp.is_reachable(k_rem, R_cand, allow_nterm=True) & valid_int
            valid_tokens = torch.cat([reach_0, reach_int.expand(B_tot, L - 1, V)], dim=1)
        has_valid = valid_tokens.any(dim=-1, keepdim=True)

        base_logits = logits.masked_fill(~gram_allowed, -1e9)
        unreachable_val = (base_logits - guidance_penalty) if guidance_penalty is not None else torch.full_like(base_logits, -1e9)
        modified_logits = torch.where(
            has_valid,
            torch.where(valid_tokens, base_logits, unreachable_val),
            base_logits,
        )
        return torch.where(active_mask.unsqueeze(-1), modified_logits, logits)

    is_masked = (x_t == mask_id) & active_mask
    num_masked = is_masked.sum(dim=-1, keepdim=True)  # (B_tot, 1)

    # Accumulate committed and remaining residue mass in float64 to eliminate multi-step sequential
    # IEEE-754 float32 summation drift above 4096 Da (0 false prunes across [-50, 5500] Da).
    current_mass_f64 = (
        full_mass_table.double()[x_t.clamp(0, len(full_mass_table) - 1)]
        * (~is_masked & active_mask).double()
    ).sum(dim=-1, keepdim=True)  # (B_tot, 1)

    rem_mass_f64 = target_residue_mass.double().unsqueeze(-1) - current_mass_f64  # (B_tot, 1)
    rem_mass = rem_mass_f64.float()

    if use_exact_dp:
        if reachability_dp is None:
            reachability_dp = ExactReachabilityDP.get_default(device=logits.device, tol_da=tol)
        else:
            reachability_dp = reachability_dp.to(logits.device)

        k_next = (num_masked - 1).clamp(min=0)
        R_next = (rem_mass_f64.unsqueeze(-1) - mass_table[:V].double().view(1, 1, -1)).float()  # (B_tot, 1, V)

        # Position 0: remaining k_next positions are strictly interior (d >= 1)
        reach_0 = reachability_dp.is_reachable(k_next.unsqueeze(-1), R_next, allow_nterm=False) & pos0_vocab
        if L == 1:
            valid_tokens = reach_0
        else:
            # Interior positions d >= 1: allow N-term in remaining positions iff position 0 is still masked
            pos0_still_masked = is_masked[:, 0:1].unsqueeze(-1)  # (B_tot, 1, 1)
            reach_int = (
                reachability_dp.is_reachable(k_next.unsqueeze(-1), R_next, allow_nterm=pos0_still_masked)
                & valid_int
            )
            valid_tokens = torch.cat([reach_0, reach_int.expand(B_tot, L - 1, V)], dim=1)

        has_valid = valid_tokens.any(dim=-1, keepdim=True)  # (B_tot, L, 1)
        gram_logits = logits.masked_fill(~gram_allowed, -1e9)
        dist_to_budget = (R_next - (k_next * 110.0).unsqueeze(-1)).abs()
        unreachable_val = (gram_logits - guidance_penalty) if guidance_penalty is not None else torch.full_like(gram_logits, -1e9)
        modified_logits = torch.where(
            has_valid,
            torch.where(valid_tokens, gram_logits, unreachable_val),
            (gram_logits - dist_to_budget * 2.0).masked_fill(~gram_allowed, -1e9),
        )
        return torch.where(is_masked.unsqueeze(-1), modified_logits, logits)

    # Fallback 4-stage interval bounds
    single_rem_mask = (num_masked == 1) & is_masked  # (B_total, L)
    if single_rem_mask.any():
        target_m = rem_mass.unsqueeze(-1)  # (B_total, 1, 1)
        mass_diffs = (mass_table.view(1, 1, -1) - target_m).abs()  # (B_total, 1, V)
        valid_aa = (mass_diffs <= tol) & (mass_table.view(1, 1, -1) > 0)  # (B_total, 1, V)
        has_valid = valid_aa.any(dim=-1, keepdim=True)  # (B_total, 1, 1)

        modified_logits = torch.where(
            has_valid,
            torch.where(valid_aa, logits, torch.full_like(logits, -1e9)),
            logits - mass_diffs * 5.0,
        )
        logits = torch.where(single_rem_mask.unsqueeze(-1), modified_logits, logits)

    two_rem_mask = (num_masked == 2) & is_masked  # (B_total, L)
    if two_rem_mask.any() and valid_aa_masses is not None:
        R = rem_mass.unsqueeze(-1) - mass_table.view(1, 1, -1)  # (B_total, 1, V)
        dist_to_single = (R.unsqueeze(-1) - valid_aa_masses.view(1, 1, 1, -1)).abs().min(dim=-1).values
        valid_2 = (dist_to_single <= tol) & (mass_table.view(1, 1, -1) > 0)
        has_valid_2 = valid_2.any(dim=-1, keepdim=True)
        mod_2 = torch.where(
            has_valid_2,
            torch.where(valid_2, logits, torch.full_like(logits, -1e9)),
            logits - dist_to_single * 5.0,
        )
        logits = torch.where(two_rem_mask.unsqueeze(-1), mod_2, logits)

    three_rem_mask = (num_masked == 3) & is_masked  # (B_total, L)
    if three_rem_mask.any() and pairs_2 is not None:
        R = rem_mass.unsqueeze(-1) - mass_table.view(1, 1, -1)  # (B_total, 1, V)
        dist_to_pair = (R.unsqueeze(-1) - pairs_2.view(1, 1, 1, -1)).abs().min(dim=-1).values
        valid_3 = (dist_to_pair <= tol) & (mass_table.view(1, 1, -1) > 0)
        has_valid_3 = valid_3.any(dim=-1, keepdim=True)
        mod_3 = torch.where(
            has_valid_3,
            torch.where(valid_3, logits, torch.full_like(logits, -1e9)),
            logits - dist_to_pair * 5.0,
        )
        logits = torch.where(three_rem_mask.unsqueeze(-1), mod_3, logits)

    multi_rem_mask = (num_masked >= 4) & is_masked  # (B_total, L)
    if multi_rem_mask.any():
        rem_count = (num_masked - 1).float()
        m_lower = rem_mass - rem_count * max_aa_mass - tol
        m_upper = rem_mass - rem_count * min_aa_mass + tol
        in_interval = (
            (mass_table.view(1, 1, -1) >= m_lower.unsqueeze(-1))
            & (mass_table.view(1, 1, -1) <= m_upper.unsqueeze(-1))
            & (mass_table.view(1, 1, -1) > 0)
        )
        has_interval = in_interval.any(dim=-1, keepdim=True)
        interval_penalty = (
            torch.clamp(m_lower.unsqueeze(-1) - mass_table.view(1, 1, -1), min=0.0)
            + torch.clamp(mass_table.view(1, 1, -1) - m_upper.unsqueeze(-1), min=0.0)
        )
        mod_multi = torch.where(
            has_interval,
            torch.where(in_interval, logits, torch.full_like(logits, -1e9)),
            logits - interval_penalty * 5.0,
        )
        logits = torch.where(multi_rem_mask.unsqueeze(-1), mod_multi, logits)

    return logits


def resolve_sequential_knapsack(
    x_t: torch.Tensor,
    logits: torch.Tensor,
    active_mask: torch.Tensor,
    target_residue_mass: torch.Tensor,
    mask_id: int,
    mass_table: torch.Tensor,
    full_mass_table: torch.Tensor,
    tol: float = 1.0,
    valid_aa_masses: torch.Tensor | None = None,
    pairs_2: torch.Tensor | None = None,
    min_aa_mass: float = 57.021464,
    max_aa_mass: float = 186.079313,
    reachability_dp: ExactReachabilityDP | None = None,
    use_exact_dp: bool = True,
    guidance_penalty: float | None = None,
    vocabulary: dict[str, int] | None = None,
) -> torch.Tensor:
    """
    Sequentially resolves residual masked positions one-by-one with exact DP reachability updates.
    Prevents joint knapsack collisions when two or more positions are unmasked in the final step.
    """
    x_res = x_t.clone()
    batch_size = x_res.shape[0]
    batch_indices = torch.arange(batch_size, device=x_res.device)

    # Loop at most max_len times (typically 1-3 iterations)
    for _ in range(x_res.shape[1]):
        is_masked = (x_res == mask_id) & active_mask
        if not is_masked.any():
            break

        filtered_logits = knapsack_filter_logits_vectorized(
            logits=logits.clone(),
            x_t=x_res,
            target_residue_mass=target_residue_mass,
            active_mask=active_mask,
            mask_id=mask_id,
            mass_table=mass_table,
            full_mass_table=full_mass_table,
            tol=tol,
            valid_aa_masses=valid_aa_masses,
            pairs_2=pairs_2,
            min_aa_mass=min_aa_mass,
            max_aa_mass=max_aa_mass,
            reachability_dp=reachability_dp,
            use_exact_dp=use_exact_dp,
            guidance_penalty=guidance_penalty,
            vocabulary=vocabulary,
        )

        conf = filtered_logits.max(dim=-1).values
        conf_masked = torch.where(is_masked, conf, torch.full_like(conf, -1e9))

        best_pos = conf_masked.argmax(dim=-1)
        has_masked = is_masked.any(dim=-1)

        active_b = batch_indices[has_masked]
        active_pos = best_pos[has_masked]

        chosen_tokens = filtered_logits[active_b, active_pos].argmax(dim=-1)
        x_res[active_b, active_pos] = chosen_tokens

    return x_res


def resolve_uniform_knapsack(
    x_t: torch.Tensor,
    logits: torch.Tensor,
    active_mask: torch.Tensor,
    target_residue_mass: torch.Tensor,
    mass_table: torch.Tensor,
    full_mass_table: torch.Tensor,
    tol: float = 1.0,
    valid_aa_masses: torch.Tensor | None = None,
    pairs_2: torch.Tensor | None = None,
    vocabulary: dict[str, int] | None = None,
) -> torch.Tensor:
    """
    Refines completed sequences to enforce exact continuous precursor mass conservation
    while respecting positional N-terminal PTM grammar.
    """
    x_res = x_t.clone()

    current_mass = (
        full_mass_table[x_res.clamp(0, len(full_mass_table) - 1)] * active_mask.float()
    ).sum(dim=-1)  # (B,)
    target_mass = target_residue_mass.view(-1)  # (B,)
    mass_err = (current_mass - target_mass).abs()

    violating_indices = torch.where(mass_err > tol)[0]
    if len(violating_indices) == 0:
        return x_res

    V = logits.shape[-1]
    valid_int, valid_p0_long = _build_positional_vocab_masks(V, mass_table, vocabulary)
    valid_int_1d = valid_int.view(V)
    valid_p0_1d = valid_p0_long.view(V)

    for b in violating_indices:
        b_mask = active_mask[b]
        active_positions = torch.where(b_mask)[0]
        if len(active_positions) == 0:
            continue

        b_cur_m = current_mass[b]
        b_tgt_m = target_mass[b]
        b_logits = logits[b]  # (L, V)
        eff_len = int(b_mask.sum().item())

        pos_vocab_ok = torch.where(
            (active_positions.unsqueeze(-1) == 0) & (eff_len >= 2),
            valid_p0_1d.unsqueeze(0),
            valid_int_1d.unsqueeze(0),
        )  # (num_active, V)

        # 1. Try single-token substitutions
        pos_orig_tokens = x_res[b, active_positions]
        pos_orig_masses = full_mass_table[pos_orig_tokens.clamp(0, len(full_mass_table) - 1)]
        R_needed = b_tgt_m - (b_cur_m - pos_orig_masses)  # (num_active,)

        diffs = (mass_table[:V].view(1, -1) - R_needed.unsqueeze(-1)).abs()
        valid_subs = (diffs <= tol) & pos_vocab_ok

        if valid_subs.any():
            cand_logits = torch.where(valid_subs, b_logits[active_positions], torch.full_like(b_logits[active_positions], -1e9))
            best_token_per_pos = cand_logits.argmax(dim=-1)
            best_logit_per_pos = cand_logits.max(dim=-1).values

            valid_positions = valid_subs.any(dim=-1)
            best_logit_per_pos = torch.where(valid_positions, best_logit_per_pos, torch.full_like(best_logit_per_pos, -1e9))

            best_pos_idx = best_logit_per_pos.argmax()
            chosen_pos = active_positions[best_pos_idx]
            chosen_token = best_token_per_pos[best_pos_idx]

            x_res[b, chosen_pos] = chosen_token
            continue

        # 2. Vectorized 2-token substitutions across active positions (zero Python sync loops)
        num_act = len(active_positions)
        if num_act >= 2:
            # Quick physical feasibility bound before building pair tensor
            max_new_pair = 2.0 * float(mass_table[:V].max().item())
            min_new_pair = float(mass_table[valid_p0_1d].min().item() + mass_table[valid_int_1d].min().item())
            pos_m = pos_orig_masses  # (num_act,)
            tri_i, tri_j = torch.triu_indices(num_act, num_act, offset=1, device=x_t.device)
            R_pairs = b_tgt_m - (b_cur_m - pos_m[tri_i] - pos_m[tri_j])  # (num_pairs,)
            if ((R_pairs >= min_new_pair - tol) & (R_pairs <= max_new_pair + tol)).any():
                p1_vec = active_positions[tri_i]  # (P_pairs,)
                p2_vec = active_positions[tri_j]  # (P_pairs,)
                p1_is_nt = (p1_vec == 0) & (eff_len >= 2)
                # Candidate masses: (1, V, V)
                pair_mass_mat = mass_table[:V].view(1, V, 1) + mass_table[:V].view(1, 1, V)
                within_tol = (pair_mass_mat - R_pairs.view(-1, 1, 1)).abs() <= tol  # (P_pairs, V, V)
                # Positional PTM grammar: p2 > p1 >= 0 so p2 is strictly interior; p1 may be N-term iff p1==0 & eff_len>=2
                v1_mask = torch.where(p1_is_nt.unsqueeze(-1), valid_p0_1d.unsqueeze(0), valid_int_1d.unsqueeze(0))  # (P_pairs, V)
                grammar_ok = v1_mask.unsqueeze(2) & valid_int_1d.view(1, 1, V)
                feasible = within_tol & grammar_ok
                if feasible.any():
                    pair_scores = b_logits[p1_vec].unsqueeze(2) + b_logits[p2_vec].unsqueeze(1)  # (P_pairs, V, V)
                    pair_scores = pair_scores.masked_fill(~feasible, -1e9)
                    flat_best = int(pair_scores.view(-1).argmax().item())
                    vv = V * V
                    pair_idx = flat_best // vv
                    rem_vv = flat_best % vv
                    t1_id = rem_vv // V
                    t2_id = rem_vv % V
                    x_res[b, p1_vec[pair_idx]] = t1_id
                    x_res[b, p2_vec[pair_idx]] = t2_id

    return x_res


def _common_prefix_suffix_len(a: list[int], b: list[int], i_id: int, l_id: int) -> tuple[int, int]:
    la, lb = len(a), len(b)
    min_l = min(la, lb)
    p = 0
    while p < min_l:
        ta = l_id if a[p] == i_id else a[p]
        tb = l_id if b[p] == i_id else b[p]
        if ta != tb:
            break
        p += 1
    s = 0
    while s < (min_l - p):
        ta = l_id if a[la - 1 - s] == i_id else a[la - 1 - s]
        tb = l_id if b[lb - 1 - s] == i_id else b[lb - 1 - s]
        if ta != tb:
            break
        s += 1
    return p, s


@torch.no_grad()
def compute_contrastive_rerank_features_gpu(
    *,
    x_t: torch.Tensor,
    is_non_pad: torch.Tensor,
    cand_lengths_flat: torch.Tensor,
    cand_length_log_probs: torch.Tensor,
    mean_log_prob: torch.Tensor,
    min1_unmask_lp: torch.Tensor,
    min2_unmask_lp: torch.Tensor,
    step0_il_lp: torch.Tensor | None,
    delta_m: torch.Tensor,
    frag_score: torch.Tensor,
    frag_components: dict[str, torch.Tensor],
    terminal_bonus: torch.Tensor,
    mz_array: torch.Tensor,
    intensity_array: torch.Tensor,
    spectrum_mask: torch.Tensor,
    precursor_mass: torch.Tensor,
    precursor_charge: torch.Tensor,
    cond_conditioner_base: torch.Tensor,
    peak_mask_base: torch.Tensor,
    decoder,
    vocabulary: dict[str, int],
    full_mass_table: torch.Tensor,
    batch_size: int,
    K_total: int,
    knapsack_tol_da: float = 0.10,
) -> tuple[np.ndarray, list[list[str]]]:
    """
    Compute the 39-dimensional Contrastive Reranker feature matrix (B, M, 39) on GPU/CPU
    reusing cached spectrum conditioner & step-0 marginal logits (zero extra encoder passes,
    ~1.2 contender-disagreement decoder rows per spectrum).
    """
    device = x_t.device
    pad_id = vocabulary["<pad>"]
    mask_id = vocabulary.get("<mask_token>", vocabulary.get("<mask>"))
    i_id = vocabulary.get("I", -1)
    l_id = vocabulary.get("L", -1)
    V_full = len(full_mass_table)

    all_seqs_flat = decode_tokens(x_t, vocabulary)
    seqs_2d = [all_seqs_flat[i * K_total : (i + 1) * K_total] for i in range(batch_size)]

    x_cpu = x_t.detach().cpu().tolist()
    lens_2d = cand_lengths_flat.view(batch_size, K_total).detach().cpu().tolist()
    len_lp_2d = cand_length_log_probs.view(batch_size, K_total).detach().cpu().tolist()
    mlp_2d = mean_log_prob.view(batch_size, K_total).detach().cpu().tolist()
    min1_2d = min1_unmask_lp.view(batch_size, K_total).detach().cpu().tolist()
    min2_2d = min2_unmask_lp.view(batch_size, K_total).detach().cpu().tolist()
    dm_2d = delta_m.view(batch_size, K_total).detach().cpu().tolist()
    frag_2d = frag_score.view(batch_size, K_total).detach().cpu().tolist()
    ladd_2d = (
        frag_components["ladder_score"].view(batch_size, K_total).detach().cpu().tolist()
        if "ladder_score" in frag_components
        else [[0.0] * K_total for _ in range(batch_size)]
    )
    cov_2d = (
        frag_components["theo_coverage"].view(batch_size, K_total).detach().cpu().tolist()
        if "theo_coverage" in frag_components
        else [[0.0] * K_total for _ in range(batch_size)]
    )
    bal_2d = (
        frag_components["ion_balance"].view(batch_size, K_total).detach().cpu().tolist()
        if "ion_balance" in frag_components
        else [[0.0] * K_total for _ in range(batch_size)]
    )
    unm_2d = (
        frag_components["unmatched_penalty"].view(batch_size, K_total).detach().cpu().tolist()
        if "unmatched_penalty" in frag_components
        else [[0.0] * K_total for _ in range(batch_size)]
    )
    term_2d = terminal_bonus.view(batch_size, K_total).detach().cpu().tolist()
    pmass_list = precursor_mass.detach().cpu().tolist()

    step0_lp_np = step0_il_lp.detach().cpu().numpy() if step0_il_lp is not None else None

    # 1. Deduplicate candidates & build Contender-Only Simultaneous Disagreement-Locus queries
    uniq_spec_idx: list[int] = []
    uniq_tokens_list: list[list[int]] = []
    uniq_lens_list: list[int] = []
    cand_to_uniq = np.zeros((batch_size, K_total), dtype=np.int32)
    cand_tok_cache: list[list[list[int]]] = []

    q_spec_idx: list[int] = []
    q_len_list: list[int] = []
    q_seq_list: list[list[int]] = []
    q_t_list: list[float] = []
    disagree_map: dict[tuple[int, int], tuple[int, list[int], set[str]]] = {}

    max_L = max(1, int(x_t.shape[1]))
    for i in range(batch_size):
        seen_u: dict[str, int] = {}
        row_toks: list[list[int]] = []
        by_len_cands: dict[int, list[tuple[float, list[int]]]] = {}
        for j in range(K_total):
            flat_idx = i * K_total + j
            Lj = max(1, min(max_L, int(lens_2d[i][j])))
            tks = [int(tok) for tok in x_cpu[flat_idx][:Lj] if int(tok) not in (pad_id, mask_id)]
            if not tks:
                tks = [int(x_cpu[flat_idx][0])]
            Lj = len(tks)
            row_toks.append(tks)
            key = ",".join(map(str, tks))
            if key not in seen_u:
                uid = len(uniq_tokens_list)
                seen_u[key] = uid
                uniq_spec_idx.append(i)
                uniq_tokens_list.append(tks)
                uniq_lens_list.append(Lj)
            cand_to_uniq[i, j] = seen_u[key]
            if dm_2d[i][j] <= knapsack_tol_da:
                by_len_cands.setdefault(Lj, []).append((mlp_2d[i][j], tks))
        cand_tok_cache.append(row_toks)

        for L_val, cand_tups in by_len_cands.items():
            cand_tups.sort(key=lambda x: x[0], reverse=True)
            best_lp = cand_tups[0][0]
            contenders: list[list[int]] = []
            seen_il_keys = set()
            for lp_v, tks in cand_tups:
                if lp_v < best_lp - 0.35:
                    continue
                il_k = ",".join(str(l_id if x == i_id else x) for x in tks)
                if il_k not in seen_il_keys:
                    seen_il_keys.add(il_k)
                    contenders.append(tks)
                if len(contenders) >= 4:
                    break
            if len(contenders) >= 2:
                d_pos = [
                    d for d in range(L_val)
                    if len({(l_id if x[d] == i_id else x[d]) for x in contenders}) > 1
                ]
                if 1 <= len(d_pos) <= max(6, L_val // 2):
                    qid = len(q_spec_idx)
                    q_spec_idx.append(i)
                    q_len_list.append(L_val)
                    m_seq = list(contenders[0])
                    for d in d_pos:
                        m_seq[d] = mask_id
                    q_seq_list.append(m_seq)
                    fc = max(0.02, min(0.98, 1.0 - len(d_pos) / max(1.0, float(L_val))))
                    q_t_list.append(float(inverse_cosine_scheduler(torch.tensor(fc)).item()))
                    disagree_map[(i, L_val)] = (qid, d_pos, set(seen_il_keys))

    Q = len(q_spec_idx)
    q_lp_np = None
    if Q > 0:
        q_sp_t = torch.tensor(q_spec_idx, device=device, dtype=torch.long)
        q_ln_t = torch.tensor(q_len_list, device=device, dtype=torch.long)
        q_tm_t = torch.tensor(q_t_list, device=device, dtype=torch.float32)
        q_x_t = torch.full((Q, max_L), pad_id, device=device, dtype=torch.long)
        q_act_t = torch.zeros((Q, max_L), device=device, dtype=torch.bool)
        for qi, seq_m in enumerate(q_seq_list):
            Lq = len(seq_m)
            q_x_t[qi, :Lq] = torch.tensor(seq_m, device=device, dtype=torch.long)
            q_act_t[qi, :Lq] = True
        lp_chunks = []
        for c0 in range(0, Q, 1536):
            c1 = min(Q, c0 + 1536)
            sp_c = q_sp_t[c0:c1]
            logits_q = decoder(
                q_tm_t[c0:c1],
                precursor_mass[sp_c],
                precursor_charge[sp_c],
                cond_conditioner_base[sp_c],
                q_x_t[c0:c1],
                q_ln_t[c0:c1],
                peak_mask_base[sp_c],
                ~q_act_t[c0:c1],
            )
            probs_q = F.softmax(logits_q.float(), dim=-1)
            if i_id >= 0 and l_id >= 0 and max(i_id, l_id) < probs_q.shape[-1]:
                il_p = probs_q[:, :, i_id] + probs_q[:, :, l_id]
                probs_q[:, :, i_id] = il_p
                probs_q[:, :, l_id] = il_p
            lp_chunks.append(torch.log(probs_q.clamp(min=1e-12)).cpu())
        q_lp_np = torch.cat(lp_chunks, dim=0).numpy()

    # 2. Vectorized High-Precision Orbitrap (15ppm / 12mDa) Gaussian + +13C Isotope Fragment Physics
    U = len(uniq_tokens_list)
    u_spec_t = torch.tensor(uniq_spec_idx, device=device, dtype=torch.long)
    u_len_t = torch.tensor(uniq_lens_list, device=device, dtype=torch.long)
    u_seq_t = torch.full((U, max_L), pad_id, device=device, dtype=torch.long)
    u_act_t = torch.zeros((U, max_L), device=device, dtype=torch.bool)
    for ui, tks in enumerate(uniq_tokens_list):
        u_seq_t[ui, :len(tks)] = torch.tensor(tks, device=device, dtype=torch.long)
        u_act_t[ui, :len(tks)] = True

    nterm_ids = [idx for tok, idx in vocabulary.items() if tok in N_TERM_MODIFICATIONS]
    u_has_nt = torch.zeros(U, dtype=torch.bool, device=device)
    if max_L > 0 and nterm_ids:
        for nid in nterm_ids:
            u_has_nt |= (u_seq_t[:, 0] == nid) & u_act_t[:, 0]
    u_first_bond = u_has_nt.long().unsqueeze(1)
    pos_idx = torch.arange(max_L, device=device).unsqueeze(0)
    valid_frag = (pos_idx >= u_first_bond) & (pos_idx < (u_len_t.unsqueeze(1) - 1))
    mz_u = mz_array[u_spec_t].float()
    int_u = intensity_array[u_spec_t].float()
    val_p_u = ~spectrum_mask[u_spec_t]
    chg_u = precursor_charge[u_spec_t]
    pmass_u = precursor_mass[u_spec_t].float()

    max_int_u = (int_u * val_p_u.float()).max(dim=-1, keepdim=True).values.clamp(min=1e-6)
    rel_sqrt_int = torch.sqrt((int_u / max_int_u).clamp(min=0.0)) * val_p_u.float()
    tot_sqrt_int = rel_sqrt_int.sum(dim=-1).clamp(min=1e-6)

    tok_m = full_mass_table[u_seq_t.clamp(0, V_full - 1)] * u_act_t.float()
    b1 = tok_m.cumsum(dim=1) + M_H
    tot_res_m = tok_m.sum(dim=-1, keepdim=True)
    y1 = tot_res_m - (b1 - M_H) + M_H2O + M_H
    b2 = (b1 + M_H) / 2.0
    y2 = (y1 + M_H) / 2.0
    a1 = b1 - 27.994915
    b1_iso = b1 + M_C13_DIFF
    y1_iso = y1 + M_C13_DIFF
    allow_z2 = (chg_u >= 3).unsqueeze(1) & valid_frag

    def _match_series(theo_mz_mat, allow_mask, ppm_tol, da_tol, sigma_ppm, sigma_da):
        diff_signed = mz_u.unsqueeze(2) - theo_mz_mat.unsqueeze(1)
        diff = diff_signed.abs()
        tol = torch.maximum(theo_mz_mat.unsqueeze(1) * (ppm_tol * 1e-6), torch.tensor(da_tol, device=device))
        hit = (diff <= tol) & allow_mask.unsqueeze(1) & val_p_u.unsqueeze(2)
        sig = torch.maximum(theo_mz_mat.unsqueeze(1) * (sigma_ppm * 1e-6), torch.tensor(sigma_da, device=device))
        gw = torch.where(hit, torch.exp(-0.5 * (diff / sig) ** 2) * rel_sqrt_int.unsqueeze(2), torch.zeros_like(diff))
        best_g = gw.max(dim=1).values
        any_h = hit.any(dim=1)
        pk_h = hit.any(dim=2)
        bs_i = gw.argmax(dim=1, keepdim=True)
        sppm = (diff_signed.gather(1, bs_i).squeeze(1) / theo_mz_mat.clamp(min=100.0)) * 1e6
        return best_g, any_h, pk_h, sppm

    b1_g, b1_h15, b1_pk15, b1_sppm = _match_series(b1, valid_frag, 15.0, 0.012, 8.0, 0.006)
    y1_g, y1_h15, y1_pk15, y1_sppm = _match_series(y1, valid_frag, 15.0, 0.012, 8.0, 0.006)
    b2_g, b2_h15, b2_pk15, _ = _match_series(b2, allow_z2, 15.0, 0.012, 8.0, 0.006)
    y2_g, y2_h15, y2_pk15, _ = _match_series(y2, allow_z2, 15.0, 0.012, 8.0, 0.006)
    a1_g, _, a1_pk15, _ = _match_series(a1, valid_frag, 15.0, 0.012, 8.0, 0.006)
    _, b1_iso_h, b1_iso_pk, _ = _match_series(b1_iso, valid_frag, 15.0, 0.015, 10.0, 0.008)
    _, y1_iso_h, y1_iso_pk, _ = _match_series(y1_iso, valid_frag, 15.0, 0.015, 10.0, 0.008)
    iso_conf = ((b1_h15 & b1_iso_h) | (y1_h15 & y1_iso_h)) & valid_frag

    _, _, b1_pk50, _ = _match_series(b1, valid_frag, 20.0, 0.05, 20.0, 0.025)
    _, _, y1_pk50, _ = _match_series(y1, valid_frag, 20.0, 0.05, 20.0, 0.025)
    _, _, b2_pk50, _ = _match_series(b2, allow_z2, 20.0, 0.05, 20.0, 0.025)
    _, _, y2_pk50, _ = _match_series(y2, allow_z2, 20.0, 0.05, 20.0, 0.025)

    cleav_h15 = (b1_h15 | y1_h15 | b2_h15 | y2_h15) & valid_frag
    cleav_gauss = (b1_g + y1_g + 0.6 * (b2_g + y2_g) + 0.35 * a1_g) * valid_frag.float()

    n_bonds = (u_len_t - 1 - u_has_nt.long()).clamp(min=1).float()
    n_int = (u_len_t - 2 - u_has_nt.long()).clamp(min=1).float()
    adj_valid_u = valid_frag[:, :-1] & valid_frag[:, 1:]
    gauss_unnorm_np = cleav_gauss.sum(dim=-1).cpu().numpy()
    gauss_norm_np = (cleav_gauss.sum(dim=-1) / n_bonds).cpu().numpy()
    n_cleav15_np = cleav_h15.float().sum(dim=-1).cpu().numpy()
    cc15_np = (cleav_h15.float().sum(dim=-1) / n_bonds).cpu().numpy()
    bc15_np = (
        (cleav_h15[:, :-1] & cleav_h15[:, 1:] & adj_valid_u).float().sum(dim=-1)
        / n_int
    ).cpu().numpy()
    iso_frac_np = (iso_conf.float().sum(dim=-1) / n_bonds).cpu().numpy()

    pk15_any = b1_pk15 | y1_pk15 | b2_pk15 | y2_pk15 | a1_pk15 | b1_iso_pk | y1_iso_pk
    pk50_any = b1_pk50 | y1_pk50 | b2_pk50 | y2_pk50 | pk15_any
    expl15_np = ((rel_sqrt_int * pk15_any.float()).sum(dim=-1) / tot_sqrt_int).cpu().numpy()
    expl50_np = ((rel_sqrt_int * pk50_any.float()).sum(dim=-1) / tot_sqrt_int).cpu().numpy()

    sppm_vals = torch.cat(
        [
            torch.where(b1_h15, b1_sppm, torch.zeros_like(b1_sppm)),
            torch.where(y1_h15, y1_sppm, torch.zeros_like(y1_sppm)),
        ],
        dim=1,
    )
    sppm_cnt = b1_h15.float().sum(dim=-1) + y1_h15.float().sum(dim=-1)
    sys_ppm_shift = torch.where(sppm_cnt >= 3.0, sppm_vals.sum(dim=-1) / sppm_cnt.clamp(min=1.0), torch.zeros_like(sppm_cnt))
    signed_prec_ppm = ((pmass_u - M_H2O - tot_res_m.squeeze(-1)) / (pmass_u - M_H2O).clamp(min=100.0)) * 1e6
    cal_abs_ppm_np = (signed_prec_ppm - sys_ppm_shift).abs().cpu().numpy()

    b1_np = b1.cpu().numpy()
    cleav_gauss_mat_np = cleav_gauss.cpu().numpy()

    # 3. Assemble (B, K_total, 39) feature array
    X_out = np.zeros((batch_size, K_total, 39), dtype=np.float32)
    for i in range(batch_size):
        c_seqs = seqs_2d[i]
        c_il = [canonicalize_peptide(s).replace("I", "L") for s in c_seqs]
        c_lens = [len(cand_tok_cache[i][j]) for j in range(K_total)]
        c_len_lp = len_lp_2d[i]
        c_mlp = mlp_2d[i]
        c_min1 = min1_2d[i]
        c_min2 = min2_2d[i]
        c_dm = dm_2d[i]
        p_m = float(pmass_list[i])
        res_m = max(100.0, p_m - M_H2O)

        valid_cands = [j for j in range(K_total) if c_dm[j] <= knapsack_tol_da] or list(range(K_total))
        n_val_c = float(len(valid_cands))
        il_counts = Counter(c_il[j] for j in valid_cands)

        traj_logits = np.array(
            [
                (c_mlp[j] * c_lens[j] + 0.20 * c_len_lp[j]) if j in valid_cands else -1e6
                for j in range(K_total)
            ],
            dtype=np.float64,
        )
        traj_logits -= traj_logits.max()
        traj_probs = np.exp(np.clip(traj_logits, -50.0, 0.0))
        for j in range(K_total):
            if j not in valid_cands:
                traj_probs[j] = 0.0
        traj_probs /= max(1e-9, float(traj_probs.sum()))

        post_by_il: dict[str, float] = {}
        post_by_len: dict[int, float] = {}
        for j in valid_cands:
            post_by_il[c_il[j]] = post_by_il.get(c_il[j], 0.0) + float(traj_probs[j])
            post_by_len[c_lens[j]] = post_by_len.get(c_lens[j], 0.0) + float(traj_probs[j])

        u_ids_i = [int(cand_to_uniq[i, j]) for j in range(K_total)]
        neg_log_err = [-math.log(max(1e-4, -c_mlp[j] + 1e-4)) for j in range(K_total)]

        s0_mean = np.zeros(K_total, dtype=np.float32)
        s0_min = np.zeros(K_total, dtype=np.float32)
        cont_diff = np.zeros(K_total, dtype=np.float32)

        if step0_lp_np is not None:
            V_s0 = step0_lp_np.shape[-1]
            for j in range(K_total):
                flat_idx = i * K_total + j
                tks = cand_tok_cache[i][j]
                if tks:
                    lps0 = [float(step0_lp_np[flat_idx, d, min(V_s0 - 1, tks[d])]) for d in range(len(tks))]
                    s0_mean[j] = sum(lps0) / len(lps0)
                    s0_min[j] = min(lps0)

        if q_lp_np is not None:
            by_L_val: dict[int, list[int]] = {}
            for j in valid_cands:
                by_L_val.setdefault(c_lens[j], []).append(j)
            for L_val, j_list in by_L_val.items():
                if (i, L_val) in disagree_map:
                    qd, d_pos, cont_il_set = disagree_map[(i, L_val)]
                    V_q = q_lp_np.shape[-1]
                    cont_js = [
                        j for j in j_list
                        if ",".join(str(l_id if x == i_id else x) for x in cand_tok_cache[i][j]) in cont_il_set
                    ]
                    if cont_js:
                        raw_d = [
                            sum(float(q_lp_np[qd, d, min(V_q - 1, cand_tok_cache[i][j][d])]) for d in d_pos)
                            for j in cont_js
                        ]
                        mx_d = max(raw_d)
                        mn_diff = min(max(-15.0, rv - mx_d) for rv in raw_d)
                        cont_set_js = set(cont_js)
                        for idx_l, j in enumerate(cont_js):
                            cont_diff[j] = max(-15.0, raw_d[idx_l] - mx_d)
                        for j in j_list:
                            if j not in cont_set_js:
                                cont_diff[j] = max(-15.0, min(-0.5, mn_diff - 0.5))

        u_has_nt_cpu = u_has_nt.cpu().tolist()
        cleav_maps = []
        mbr_bins: dict[int, float] = {}
        for j in range(K_total):
            uid = u_ids_i[j]
            Lj = uniq_lens_list[uid]
            k_start = 1 if u_has_nt_cpu[uid] else 0
            cmap: dict[int, float] = {}
            for k in range(k_start, max(0, Lj - 1)):
                bb = int(round(float(b1_np[uid, k]) * 50.0))
                ev = float(cleav_gauss_mat_np[uid, k])
                cmap[bb] = max(cmap.get(bb, 0.0), ev)
            cleav_maps.append(cmap)
            if j in valid_cands:
                wj = float(traj_probs[j])
                for bb in cmap:
                    mbr_bins[bb] = mbr_bins.get(bb, 0.0) + wj

        anchor_sc = np.array(
            [
                (0.18 * c_len_lp[j] + 0.35 * neg_log_err[j] + 3.5 * frag_2d[i][j] + 2.0 * gauss_norm_np[u_ids_i[j]] + 1.0 * term_2d[i][j])
                if j in valid_cands
                else -1e6
                for j in range(K_total)
            ]
        )
        top1_j = int(anchor_sc.argmax())
        best_at_len: dict[int, int] = {}
        for j in valid_cands:
            Lv = c_lens[j]
            if Lv not in best_at_len or anchor_sc[j] > anchor_sc[best_at_len[Lv]]:
                best_at_len[Lv] = j

        S_per_len = max(1, K_total // max(1, len(set(c_lens))))

        for j in range(K_total):
            uid = u_ids_i[j]
            Lj = max(1, uniq_lens_list[uid])
            tks_j = cand_tok_cache[i][j]
            cmap_j = cleav_maps[j]

            rival_j = top1_j
            if c_il[j] == c_il[top1_j]:
                others = [m for m in valid_cands if c_il[m] != c_il[j]]
                rival_j = max(others, key=lambda m: anchor_sc[m]) if others else j
            cmap_r = cleav_maps[rival_j]
            tks_r = cand_tok_cache[i][rival_j]

            uniq_j = sum(ev for bb, ev in cmap_j.items() if (bb not in cmap_r and (bb - 1) not in cmap_r and (bb + 1) not in cmap_r))
            uniq_r = sum(ev for bb, ev in cmap_r.items() if (bb not in cmap_j and (bb - 1) not in cmap_j and (bb + 1) not in cmap_j))
            diag_15ppm_win = uniq_j - uniq_r

            p_lr, s_lr = _common_prefix_suffix_len(tks_j, tks_r, i_id, l_id)
            s0_loc_diff = 0.0
            if step0_lp_np is not None and (p_lr + s_lr) < max(len(tks_j), len(tks_r)):
                V_s0 = step0_lp_np.shape[-1]
                fj = i * K_total + j
                fr = i * K_total + rival_j
                jsub = [float(step0_lp_np[fj, d, min(V_s0 - 1, tks_j[d])]) for d in range(p_lr, len(tks_j) - s_lr)]
                rsub = [float(step0_lp_np[fr, d, min(V_s0 - 1, tks_r[d])]) for d in range(p_lr, len(tks_r) - s_lr)]
                mj = (sum(jsub) / len(jsub)) if jsub else 0.0
                mr = (sum(rsub) / len(rsub)) if rsub else 0.0
                s0_loc_diff = max(-10.0, min(10.0, mj - mr))

            is_longer_split = 0.0
            is_shorter_split = 0.0
            split_ion_ev = 0.0
            split_mlp_gain = 0.0
            for dL in (1, 2):
                if (Lj - dL) in best_at_len:
                    sj = best_at_len[Lj - dL]
                    tks_s = cand_tok_cache[i][sj]
                    ps_p, ps_s = _common_prefix_suffix_len(tks_j, tks_s, i_id, l_id)
                    if len(tks_s) >= 3 and (ps_p + ps_s) >= len(tks_s) - 2:
                        is_longer_split = 1.0
                        int_ks = [k for k in range(max(0, ps_p), min(Lj - 1, Lj - ps_s - 1))]
                        int_evs = [float(cleav_gauss_mat_np[uid, k]) for k in int_ks]
                        flk_ks = [k for k in (ps_p - 1, Lj - ps_s - 1) if 0 <= k < Lj - 1]
                        flk_ev = (sum(float(cleav_gauss_mat_np[uid, k]) for k in flk_ks) / len(flk_ks)) if flk_ks else 0.3
                        split_ion_ev = (max(int_evs) if int_evs else 0.0) - 0.12 * min(1.0, flk_ev)
                        split_mlp_gain = neg_log_err[j] - neg_log_err[sj]
                        break
            for dL in (1, 2):
                if (Lj + dL) in best_at_len:
                    lj = best_at_len[Lj + dL]
                    tks_l = cand_tok_cache[i][lj]
                    ul = u_ids_i[lj]
                    Ll = uniq_lens_list[ul]
                    ps_p, ps_s = _common_prefix_suffix_len(tks_j, tks_l, i_id, l_id)
                    if len(tks_j) >= 3 and (ps_p + ps_s) >= len(tks_j) - 2:
                        is_shorter_split = 1.0
                        int_ks = [k for k in range(max(0, ps_p), min(Ll - 1, Ll - ps_s - 1))]
                        int_evs = [float(cleav_gauss_mat_np[ul, k]) for k in int_ks]
                        flk_ks = [k for k in (ps_p - 1, Ll - ps_s - 1) if 0 <= k < Ll - 1]
                        flk_ev = (sum(float(cleav_gauss_mat_np[ul, k]) for k in flk_ks) / len(flk_ks)) if flk_ks else 0.3
                        split_ion_ev -= ((max(int_evs) if int_evs else 0.0) - 0.12 * min(1.0, flk_ev))
                        split_mlp_gain = neg_log_err[j] - neg_log_err[lj]
                        break

            mbr_c = (
                sum(max(mbr_bins.get(bb, 0.0), mbr_bins.get(bb - 1, 0.0), mbr_bins.get(bb + 1, 0.0)) for bb in cmap_j)
                / float(max(1, len(cmap_j)))
            ) if cmap_j else 1.0

            raw_ppm = (c_dm[j] / res_m) * 1e6
            cal_ppm = float(cal_abs_ppm_np[uid])

            X_out[i, j] = [
                max(-10.0, c_len_lp[j]),
                math.exp(max(-20.0, c_len_lp[j])),
                max(-5.0, c_mlp[j]),
                max(-50.0, c_mlp[j] * Lj),
                neg_log_err[j],
                max(-10.0, c_min1[j]),
                max(-10.0, c_min2[j]),
                float(s0_mean[j]),
                float(s0_min[j]),
                float(s0_loc_diff),
                float(cont_diff[j]),
                float(il_counts[c_il[j]]) / n_val_c,
                float(post_by_il.get(c_il[j], 0.0)),
                float(post_by_len.get(c_lens[j], 0.0)),
                float(mbr_c),
                1.0 if (j % S_per_len == 0) else 0.0,
                float(frag_2d[i][j]),
                float(gauss_norm_np[uid]),
                float(gauss_unnorm_np[uid]),
                float(cc15_np[uid]),
                float(n_cleav15_np[uid]),
                float(bc15_np[uid]),
                float(iso_frac_np[uid]),
                float(expl15_np[uid]),
                float(expl50_np[uid]),
                float(ladd_2d[i][j]),
                float(cov_2d[i][j]),
                float(bal_2d[i][j]),
                float(unm_2d[i][j]),
                float(term_2d[i][j]),
                float(diag_15ppm_win),
                is_longer_split,
                is_shorter_split,
                float(split_ion_ev),
                float(split_mlp_gain),
                min(50.0, cal_ppm),
                1.0 if min(raw_ppm, cal_ppm) <= 15.0 else 0.0,
                1.0 if c_dm[j] <= knapsack_tol_da else 0.0,
                float(Lj),
            ]

    return X_out, seqs_2d


@torch.no_grad()
def predict_peptide(
    mz_array: torch.Tensor,
    intensity_array: torch.Tensor,
    precursor_mass: torch.Tensor,
    precursor_charge: torch.Tensor,
    mz_complementary: torch.Tensor,
    spectrum_mask: torch.Tensor,
    vocabulary: dict[str, int],
    spectrum_encoder,
    length_predictor,
    decoder,
    guidance,
    scheduler,
    num_steps: int = 20,
    noising_scheme: str = "mask",
    guidance_scale: float = 1.0,
    top_k_lengths: int = 3,
    alpha: float = 12.0,
    beta: float = 2.0,
    decoding_strategy: str = "confidence",
    temperature: float = 0.5,
    trypsin_prior: bool = True,
    tolerance_ppm: float = 20.0,
    tolerance_da: float = 0.05,
    mask_self_attention: bool = True,
    return_scores: bool = False,
    use_knapsack_filter: bool = True,
    use_exact_dp_knapsack: bool = True,
    knapsack_tol_da: float = 0.10,
    reachability_dp: ExactReachabilityDP | None = None,
    num_samples_per_length: int = 2,
    eta: float = 0.15,
    enzyme: str | None = "trypsin",
    use_composite_ladders: bool = True,
    use_sequential_knapsack: bool = True,
    use_post_mass_snap: bool = True,
    use_peak_evidence: bool = True,
    knapsack_guidance_penalty: float | None = None,
    implicit_length: bool = False,
    max_peptide_length: int = 30,
    esm_guidance_helper: object | None = None,
    esm_mode: str = "none",
    esm_guidance_scale: float = 0.2,
    esm_late_stage_t: float = 0.75,
    length_weight: float = 0.10,
    terminal_weight: float = 8.0,
    lambda_mass: float = 0.0,
    sigma_nom: float = 2.5,
    length_norm_exponent: float = 1.0,
    return_all_candidates: bool = False,
    hybrid_beam: bool = True,
    enforce_ptm_grammar: bool = True,
    reranker: object | None = None,
    compute_contrastive_features: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, list[str]] | tuple[torch.Tensor, torch.Tensor, list[str], torch.Tensor] | tuple[torch.Tensor, torch.Tensor, list[str], torch.Tensor, dict]:
    """
    Run de novo inference with Top-k Length Beam Decoding, Dynamic Knapsack Filtering, and fragment ladder scoring.

    Predicts the top-k most likely peptide lengths from the length classifier,
    runs discrete flow matching integration with dynamic mass budget logit masking,
    and scores candidate sequences based on:
        Score(Y) = log P(L|S) + mean log P(Y_i|S,L) - alpha * MassError + beta * FragMatch + Prior
    and selects the optimal sequence per spectrum.
    """
    spectrum_encoder.eval()
    length_predictor.eval()
    decoder.eval()
    guidance.eval()
    scheduler = get_scheduler(scheduler)
    noising_scheme = (
        "mask" if str(noising_scheme).lower() in ("mask", "absorbing") else str(noising_scheme).lower()
    )

    device = mz_array.device
    batch_size = mz_array.shape[0]
    pad_id = vocabulary["<pad>"]
    mask_token_id = vocabulary.get("<mask_token>", vocabulary.get("<mask" + ">"))

    # 1. Encode spectra (computed once per spectrum)
    spectrum_emb_cls, spectrum_emb_peaks, peak_mask = spectrum_encoder(
        mz_array,
        mz_complementary,
        intensity_array,
        spectrum_mask,
    )

    # 2. Predict candidate lengths
    if implicit_length:
        cand_lengths_flat = torch.full((batch_size,), max_peptide_length, dtype=torch.long, device=device)
        K = 1
        K_total = 1
        sample_temperature = temperature
        cand_length_log_probs = torch.zeros(batch_size, device=device)
        precursor_mass_exp = precursor_mass
        precursor_charge_exp = precursor_charge
        spectrum_emb_peaks_exp = spectrum_emb_peaks
        peak_mask_exp = peak_mask
        mz_array_exp = mz_array
        intensity_array_exp = intensity_array
        spectrum_mask_exp = spectrum_mask
        use_knapsack_filter = False
        use_sequential_knapsack = False
        enforce_ptm_grammar = False
    else:
        length_logits = length_predictor(
            spectrum_emb_cls,
            precursor_mass,
            precursor_charge,
        )
        if use_knapsack_filter and use_exact_dp_knapsack:
            if reachability_dp is None:
                reachability_dp = ExactReachabilityDP.get_default(device=device, tol_da=knapsack_tol_da)
            else:
                reachability_dp = reachability_dp.to(device)
            target_res_mass = (precursor_mass - M_H2O).clamp(min=0.0)
            num_classes = length_logits.shape[-1]
            reach_mask = torch.zeros_like(length_logits, dtype=torch.bool)
            for c in range(num_classes):
                L = class_to_length(c)
                reach_mask[:, c] = reachability_dp.is_length_reachable(L, target_res_mass)
            has_reachable = reach_mask.any(dim=-1, keepdim=True)
            length_logits = torch.where(has_reachable & (~reach_mask), torch.tensor(-1e9, device=device), length_logits)

            if lambda_mass > 0.0:
                nom_len = target_res_mass / 110.62
                class_lens = torch.tensor([class_to_length(c) for c in range(num_classes)], device=device, dtype=torch.float32)
                len_diff = class_lens.unsqueeze(0) - nom_len.unsqueeze(1)
                log_p_mass = - (len_diff ** 2) / (2.0 * (sigma_nom ** 2))
                length_logits = length_logits + lambda_mass * log_p_mass

        k_cand = max(1, min(top_k_lengths, length_logits.shape[-1]))

        if hybrid_beam:
            K = k_cand
            S = max(1, int(num_samples_per_length))
            topk = torch.topk(length_logits, k=K, dim=-1)
            topk_classes = topk.indices  # (B, K)
            cand_lengths = clamp_length(class_to_length(topk_classes))  # (B, K)
            cand_lengths_beam = cand_lengths.unsqueeze(2).repeat(1, 1, S).reshape(batch_size, K * S)
            cand_lengths_flat = cand_lengths_beam.reshape(-1)

            length_log_probs = F.log_softmax(length_logits, dim=-1)
            cand_lp = length_log_probs.gather(-1, topk_classes)  # (B, K)
            cand_length_log_probs = cand_lp.unsqueeze(2).repeat(1, 1, S).reshape(-1)

            K_total = K * S
            precursor_mass_exp = precursor_mass.repeat_interleave(K_total, dim=0)
            precursor_charge_exp = precursor_charge.repeat_interleave(K_total, dim=0)
            spectrum_emb_peaks_exp = spectrum_emb_peaks.repeat_interleave(K_total, dim=0)
            peak_mask_exp = peak_mask.repeat_interleave(K_total, dim=0)
            mz_array_exp = mz_array.repeat_interleave(K_total, dim=0)
            intensity_array_exp = intensity_array.repeat_interleave(K_total, dim=0)
            spectrum_mask_exp = spectrum_mask.repeat_interleave(K_total, dim=0)

            stoch_temp = 0.7 if temperature <= 0.05 else temperature
            temp_per_k = [0.0 if s == 0 else stoch_temp for s in range(S)]
            temp_pattern = torch.tensor(temp_per_k * K, device=device, dtype=torch.float32)
            sample_temperature = temp_pattern.repeat(batch_size).view(-1, 1)
        elif k_cand == 1:
            length_classes = length_logits.argmax(dim=-1)
            cand_lengths_flat = clamp_length(class_to_length(length_classes))
            K = 1
            length_log_probs = F.log_softmax(length_logits, dim=-1)
            cand_length_log_probs = length_log_probs.gather(-1, length_classes.unsqueeze(-1)).squeeze(-1)
            precursor_mass_exp = precursor_mass
            precursor_charge_exp = precursor_charge
            spectrum_emb_peaks_exp = spectrum_emb_peaks
            peak_mask_exp = peak_mask
            mz_array_exp = mz_array
            intensity_array_exp = intensity_array
            spectrum_mask_exp = spectrum_mask
        else:
            topk = torch.topk(length_logits, k=k_cand, dim=-1)
            topk_classes = topk.indices  # (B, K)
            cand_lengths = clamp_length(class_to_length(topk_classes))  # (B, K)
            cand_lengths_flat = cand_lengths.reshape(-1)  # (B * K,)
            K = k_cand
            length_log_probs = F.log_softmax(length_logits, dim=-1)
            cand_length_log_probs = length_log_probs.gather(-1, topk_classes).reshape(-1)  # (B * K,)

            # Parallelize across candidates via batch interleave
            precursor_mass_exp = precursor_mass.repeat_interleave(K, dim=0)
            precursor_charge_exp = precursor_charge.repeat_interleave(K, dim=0)
            spectrum_emb_peaks_exp = spectrum_emb_peaks.repeat_interleave(K, dim=0)
            peak_mask_exp = peak_mask.repeat_interleave(K, dim=0)
            mz_array_exp = mz_array.repeat_interleave(K, dim=0)
            intensity_array_exp = intensity_array.repeat_interleave(K, dim=0)
            spectrum_mask_exp = spectrum_mask.repeat_interleave(K, dim=0)

    if (not hybrid_beam) and (not implicit_length):
        S = max(1, int(num_samples_per_length))
        if S > 1:
            cand_lengths_flat = cand_lengths_flat.repeat_interleave(S, dim=0)
            cand_length_log_probs = cand_length_log_probs.repeat_interleave(S, dim=0)
            precursor_mass_exp = precursor_mass_exp.repeat_interleave(S, dim=0)
            precursor_charge_exp = precursor_charge_exp.repeat_interleave(S, dim=0)
            spectrum_emb_peaks_exp = spectrum_emb_peaks_exp.repeat_interleave(S, dim=0)
            peak_mask_exp = peak_mask_exp.repeat_interleave(S, dim=0)
            mz_array_exp = mz_array_exp.repeat_interleave(S, dim=0)
            intensity_array_exp = intensity_array_exp.repeat_interleave(S, dim=0)
            spectrum_mask_exp = spectrum_mask_exp.repeat_interleave(S, dim=0)
            K_total = K * S
        else:
            K_total = K

    total_samples = batch_size * K_total
    max_len = int(cand_lengths_flat.max().item())
    active_mask = (
        torch.ones((total_samples, max_len), dtype=torch.bool, device=device)
        if implicit_length
        else length_to_active_mask(cand_lengths_flat, max_len)
    )
    target_residue_mass_exp = (precursor_mass_exp - M_H2O).clamp(min=0.0)

    # Build mass lookup tables
    num_classes = decoder.head.weight.shape[0] if hasattr(decoder, "head") else 30
    mass_table = torch.zeros(num_classes, device=device, dtype=torch.float32)
    for token, idx in vocabulary.items():
        if token in AA_MASSES_DICT and idx < num_classes:
            mass_table[idx] = AA_MASSES_DICT[token]

    full_mass_table = torch.zeros(
        max(vocabulary.values()) + 1, device=device, dtype=torch.float32
    )
    for token, idx in vocabulary.items():
        if token in AA_MASSES_DICT:
            full_mass_table[idx] = AA_MASSES_DICT[token]

    # Precompute valid single and pairwise AA masses for multi-step knapsack guidance
    valid_masses_list = sorted(set([v for k, v in AA_MASSES_DICT.items() if len(k) == 1 and v > 0]))
    valid_aa_masses = torch.tensor(valid_masses_list, dtype=torch.float32, device=device)
    min_aa_mass = float(valid_aa_masses.min().item())
    max_aa_mass = float(valid_aa_masses.max().item())
    pairs_2 = (valid_aa_masses.unsqueeze(0) + valid_aa_masses.unsqueeze(1)).view(-1).unique()

    if (not hybrid_beam) and (not implicit_length):
        # Multi-candidate sampling temperatures: candidate 0 is greedy MAP, 1..S-1 are stochastic
        if S > 1:
            sample_idx = torch.arange(total_samples, device=device) % S
            sample_temperature = torch.where(
                sample_idx == 0,
                torch.tensor(temperature, device=device),
                torch.tensor(0.7 if temperature <= 0.05 else temperature, device=device),
            ).view(-1, 1)
        else:
            sample_temperature = temperature

    # 3. Initialize noisy candidate sequences
    x_t = _initialize_noisy_sequence(
        total_samples,
        max_len,
        vocabulary,
        device,
        noising_scheme,
        cand_lengths_flat,
    )

    time_grid = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
    sample_step = (
        inference_sample_mask if noising_scheme == "mask" else inference_sample_uniform
    )

    # Pre-cache conditioners outside integration loop
    if guidance_scale != 1.0:
        cond_conditioner = guidance(
            spectrum_emb_peaks_exp, guidance_prob=0.0, need_guidance=False
        )
        uncond_conditioner = guidance.unconditional.view(1, 1, -1).expand_as(
            spectrum_emb_peaks_exp
        )
    else:
        cond_conditioner = guidance(
            spectrum_emb_peaks_exp, guidance_prob=0.0, need_guidance=False
        )
        uncond_conditioner = None

    seq_padding_mask = (~active_mask if mask_self_attention else None) if not implicit_length else None

    # 4. Discrete flow matching reverse integration
    last_logits = None
    step0_il_lp = None
    need_cand_feats = (return_all_candidates or (reranker is not None)) and (K_total > 1) and (not implicit_length)
    i_id_voc = vocabulary.get("I", -1)
    l_id_voc = vocabulary.get("L", -1)
    unmask_log_probs = torch.zeros(x_t.shape, device=device, dtype=torch.float32)
    has_unmask_lp = (noising_scheme == "mask") and (num_steps > 0)
    for step in range(num_steps):
        t_scalar = step / num_steps
        delta_t = 1.0 / num_steps
        t = torch.full((total_samples,), t_scalar, device=device)
        kt, kt_derivative = scheduler(t)
        t_next = torch.full((total_samples,), min(1.0, (step + 1) / num_steps), device=device)
        kt_next, _ = scheduler(t_next)

        if guidance_scale > 1.0 and uncond_conditioner is not None:
            cond_logits = decoder(
                t,
                precursor_mass_exp,
                precursor_charge_exp,
                cond_conditioner,
                x_t,
                cand_lengths_flat,
                peak_mask_exp,
                seq_padding_mask,
            )
            uncond_logits = decoder(
                t,
                precursor_mass_exp,
                precursor_charge_exp,
                uncond_conditioner,
                x_t,
                cand_lengths_flat,
                peak_mask_exp,
                seq_padding_mask,
            )
            logits = uncond_logits + guidance_scale * (cond_logits - uncond_logits)
        else:
            logits = decoder(
                t,
                precursor_mass_exp,
                precursor_charge_exp,
                cond_conditioner,
                x_t,
                cand_lengths_flat,
                peak_mask_exp,
                seq_padding_mask,
            )

        if esm_guidance_helper is not None and esm_guidance_scale > 0.0:
            if esm_mode == "in_loop":
                esm_logits = esm_guidance_helper.compute_guided_logits(x_t, active_mask)
                logits = logits + esm_guidance_scale * esm_logits.to(logits.dtype)
            elif esm_mode == "late_stage" and t_scalar >= esm_late_stage_t:
                ramp = (t_scalar - esm_late_stage_t) / max(1e-4, 1.0 - esm_late_stage_t)
                current_scale = esm_guidance_scale * ramp
                esm_logits = esm_guidance_helper.compute_guided_logits(x_t, active_mask)
                logits = logits + current_scale * esm_logits.to(logits.dtype)

        last_logits = logits
        raw_step_logits = logits
        if step == 0 and need_cand_feats:
            p0 = F.softmax(raw_step_logits.float(), dim=-1)
            if i_id_voc >= 0 and l_id_voc >= 0 and max(i_id_voc, l_id_voc) < p0.shape[-1]:
                il_p0 = p0[:, :, i_id_voc] + p0[:, :, l_id_voc]
                p0[:, :, i_id_voc] = il_p0
                p0[:, :, l_id_voc] = il_p0
            step0_il_lp = torch.log(p0.clamp(min=1e-12))
        if use_knapsack_filter:
            logits = knapsack_filter_logits_vectorized(
                logits=raw_step_logits,
                x_t=x_t,
                target_residue_mass=target_residue_mass_exp,
                active_mask=active_mask,
                mask_id=mask_token_id,
                mass_table=mass_table,
                full_mass_table=full_mass_table,
                tol=knapsack_tol_da,
                valid_aa_masses=valid_aa_masses,
                pairs_2=pairs_2,
                min_aa_mass=min_aa_mass,
                max_aa_mass=max_aa_mass,
                reachability_dp=reachability_dp,
                use_exact_dp=use_exact_dp_knapsack,
                guidance_penalty=knapsack_guidance_penalty,
                noising_scheme=noising_scheme,
                vocabulary=vocabulary,
            )
        elif enforce_ptm_grammar:
            logits = apply_positional_ptm_grammar(
                logits=raw_step_logits,
                active_mask=active_mask,
                mass_table=mass_table,
                vocabulary=vocabulary,
            )

        confidence_bonus = None
        if use_peak_evidence and mz_array_exp is not None and noising_scheme == "mask":
            is_committed = (x_t != mask_token_id) & active_mask
            x_1_cand = torch.where(is_committed, x_t, logits.argmax(dim=-1))
            cand_masses = full_mass_table[x_1_cand.clamp(0, len(full_mass_table) - 1)] * active_mask.float()
            b_masses = cand_masses.cumsum(dim=-1) + M_H
            valid_peaks = ~spectrum_mask_exp

            nterm_ids_cb = [idx for tok, idx in vocabulary.items() if tok in N_TERM_MODIFICATIONS]
            has_nt_cb = torch.zeros(x_1_cand.size(0), dtype=torch.bool, device=device)
            if x_1_cand.size(1) > 0 and nterm_ids_cb:
                for nid in nterm_ids_cb:
                    has_nt_cb |= (x_1_cand[:, 0] == nid) & active_mask[:, 0]
            pos_cb = torch.arange(x_1_cand.size(1), device=device).unsqueeze(0)
            eff_len_cb = active_mask.sum(dim=-1, keepdim=True)
            valid_bond_cb = (pos_cb >= has_nt_cb.long().unsqueeze(1)) & (pos_cb < (eff_len_cb - 1))

            sub_len = min(120, mz_array_exp.shape[1])
            mz_sub = mz_array_exp[:, :sub_len]
            valid_sub = valid_peaks[:, :sub_len]

            b_diff = (mz_sub.unsqueeze(1) - b_masses.unsqueeze(-1)).abs()
            b_match = (b_diff <= tolerance_da) & valid_sub.unsqueeze(1)
            has_b = b_match.any(dim=-1) & valid_bond_cb

            y_masses = target_residue_mass_exp.unsqueeze(-1) - (b_masses - M_H) + M_H2O + M_H
            y_diff = (mz_sub.unsqueeze(1) - y_masses.unsqueeze(-1)).abs()
            y_match = (y_diff <= tolerance_da) & valid_sub.unsqueeze(1)
            has_y = y_match.any(dim=-1) & valid_bond_cb

            confidence_bonus = torch.where((has_b | has_y) & active_mask, 0.25, 0.0)

        if noising_scheme == "mask":
            step_filter_fn = None
            if use_knapsack_filter and use_sequential_knapsack:
                def step_filter_fn(
                    sub_logits: torch.Tensor,
                    sub_xt: torch.Tensor,
                    active_rows: torch.Tensor,
                ) -> torch.Tensor:
                    return knapsack_filter_logits_vectorized(
                        logits=sub_logits,
                        x_t=sub_xt,
                        target_residue_mass=target_residue_mass_exp[active_rows],
                        active_mask=active_mask[active_rows],
                        mask_id=mask_token_id,
                        mass_table=mass_table,
                        full_mass_table=full_mass_table,
                        tol=knapsack_tol_da,
                        valid_aa_masses=valid_aa_masses,
                        pairs_2=pairs_2,
                        min_aa_mass=min_aa_mass,
                        max_aa_mass=max_aa_mass,
                        reachability_dp=reachability_dp,
                        use_exact_dp=use_exact_dp_knapsack,
                        guidance_penalty=knapsack_guidance_penalty,
                        noising_scheme=noising_scheme,
                        vocabulary=vocabulary,
                    )

            x_t = inference_sample_mask(
                kt,
                kt_derivative,
                x_t,
                raw_step_logits if step_filter_fn is not None else logits,
                vocabulary,
                delta_t,
                active_mask=active_mask,
                temperature=sample_temperature,
                strategy=decoding_strategy,
                kt_next=kt_next,
                eta=eta,
                is_final_step=(step == num_steps - 1),
                confidence_bonus=confidence_bonus,
                t_scalar=t_scalar,
                step_filter_fn=step_filter_fn,
                step_log_probs=unmask_log_probs,
                raw_logits_for_lp=raw_step_logits,
            )
        else:
            x_t = inference_sample_uniform(
                kt,
                kt_derivative,
                x_t,
                logits,
                vocabulary,
                delta_t,
                active_mask=active_mask,
                temperature=sample_temperature,
                eta=eta,
                is_final_step=(step == num_steps - 1),
            )
        x_t = apply_length_padding(x_t, cand_lengths_flat, pad_id)

    # Final knapsack resolution:
    if noising_scheme == "uniform":
        if use_post_mass_snap and (use_sequential_knapsack or use_knapsack_filter):
            x_t = resolve_uniform_knapsack(
                x_t=x_t,
                logits=last_logits if last_logits is not None else logits,
                active_mask=active_mask,
                target_residue_mass=target_residue_mass_exp,
                mass_table=mass_table,
                full_mass_table=full_mass_table,
                tol=knapsack_tol_da,
                valid_aa_masses=valid_aa_masses,
                pairs_2=pairs_2,
                vocabulary=vocabulary,
            )
    else:
        x_t_before_post = x_t.clone()
        # Final unmasking safety: if any active position is still masked, unmask via sequential knapsack
        mask_token_id = vocabulary.get("<mask_token>", vocabulary.get("<mask" + ">"))
        if mask_token_id is not None and last_logits is not None:
            rem_mask = (x_t == mask_token_id) & active_mask
            if rem_mask.any():
                if implicit_length:
                    x_t[rem_mask] = last_logits.argmax(dim=-1)[rem_mask]
                elif use_sequential_knapsack:
                    x_t = resolve_sequential_knapsack(
                        x_t=x_t,
                        logits=last_logits,
                        active_mask=active_mask,
                        target_residue_mass=target_residue_mass_exp,
                        mask_id=mask_token_id,
                        mass_table=mass_table,
                        full_mass_table=full_mass_table,
                        tol=knapsack_tol_da,
                        valid_aa_masses=valid_aa_masses,
                        pairs_2=pairs_2,
                        min_aa_mass=min_aa_mass,
                        max_aa_mass=max_aa_mass,
                        reachability_dp=reachability_dp,
                        use_exact_dp=use_exact_dp_knapsack,
                        guidance_penalty=knapsack_guidance_penalty,
                        vocabulary=vocabulary,
                    )
                elif use_knapsack_filter:
                    final_logits = knapsack_filter_logits_vectorized(
                        logits=last_logits.clone(),
                        x_t=x_t,
                        target_residue_mass=target_residue_mass_exp,
                        active_mask=active_mask,
                        mask_id=mask_token_id,
                        mass_table=mass_table,
                        full_mass_table=full_mass_table,
                        tol=knapsack_tol_da,
                        valid_aa_masses=valid_aa_masses,
                        pairs_2=pairs_2,
                        min_aa_mass=min_aa_mass,
                        max_aa_mass=max_aa_mass,
                        reachability_dp=reachability_dp,
                        use_exact_dp=use_exact_dp_knapsack,
                        guidance_penalty=knapsack_guidance_penalty,
                        noising_scheme=noising_scheme,
                        vocabulary=vocabulary,
                    )
                    x_t[rem_mask] = final_logits.argmax(dim=-1)[rem_mask]
                else:
                    x_t[rem_mask] = last_logits.argmax(dim=-1)[rem_mask]

        if last_logits is not None and use_knapsack_filter and use_post_mass_snap and not implicit_length:
            x_t = resolve_uniform_knapsack(
                x_t=x_t,
                logits=last_logits,
                active_mask=active_mask,
                target_residue_mass=target_residue_mass_exp,
                mass_table=mass_table,
                full_mass_table=full_mass_table,
                tol=knapsack_tol_da,
                valid_aa_masses=valid_aa_masses,
                pairs_2=pairs_2,
                vocabulary=vocabulary,
            )
        if has_unmask_lp and last_logits is not None:
            changed_post = (x_t != x_t_before_post) & active_mask
            if changed_post.any():
                final_raw_lp = F.log_softmax(last_logits.float(), dim=-1)
                tok_post = x_t.clamp(0, final_raw_lp.shape[-1] - 1)
                lp_post = final_raw_lp.gather(-1, tok_post.unsqueeze(-1)).squeeze(-1)
                unmask_log_probs[changed_post] = lp_post[changed_post]

    # 5. Candidate scoring & beam selection
    if last_logits is not None:
        is_non_pad = ((x_t != pad_id) & (x_t != mask_token_id)) if implicit_length else active_mask
        eff_lens = is_non_pad.sum(dim=-1).float().clamp(min=1.0) if implicit_length else cand_lengths_flat.float().clamp(min=1.0)

        # Mass error: |sum m(aa) - (M_prec - M_H2O)|
        seq_masses = (
            full_mass_table[x_t.clamp(0, len(full_mass_table) - 1)] * is_non_pad.float()
        ).sum(dim=-1)
        target_residue_mass = target_residue_mass_exp
        delta_m = (seq_masses - target_residue_mass).abs()

        # Relative PPM mass error (in 100 ppm units)
        relative_mass_error = (delta_m / target_residue_mass.clamp(min=1.0)) * 1e4

        # Spectral log-likelihood: true unmask-time conditional log P(Y_i | X_{t(i)}, Spectrum)
        if has_unmask_lp:
            token_log_probs = unmask_log_probs * is_non_pad.float()
        else:
            log_probs = F.log_softmax(last_logits, dim=-1)
            token_indices = x_t.clamp(min=0, max=last_logits.shape[-1] - 1)
            token_log_probs = log_probs.gather(
                dim=-1, index=token_indices.unsqueeze(-1)
            ).squeeze(-1)
            token_log_probs = token_log_probs * is_non_pad.float()
        mean_log_prob = token_log_probs.sum(dim=-1) / (eff_lens ** length_norm_exponent)
        lp_masked_hi = token_log_probs.masked_fill(~is_non_pad, 1e4)
        sorted_tok_lp, _ = torch.sort(lp_masked_hi, dim=-1)
        min1_unmask_lp = sorted_tok_lp[:, 0].clamp(min=-10.0)
        min2_unmask_lp = torch.where(
            eff_lens >= 2.0,
            0.5 * (sorted_tok_lp[:, 0] + sorted_tok_lp[:, 1]),
            sorted_tok_lp[:, 0],
        ).clamp(min=-10.0)

        # Explained spectral intensity from theoretical b/y fragment matching
        frag_components = {}
        if beta > 0.0 or return_all_candidates or (reranker is not None):
            frag_out = compute_fragment_matching_scores(
                x_t=x_t,
                active_mask=is_non_pad,
                mz_array_exp=mz_array_exp,
                intensity_array_exp=intensity_array_exp,
                spectrum_mask_exp=spectrum_mask_exp,
                vocabulary=vocabulary,
                tolerance_ppm=tolerance_ppm,
                tolerance_da=tolerance_da,
                use_composite_ladders=use_composite_ladders,
                return_components=(return_all_candidates or (reranker is not None)),
            )
            if isinstance(frag_out, dict):
                frag_score = frag_out["frag_score"]
                frag_components = frag_out
            else:
                frag_score = frag_out
        else:
            frag_score = torch.zeros(total_samples, device=device)

        # Optional enzymatic C-terminal cleavage prior (Evidence-conditioned)
        terminal_bonus = compute_terminal_prior(
            x_t=x_t,
            cand_lengths=eff_lens.long() if implicit_length else cand_lengths_flat,
            vocabulary=vocabulary,
            enzyme=(enzyme if trypsin_prior else None),
            mz_array_exp=mz_array_exp,
            spectrum_mask_exp=spectrum_mask_exp,
            tolerance_da=tolerance_da,
        )

        esm_rerank_score = torch.zeros(total_samples, device=device)
        if esm_guidance_helper is not None and esm_mode == "rerank" and esm_guidance_scale > 0.0:
            esm_rerank_score = esm_guidance_helper.compute_sequence_log_likelihood(x_t, is_non_pad)

        # Bayesian Joint Posterior Score:
        # length_weight * log P(L | S) + mean_i log P(Y_i | S, L) - alpha * mass_error + beta * frag_score + prior + esm_score
        score = (
            length_weight * cand_length_log_probs
            + mean_log_prob
            - alpha * relative_mass_error
            + beta * frag_score
            + terminal_weight * terminal_bonus
            + esm_guidance_scale * esm_rerank_score
        )
        if K_total > 1:
            is_valid_mass = (delta_m <= knapsack_tol_da).view(batch_size, K_total)
            has_valid_cand = is_valid_mass.any(dim=-1, keepdim=True)
            mass_penalty = torch.where(
                has_valid_cand & (~is_valid_mass),
                torch.tensor(-1000.0, device=device),
                torch.tensor(0.0, device=device),
            ).view(-1)
            score = score + mass_penalty
    else:
        score = torch.zeros(total_samples, device=device)

    contrastive_features_np = None
    cached_seqs_2d = None
    if need_cand_feats and (last_logits is not None) and (
        compute_contrastive_features or getattr(reranker, "expects_contrastive_features", False)
    ):
        cond_base = cond_conditioner[::K_total]
        pmask_base = peak_mask_exp[::K_total]
        contrastive_features_np, cached_seqs_2d = compute_contrastive_rerank_features_gpu(
            x_t=x_t,
            is_non_pad=is_non_pad,
            cand_lengths_flat=cand_lengths_flat,
            cand_length_log_probs=cand_length_log_probs,
            mean_log_prob=mean_log_prob,
            min1_unmask_lp=min1_unmask_lp,
            min2_unmask_lp=min2_unmask_lp,
            step0_il_lp=step0_il_lp,
            delta_m=delta_m,
            frag_score=frag_score,
            frag_components=frag_components,
            terminal_bonus=terminal_bonus,
            mz_array=mz_array,
            intensity_array=intensity_array,
            spectrum_mask=spectrum_mask,
            precursor_mass=precursor_mass,
            precursor_charge=precursor_charge,
            cond_conditioner_base=cond_base,
            peak_mask_base=pmask_base,
            decoder=decoder,
            vocabulary=vocabulary,
            full_mass_table=full_mass_table,
            batch_size=batch_size,
            K_total=K_total,
            knapsack_tol_da=knapsack_tol_da,
        )

    default_score = score
    if reranker is not None and K_total > 1 and last_logits is not None:
        if getattr(reranker, "expects_contrastive_features", False) and contrastive_features_np is not None:
            rr_sc_np = reranker.score_numpy(contrastive_features_np)
        else:
            from inference.reranker import extract_candidate_features
            if cached_seqs_2d is None:
                all_s = decode_tokens(x_t, vocabulary)
                cached_seqs_2d = [all_s[i * K_total : (i + 1) * K_total] for i in range(batch_size)]
            recs_tmp = []
            for i in range(batch_size):
                p_m = float(precursor_mass[i].item())
                res_m = max(1.0, p_m - M_H2O)
                c_dm = delta_m.view(batch_size, K_total)[i].detach().cpu().tolist()
                recs_tmp.append(
                    {
                        "target": "",
                        "precursor_mass": p_m,
                        "candidates": cached_seqs_2d[i],
                        "cand_lengths": cand_lengths_flat.view(batch_size, K_total)[i].detach().cpu().tolist(),
                        "cand_length_log_prob": cand_length_log_probs.view(batch_size, K_total)[i].detach().cpu().tolist(),
                        "mean_log_prob": mean_log_prob.view(batch_size, K_total)[i].detach().cpu().tolist(),
                        "frag_score": frag_score.view(batch_size, K_total)[i].detach().cpu().tolist(),
                        "explained_intensity": (
                            frag_components["explained_intensity"].view(batch_size, K_total)[i].detach().cpu().tolist()
                            if "explained_intensity" in frag_components
                            else [0.0] * K_total
                        ),
                        "theo_coverage": (
                            frag_components["theo_coverage"].view(batch_size, K_total)[i].detach().cpu().tolist()
                            if "theo_coverage" in frag_components
                            else [0.0] * K_total
                        ),
                        "ladder_score": (
                            frag_components["ladder_score"].view(batch_size, K_total)[i].detach().cpu().tolist()
                            if "ladder_score" in frag_components
                            else [0.0] * K_total
                        ),
                        "ion_balance": (
                            frag_components["ion_balance"].view(batch_size, K_total)[i].detach().cpu().tolist()
                            if "ion_balance" in frag_components
                            else [0.0] * K_total
                        ),
                        "unmatched_penalty": (
                            frag_components["unmatched_penalty"].view(batch_size, K_total)[i].detach().cpu().tolist()
                            if "unmatched_penalty" in frag_components
                            else [0.0] * K_total
                        ),
                        "term_bonus": terminal_bonus.view(batch_size, K_total)[i].detach().cpu().tolist(),
                        "ppm_error": [(abs(float(dm)) / res_m) * 1e6 for dm in c_dm],
                    }
                )
            f16, _ = extract_candidate_features(recs_tmp)
            rr_sc_np = reranker.score_numpy(f16)
        score = torch.from_numpy(rr_sc_np).to(device=device, dtype=torch.float32).view(-1)

    all_candidates_data = None
    if return_all_candidates:
        if cached_seqs_2d is not None:
            seqs_by_spec = cached_seqs_2d
        else:
            all_seqs_flat = decode_tokens(x_t, vocabulary)
            seqs_by_spec = [
                all_seqs_flat[i * K_total : (i + 1) * K_total]
                for i in range(batch_size)
            ]
        all_candidates_data = {
            "sequences": seqs_by_spec,
            "scores": default_score.view(batch_size, K_total).detach().cpu(),
            "reranker_scores": score.view(batch_size, K_total).detach().cpu(),
            "contrastive_features": (
                torch.from_numpy(contrastive_features_np)
                if contrastive_features_np is not None
                else None
            ),
            "cand_lengths": cand_lengths_flat.view(batch_size, K_total).detach().cpu(),
            "cand_length_log_probs": (
                cand_length_log_probs.view(batch_size, K_total).detach().cpu()
                if last_logits is not None
                else torch.zeros((batch_size, K_total))
            ),
            "mean_log_prob": (
                mean_log_prob.view(batch_size, K_total).detach().cpu()
                if last_logits is not None
                else torch.zeros((batch_size, K_total))
            ),
            "delta_m": (
                delta_m.view(batch_size, K_total).detach().cpu()
                if last_logits is not None
                else torch.zeros((batch_size, K_total))
            ),
            "relative_mass_error": (
                relative_mass_error.view(batch_size, K_total).detach().cpu()
                if last_logits is not None
                else torch.zeros((batch_size, K_total))
            ),
            "frag_score": (
                frag_score.view(batch_size, K_total).detach().cpu()
                if last_logits is not None
                else torch.zeros((batch_size, K_total))
            ),
            "explained_intensity": (
                frag_components["explained_intensity"].view(batch_size, K_total).detach().cpu()
                if "explained_intensity" in frag_components
                else torch.zeros((batch_size, K_total))
            ),
            "theo_coverage": (
                frag_components["theo_coverage"].view(batch_size, K_total).detach().cpu()
                if "theo_coverage" in frag_components
                else torch.zeros((batch_size, K_total))
            ),
            "ladder_score": (
                frag_components["ladder_score"].view(batch_size, K_total).detach().cpu()
                if "ladder_score" in frag_components
                else torch.zeros((batch_size, K_total))
            ),
            "ion_balance": (
                frag_components["ion_balance"].view(batch_size, K_total).detach().cpu()
                if "ion_balance" in frag_components
                else torch.zeros((batch_size, K_total))
            ),
            "unmatched_penalty": (
                frag_components["unmatched_penalty"].view(batch_size, K_total).detach().cpu()
                if "unmatched_penalty" in frag_components
                else torch.zeros((batch_size, K_total))
            ),
            "terminal_bonus": (
                terminal_bonus.view(batch_size, K_total).detach().cpu()
                if last_logits is not None
                else torch.zeros((batch_size, K_total))
            ),
        }

    if K_total > 1:
        score_2d = score.view(batch_size, K_total)
        best_k = score_2d.argmax(dim=-1)  # (B,)

        batch_idx = torch.arange(batch_size, device=device)
        best_indices = batch_idx * K_total + best_k

        selected_x_t = x_t[best_indices]
        selected_lengths = cand_lengths_flat[best_indices]
        selected_scores = score_2d.gather(dim=-1, index=best_k.unsqueeze(-1)).squeeze(-1)
    else:
        selected_x_t = x_t
        selected_lengths = cand_lengths_flat
        selected_scores = score

    sequences = decode_tokens(selected_x_t, vocabulary)
    if implicit_length:
        selected_lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long, device=device)
    if return_all_candidates:
        if return_scores:
            return selected_x_t, selected_lengths, sequences, selected_scores, all_candidates_data
        return selected_x_t, selected_lengths, sequences, all_candidates_data
    if return_scores:
        return selected_x_t, selected_lengths, sequences, selected_scores
    return selected_x_t, selected_lengths, sequences
