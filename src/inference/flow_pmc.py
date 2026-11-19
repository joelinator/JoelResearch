"""
Unified End-to-End Discrete Flow + Exact CUDA Top-S Knapsack PMC + Symmetric Verifier + LOO Gibbs Engine.

Implements the canonical DFlowNovo decoding pipeline on the pretrained MassIVE-KB backbone:
  1. Single-Trajectory K-Step Absorbing CTMC Flow (`K=5`, 1 deterministic trajectory per length across
     top-K_L `KnapsackDP`-reachable lengths, `max_anchor_frac=0.72` pre-final anchor cap), recording
     unmask-time conditional logits `Z^{cond}` and caching `t=0` marginals.
  2. Exact I/L-Collapsed Top-S CUDA Viterbi Knapsack PMC (`ExactPMCDecoder`, `S=4` -> `C=16` candidates)
     with drift-compensated continuous `float64` verification and MAP-preserving elemental-isomer deduplication.
  3. Symmetric Forward-Inverse Cross-Attention Verification (`SpectralPeptideVerifier` reusing cached
     `SpectrumEncoder` peak embeddings + 39 generative/fragment features -> `CandidateReranker`).
  4. 1-Step Leave-One-Out (`t -> 1`) Isomer Gibbs Refinement (`apply_loo_isomer_gibbs_batch`) resolving
     early-unmasked `{D/N(deam), E/Q(deam)}` blind spots via pure neural `[loo_odds, t0_odds, verif_odds]`.
"""

from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn.functional as F

from data.constants import AA_MASSES_DICT, M_H2O, N_TERM_MODIFICATIONS
from data.lengths import apply_length_padding, clamp_length, class_to_length, length_to_active_mask
from flow_matching.sampling import inference_sample_mask
from flow_matching.scheduler import inverse_cosine_scheduler
from inference.knapsack_dp import ExactReachabilityDP
from inference.pmc_dp import ExactPMCDecoder
from inference.predict import (
    _initialize_noisy_sequence,
    compute_contrastive_rerank_features_gpu,
    compute_fragment_matching_scores,
    compute_terminal_prior,
    decode_tokens,
    knapsack_filter_logits_vectorized,
)
from inference.reranker import CandidateReranker, MASS_OK_COL
from model.spectral_verifier import SpectralPeptideVerifier

VERIFIER_FEATURE_NAMES: tuple[str, ...] = (
    "verif_logit",
    "verif_pool_prob",
    "verif_margin_vs_best_other",
    "verif_margin_vs_same_len_other",
    "ms2pip_spectral_angle",
    "ms2pip_sa_margin_vs_best_other",
    "ms2pip_cosine",
    "ms2pip_nterm_cosine",
    "ms2pip_max_pred_miss",
    "ms2pip_expected_missing_bonds",
)


def build_mass_tables(
    vocab: dict[str, int],
    num_out_classes: int,
    device: torch.device,
) -> dict[str, torch.Tensor | float | list[int]]:
    mass_table = torch.zeros(num_out_classes, device=device, dtype=torch.float32)
    full_mass_table = torch.zeros(max(vocab.values()) + 1, device=device, dtype=torch.float32)
    for tok, idx in vocab.items():
        if tok in AA_MASSES_DICT:
            full_mass_table[idx] = float(AA_MASSES_DICT[tok])
            if idx < num_out_classes:
                mass_table[idx] = float(AA_MASSES_DICT[tok])
    valid_masses_list = sorted(set(v for k, v in AA_MASSES_DICT.items() if len(k) == 1 and v > 0))
    valid_aa_masses = torch.tensor(valid_masses_list, dtype=torch.float32, device=device)
    min_aa_mass = float(valid_aa_masses.min().item())
    max_aa_mass = float(valid_aa_masses.max().item())
    pairs_2 = (valid_aa_masses.unsqueeze(0) + valid_aa_masses.unsqueeze(1)).view(-1).unique()
    nterm_ids = [vocab[t] for t in N_TERM_MODIFICATIONS if t in vocab]
    return {
        "mass_table": mass_table,
        "full_mass_table": full_mass_table,
        "valid_aa_masses": valid_aa_masses,
        "pairs_2": pairs_2,
        "min_aa_mass": min_aa_mass,
        "max_aa_mass": max_aa_mass,
        "nterm_ids": nterm_ids,
    }


@torch.no_grad()
def run_single_traj_flow_logits(
    *,
    num_steps: int,
    scheduler_fn,
    cand_lengths_k: torch.Tensor,
    p_mass_k: torch.Tensor,
    p_chg_k: torch.Tensor,
    cond_k: torch.Tensor,
    peak_mask_k: torch.Tensor,
    decoder,
    vocab: dict[str, int],
    mass_table: torch.Tensor,
    full_mass_table: torch.Tensor,
    valid_aa_masses: torch.Tensor,
    pairs_2: torch.Tensor,
    min_aa_mass: float,
    max_aa_mass: float,
    reachability_dp: ExactReachabilityDP,
    knapsack_tol_da: float = 0.10,
    max_anchor_frac_before_final: float = 0.72,
    decoding_strategy: str = "confidence",
    guidance_scale: float = 1.0,
    uncond_k: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Execute `num_steps` DFM reverse steps with 1 trajectory per candidate length.
    Returns `(cond_masked_logits, raw_step0_logits, x_greedy_flow)`.
    """
    device = cand_lengths_k.device
    N_k = cand_lengths_k.shape[0]
    L_max = int(cand_lengths_k.max().item())
    pad_id = vocab["<pad>"]
    mask_id = vocab.get("<mask_token>", vocab.get("<mask>"))
    active_mask_k = length_to_active_mask(cand_lengths_k, L_max)
    seq_pad_mask_k = ~active_mask_k
    target_res_k = (p_mass_k - M_H2O).clamp(min=0.0)
    use_cfg = (uncond_k is not None) and abs(float(guidance_scale) - 1.0) > 1e-6

    x_t = _initialize_noisy_sequence(N_k, L_max, vocab, device, "mask", cand_lengths_k)
    cond_masked_logits: torch.Tensor | None = None
    raw_step0_logits: torch.Tensor | None = None

    for step in range(num_steps):
        t_scalar = step / num_steps
        delta_t = 1.0 / num_steps
        t_vec = torch.full((N_k,), t_scalar, device=device, dtype=torch.float32)
        kt, kt_deriv = scheduler_fn(t_vec)
        next_frac = min(1.0, (step + 1) / num_steps)
        t_next = torch.full((N_k,), next_frac, device=device, dtype=torch.float32)
        kt_next, _ = scheduler_fn(t_next)
        if step < num_steps - 1 and max_anchor_frac_before_final < 1.0:
            kt_next = torch.clamp(kt_next, max=float(max_anchor_frac_before_final))

        is_currently_masked = (x_t == mask_id) & active_mask_k

        if use_cfg:
            logits_c = decoder(
                t_vec, p_mass_k, p_chg_k, cond_k, x_t, cand_lengths_k, peak_mask_k, seq_pad_mask_k
            )
            logits_u = decoder(
                t_vec, p_mass_k, p_chg_k, uncond_k, x_t, cand_lengths_k, peak_mask_k, seq_pad_mask_k
            )
            raw_logits = logits_u + float(guidance_scale) * (logits_c - logits_u)
        else:
            raw_logits = decoder(
                t_vec, p_mass_k, p_chg_k, cond_k, x_t, cand_lengths_k, peak_mask_k, seq_pad_mask_k
            )

        if step == 0:
            raw_step0_logits = raw_logits.float()
            cond_masked_logits = raw_logits.float().clone()
        else:
            cond_masked_logits = torch.where(
                is_currently_masked.unsqueeze(-1),
                raw_logits.float(),
                cond_masked_logits,
            )

        def _seq_filter_fn(r_log: torch.Tensor, cur_x: torch.Tensor, r_idx: torch.Tensor) -> torch.Tensor:
            return knapsack_filter_logits_vectorized(
                logits=r_log,
                x_t=cur_x,
                target_residue_mass=target_res_k[r_idx],
                active_mask=active_mask_k[r_idx],
                mask_id=mask_id,
                mass_table=mass_table,
                full_mass_table=full_mass_table,
                tol=knapsack_tol_da,
                valid_aa_masses=valid_aa_masses,
                pairs_2=pairs_2,
                min_aa_mass=min_aa_mass,
                max_aa_mass=max_aa_mass,
                reachability_dp=reachability_dp,
                use_exact_dp=True,
                guidance_penalty=None,
                noising_scheme="mask",
                vocabulary=vocab,
            )

        x_t = inference_sample_mask(
            kt,
            kt_deriv,
            x_t,
            raw_logits,
            vocab,
            delta_t,
            active_mask=active_mask_k,
            temperature=0.0,
            strategy=decoding_strategy,
            kt_next=kt_next,
            eta=0.0,
            is_final_step=(step == num_steps - 1),
            t_scalar=t_scalar,
            step_filter_fn=_seq_filter_fn,
        )
        x_t = apply_length_padding(x_t, cand_lengths_k, pad_id)

    return cond_masked_logits, raw_step0_logits, x_t


@torch.no_grad()
def compute_verifier_10_features_gpu(
    *,
    x_cand: torch.Tensor,            # (B * M, L_max)
    is_non_pad: torch.Tensor,        # (B * M, L_max) bool
    cand_lengths_flat: torch.Tensor, # (B * M,)
    delta_m: torch.Tensor,           # (B * M,)
    spec_peaks: torch.Tensor,        # (B, P, 512) cached SpectrumEncoder memory
    peak_mask: torch.Tensor,         # (B, P)
    mz_arr: torch.Tensor,            # (B, P)
    int_arr: torch.Tensor,           # (B, P)
    p_mass: torch.Tensor,            # (B,)
    p_chg: torch.Tensor,             # (B,)
    verifier: SpectralPeptideVerifier,
    vocab: dict[str, int],
    full_mass_table: torch.Tensor,
    nterm_ids: list[int],
    batch_size: int,
    num_cands: int,
    knapsack_tol_da: float = 0.10,
) -> np.ndarray:
    """
    Fully vectorized GPU computation of the 10 `SpectralPeptideVerifier` + MS2PIP features,
    reusing cached `spec_peaks` (zero extra `SpectrumEncoder` pass, zero Python loops).
    """
    device = x_cand.device
    B, M = int(batch_size), int(num_cands)
    L_max = int(x_cand.shape[1])

    # Normalize raw `C` to `C(cam)` if synonymous so token embeddings match `parse_peptide(decode_tokens(...))`
    c_id = vocab.get("C", -1)
    ccam_id = vocab.get("C(cam)", -1)
    c_seq = x_cand.clone()
    if c_id >= 0 and ccam_id >= 0 and abs(AA_MASSES_DICT.get("C", 0.0) - AA_MASSES_DICT.get("C(cam)", -1.0)) < 1e-4:
        c_seq = torch.where((c_seq == c_id) & is_non_pad, torch.full_like(c_seq, ccam_id), c_seq)

    c_act = is_non_pad.clone()
    empty_rows = ~c_act.any(dim=-1)
    if empty_rows.any() and L_max > 0:
        c_seq[empty_rows, 0] = vocab["A"]
        c_act[empty_rows, 0] = True

    spec_idx = torch.arange(B, device=device).repeat_interleave(M)
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.autocast(device_type=device.type if amp_enabled else "cpu", dtype=amp_dtype, enabled=amp_enabled):
        out = verifier.forward_candidates(
            seq_tokens=c_seq,
            active_mask=c_act,
            spec_idx=spec_idx,
            spec_peaks_emb=spec_peaks,
            spec_peak_mask=peak_mask,
            mz_arr=mz_arr,
            int_arr=int_arr,
            p_mass=p_mass,
            p_chg=p_chg,
            full_mass_table=full_mass_table,
            nterm_ids=nterm_ids,
            grouped_m=M,
        )

    vl = out["verif_logit"].float().view(B, M)
    sa = out["sa_sim"].float().view(B, M)
    cs = out["cos_sim"].float().view(B, M)
    nt = out["nterm_cos"].float().view(B, M)
    mm = out["max_pred_miss"].float().view(B, M)
    em = out["expected_missing_bonds"].float().view(B, M)

    c_lens = cand_lengths_flat.view(B, M)
    c_mok = delta_m.view(B, M) <= (float(knapsack_tol_da) + 5e-4)
    has_mok = c_mok.any(dim=-1, keepdim=True)
    valid_m = torch.where(has_mok, c_mok, torch.ones_like(c_mok))  # (B, M)

    # Pool softmax probability over mass-valid candidates
    vl_masked = vl.masked_fill(~valid_m, -1e9)
    vmax = vl_masked.max(dim=-1, keepdim=True).values
    exps = torch.where(valid_m, torch.exp((vl - vmax).clamp(-40.0, 0.0)), torch.zeros_like(vl))
    vprob = exps / exps.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    if M > 1:
        eye = torch.eye(M, dtype=torch.bool, device=device).unsqueeze(0)  # (1, M, M)
        other_valid = valid_m.unsqueeze(1) & (~eye)                       # (B, M, M)
        has_other = other_valid.any(dim=-1)                               # (B, M)

        vl_oth = vl.unsqueeze(1).expand(B, M, M).masked_fill(~other_valid, -1e9).max(dim=-1).values
        best_other_vl = torch.where(has_other, vl_oth, vl)

        sa_oth = sa.unsqueeze(1).expand(B, M, M).masked_fill(~other_valid, -1e9).max(dim=-1).values
        best_other_sa = torch.where(has_other, sa_oth, sa)

        same_len_other = other_valid & (c_lens.unsqueeze(2) == c_lens.unsqueeze(1))
        has_sl_other = same_len_other.any(dim=-1)
        vl_sl = vl.unsqueeze(1).expand(B, M, M).masked_fill(~same_len_other, -1e9).max(dim=-1).values
        best_sl_vl = torch.where(has_sl_other, vl_sl, vl)
    else:
        best_other_vl = vl
        best_other_sa = sa
        best_sl_vl = vl

    X10 = torch.stack(
        [
            vl,
            vprob,
            (vl - best_other_vl).clamp(-15.0, 15.0),
            (vl - best_sl_vl).clamp(-15.0, 15.0),
            sa,
            sa - best_other_sa,
            cs,
            nt,
            mm,
            em,
        ],
        dim=-1,
    )
    return X10.cpu().numpy().astype(np.float32)


@torch.no_grad()
def apply_loo_isomer_gibbs_batch(
    *,
    best_x: torch.Tensor,              # (B, L_max) selected top-1 token IDs
    best_lengths: torch.Tensor,        # (B,) active lengths of selected candidates
    best_len_slot: torch.Tensor,       # (B,) index in [0..K_L-1] for cached raw_step0_logits_bk
    raw_step0_logits_bk: torch.Tensor, # (B, K_L, L_max, V) cached t=0 logits from Stage 1 (0 extra passes!)
    spec_peaks: torch.Tensor,          # (B, P, 512) cached SpectrumEncoder memory
    peak_mask: torch.Tensor,           # (B, P)
    cond_base: torch.Tensor,           # (B, P, 512) cached guidance-conditioned memory
    mz_arr: torch.Tensor,              # (B, P)
    int_arr: torch.Tensor,             # (B, P)
    p_mass: torch.Tensor,              # (B,)
    p_chg: torch.Tensor,               # (B,)
    decoder,
    verifier: SpectralPeptideVerifier | None,
    vocab: dict[str, int],
    full_mass_table: torch.Tensor,
    nterm_ids: list[int],
    zero_param_gibbs: bool = False,
) -> torch.Tensor:
    """
    1-Step Leave-One-Out (`t -> 1`) Isomer Gibbs Refinement on `{D/N(deam), E/Q(deam)}` loci.
    Reuses cached `spec_peaks`, `cond_base`, and `raw_step0_logits_bk` (zero redundant encoder or t=0 passes!).
    """
    device = best_x.device
    B, L_max = best_x.shape
    if L_max == 0:
        return best_x

    pad_id = vocab["<pad>"]
    mask_id = vocab.get("<mask_token>", vocab.get("<mask>"))
    d_id, nd_id = vocab["D"], vocab["N(deam)"]
    e_id, qd_id = vocab["E"], vocab["Q(deam)"]
    c_id = vocab.get("C", -1)
    ccam_id = vocab.get("C(cam)", -1)

    # Canonicalize C -> C(cam) on active slots before context evaluation
    x_work = best_x.clone()
    pos_grid = torch.arange(L_max, device=device).unsqueeze(0)
    act_mask = pos_grid < best_lengths.unsqueeze(1)
    if c_id >= 0 and ccam_id >= 0 and abs(AA_MASSES_DICT.get("C", 0.0) - AA_MASSES_DICT.get("C(cam)", -1.0)) < 1e-4:
        x_work = torch.where((x_work == c_id) & act_mask, torch.full_like(x_work, ccam_id), x_work)
    x_work = torch.where(act_mask, x_work, torch.full_like(x_work, pad_id))

    is_dn = ((x_work == d_id) | (x_work == nd_id)) & act_mask
    is_eq = ((x_work == e_id) | (x_work == qd_id)) & act_mask
    is_locus = is_dn | is_eq

    locus_coords = torch.nonzero(is_locus, as_tuple=False)  # (Q, 2) -> [b_idx, p_idx]
    Q = int(locus_coords.shape[0])
    if Q == 0:
        return x_work

    sp_q = locus_coords[:, 0]
    pos_q = locus_coords[:, 1]
    is_q_type = is_eq[sp_q, pos_q]
    acid_ids = torch.where(is_q_type, torch.full_like(pos_q, e_id), torch.full_like(pos_q, d_id))
    deam_ids = torch.where(is_q_type, torch.full_like(pos_q, qd_id), torch.full_like(pos_q, nd_id))

    len_q = best_lengths[sp_q]
    act_q = act_mask[sp_q]
    q_arange = torch.arange(Q, device=device)

    seq_masked = x_work[sp_q].clone()
    seq_masked[q_arange, pos_q] = mask_id

    seq_acid = x_work[sp_q].clone()
    seq_acid[q_arange, pos_q] = acid_ids

    seq_deam = x_work[sp_q].clone()
    seq_deam[q_arange, pos_q] = deam_ids

    frac_clean = (1.0 - 1.0 / len_q.float().clamp(min=1.0)).clamp(0.05, 0.985)
    t_loo = inverse_cosine_scheduler(frac_clean).to(device=device, dtype=torch.float32)

    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.autocast(device_type=device.type if amp_enabled else "cpu", dtype=amp_dtype, enabled=amp_enabled):
        logits_loo = decoder(
            t_loo,
            p_mass[sp_q],
            p_chg[sp_q],
            cond_base[sp_q],
            seq_masked,
            len_q,
            peak_mask[sp_q],
            ~act_q,
        )
        if verifier is not None and not zero_param_gibbs:
            ver_seq_2q = torch.cat([seq_acid, seq_deam], dim=0)
            ver_act_2q = torch.cat([act_q, act_q], dim=0)
            ver_sp_2q = torch.cat([sp_q, sp_q], dim=0)
            ver_out = verifier.forward_candidates(
                seq_tokens=ver_seq_2q,
                active_mask=ver_act_2q,
                spec_idx=ver_sp_2q,
                spec_peaks_emb=spec_peaks,
                spec_peak_mask=peak_mask,
                mz_arr=mz_arr,
                int_arr=int_arr,
                p_mass=p_mass,
                p_chg=p_chg,
                full_mass_table=full_mass_table,
                nterm_ids=nterm_ids,
                grouped_m=0,
            )
            v_2q = ver_out["verif_logit"].float()
            ver_odds = v_2q[Q:] - v_2q[:Q]
        else:
            ver_odds = torch.zeros(Q, dtype=torch.float32, device=device)

    lp_loo_pos = F.log_softmax(logits_loo[q_arange, pos_q].float(), dim=-1)
    loo_odds = lp_loo_pos[q_arange, deam_ids] - lp_loo_pos[q_arange, acid_ids]

    # Reuse cached t=0 logits from Stage 1 (`raw_step0_logits_bk`) — 0 extra decoder passes!
    step0_sel = raw_step0_logits_bk[sp_q, best_len_slot[sp_q], pos_q].float()
    lp_t0_pos = F.log_softmax(step0_sel, dim=-1)
    t0_odds = lp_t0_pos[q_arange, deam_ids] - lp_t0_pos[q_arange, acid_ids]

    if zero_param_gibbs or verifier is None or int(verifier.gibbs_calibrated.item()) == 0:
        want_deam = loo_odds > 0.0
    else:
        odds_3d = torch.stack([loo_odds, t0_odds, ver_odds], dim=-1)
        probs_deam = verifier.predict_gibbs_deamidation_prob(odds_3d)
        want_deam = probs_deam > float(verifier.gibbs_prob_threshold.item())

    chosen_tok = torch.where(want_deam, deam_ids, acid_ids)
    x_out = x_work.clone()
    x_out[sp_q, pos_q] = chosen_tok
    return x_out


@torch.no_grad()
def decode_batch_flow_pmc(
    *,
    mz_arr: torch.Tensor,
    int_arr: torch.Tensor,
    p_mass: torch.Tensor,
    p_chg: torch.Tensor,
    mz_comp: torch.Tensor,
    spec_mask: torch.Tensor,
    spectrum_encoder,
    length_predictor,
    decoder,
    guidance,
    reachability_dp: ExactReachabilityDP,
    pmc_decoder: ExactPMCDecoder,
    vocab: dict[str, int],
    mass_info: dict,
    scheduler_fn,
    reranker: CandidateReranker | None = None,
    verifier: SpectralPeptideVerifier | None = None,
    num_steps: int = 5,
    top_k_lengths: int = 4,
    num_samples_per_length: int = 4,
    max_anchor_frac: float = 0.72,
    knapsack_tol_da: float = 0.10,
    collapse_elemental_isomers: bool = True,
    decoding_strategy: str = "confidence",
    guidance_scale: float = 1.0,
    trypsin_prior: bool = False,
    use_loo_gibbs: bool = True,
    zero_param_gibbs: bool = False,
    compute_contrastive_features: bool = True,
    return_records: bool = False,
    targets: list[str] | None = None,
) -> dict:
    """
    Execute unified batched DFlowNovo inference (`Flow-PMC` + optional `SpectralPeptideVerifier` + LOO Gibbs).
    """
    device = mz_arr.device
    B = int(mz_arr.shape[0])
    K_L = int(top_k_lengths)
    S = int(num_samples_per_length)
    K_total = K_L * S
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16

    mass_table = mass_info["mass_table"]
    full_mass_table = mass_info["full_mass_table"]
    valid_aa_masses = mass_info["valid_aa_masses"]
    pairs_2 = mass_info["pairs_2"]
    min_aa_mass = float(mass_info["min_aa_mass"])
    max_aa_mass = float(mass_info["max_aa_mass"])
    nterm_ids = mass_info["nterm_ids"]
    num_out_classes = int(mass_table.shape[0])
    i_id_voc = vocab.get("I", -1)
    l_id_voc = vocab.get("L", -1)

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # --- Stage 1: 1x SpectrumEncoder + K_L * K_steps Single-Trajectory Flow ---
    _sync()
    t0 = time.perf_counter()
    with torch.autocast(device_type=device.type if amp_enabled else "cpu", dtype=amp_dtype, enabled=amp_enabled):
        spec_cls, spec_peaks, peak_mask = spectrum_encoder(mz_arr, mz_comp, int_arr, spec_mask)
        length_logits = length_predictor(spec_cls, p_mass, p_chg)

        target_res_mass = (p_mass - M_H2O).clamp(min=0.0)
        num_len_classes = length_logits.shape[-1]
        reach_mask = torch.zeros_like(length_logits, dtype=torch.bool)
        for c in range(num_len_classes):
            Lc = class_to_length(c)
            reach_mask[:, c] = reachability_dp.is_length_reachable(Lc, target_res_mass)
        has_reach = reach_mask.any(dim=-1, keepdim=True)
        masked_len_logits = torch.where(has_reach & (~reach_mask), torch.tensor(-1e9, device=device), length_logits)

        length_lp_all = F.log_softmax(masked_len_logits.float(), dim=-1)
        topk_len = torch.topk(masked_len_logits, k=K_L, dim=-1)
        topk_classes = topk_len.indices
        cand_lengths_bk = clamp_length(class_to_length(topk_classes))
        cand_len_lp_bk = length_lp_all.gather(-1, topk_classes)

        cand_lengths_k = cand_lengths_bk.reshape(-1)
        cond_base = guidance(spec_peaks, guidance_prob=0.0, need_guidance=False)
        cond_k = cond_base.repeat_interleave(K_L, dim=0)
        peak_mask_k = peak_mask.repeat_interleave(K_L, dim=0)
        p_mass_k = p_mass.repeat_interleave(K_L, dim=0)
        p_chg_k = p_chg.repeat_interleave(K_L, dim=0)

        uncond_k = None
        if abs(float(guidance_scale) - 1.0) > 1e-6:
            uncond_k = guidance.unconditional.view(1, 1, -1).expand_as(cond_k)

        eff_anchor_cap = float(max_anchor_frac) if int(num_steps) >= 2 else 1.0
        cond_masked_logits_k, raw_step0_logits_k, x_greedy_k = run_single_traj_flow_logits(
            num_steps=int(num_steps),
            scheduler_fn=scheduler_fn,
            cand_lengths_k=cand_lengths_k,
            p_mass_k=p_mass_k,
            p_chg_k=p_chg_k,
            cond_k=cond_k,
            peak_mask_k=peak_mask_k,
            decoder=decoder,
            vocab=vocab,
            mass_table=mass_table,
            full_mass_table=full_mass_table,
            valid_aa_masses=valid_aa_masses,
            pairs_2=pairs_2,
            min_aa_mass=min_aa_mass,
            max_aa_mass=max_aa_mass,
            reachability_dp=reachability_dp,
            knapsack_tol_da=knapsack_tol_da,
            max_anchor_frac_before_final=eff_anchor_cap,
            decoding_strategy=decoding_strategy,
            guidance_scale=guidance_scale,
            uncond_k=uncond_k,
        )
    _sync()
    encoder_and_flow_sec = time.perf_counter() - t0

    L_max = int(cond_masked_logits_k.shape[1])
    raw_step0_logits_bk = raw_step0_logits_k.view(B, K_L, L_max, -1)

    # Single-trajectory L_top1 greedy flow prediction (reference)
    xg_top1 = x_greedy_k.view(B, K_L, L_max)[:, 0]
    cml_top1 = F.log_softmax(cond_masked_logits_k.view(B, K_L, L_max, -1)[:, 0], dim=-1)
    act_top1 = length_to_active_mask(cand_lengths_bk[:, 0], L_max)
    g_lp = (cml_top1.gather(-1, xg_top1.clamp(0, num_out_classes - 1).unsqueeze(-1)).squeeze(-1) * act_top1.float()).sum(
        dim=-1
    ) / cand_lengths_bk[:, 0].float().clamp(min=1.0)
    flow_greedy_l1_preds = decode_tokens(xg_top1, vocab)
    flow_greedy_l1_scores = (g_lp + 0.10 * cand_len_lp_bk[:, 0]).cpu().tolist()

    # Step-0 I/L-collapsed marginals for reranker features #7-#9
    p0 = F.softmax(raw_step0_logits_k.float(), dim=-1)
    if i_id_voc >= 0 and l_id_voc >= 0 and max(i_id_voc, l_id_voc) < p0.shape[-1]:
        il_p0 = p0[:, :, i_id_voc] + p0[:, :, l_id_voc]
        p0[:, :, i_id_voc] = il_p0
        p0[:, :, l_id_voc] = il_p0
    true_step0_il_lp_k = torch.log(p0.clamp(min=1e-12))

    # --- Stage 2: Exact Top-S CUDA Viterbi Knapsack PMC ---
    _sync()
    t_pmc0 = time.perf_counter()
    target_res_k = (p_mass_k - M_H2O).clamp(min=0.0)
    seqs_ks, tok_il_lp_ks, _ = pmc_decoder.decode_top_s(
        raw_logits=cond_masked_logits_k,
        lengths=cand_lengths_k,
        target_residue_mass=target_res_k,
        num_samples_per_length=S,
        tol_da=knapsack_tol_da,
        collapse_elemental_isomers=collapse_elemental_isomers,
    )
    _sync()
    pmc_dp_sec = time.perf_counter() - t_pmc0

    # --- Stage 3: Fragment + Symmetric Verifier Feature Extraction & Candidate Reranking ---
    _sync()
    t_fv0 = time.perf_counter()
    x_cand = seqs_ks.reshape(B * K_total, L_max)
    tok_lp_cand = tok_il_lp_ks.reshape(B * K_total, L_max)
    cand_lengths_flat = cand_lengths_bk.unsqueeze(2).expand(B, K_L, S).reshape(-1)
    cand_length_log_probs = cand_len_lp_bk.unsqueeze(2).expand(B, K_L, S).reshape(-1)
    is_non_pad = length_to_active_mask(cand_lengths_flat, L_max)
    eff_lens = cand_lengths_flat.float().clamp(min=1.0)

    total_log_prob = tok_lp_cand.sum(dim=-1)
    mean_log_prob = total_log_prob / eff_lens
    lp_masked_hi = tok_lp_cand.masked_fill(~is_non_pad, 1e4)
    sorted_tok_lp, _ = torch.sort(lp_masked_hi, dim=-1)
    min1_lp = sorted_tok_lp[:, 0].clamp(min=-10.0)
    min2_lp = torch.where(
        eff_lens >= 2.0,
        0.5 * (sorted_tok_lp[:, 0] + sorted_tok_lp[:, 1]),
        sorted_tok_lp[:, 0],
    ).clamp(min=-10.0)

    seq_masses = (full_mass_table[x_cand.clamp(0, len(full_mass_table) - 1)] * is_non_pad.float()).sum(dim=-1)
    target_res_exp = target_res_mass.repeat_interleave(K_total, dim=0)
    delta_m = (seq_masses - target_res_exp).abs()

    mz_exp = mz_arr.repeat_interleave(K_total, dim=0)
    int_exp = int_arr.repeat_interleave(K_total, dim=0)
    smask_exp = spec_mask.repeat_interleave(K_total, dim=0)

    frag_components = compute_fragment_matching_scores(
        x_t=x_cand,
        active_mask=is_non_pad,
        mz_array_exp=mz_exp,
        intensity_array_exp=int_exp,
        spectrum_mask_exp=smask_exp,
        vocabulary=vocab,
        use_composite_ladders=True,
        return_components=True,
    )
    frag_score = frag_components["frag_score"]
    terminal_bonus = (
        compute_terminal_prior(
            x_t=x_cand,
            cand_lengths=cand_lengths_flat,
            vocabulary=vocab,
            enzyme="trypsin",
            mz_array_exp=mz_exp,
            spectrum_mask_exp=smask_exp,
        )
        if trypsin_prior
        else torch.zeros_like(mean_log_prob)
    )

    rel_mass_err = (delta_m / target_res_exp.clamp(min=1.0)) * 1e4
    default_score = 0.10 * cand_length_log_probs + mean_log_prob - 0.5 * rel_mass_err + 0.5 * frag_score
    is_valid_mass = (delta_m <= (knapsack_tol_da + 5e-4)).view(B, K_total)
    has_valid_cand = is_valid_mass.any(dim=-1, keepdim=True)
    default_score = default_score + torch.where(
        has_valid_cand & (~is_valid_mass),
        torch.tensor(-1000.0, device=device),
        torch.tensor(0.0, device=device),
    ).view(-1)

    need_39 = bool(compute_contrastive_features or return_records or (reranker is not None and reranker.mode == "contrastive_hybrid"))
    need_verif_10 = bool(verifier is not None and (return_records or (reranker is not None and getattr(reranker, "raw_d", 39) >= 49)))

    if need_39:
        step0_il_lp_exp = true_step0_il_lp_k.repeat_interleave(S, dim=0)
        cfeats_39_np, seqs_2d = compute_contrastive_rerank_features_gpu(
            x_t=x_cand,
            is_non_pad=is_non_pad,
            cand_lengths_flat=cand_lengths_flat,
            cand_length_log_probs=cand_length_log_probs,
            mean_log_prob=mean_log_prob,
            min1_unmask_lp=min1_lp,
            min2_unmask_lp=min2_lp,
            step0_il_lp=step0_il_lp_exp,
            delta_m=delta_m,
            frag_score=frag_score,
            frag_components=frag_components,
            terminal_bonus=terminal_bonus,
            mz_array=mz_arr,
            intensity_array=int_arr,
            spectrum_mask=spec_mask,
            precursor_mass=p_mass,
            precursor_charge=p_chg,
            cond_conditioner_base=cond_base,
            peak_mask_base=peak_mask,
            decoder=decoder,
            vocabulary=vocab,
            full_mass_table=full_mass_table,
            batch_size=B,
            K_total=K_total,
            knapsack_tol_da=knapsack_tol_da,
        )
    else:
        cfeats_39_np = None
        seqs_flat = decode_tokens(x_cand, vocab)
        seqs_2d = [seqs_flat[i * K_total : (i + 1) * K_total] for i in range(B)]

    if need_verif_10:
        X10_np = compute_verifier_10_features_gpu(
            x_cand=x_cand,
            is_non_pad=is_non_pad,
            cand_lengths_flat=cand_lengths_flat,
            delta_m=delta_m,
            spec_peaks=spec_peaks,
            peak_mask=peak_mask,
            mz_arr=mz_arr,
            int_arr=int_arr,
            p_mass=p_mass,
            p_chg=p_chg,
            verifier=verifier,
            vocab=vocab,
            full_mass_table=full_mass_table,
            nterm_ids=nterm_ids,
            batch_size=B,
            num_cands=K_total,
            knapsack_tol_da=knapsack_tol_da,
        )
        feats_full_np = np.concatenate([cfeats_39_np, X10_np], axis=-1).astype(np.float32)
    else:
        feats_full_np = cfeats_39_np

    _sync()
    feat_and_verif_sec = time.perf_counter() - t_fv0

    # --- Reranker Head Scoring ---
    _sync()
    t_rh0 = time.perf_counter()
    mok_np = is_valid_mass.cpu().numpy()
    hok_np = mok_np.any(axis=-1, keepdims=True)

    if reranker is None:
        raw_scores_2d = default_score.view(B, K_total).cpu().numpy()
    elif reranker.mode == "contrastive_hybrid":
        req_d = int(getattr(reranker, "raw_d", 39))
        raw_scores_2d = reranker.score_numpy(feats_full_np[:, :, :req_d])
    else:
        # 16-feature linear / MLP ListNet fallback
        from inference.reranker import extract_candidate_features
        tmp_recs = _pack_batch_records(
            B=B,
            K_total=K_total,
            seqs_2d=seqs_2d,
            targets=targets,
            p_mass=p_mass,
            cand_lengths_flat=cand_lengths_flat,
            cand_length_log_probs=cand_length_log_probs,
            total_log_prob=total_log_prob,
            mean_log_prob=mean_log_prob,
            delta_m=delta_m,
            frag_score=frag_score,
            frag_components=frag_components,
            terminal_bonus=terminal_bonus,
            default_score=default_score,
            feats_np=None,
        )
        f16, _ = extract_candidate_features(tmp_recs)
        raw_scores_2d = reranker.score_numpy(f16)

    gated_scores_2d = np.where(hok_np & (~mok_np), raw_scores_2d - 1e6, raw_scores_2d)
    best_j_np = gated_scores_2d.argmax(axis=-1)
    conf_np = gated_scores_2d[np.arange(B), best_j_np].astype(np.float32)
    pre_gibbs_preds = [seqs_2d[i][int(best_j_np[i])] for i in range(B)]
    _sync()
    reranker_head_sec = time.perf_counter() - t_rh0

    # --- Stage 4: 1-Step Leave-One-Out (`t -> 1`) Isomer Gibbs Refinement ---
    _sync()
    t_gb0 = time.perf_counter()
    if use_loo_gibbs and int(num_steps) >= 1:
        best_j_t = torch.from_numpy(best_j_np).to(device=device, dtype=torch.long)
        x_cand_3d = x_cand.view(B, K_total, L_max)
        best_x = x_cand_3d[torch.arange(B, device=device), best_j_t]
        best_len = cand_lengths_flat.view(B, K_total)[torch.arange(B, device=device), best_j_t]
        best_len_slot = torch.div(best_j_t, S, rounding_mode="floor").clamp(0, K_L - 1)

        polished_x = apply_loo_isomer_gibbs_batch(
            best_x=best_x,
            best_lengths=best_len,
            best_len_slot=best_len_slot,
            raw_step0_logits_bk=raw_step0_logits_bk,
            spec_peaks=spec_peaks,
            peak_mask=peak_mask,
            cond_base=cond_base,
            mz_arr=mz_arr,
            int_arr=int_arr,
            p_mass=p_mass,
            p_chg=p_chg,
            decoder=decoder,
            verifier=verifier,
            vocab=vocab,
            full_mass_table=full_mass_table,
            nterm_ids=nterm_ids,
            zero_param_gibbs=zero_param_gibbs,
        )
        final_preds = decode_tokens(polished_x, vocab)
    else:
        final_preds = list(pre_gibbs_preds)
    _sync()
    loo_gibbs_sec = time.perf_counter() - t_gb0

    batch_records = None
    if return_records:
        batch_records = _pack_batch_records(
            B=B,
            K_total=K_total,
            seqs_2d=seqs_2d,
            targets=targets,
            p_mass=p_mass,
            cand_lengths_flat=cand_lengths_flat,
            cand_length_log_probs=cand_length_log_probs,
            total_log_prob=total_log_prob,
            mean_log_prob=mean_log_prob,
            delta_m=delta_m,
            frag_score=frag_score,
            frag_components=frag_components,
            terminal_bonus=terminal_bonus,
            default_score=default_score,
            feats_np=feats_full_np,
        )

    return {
        "predictions": final_preds,
        "pre_gibbs_predictions": pre_gibbs_preds,
        "scores": conf_np,
        "candidates_2d": seqs_2d,
        "features": feats_full_np,
        "default_score_2d": default_score.view(B, K_total).cpu().numpy(),
        "delta_m_2d": delta_m.view(B, K_total).cpu().numpy(),
        "cand_len_lp_2d": cand_length_log_probs.view(B, K_total).cpu().numpy(),
        "total_lp_2d": total_log_prob.view(B, K_total).cpu().numpy(),
        "flow_greedy_l1_preds": flow_greedy_l1_preds,
        "flow_greedy_l1_scores": flow_greedy_l1_scores,
        "records": batch_records,
        "timings": {
            "encoder_and_flow_sec": float(encoder_and_flow_sec),
            "pmc_dp_sec": float(pmc_dp_sec),
            "feat_and_verif_sec": float(feat_and_verif_sec),
            "reranker_head_sec": float(reranker_head_sec),
            "loo_gibbs_sec": float(loo_gibbs_sec),
        },
    }


def _pack_batch_records(
    *,
    B: int,
    K_total: int,
    seqs_2d: list[list[str]],
    targets: list[str] | None,
    p_mass: torch.Tensor,
    cand_lengths_flat: torch.Tensor,
    cand_length_log_probs: torch.Tensor,
    total_log_prob: torch.Tensor,
    mean_log_prob: torch.Tensor,
    delta_m: torch.Tensor,
    frag_score: torch.Tensor,
    frag_components: dict[str, torch.Tensor],
    terminal_bonus: torch.Tensor,
    default_score: torch.Tensor,
    feats_np: np.ndarray | None,
) -> list[dict]:
    p_mass_cpu = p_mass.cpu().tolist()
    c_lens_2d = cand_lengths_flat.view(B, K_total).cpu().tolist()
    c_len_lp_2d = cand_length_log_probs.view(B, K_total).cpu().tolist()
    c_tot_lp_2d = total_log_prob.view(B, K_total).cpu().tolist()
    c_mean_lp_2d = mean_log_prob.view(B, K_total).cpu().tolist()
    c_dm_2d = delta_m.view(B, K_total).cpu().tolist()
    c_def_2d = default_score.view(B, K_total).cpu().tolist()
    c_frag_2d = frag_score.view(B, K_total).cpu().tolist()
    c_exp_2d = frag_components["explained_intensity"].view(B, K_total).cpu().tolist()
    c_cov_2d = frag_components["theo_coverage"].view(B, K_total).cpu().tolist()
    c_lad_2d = frag_components["ladder_score"].view(B, K_total).cpu().tolist()
    c_bal_2d = frag_components["ion_balance"].view(B, K_total).cpu().tolist()
    c_unm_2d = frag_components["unmatched_penalty"].view(B, K_total).cpu().tolist()
    c_clv_2d = frag_components["cleavage_coverage"].view(B, K_total).cpu().tolist()
    c_brk_2d = frag_components["bracket_coverage"].view(B, K_total).cpu().tolist()
    c_trm_2d = terminal_bonus.view(B, K_total).cpu().tolist()

    recs = []
    for i in range(B):
        rec = {
            "target": targets[i] if targets is not None else "",
            "precursor_mass": float(p_mass_cpu[i]),
            "candidates": seqs_2d[i],
            "cand_lengths": c_lens_2d[i],
            "cand_length_log_prob": c_len_lp_2d[i],
            "total_log_prob": c_tot_lp_2d[i],
            "mean_log_prob": c_mean_lp_2d[i],
            "delta_m": c_dm_2d[i],
            "frag_score": c_frag_2d[i],
            "explained_intensity": c_exp_2d[i],
            "theo_coverage": c_cov_2d[i],
            "ladder_score": c_lad_2d[i],
            "ion_balance": c_bal_2d[i],
            "unmatched_penalty": c_unm_2d[i],
            "cleavage_coverage": c_clv_2d[i],
            "bracket_coverage": c_brk_2d[i],
            "terminal_bonus": c_trm_2d[i],
            "default_score": c_def_2d[i],
            "is_greedy_branch": [True] * K_total,
        }
        if feats_np is not None:
            rec["contrastive_features"] = feats_np[i, :, :39]
            if feats_np.shape[-1] > 39:
                rec["verifier_features"] = feats_np[i, :, 39:]
        recs.append(rec)
    return recs
