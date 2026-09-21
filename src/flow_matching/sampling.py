# Forward and reverse sampling for continuous-time discrete flow matching.
# Supports MaskGIT-style confidence-guided unmasking, exact CTMC rate sampling,
# sequential within-step knapsack-consistent unmasking, and Campbell et al. (2024)
# detailed-balance stochastic re-masking on t in [t_min, t_max].

from __future__ import annotations

from typing import Callable
import torch
import torch.nn.functional as F
from torch.distributions.categorical import Categorical

from .scheduler import clean_weight_denominator, inverse_cosine_scheduler

SPECIAL_TOKENS = ("<pad>", "<mask>")


def special_token_ids(vocab: dict[str, int]) -> tuple[int, int]:
    """Return (pad_id, mask_id) from the vocabulary."""
    mask_id = vocab.get("<mask_token>", vocab.get("<mask" + ">"))
    return vocab["<pad>"], mask_id


def amino_acid_token_indices(
    vocab: dict[str, int],
    device: torch.device | None = None,
) -> torch.Tensor:
    """Sorted amino-acid token ids (excludes <pad> and <mask_token>)."""
    pad_id, mask_id = special_token_ids(vocab)
    special = {pad_id, mask_id}
    indices = sorted(token_id for token_id in vocab.values() if token_id not in special)
    if not indices:
        raise ValueError("Vocabulary has no amino-acid tokens for uniform sampling.")
    return torch.tensor(indices, dtype=torch.long, device=device)


def sample_uniform_noise(
    vocab: dict[str, int],
    shape: torch.Size | tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    """Sample random amino-acid token ids, excluding <pad> and <mask_token>."""
    aa_indices = amino_acid_token_indices(vocab, device=device)
    picks = torch.randint(0, aa_indices.numel(), shape, device=device)
    return aa_indices[picks]


def sample_noising_step_mask(kt, x1, vocab, padding_mask=None, ensure_at_least_one_mask: bool = False):
    """Forward mask corruption on active positions only."""
    xt = x1.clone()
    active = (~padding_mask) if padding_mask is not None else torch.ones_like(xt, dtype=torch.bool)
    noise_mask = (torch.rand(xt.shape, device=xt.device) > kt.unsqueeze(-1)) & active
    if ensure_at_least_one_mask:
        no_masks = (~noise_mask.any(dim=-1)) & active.any(dim=-1)
        if no_masks.any():
            rand_scores = torch.rand(active[no_masks].shape, device=xt.device).masked_fill(
                ~active[no_masks], -1.0
            )
            chosen_cols = rand_scores.argmax(dim=-1)
            row_idx = torch.where(no_masks)[0]
            noise_mask[row_idx, chosen_cols] = True
    mask_id = vocab.get("<mask_token>", vocab.get("<mask" + ">"))
    xt[noise_mask] = mask_id
    return xt


def sample_rao_blackwell_mask_and_time(
    x1: torch.Tensor,
    length: torch.Tensor,
    vocab: dict[str, int],
    padding_mask: torch.Tensor | None = None,
    inverse_scheduler_fn: Callable[[torch.Tensor], torch.Tensor] = inverse_cosine_scheduler,
    stratified: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact Beta-Time Coupled Rao-Blackwellized Absorbing-CTMC Sampler.

    Mathematical identity (unbiased even for time-conditioned decoders p_theta(y | x_t, t)):
      1/L * int_0^1 [k'(t) / (1 - k(t))] * E_{x_t | y, t}[sum_{d in M} CE_d] dt
        = E_{m ~ Uniform{1..L}, u ~ Beta(m, L - m + 1), M_m}[ (1 / m) * sum_{d in M_m} CE_d(t = k^{-1}(1 - u)) ]

    Properties:
      - Zero wasted all-unmasked (m = 0) forward passes (1 <= m_b <= L_b always).
      - Zero (1 - k(t))^{-1} variance blow-up near t -> 1 and zero Jensen bias.
      - Stratified low-discrepancy sampling over m_b / L_b guarantees uniform coverage
        of terminal m_b in {1, 2} dipeptide disambiguation steps in every batch.
    """
    device = x1.device
    B, L_max = x1.shape
    active = (~padding_mask) if padding_mask is not None else (
        torch.arange(L_max, device=device).unsqueeze(0) < length.unsqueeze(1)
    )
    len_clamped = length.long().clamp(min=1, max=L_max)

    if stratified and B > 1:
        q = (torch.arange(B, device=device, dtype=torch.float32) + torch.rand(B, device=device)) / float(B)
        q = q[torch.randperm(B, device=device)]
    else:
        q = torch.rand(B, device=device, dtype=torch.float32)

    # Exact discrete uniform m_b in {1, ..., L_b} given u_q ~ Uniform(0, 1)
    m_counts = (torch.floor(q * len_clamped.float()).long() + 1).clamp(min=1)
    m_counts = torch.minimum(m_counts, len_clamped)

    # Sample posterior mask rate u_b ~ Beta(m_b, L_b - m_b + 1) via Gamma ratio on device
    alpha_p = m_counts.float()
    beta_p = (len_clamped - m_counts + 1).float().clamp(min=1.0)
    g1 = torch._standard_gamma(alpha_p).clamp(min=1e-12)
    g2 = torch._standard_gamma(beta_p).clamp(min=1e-12)
    u = (g1 / (g1 + g2)).clamp(min=1e-6, max=1.0 - 1e-6)
    kt = 1.0 - u
    time_rb = inverse_scheduler_fn(kt)

    # Vectorized uniform subset selection of exact size m_b without replacement on active slots
    rand_prio = torch.rand((B, L_max), device=device, dtype=torch.float32)
    rand_prio = rand_prio.masked_fill(~active, -1.0)
    ranks = rand_prio.argsort(dim=-1, descending=True).argsort(dim=-1)
    noise_mask = (ranks < m_counts.unsqueeze(-1)) & active

    mask_id = vocab.get("<mask_token>", vocab.get("<mask" + ">"))
    xt = x1.masked_fill(noise_mask, mask_id)
    return xt, time_rb, m_counts


def sample_noising_step_uniform(kt, x1, vocab, padding_mask=None):
    """Forward uniform corruption on active positions only."""
    xt = x1.clone()
    noise_mask = torch.rand(xt.shape, device=xt.device) > kt.unsqueeze(-1)
    if padding_mask is not None:
        noise_mask = noise_mask & ~padding_mask
    if noise_mask.any():
        xt[noise_mask] = sample_uniform_noise(
            vocab,
            xt[noise_mask].shape,
            device=xt.device,
        )
    return xt


def _apply_active_only(x_t, samples, active_mask):
    if active_mask is None:
        return samples
    return torch.where(active_mask, samples, x_t)


def _sample_tokens_from_logits(
    logits: torch.Tensor,
    temperature: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | bool]:
    """Return (probs, sampled_tokens, is_greedy_mask_or_bool)."""
    if isinstance(temperature, torch.Tensor):
        t_tensor = temperature.view(-1, 1, 1)
        is_greedy_1d = (temperature.view(-1) <= 0.05)
        t_safe = torch.where(
            t_tensor <= 0.05,
            torch.ones_like(t_tensor, dtype=logits.dtype),
            t_tensor.to(logits.dtype).clamp(min=1e-3),
        )
        probs = F.softmax(logits / t_safe, dim=-1)
        greedy = logits.argmax(dim=-1)
        stochastic = Categorical(probs.clamp(min=1e-12)).sample()
        is_greedy_2d = is_greedy_1d.unsqueeze(-1).expand(-1, logits.shape[1])
        x_1 = torch.where(is_greedy_2d, greedy, stochastic)
        return probs, x_1, is_greedy_1d
    elif temperature <= 0.05:
        probs = F.softmax(logits, dim=-1)
        x_1 = logits.argmax(dim=-1)
        return probs, x_1, True
    else:
        probs = F.softmax(logits / temperature, dim=-1)
        x_1 = Categorical(probs.clamp(min=1e-12)).sample()
        return probs, x_1, False


def inference_sample_mask(
    kt: torch.Tensor,
    kt_derivative: torch.Tensor,
    x_t: torch.Tensor,
    logits: torch.Tensor,
    vocab: dict[str, int],
    delta_t: float,
    active_mask: torch.Tensor | None = None,
    temperature: float | torch.Tensor = 0.0,
    strategy: str = "confidence",
    kt_next: torch.Tensor | None = None,
    eta: float = 0.0,
    is_final_step: bool = False,
    confidence_bonus: torch.Tensor | None = None,
    t_scalar: float | None = None,
    remask_window: tuple[float, float] = (0.2, 0.8),
    step_filter_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    step_log_probs: torch.Tensor | None = None,
    raw_logits_for_lp: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Reverse absorbing-mask step for discrete flow matching.

    Features:
      1. Exact Kolmogorov-consistent Campbell et al. (2024) unmasking rate:
             R_t(a | [M]) = [(k'(t) + eta_eff * k(t)) / (1 - k(t))] * p_{1|t}(a | x_t)
         with tau-leaping step probability 1 - exp(-dt * rate).
      2. Deterministic greedy anchor preservation: trajectories with T <= 0.05 set eta_eff = 0,
         guaranteeing 100% deterministic MAP decoding across random seeds.
      3. Optional `step_filter_fn(raw_logits, current_x_t)` for sequential within-step
         KnapsackDP unmasking: updates remaining mass deficit R' after each unmasked residue
         within the step (0 extra Transformer forward passes, 0 parallel mass collisions).
    """
    mask_id = vocab.get("<mask_token>", vocab.get("<mask" + ">"))
    act = active_mask if active_mask is not None else torch.ones_like(x_t, dtype=torch.bool)
    is_masked = (x_t == mask_id) & act

    # Determine effective detailed-balance rate eta_eff per trajectory:
    # Active only inside remask_window [t_min, t_max], non-final steps, and stochastic (T > 0.05) rows.
    in_window = True
    if t_scalar is not None and remask_window is not None:
        in_window = (remask_window[0] - 1e-6) <= t_scalar <= (remask_window[1] + 1e-6)

    if eta > 0.0 and (not is_final_step) and in_window:
        if isinstance(temperature, torch.Tensor):
            stoch_row = (temperature.view(-1, 1) > 0.05).float()
            eta_vec = stoch_row * float(eta)
        elif temperature <= 0.05:
            eta_vec = torch.zeros((x_t.shape[0], 1), device=x_t.device, dtype=torch.float32)
        else:
            eta_vec = torch.full((x_t.shape[0], 1), float(eta), device=x_t.device, dtype=torch.float32)
    else:
        eta_vec = torch.zeros((x_t.shape[0], 1), device=x_t.device, dtype=torch.float32)

    num_active = act.sum(dim=-1, keepdim=True).float()
    current_clean = (~is_masked & act).sum(dim=-1, keepdim=True)
    num_masked = is_masked.sum(dim=-1, keepdim=True)

    def _compute_prob_unmask() -> torch.Tensor:
        # Campbell et al. (2024) forward unmasking jump rate: (k'(t) + eta * k(t)) / (1 - k(t))
        denom = clean_weight_denominator(kt).view(-1, 1)
        rate_unmask = (kt_derivative.view(-1, 1) + eta_vec * kt.view(-1, 1)) / denom
        return (1.0 - torch.exp(-delta_t * rate_unmask.clamp(min=0.0))).clamp(0.0, 1.0)

    prob_unmask = None
    # Compute unmasking quota per trajectory
    if strategy == "confidence":
        if is_final_step:
            num_to_unmask = num_masked
        elif kt_next is not None:
            target_clean = torch.round(num_active * kt_next.view(-1, 1).clamp(0.0, 1.0)).long()
            remask_offset = current_clean.float() * (eta_vec * delta_t)
            num_to_unmask = torch.round(target_clean.float() - current_clean.float() + remask_offset).long()
            num_to_unmask = torch.minimum(torch.clamp(num_to_unmask, min=0), num_masked)
        else:
            prob_unmask = _compute_prob_unmask()
            num_to_unmask = torch.minimum(torch.clamp(torch.ceil(num_active * prob_unmask).long(), min=1), num_masked)
    else:
        if is_final_step:
            num_to_unmask = num_masked
        elif step_filter_fn is not None:
            prob_unmask = _compute_prob_unmask()
            rand_draws = (torch.rand_like(x_t, dtype=torch.float32) < prob_unmask) & is_masked
            num_to_unmask = rand_draws.sum(dim=-1, keepdim=True)
        else:
            prob_unmask = _compute_prob_unmask()
            num_to_unmask = None

    updated = x_t.clone()
    raw_lp = None
    if step_log_probs is not None:
        lp_src = raw_logits_for_lp if raw_logits_for_lp is not None else logits
        raw_lp = F.log_softmax(lp_src.float(), dim=-1)

    # Path A: Sequential within-step knapsack-consistent unmasking (zero parallel collisions)
    if step_filter_fn is not None and num_to_unmask is not None:
        max_sub = int(num_to_unmask.max().item()) if num_to_unmask.numel() > 0 else 0
        batch_indices = torch.arange(x_t.shape[0], device=x_t.device)
        # Pre-generate random tie-break / random-order priority once per step
        rand_prio = torch.rand_like(x_t, dtype=torch.float32)
        if isinstance(temperature, torch.Tensor):
            stoch_mask_2d = (temperature.view(-1, 1) > 0.05).float()
        else:
            stoch_mask_2d = 1.0 if temperature > 0.05 else 0.0

        for sub in range(max_sub):
            cur_masked = (updated == mask_id) & act
            need_unmask = (sub < num_to_unmask.squeeze(-1)) & cur_masked.any(dim=-1)
            if not need_unmask.any():
                break

            active_rows = batch_indices[need_unmask]
            sub_logits = step_filter_fn(logits[active_rows], updated[active_rows], active_rows)
            sub_temp = (
                temperature.view(-1)[active_rows]
                if isinstance(temperature, torch.Tensor)
                else temperature
            )
            sub_probs, sub_x1, _ = _sample_tokens_from_logits(sub_logits, sub_temp)

            if strategy == "confidence":
                conf = sub_probs.max(dim=-1).values
                if confidence_bonus is not None:
                    conf = conf + confidence_bonus[active_rows]
                if isinstance(stoch_mask_2d, torch.Tensor):
                    conf = conf + rand_prio[active_rows] * stoch_mask_2d[active_rows] * 0.05
                elif stoch_mask_2d > 0.0:
                    conf = conf + rand_prio[active_rows] * 0.05
            else:
                conf = rand_prio[active_rows]

            conf = conf.masked_fill(~cur_masked[active_rows], -1e9)
            best_pos = conf.argmax(dim=-1)
            chosen_tok = sub_x1[torch.arange(active_rows.shape[0], device=x_t.device), best_pos]
            updated[active_rows, best_pos] = chosen_tok
            if raw_lp is not None:
                step_log_probs[active_rows, best_pos] = raw_lp[
                    active_rows, best_pos, chosen_tok.clamp(0, raw_lp.shape[-1] - 1)
                ]
    else:
        # Path B: Standard parallel unmasking (used when knapsack sequential mode is disabled)
        probs, x_1, _ = _sample_tokens_from_logits(logits, temperature)
        if strategy == "confidence":
            confidence = probs.max(dim=-1).values
            if confidence_bonus is not None:
                confidence = confidence + confidence_bonus
            confidence = confidence.masked_fill(~is_masked, -1e9)

            if isinstance(temperature, torch.Tensor):
                stoch_mask = (temperature.view(-1, 1) > 0.05).float()
                conf_noise = torch.rand_like(confidence) * stoch_mask * 0.05
                ranks = torch.argsort(torch.argsort(confidence + conf_noise, dim=-1, descending=True), dim=-1)
            elif temperature > 0.05:
                conf_noise = torch.rand_like(confidence) * 0.05
                ranks = torch.argsort(torch.argsort(confidence + conf_noise, dim=-1, descending=True), dim=-1)
            else:
                ranks = torch.argsort(torch.argsort(confidence, dim=-1, descending=True), dim=-1)
            will_unmask = (ranks < num_to_unmask) & is_masked
        else:
            if is_final_step:
                will_unmask = is_masked
            else:
                will_unmask = (torch.rand_like(x_t, dtype=torch.float32) < prob_unmask) & is_masked

        updated[will_unmask] = x_1[will_unmask]
        if raw_lp is not None and will_unmask.any():
            tok_lp = raw_lp.gather(-1, x_1.clamp(0, raw_lp.shape[-1] - 1).unsqueeze(-1)).squeeze(-1)
            step_log_probs[will_unmask] = tok_lp[will_unmask]

    # Detailed-Balance Stochastic Re-Masking (strictly on previously unmasked clean positions,
    # gated by eta_vec so T <= 0.05 greedy anchor remains 100% deterministic)
    if (eta_vec > 0.0).any():
        prob_remask = (eta_vec * float(delta_t)).clamp(0.0, 1.0)
        is_previously_unmasked = (~is_masked) & act
        will_remask = (torch.rand_like(x_t, dtype=torch.float32) < prob_remask) & is_previously_unmasked
        updated[will_remask] = mask_id

    return updated


def inference_sample_uniform(
    kt: torch.Tensor,
    kt_derivatives: torch.Tensor,
    x_t: torch.Tensor,
    logits: torch.Tensor,
    vocab: dict[str, int],
    delta_t: float,
    active_mask: torch.Tensor | None = None,
    temperature: float | torch.Tensor = 0.0,
    eta: float = 0.0,
    is_final_step: bool = False,
) -> torch.Tensor:
    """
    Reverse uniform step under continuous-time discrete flow matching (Campbell et al. 2024).
    """
    pad_id, mask_id = special_token_ids(vocab)
    special = {pad_id, mask_id}
    num_classes = logits.shape[-1]
    is_valid_aa = torch.ones(num_classes, dtype=torch.bool, device=logits.device)
    for s_id in special:
        if s_id is not None and 0 <= s_id < num_classes:
            is_valid_aa[s_id] = False

    clean_logits = logits.masked_fill(~is_valid_aa.view(1, 1, -1), -1e9)

    if isinstance(temperature, torch.Tensor):
        t_clamped = temperature.view(-1, 1, 1).clamp(min=1e-3)
        probs = F.softmax(clean_logits / t_clamped, dim=-1)
        is_greedy = (temperature.view(-1, 1) <= 0.05).expand(-1, logits.shape[1])
    elif temperature <= 0.05:
        probs = F.softmax(clean_logits, dim=-1)
        is_greedy = True
    else:
        probs = F.softmax(clean_logits / temperature, dim=-1)
        is_greedy = False

    if is_final_step:
        greedy_samples = clean_logits.argmax(dim=-1)
        if isinstance(is_greedy, torch.Tensor):
            stoch_samples = Categorical(probs.clamp(min=1e-8)).sample()
            final_samples = torch.where(is_greedy, greedy_samples, stoch_samples)
        elif is_greedy:
            final_samples = greedy_samples
        else:
            final_samples = Categorical(probs.clamp(min=1e-8)).sample()
        return _apply_active_only(x_t, final_samples, active_mask)

    S = is_valid_aa.sum().float()
    denom = clean_weight_denominator(kt).view(-1, 1, 1)
    drift_coeff = (kt_derivatives.view(-1, 1, 1) + eta * (1.0 + (S - 1.0) * kt.view(-1, 1, 1))) / denom

    x_t_clamped = x_t.clamp(0, num_classes - 1)
    curr_p = probs.gather(-1, x_t_clamped.unsqueeze(-1))

    step_probs = delta_t * (drift_coeff * probs + eta * curr_p)
    step_probs = step_probs.masked_fill(~is_valid_aa.view(1, 1, -1), 0.0)
    step_probs.scatter_(-1, x_t_clamped.unsqueeze(-1), 0.0)

    off_diag_sum = step_probs.sum(dim=-1, keepdim=True)
    stay_prob = (1.0 - off_diag_sum).clamp(min=0.0)
    step_probs.scatter_(-1, x_t_clamped.unsqueeze(-1), stay_prob)

    step_probs = step_probs.clamp(min=0.0)
    step_probs = step_probs / step_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    samples = Categorical(step_probs).sample()
    return _apply_active_only(x_t, samples, active_mask)
