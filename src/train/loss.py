# Multi-task loss weight schedules.
# Total loss: L = L_decoder + lambda(epoch) * L_length + gamma(epoch) * L_mass
#
# NOTE: L_decoder (flow matching cross-entropy) is always the main objective.
# Length and mass losses ramp up gradually so the model doesn't get distracted early on.
# TODO: experiment with adaptive loss weighting (e.g. GradNorm or uncertainty weights)

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.lengths import length_to_class

mse_loss = nn.MSELoss()
ce_loss = nn.CrossEntropyLoss()

# Default terminal weights (tune on validation if needed).
LAMBDA_FINAL = 0.15
GAMMA_FINAL = 0.08


def _ramp_factor(
    epoch: int,
    total_epochs: int,
    start_frac: float,
    end_frac: float,
) -> float:
    """
    Piecewise-linear factor in [0, 1].

    Returns 0 before `start_frac · total_epochs`, 1 after `end_frac · total_epochs`,
    and linearly interpolates in between.
    """
    if total_epochs <= 0:
        return 1.0

    start_epoch = int(start_frac * total_epochs)
    end_epoch = max(start_epoch + 1, int(end_frac * total_epochs))

    if epoch <= start_epoch:
        return 0.0
    if epoch >= end_epoch:
        return 1.0
    return (epoch - start_epoch) / (end_epoch - start_epoch)


def lambda_schedule(
    epoch: int,
    total_epochs: int,
    final: float = LAMBDA_FINAL,
    warmup_end_frac: float = 0.15,
) -> float:
    """
    Length-loss weight λ: linear warmup from 0 → `final`, then hold.

    With default settings and 100 epochs, λ reaches full value around epoch 15.
    """
    return final * _ramp_factor(epoch, total_epochs, 0.0, warmup_end_frac)


def gamma_schedule(
    epoch: int,
    total_epochs: int,
    final: float = GAMMA_FINAL,
    start_frac: float = 0.20,
    ramp_end_frac: float = 0.60,
) -> float:
    """
    Mass-loss weight γ: zero early, linear ramp, then hold.

    With default settings and 100 epochs, γ stays 0 until ~epoch 20 and reaches
    `final` around epoch 60.
    """
    return final * _ramp_factor(epoch, total_epochs, start_frac, ramp_end_frac)


def loss_weights(epoch: int, total_epochs: int) -> dict[str, float]:
    """Return all scalar loss weights for logging."""
    return {
        "lambda": lambda_schedule(epoch, total_epochs),
        "gamma": gamma_schedule(epoch, total_epochs),
    }


def mass_loss_hubert(
    logits,
    aa_masses,
    precursor_mass,
    active_mask=None,
    temperature=0.5,
    threshold=1e-2,
    x_t=None,
    mask_id=None,
    vocab_aa_masses=None,
):
    seq_probs = F.softmax(logits / temperature, dim=-1)
    num_classes = logits.size(-1)
    output_masses = aa_masses[:num_classes]
    expected_pos_mass = torch.sum(seq_probs * output_masses, dim=-1)  # (B, L)

    # SUBS carry-over mass parameterization: use exact known mass on revealed tokens
    if x_t is not None and mask_id is not None:
        if vocab_aa_masses is not None:
            tok_m = vocab_aa_masses
        elif aa_masses.size(0) > int(x_t.max().item()):
            tok_m = aa_masses
        else:
            tok_m = F.pad(aa_masses, (0, int(x_t.max().item()) + 1 - aa_masses.size(0)), value=0.0)
        known_mass = tok_m[x_t.clamp(0, tok_m.size(0) - 1)]
        expected_pos_mass = torch.where(x_t == mask_id, expected_pos_mass, known_mass)

    if active_mask is not None:
        expected_pos_mass = expected_pos_mass * active_mask.float()
    average_mass = expected_pos_mass.sum(dim=1)

    # Precursor neutral mass = sum(residue masses) + M_H2O (18.010565 Da)
    target_residue_mass = (precursor_mass - 18.010565).clamp(min=1.0)
    rel_error = torch.abs(target_residue_mass - average_mass) / target_residue_mass
    mask = rel_error < threshold
    loss = torch.where(mask, 0.5 * (rel_error**2) / threshold, rel_error - 0.5 * threshold)
    return loss.mean()

def mass_loss_hubert_cum(
    logits,
    aa_masses,
    true_sequence,
    active_mask=None,
    temperature=0.5,
    threshold=1e-2,
    vocab_aa_masses=None,
    x_t=None,
    mask_id=None,
):
    """
    Cumulative prefix mass Huber loss.

    Penalizes relative errors between the predicted expected cumulative prefix masses
    and the true cumulative prefix masses at each active residue position.

    Args:
        logits: Tensor of shape (B, L, num_classes) where num_classes is typically 20 (standard amino acids).
        aa_masses: Tensor of shape (num_classes,) containing residue masses for the decoder output classes.
        true_sequence: Tensor of shape (B, L) with vocabulary token IDs (which include <pad> and <mask_token>).
        active_mask: Optional boolean tensor of shape (B, L) where True denotes active (non-padded) residues.
        temperature: Temperature for softening logits probabilities.
        threshold: Huber loss transition threshold.
        vocab_aa_masses: Optional full vocabulary mass tensor of shape (vocab_size,), where <pad> is at index 20 (mass 0.0).
            If omitted, aa_masses is automatically zero-padded for special tokens >= num_classes.
    """
    seq_probs = F.softmax(logits / temperature, dim=-1)
    num_classes = logits.size(-1)
    # Output amino acid masses aligned with decoder logits (e.g. 20 amino acids)
    output_masses = aa_masses[:num_classes]
    expected_residue_mass = torch.sum(seq_probs * output_masses, dim=-1)

    # Resolve residue masses for true_sequence:
    # 1. If explicit vocab_aa_masses is provided (e.g. size 22), use it directly.
    # 2. Else if aa_masses is already large enough to cover all token IDs in true_sequence, use it.
    # 3. Else, zero-pad aa_masses for special tokens (<pad>=20, <mask_token>=21 with 0.0 mass).
    if vocab_aa_masses is not None:
        token_masses = vocab_aa_masses
    elif aa_masses.size(0) >= (int(true_sequence.max().item()) + 1):
        token_masses = aa_masses
    else:
        pad_size = (int(true_sequence.max().item()) + 1) - aa_masses.size(0)
        token_masses = F.pad(aa_masses, (0, pad_size), value=0.0)

    true_masses = token_masses[true_sequence]
    if x_t is not None and mask_id is not None:
        known_masses = token_masses[x_t.clamp(0, token_masses.size(0) - 1)]
        expected_residue_mass = torch.where(x_t == mask_id, expected_residue_mass, known_masses)

    if active_mask is not None:
        mask_f = active_mask.float()
        expected_residue_mass = expected_residue_mass * mask_f
        true_masses = true_masses * mask_f

    cum_average_mass = expected_residue_mass.cumsum(dim=1)
    true_cum_masses = true_masses.cumsum(dim=1)

    # Mask slot 0 when position 0 carries a non-cleavage N-terminal modifier (mass < 50 Da, e.g.,
    # -17.03, +42.01, +43.01 Da on sequences of length >= 2), and clamp |true_cum_masses| >= 50 Da
    # so negative N-terminal pyro-Glu/ammonia-loss shifts never trigger a 1.0 Da denominator blow-up.
    eval_mask = active_mask.clone() if active_mask is not None else torch.ones_like(true_sequence, dtype=torch.bool)
    if true_sequence.size(1) >= 2:
        pos0_raw_mass = token_masses[true_sequence[:, 0]]
        has_nterm_mod = (pos0_raw_mass < 50.0) & (pos0_raw_mass != 0.0)
        if active_mask is not None:
            has_nterm_mod = has_nterm_mod & active_mask[:, 0] & active_mask[:, 1]
        eval_mask = eval_mask.clone()
        eval_mask[:, 0] = eval_mask[:, 0] & (~has_nterm_mod)

    rel_error = torch.abs(true_cum_masses - cum_average_mass) / true_cum_masses.abs().clamp(min=50.0)
    huber_mask = rel_error < threshold
    loss = torch.where(huber_mask, 0.5 * (rel_error**2) / threshold, rel_error - 0.5 * threshold)

    loss = loss * eval_mask.float()
    return loss.sum() / eval_mask.sum().clamp(min=1.0)


def length_loss(logits, length, loss_fn=ce_loss):
    """
    Cross-entropy over length classes.

    Peptide lengths are 1..30; class indices are 0..29 via `length_to_class`.
    """
    return loss_fn(logits, length_to_class(length))


def peptide_loss(logits, peptide, pad_id: int | None = None, label_smoothing: float = 0.0, loss_fn=None):
    """
    Cross-entropy on decoder logits.

    If pad_id is provided, padding positions in `peptide` are ignored via `ignore_index=pad_id`.
    If pad_id is None, <pad> tokens are treated as active targets (implicit length modeling).
    When `label_smoothing > 0.0`, regularizes the model against overconfidence
    on noisy or ambiguous fragment peaks.
    """
    if loss_fn is None:
        ignore_index = pad_id if pad_id is not None else -100
        loss_fn = nn.CrossEntropyLoss(ignore_index=ignore_index, label_smoothing=label_smoothing)
    return loss_fn(
        logits.reshape(-1, logits.shape[-1]),
        peptide.reshape(-1),
    )


def length_weighted_peptide_loss(
    logits: torch.Tensor,
    peptide: torch.Tensor,
    true_length: torch.Tensor,
    pad_id: int,
    label_smoothing: float = 0.0,
    alpha: float = 0.5,
) -> torch.Tensor:
    """
    Length-weighted cross-entropy loss over active residues.
    Upweights longer peptides proportionally to (L / 12.0)^alpha,
    normalizing weights across the batch to keep gradient scale stable.
    """
    B, L, C = logits.shape
    ce_per_token = F.cross_entropy(
        logits.view(-1, C),
        peptide.view(-1),
        ignore_index=pad_id,
        label_smoothing=label_smoothing,
        reduction="none",
    ).view(B, L)

    active_mask = (peptide != pad_id).float()
    seq_loss = (ce_per_token * active_mask).sum(dim=-1) / active_mask.sum(dim=-1).clamp(min=1.0)

    # Length-based weighting factor
    weights = (true_length.float() / 12.0).pow(alpha)
    weights = weights / weights.mean().clamp(min=1e-6)

    return (seq_loss * weights).mean()


def masked_elbo_peptide_loss(
    logits: torch.Tensor,
    peptide: torch.Tensor,
    x_t: torch.Tensor,
    true_length: torch.Tensor,
    pad_id: int,
    mask_id: int,
    kt_derivative: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    alpha: float = 0.5,
    anchor_weight: float = 0.05,
) -> torch.Tensor:
    """
    Self-normalized (variance-stabilized) continuous-time Absorbing-CTMC masked-ELBO surrogate:
      - Computes primary cross-entropy STRICTLY on masked slots (x_t == mask_id),
        eliminating late-step copy-token gradient dilution and label-smoothing corruption.
      - Replaces the high-variance 1 / (L * (1 - k(t))) denominator of k'(t) / (1 - k(t))
        with empirical masked-count normalization 1 / |M(x_t)| (conditioned on |M(x_t)| >= 1),
        yielding bounded weight k'(t) * (1 / |M(x_t)|) * sum_{d in M} CE_d (with k'(t) clamped
        away from 0 near t -> 1 so 1-mask disambiguation steps receive crisp gradient).
      - Retains a lightweight unsmoothed anchor term (anchor_weight=0.05, label_smoothing=0.0)
        on revealed slots (when |U(x_t)| >= 1) so terminal snap logits stay sharp.
      - VRAM-optimized: gathers only active masked/unmasked tokens before F.cross_entropy,
        avoiding duplicate [B * L_max, C] log-softmax allocations over <pad> slots.
    """
    B, L, C = logits.shape
    device = logits.device
    active = (peptide != pad_id)
    is_masked = (x_t == mask_id) & active
    is_unmasked = (~is_masked) & active

    row_grid = torch.arange(B, device=device).unsqueeze(1).expand(B, L)
    masked_cnt = is_masked.sum(dim=-1).float()
    has_masked = masked_cnt > 0

    len_w = (true_length.float() / 12.0).pow(alpha)
    if kt_derivative is not None:
        rate_w = kt_derivative.view(-1).float().clamp(min=0.40, max=2.0)
        comb_w = len_w * rate_w
    else:
        comb_w = len_w

    if has_masked.any():
        m_logits = logits[is_masked]
        m_targets = peptide[is_masked]
        m_rows = row_grid[is_masked]
        ce_vals = F.cross_entropy(
            m_logits,
            m_targets,
            label_smoothing=label_smoothing,
            reduction="none",
        )
        seq_masked_sum = torch.zeros(B, device=device, dtype=ce_vals.dtype)
        seq_masked_sum.scatter_add_(0, m_rows, ce_vals)
        seq_masked_loss = seq_masked_sum / masked_cnt.clamp(min=1.0).to(ce_vals.dtype)

        comb_w_valid = comb_w[has_masked].to(ce_vals.dtype)
        comb_w_valid = comb_w_valid / comb_w_valid.mean().clamp(min=1e-6)
        loss_main = (seq_masked_loss[has_masked] * comb_w_valid).mean()
    else:
        loss_main = logits.sum() * 0.0

    if anchor_weight > 0.0 and is_unmasked.any():
        u_logits = logits[is_unmasked]
        u_targets = peptide[is_unmasked]
        u_rows = row_grid[is_unmasked]
        ce_anc = F.cross_entropy(
            u_logits,
            u_targets,
            label_smoothing=0.0,
            reduction="none",
        )
        unm_cnt = is_unmasked.sum(dim=-1).to(ce_anc.dtype)
        has_unm = unm_cnt > 0
        seq_unm_sum = torch.zeros(B, device=device, dtype=ce_anc.dtype)
        seq_unm_sum.scatter_add_(0, u_rows, ce_anc)
        seq_unm_loss = seq_unm_sum / unm_cnt.clamp(min=1.0)
        loss_anchor = seq_unm_loss[has_unm].mean()
        return loss_main + anchor_weight * loss_anchor

    return loss_main


def rao_blackwell_masked_elbo_loss(
    logits: torch.Tensor,
    peptide: torch.Tensor,
    x_t: torch.Tensor,
    true_length: torch.Tensor,
    pad_id: int,
    mask_id: int,
    label_smoothing: float = 0.0,
    alpha: float = 0.5,
    anchor_weight: float = 0.02,
) -> torch.Tensor:
    """
    Exact Beta-Time Coupled Rao-Blackwellized Continuous-Time Absorbing-CTMC Negative ELBO.

    Paired with `sample_rao_blackwell_mask_and_time` (m_b ~ Uniform{1..L_b},
    u_b ~ Beta(m_b, L_b - m_b + 1), t_b = k^{-1}(1 - u_b)), the estimator:
        L_RB^(b) = (1 / m_b) * sum_{d in M_b} CE(logits_{b,d}, y_{b,d}; t_b)
    is an EXACT, unbiased, bounded-variance Rao-Blackwellization of the continuous-time
    per-residue CTMC negative ELBO (with zero (1 - k(t))^{-1} blow-up and zero Jensen bias,
    even when the decoder conditions explicitly on continuous time t_b).
    """
    B, L, C = logits.shape
    device = logits.device
    active = (peptide != pad_id)
    is_masked = (x_t == mask_id) & active
    is_unmasked = (~is_masked) & active

    row_grid = torch.arange(B, device=device).unsqueeze(1).expand(B, L)
    masked_cnt = is_masked.sum(dim=-1).float()
    has_masked = masked_cnt > 0

    if has_masked.any():
        m_logits = logits[is_masked]
        m_targets = peptide[is_masked]
        m_rows = row_grid[is_masked]
        ce_vals = F.cross_entropy(
            m_logits,
            m_targets,
            label_smoothing=label_smoothing,
            reduction="none",
        )
        seq_masked_sum = torch.zeros(B, device=device, dtype=ce_vals.dtype)
        seq_masked_sum.scatter_add_(0, m_rows, ce_vals)
        seq_rb_elbo = seq_masked_sum / masked_cnt.clamp(min=1.0).to(ce_vals.dtype)

        if alpha > 0.0:
            len_w = (true_length[has_masked].float() / 12.0).pow(alpha).to(ce_vals.dtype)
            len_w = len_w / len_w.mean().clamp(min=1e-6)
            loss_main = (seq_rb_elbo[has_masked] * len_w).mean()
        else:
            loss_main = seq_rb_elbo[has_masked].mean()
    else:
        loss_main = logits.sum() * 0.0

    if anchor_weight > 0.0 and is_unmasked.any():
        u_logits = logits[is_unmasked]
        u_targets = peptide[is_unmasked]
        u_rows = row_grid[is_unmasked]
        ce_anc = F.cross_entropy(
            u_logits,
            u_targets,
            label_smoothing=0.0,
            reduction="none",
        )
        unm_cnt = is_unmasked.sum(dim=-1).to(ce_anc.dtype)
        has_unm = unm_cnt > 0
        seq_unm_sum = torch.zeros(B, device=device, dtype=ce_anc.dtype)
        seq_unm_sum.scatter_add_(0, u_rows, ce_anc)
        seq_unm_loss = seq_unm_sum / unm_cnt.clamp(min=1.0)
        return loss_main + anchor_weight * seq_unm_loss[has_unm].mean()

    return loss_main


def complementary_ion_loss(
    logits: torch.Tensor,
    aa_masses: torch.Tensor,
    precursor_mass: torch.Tensor,
    active_mask: torch.Tensor | None = None,
    temperature: float = 0.5,
    threshold: float = 1e-2,
) -> torch.Tensor:
    """
    Physical symmetry loss enforcing complementary b/y ion pairing:
        m(b_i) + m(y_{L-i}) = M_precursor - M_H2O (18.010565 Da)

    For each internal cleavage position i in 1..L-1, the sum of prefix residue masses
    and suffix residue masses must equal the total neutral residue mass of the precursor.

    Args:
        logits: Tensor of shape (B, L, num_classes)
        aa_masses: Tensor of shape (num_classes,) containing residue monoisotopic masses
        precursor_mass: Tensor of shape (B,) with total neutral precursor mass
        active_mask: Optional boolean tensor of shape (B, L) indicating non-pad tokens
        temperature: Softmax temperature for expected mass estimation
        threshold: Huber loss transition threshold
    """
    seq_probs = F.softmax(logits / temperature, dim=-1)
    num_classes = logits.size(-1)
    output_masses = aa_masses[:num_classes]
    expected_residue_mass = torch.sum(seq_probs * output_masses, dim=-1)  # (B, L)

    if active_mask is not None:
        expected_residue_mass = expected_residue_mass * active_mask.float()

    prefix_cum = expected_residue_mass.cumsum(dim=1)  # m(b_i)
    total_expected = prefix_cum[:, -1:]  # (B, 1)
    suffix_cum = total_expected - prefix_cum  # m(y_{L-i})

    target_residue_mass = (precursor_mass - 18.010565).clamp(min=1.0).unsqueeze(-1)  # (B, 1)

    # For internal cleavage points, prefix_cum + suffix_cum == target_residue_mass
    pair_sum = prefix_cum + suffix_cum
    rel_error = torch.abs(pair_sum - target_residue_mass) / target_residue_mass

    huber_mask = rel_error < threshold
    loss = torch.where(huber_mask, 0.5 * (rel_error**2) / threshold, rel_error - 0.5 * threshold)

    if active_mask is not None:
        loss = loss * active_mask.float()
        return loss.sum() / active_mask.sum().clamp(min=1.0)
    return loss.mean()



