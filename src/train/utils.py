import random
import torch
from data.lengths import MAX_PEPTIDE_LENGTH, MIN_PEPTIDE_LENGTH


def length_noiser(
    batch_lengths: torch.Tensor,
    noising_prob: float = 0.1,
    max_: int = MAX_PEPTIDE_LENGTH,
    min_: int = MIN_PEPTIDE_LENGTH,
    per_sample: bool = False,
    return_mask: bool = False,
) -> tuple[torch.Tensor, bool | torch.Tensor]:
    """
    Perturb peptide lengths by +/-1 with probability `noising_prob`.

    Args:
        batch_lengths: Tensor of peptide lengths (B,).
        noising_prob: Probability of perturbing lengths.
        max_: Maximum allowed peptide length.
        min_: Minimum allowed peptide length.
        per_sample: If True, draw independent +/-1 perturbations per item; if False (default,
            matching MassIVE-KB v3 pretraining), synchronize perturbation at the batch level
            so unperturbed batches retain full precursor/cumulative mass supervision.
        return_mask: If True, return the per-sample boolean mask `(noised != batch_lengths)` of
            shape (B,) as the second tuple element (recommended when `per_sample=True` at large
            batch sizes so mass losses can be masked per sample rather than per batch).

    Returns:
        (noised_lengths, is_noised)
    """
    if noising_prob <= 0.0:
        if return_mask:
            return batch_lengths, torch.zeros_like(batch_lengths, dtype=torch.bool)
        return batch_lengths, False

    if per_sample:
        u = torch.rand(batch_lengths.shape, device=batch_lengths.device, dtype=torch.float32)
        delta = torch.zeros_like(batch_lengths)
        delta = torch.where(u <= (noising_prob / 2.0), torch.full_like(batch_lengths, -1), delta)
        delta = torch.where(
            (u > (noising_prob / 2.0)) & (u <= noising_prob),
            torch.full_like(batch_lengths, 1),
            delta,
        )
        noised = (batch_lengths + delta).clamp(min=min_, max=max_)
        changed = noised != batch_lengths
        return noised, (changed if return_mask else bool(changed.any().item()))

    r = random.random()
    if r <= noising_prob / 2.0:
        noised = (batch_lengths - 1).clamp(min=min_, max=max_)
        changed = noised != batch_lengths
        return noised, (changed if return_mask else bool(changed.any().item()))

    elif r <= noising_prob:
        noised = (batch_lengths + 1).clamp(min=min_, max=max_)
        changed = noised != batch_lengths
        return noised, (changed if return_mask else bool(changed.any().item()))

    if return_mask:
        return batch_lengths, torch.zeros_like(batch_lengths, dtype=torch.bool)
    return batch_lengths, False


def get_recommended_batch_size(target_vram_pct: float = 0.85) -> int:
    """Recommend batch size based on available GPU VRAM."""
    if not torch.cuda.is_available():
        return 64
    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if total_mem_gb >= 70:
        return 1792
    elif total_mem_gb >= 35:
        return 896
    elif total_mem_gb >= 20:
        return 448
    else:
        return 128

