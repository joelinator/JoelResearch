"""
Quantization-drift-compensated, position-aware dynamic programming reachability table
for exact combinatorial precursor mass guidance (KnapsackDP).

Guarantees 0% false pruning for continuous precursor mass conservation:
    |sum_{i=1}^L m(a_i) + m_{H2O} - M_prec| <= tau
by expanding the 1D max-pooling half-window at remaining depth k by the exact worst-case
cumulative grid-quantization drift k * eps_max + 0.5 * bin_size, while supporting
single N-terminal modifications (+42.01, +43.01, -17.03) strictly at sequence position 0.
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F
from data.constants import AA_MASSES_DICT, N_TERM_MODIFICATIONS, RESIDUE_PTM_TOKENS, STANDARD_AMINO_ACIDS
from data.lengths import MAX_PEPTIDE_LENGTH


def calculate_charge_adaptive_tolerance(
    precursor_mass: float,
    precursor_charge: int,
    tolerance_ppm: float,
    alpha: float = 0.1,
) -> float:
    """Scale mass tolerance slightly with charge state to account for higher-z noise."""
    base_tolerance_da = precursor_mass * tolerance_ppm * 1e-6
    charge_factor = 1.0 + alpha * (max(1, precursor_charge) - 1)
    return base_tolerance_da * charge_factor


class ExactReachabilityDP:
    """
    Precomputed GPU reachability tables with exact quantization-drift compensation:
      - `dp_table[k, b]`: True iff k interior amino acids/PTMs sum to shifted bin b.
      - `dp_nterm_table[k, b]`: True iff k positions (where position 0 may optionally
        carry a single N-terminal modification from N_TERM_MODIFICATIONS) sum to shifted bin b.
    """

    _cached_instance: ExactReachabilityDP | None = None

    def __init__(
        self,
        aa_masses: list[float] | torch.Tensor | None = None,
        nterm_masses: list[float] | None = None,
        max_len: int = MAX_PEPTIDE_LENGTH,
        max_mass: float = 5500.0,
        min_mass: float = -50.0,
        bin_size: float = 0.01,
        tol_da: float = 0.10,
        drift_compensation: bool = True,
        device: torch.device | str = "cpu",
    ):
        self.max_len = max_len
        self.max_mass = max_mass
        self.min_mass = min_mass
        self.bin_size = bin_size
        self.tol_da = tol_da
        self.drift_compensation = drift_compensation
        self.device = torch.device(device)

        self.bin_offset = int(round(abs(min_mass) / bin_size)) if min_mass < 0.0 else 0
        # Upper bin headroom ensures (k-1)-interior partial sums never clip before applying negative
        # N-terminal shifts (e.g. -17.03 Da) or positive per-token grid rounding drift k * eps_max.
        self.headroom_bins = int(math.ceil((20.0 + max_len * 0.01) / bin_size))
        self.num_bins = int(round(max_mass / bin_size)) + self.bin_offset + self.headroom_bins + 1
        self.f32_ulp_da = 5e-4 if drift_compensation else 0.0

        if aa_masses is None:
            raw_masses = [
                AA_MASSES_DICT[aa]
                for aa in STANDARD_AMINO_ACIDS
                if aa in AA_MASSES_DICT and AA_MASSES_DICT[aa] > 0
            ]
            for k in RESIDUE_PTM_TOKENS:
                if k in AA_MASSES_DICT and AA_MASSES_DICT[k] > 0:
                    raw_masses.append(AA_MASSES_DICT[k])
            masses = sorted(set(raw_masses))
            if nterm_masses is None:
                nterm_masses = sorted(
                    set(AA_MASSES_DICT[m] for m in N_TERM_MODIFICATIONS if m in AA_MASSES_DICT)
                )
        elif isinstance(aa_masses, torch.Tensor):
            masses = sorted(set(float(m) for m in aa_masses.view(-1).tolist() if float(m) > 50.0))
            if nterm_masses is None:
                nterm_masses = []
        else:
            masses = sorted(set(float(m) for m in aa_masses if float(m) > 50.0))
            if nterm_masses is None:
                nterm_masses = []

        self.masses = masses
        self.nterm_masses = list(nterm_masses)
        self.masses_tensor = torch.tensor(self.masses, dtype=torch.float32, device=self.device)
        all_m = self.masses + self.nterm_masses
        self.all_first_masses_tensor = torch.tensor(all_m, dtype=torch.float32, device=self.device)

        # Precompute exact continuous 2-token pair sums in float64 before casting to float32
        if self.masses_tensor.numel() > 0:
            m64 = torch.tensor(self.masses, dtype=torch.float64, device=self.device)
            p_std = (m64.unsqueeze(0) + m64.unsqueeze(1)).reshape(-1)
            self.pair_masses_std = torch.unique(p_std.to(torch.float32))
        else:
            self.pair_masses_std = torch.empty(0, dtype=torch.float32, device=self.device)
        if self.all_first_masses_tensor.numel() > 0 and self.masses_tensor.numel() > 0:
            # First token in {interior U nterm}, second token in {interior}
            f64 = torch.tensor(all_m, dtype=torch.float64, device=self.device)
            m64 = torch.tensor(self.masses, dtype=torch.float64, device=self.device)
            p_nt = (f64.unsqueeze(1) + m64.unsqueeze(0)).reshape(-1)
            self.pair_masses_nt = torch.unique(p_nt.to(torch.float32))
        else:
            self.pair_masses_nt = self.pair_masses_std

        # Exact worst-case per-token quantization rounding error |round(m/dm)*dm - m|
        if all_m:
            self.max_token_quant_err = max(abs(round(m / bin_size) * bin_size - m) for m in all_m)
        else:
            self.max_token_quant_err = 0.5 * bin_size

        self.dp_table, self.dp_nterm_table = self._build_dp_tables()
        self.pooled_table = self._pool_for_tolerance(self.dp_table, tol_da)
        self.pooled_nterm_table = self._pool_for_tolerance(self.dp_nterm_table, tol_da)

    def _build_dp_tables(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Construct unpooled interior DP table and N-terminal-inclusive DP table."""
        table = torch.zeros((self.max_len + 1, self.num_bins), dtype=torch.bool, device=self.device)
        table[0, self.bin_offset] = True

        mass_bins = sorted(
            set(
                int(round(m / self.bin_size))
                for m in self.masses
                if 0 < int(round(m / self.bin_size)) < (self.num_bins - self.bin_offset)
            )
        )

        for k in range(1, self.max_len + 1):
            prev = table[k - 1]
            curr = torch.zeros(self.num_bins, dtype=torch.bool, device=self.device)
            for mb in mass_bins:
                curr[mb:] |= prev[:-mb]
            table[k] = curr

        # Build N-terminal-inclusive reachability table:
        # k remaining positions where position 0 is among them (can take either an interior AA
        # OR a single N-terminal modification token in N_TERM_MODIFICATIONS).
        nterm_table = table.clone()
        nterm_bins = [int(round(m / self.bin_size)) for m in self.nterm_masses]
        if nterm_bins:
            for k in range(1, self.max_len + 1):
                prev = table[k - 1]
                row = nterm_table[k].clone()
                for nb in nterm_bins:
                    if nb > 0 and nb < self.num_bins:
                        row[nb:] |= prev[:-nb]
                    elif nb < 0 and (-nb) < self.num_bins:
                        shift = -nb
                        row[:-shift] |= prev[shift:]
                    elif nb == 0:
                        row |= prev
                nterm_table[k] = row

        return table, nterm_table

    def _pool_for_tolerance(self, base_table: torch.Tensor, tol_da: float) -> torch.Tensor:
        """
        Apply depth-dependent 1D max-pooling over the tolerance + quantization-drift window
        so no valid continuous-mass multiset is ever falsely pruned.
        """
        pooled = torch.zeros_like(base_table)
        pooled[0] = base_table[0]
        float_rows = base_table.float()

        for k in range(1, self.max_len + 1):
            drift_da = (
                (k * self.max_token_quant_err + 0.5 * self.bin_size + self.f32_ulp_da)
                if self.drift_compensation
                else 0.0
            )
            w = max(1, int(math.ceil((tol_da + drift_da) / self.bin_size)))
            kernel_size = 2 * w + 1
            row_in = float_rows[k].view(1, 1, -1)
            row_out = F.max_pool1d(row_in, kernel_size=kernel_size, stride=1, padding=w).view(-1)
            pooled[k] = row_out[: self.num_bins] > 0.5

        return pooled

    def to(self, device: torch.device | str) -> ExactReachabilityDP:
        dev = torch.device(device)
        if self.device != dev:
            self.device = dev
            self.dp_table = self.dp_table.to(dev)
            self.dp_nterm_table = self.dp_nterm_table.to(dev)
            self.pooled_table = self.pooled_table.to(dev)
            self.pooled_nterm_table = self.pooled_nterm_table.to(dev)
            self.masses_tensor = self.masses_tensor.to(dev)
            self.all_first_masses_tensor = self.all_first_masses_tensor.to(dev)
            self.pair_masses_std = self.pair_masses_std.to(dev)
            self.pair_masses_nt = self.pair_masses_nt.to(dev)
        return self

    def is_length_reachable(
        self,
        length: int | torch.Tensor,
        target_residue_mass: float | torch.Tensor,
    ) -> torch.Tensor:
        """
        Check whether a complete peptide of `length` tokens (with optional N-term mod at pos 0
        when length >= 2) can sum to `target_residue_mass` within `tol_da`.
        """
        if not isinstance(length, torch.Tensor):
            length = torch.tensor(length, device=self.device, dtype=torch.long)
        if not isinstance(target_residue_mass, torch.Tensor):
            target_residue_mass = torch.tensor(target_residue_mass, device=self.device, dtype=torch.float32)
        length = length.to(device=self.device, dtype=torch.long)
        target_residue_mass = target_residue_mass.to(device=self.device, dtype=torch.float32)

        # Length 1 must be a genuine residue (cannot be a standalone N-terminal modifier)
        reach_no_nterm = self.is_reachable(length, target_residue_mass, allow_nterm=False)
        reach_with_nterm = self.is_reachable(length, target_residue_mass, allow_nterm=True)
        return torch.where(length >= 2, reach_with_nterm, reach_no_nterm)

    def is_reachable(
        self,
        k: int | torch.Tensor,
        remaining_mass: float | torch.Tensor,
        precursor_mass: float | None = None,
        precursor_charge: int | None = None,
        tolerance_ppm: float | None = None,
        allow_nterm: bool | torch.Tensor = False,
    ) -> torch.Tensor:
        """
        Query exact reachability: can `k` remaining positions sum to `remaining_mass` within `tol_da`?

        At k == 0, evaluates exact continuous mass conservation |remaining_mass| <= tol_check.
        At k == 1, evaluates exact continuous single-token distance against valid token masses
        (zero grid error on the penultimate step as well!).
        At k >= 2, queries the drift-compensated O(1) GPU lookup table.
        """
        if precursor_mass is not None and precursor_charge is not None and tolerance_ppm is not None:
            tol_check = calculate_charge_adaptive_tolerance(precursor_mass, precursor_charge, tolerance_ppm)
            table_std = self._pool_for_tolerance(self.dp_table, tol_check)
            table_nt = self._pool_for_tolerance(self.dp_nterm_table, tol_check)
        else:
            tol_check = self.tol_da
            table_std = self.pooled_table
            table_nt = self.pooled_nterm_table

        if not isinstance(remaining_mass, torch.Tensor):
            remaining_mass = torch.tensor(remaining_mass, device=self.device, dtype=torch.float32)
        if not isinstance(k, torch.Tensor):
            k = torch.tensor(k, device=self.device, dtype=torch.long)

        k = k.to(device=self.device, dtype=torch.long)
        remaining_mass = remaining_mass.to(device=self.device, dtype=torch.float32)

        tol_eff = tol_check + self.f32_ulp_da

        # Broadcast k and remaining_mass to common shape
        k_b, rem_b = torch.broadcast_tensors(k, remaining_mass)

        # 1. Exact continuous check for k == 0
        k0_valid = (k_b == 0) & (rem_b.abs() <= tol_eff)

        # 2. Exact continuous check for k == 1 (eliminates grid error for 2-step endings)
        if (k_b == 1).any() and self.masses_tensor.numel() > 0:
            diff_std = (rem_b.unsqueeze(-1) - self.masses_tensor).abs().min(dim=-1).values <= tol_eff
            if self.all_first_masses_tensor.numel() > 0:
                diff_nt = (rem_b.unsqueeze(-1) - self.all_first_masses_tensor).abs().min(dim=-1).values <= tol_eff
            else:
                diff_nt = diff_std
            if isinstance(allow_nterm, torch.Tensor):
                allow_b = allow_nterm.to(device=self.device, dtype=torch.bool).expand_as(k_b)
                k1_valid = (k_b == 1) & torch.where(allow_b, diff_nt, diff_std)
            elif allow_nterm:
                k1_valid = (k_b == 1) & diff_nt
            else:
                k1_valid = (k_b == 1) & diff_std
        else:
            k1_valid = torch.zeros_like(k0_valid)

        # 3. Exact continuous check for k == 2 (eliminates grid error for 3-step endings)
        if (k_b == 2).any() and self.pair_masses_std.numel() > 0:
            pdiff_std = (rem_b.unsqueeze(-1) - self.pair_masses_std).abs().min(dim=-1).values <= tol_eff
            if self.pair_masses_nt.numel() > 0:
                pdiff_nt = (rem_b.unsqueeze(-1) - self.pair_masses_nt).abs().min(dim=-1).values <= tol_eff
            else:
                pdiff_nt = pdiff_std
            if isinstance(allow_nterm, torch.Tensor):
                allow_b = allow_nterm.to(device=self.device, dtype=torch.bool).expand_as(k_b)
                k2_valid = (k_b == 2) & torch.where(allow_b, pdiff_nt, pdiff_std)
            elif allow_nterm:
                k2_valid = (k_b == 2) & pdiff_nt
            else:
                k2_valid = (k_b == 2) & pdiff_std
        else:
            k2_valid = torch.zeros_like(k0_valid)

        # 4. Drift-compensated GPU table lookup for k >= 3
        min_allowed = self.min_mass - tol_eff
        in_range = (k_b >= 3) & (k_b <= self.max_len) & (rem_b >= min_allowed) & (rem_b <= self.max_mass + tol_eff)
        bins = (rem_b / self.bin_size).round().long() + self.bin_offset
        bins_clamped = bins.clamp(0, self.num_bins - 1)
        clamped_k = k_b.clamp(0, self.max_len)

        dp_std = table_std[clamped_k, bins_clamped] & in_range
        if isinstance(allow_nterm, torch.Tensor):
            allow_b = allow_nterm.to(device=self.device, dtype=torch.bool).expand_as(k_b)
            dp_nt = table_nt[clamped_k, bins_clamped] & in_range
            dp_valid = torch.where(allow_b, dp_nt, dp_std)
        elif allow_nterm:
            dp_valid = table_nt[clamped_k, bins_clamped] & in_range
        else:
            dp_valid = dp_std

        return torch.where(
            k_b == 0,
            k0_valid,
            torch.where(k_b == 1, k1_valid, torch.where(k_b == 2, k2_valid, dp_valid)),
        )

    @classmethod
    def get_default(cls, device: torch.device | str = "cpu", tol_da: float = 0.10) -> ExactReachabilityDP:
        """Get or initialize default singleton instance."""
        dev = torch.device(device)
        if cls._cached_instance is None:
            cls._cached_instance = cls(device=dev, tol_da=tol_da)
        elif cls._cached_instance.device != dev or abs(cls._cached_instance.tol_da - tol_da) > 1e-5:
            cls._cached_instance = cls(device=dev, tol_da=tol_da)
        return cls._cached_instance

    @classmethod
    def get_instance(cls, **kwargs) -> ExactReachabilityDP:
        """Get singleton instance, creating it if needed."""
        if cls._cached_instance is None:
            cls._cached_instance = cls(**kwargs)
        return cls._cached_instance
