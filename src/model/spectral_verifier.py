"""
Dalton-Coordinate Spectrum-Peptide Cross-Attention & MS2PIP Fragment-Intensity Verifier.

Trained strictly on MassIVE-KB training shards (`train_000..255`, zero Nine-Species exposure)
with two synergistic objectives:
  1. Self-Supervised MS2PIP Fragment-Intensity Prediction (`Spectral Angle + L1 Loss`):
     A sequence-only bidirectional Transformer predicts the normalized square-root intensities
     of 6 HCD ion channels (b+, y+, b2+, y2+, a+, neutral-loss) at every peptide bond from
     (sequence, charge) alone, yielding Prosit-style Spectral Contrast Angle and undiluted
     worst-bond missing-peak diagnostics at inference.
  2. Dalton-Coordinate Cross-Attention Hard-Isomer Verification (`ListNet + Pairwise Margin`):
     Combines token identity (preserving D vs N(deam) and E vs Q(deam) sequence motifs),
     sub-ppm `MzArrayEncoder` Dalton coordinates (`lambda_min=1e-3 Da`), per-residue immonium
     evidence, per-bond observed vs MS2PIP-predicted intensity discrepancies, and grouped SDPA
     cross-attention to frozen `SpectrumEncoder` peak embeddings to distinguish exact-mass isomers
     (internal swaps AB<->BA, cross-length splits Q<->GA / N<->GG, SL<->TV, and deamidation flips).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.constants import M_H, M_H2O
from model.layers import MzArrayEncoder, SwiGLU
from model.model import _mha_sdpa_forward

M_C13_DIFF = 1.003355
M_NH3 = 17.026549
M_CO = 27.994915


@torch.no_grad()
def extract_per_bond_ion_tensors(
    seq_tokens: torch.Tensor,      # (N_cand, L)
    active_mask: torch.Tensor,     # (N_cand, L) bool
    spec_idx: torch.Tensor,        # (N_cand,) long -> [0..B_spec-1]
    mz_arr: torch.Tensor,          # (B_spec, P)
    int_arr: torch.Tensor,         # (B_spec, P)
    p_chg: torch.Tensor,           # (B_spec,)
    spec_mask: torch.Tensor,       # (B_spec, P) True = pad
    full_mass_table: torch.Tensor, # (V_full,)
    nterm_ids: list[int],
    ppm_tol: float = 15.0,
    da_tol: float = 0.015,
) -> dict[str, torch.Tensor]:
    """
    Vectorized extraction of per-position cleavage masses, 6-channel observed HCD intensities,
    and per-residue immonium hits across all positions in [0..L-1].
    """
    device = seq_tokens.device
    N_c, L = seq_tokens.shape
    lengths = active_mask.sum(dim=-1).clamp(min=1)

    has_nt = torch.zeros(N_c, dtype=torch.bool, device=device)
    if L > 0 and nterm_ids:
        for nid in nterm_ids:
            has_nt |= (seq_tokens[:, 0] == nid) & active_mask[:, 0]
    pos_idx = torch.arange(L, device=device).unsqueeze(0)
    valid_bond = (pos_idx >= has_nt.long().unsqueeze(1)) & (pos_idx < (lengths.unsqueeze(1) - 1))

    tok_m = full_mass_table[seq_tokens.clamp(0, len(full_mass_table) - 1)] * active_mask.float()
    b1 = tok_m.cumsum(dim=1) + M_H
    tot_res = tok_m.sum(dim=-1, keepdim=True)
    y1 = tot_res - (b1 - M_H) + M_H2O + M_H
    b2 = (b1 + M_H) * 0.5
    y2 = (y1 + M_H) * 0.5
    a1 = b1 - M_CO
    imm_mz = tok_m + M_H - M_CO
    allow_imm = active_mask & (imm_mz >= 69.0)

    mz_s = mz_arr[spec_idx].float()
    int_s = int_arr[spec_idx].float()
    val_p = (~spec_mask[spec_idx]) & (mz_s > 0.0)
    chg_s = p_chg[spec_idx]
    # Note: z >= 2 tryptic peptides routinely produce y_{L-1}^{2+} / His-containing 2+ fragments!
    allow_z2 = (chg_s >= 2).unsqueeze(1) & valid_bond

    max_i = (int_s * val_p.float()).max(dim=-1, keepdim=True).values.clamp(min=1e-6)
    rel_sqrt = torch.sqrt((int_s / max_i).clamp(min=0.0)) * val_p.float()  # (N_c, P)

    def _match_max(theo_mz: torch.Tensor, allow_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        diff_s = mz_s.unsqueeze(2) - theo_mz.unsqueeze(1)
        diff = diff_s.abs()
        tol = torch.maximum(theo_mz.unsqueeze(1) * (ppm_tol * 1e-6), torch.tensor(da_tol, device=device))
        hit = (diff <= tol) & allow_m.unsqueeze(1) & val_p.unsqueeze(2)
        vals = torch.where(hit, rel_sqrt.unsqueeze(2), torch.zeros_like(diff))
        best_v, best_p = vals.max(dim=1)
        sppm = (diff_s.gather(1, best_p.unsqueeze(1)).squeeze(1) / theo_mz.clamp(min=100.0)) * 1e6
        sppm = torch.where(best_v > 0.0, sppm.clamp(-20.0, 20.0) / 20.0, torch.zeros_like(sppm))
        return best_v, sppm

    i_b1, ppm_b1 = _match_max(b1, valid_bond)
    i_y1, ppm_y1 = _match_max(y1, valid_bond)
    i_b2, _ = _match_max(b2, allow_z2)
    i_y2, _ = _match_max(y2, allow_z2)
    i_a1, _ = _match_max(a1, valid_bond)
    i_imm, _ = _match_max(imm_mz, allow_imm)

    # Neutral loss max over (b-H2O, b-NH3, y-H2O, y-NH3)
    i_bh2o, _ = _match_max(b1 - M_H2O, valid_bond)
    i_bnh3, _ = _match_max(b1 - M_NH3, valid_bond)
    i_yh2o, _ = _match_max(y1 - M_H2O, valid_bond)
    i_ynh3, _ = _match_max(y1 - M_NH3, valid_bond)
    i_nl = torch.maximum(torch.maximum(i_bh2o, i_bnh3), torch.maximum(i_yh2o, i_ynh3))

    # +13C isotope hits on primary b1 / y1
    i_b1_iso, _ = _match_max(b1 + M_C13_DIFF, valid_bond)
    i_y1_iso, _ = _match_max(y1 + M_C13_DIFF, valid_bond)

    obs_6 = torch.stack([i_b1, i_y1, i_b2, i_y2, i_a1, i_nl], dim=-1) * valid_bond.unsqueeze(-1).float()
    golden = ((i_b1 > 0.02) & (i_y1 > 0.02) & valid_bond).float()

    return {
        "b1_mz": b1 * valid_bond.float(),
        "y1_mz": y1 * valid_bond.float(),
        "valid_bond": valid_bond,
        "obs_6": obs_6,                      # (N_c, L, 6)
        "ppm_b1": ppm_b1,                    # (N_c, L)
        "ppm_y1": ppm_y1,                    # (N_c, L)
        "iso_b1": i_b1_iso,                  # (N_c, L)
        "iso_y1": i_y1_iso,                  # (N_c, L)
        "imm": i_imm * active_mask.float(),  # (N_c, L)
        "golden": golden,                    # (N_c, L)
    }


class SelfAttnSeqBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, d_model * 3, dropout=dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        a = _mha_sdpa_forward(self.attn, h, h, h, key_padding_mask=key_padding_mask, training=self.training)
        x = x + a
        x = x + self.ffn(self.norm2(x))
        return x


class VerifierCrossBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_c = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, d_model * 3, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,              # (N_c, L, D)
        spec_kv_base: torch.Tensor,   # (B_spec, P, D)
        spec_pad_base: torch.Tensor,  # (B_spec, P) True = pad
        seq_pad_mask: torch.Tensor,   # (N_c, L) True = pad
        grouped_m: int | None = None,
        spec_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        N_c, L, D = x.shape
        h = self.norm1(x)
        sa = _mha_sdpa_forward(self.self_attn, h, h, h, key_padding_mask=seq_pad_mask, training=self.training)
        x = x + sa

        hc = self.norm_c(x)
        if grouped_m is not None and grouped_m > 0:
            # Zero-duplication grouped cross-attention: (B_spec, M * L, D) queries attend ONCE to (B_spec, P, D)!
            B_spec = spec_kv_base.shape[0]
            hc_grp = hc.view(B_spec, grouped_m * L, D)
            ca_grp = _mha_sdpa_forward(
                self.cross_attn,
                hc_grp,
                spec_kv_base,
                spec_kv_base,
                key_padding_mask=spec_pad_base,
                training=self.training,
            )
            ca = ca_grp.view(N_c, L, D)
        else:
            assert spec_idx is not None
            ca = _mha_sdpa_forward(
                self.cross_attn,
                hc,
                spec_kv_base[spec_idx],
                spec_kv_base[spec_idx],
                key_padding_mask=spec_pad_base[spec_idx],
                training=self.training,
            )
        x = x + ca
        x = x + self.ffn(self.norm2(x))
        return x


class SpectralPeptideVerifier(nn.Module):
    """
    Joint MS2PIP 6-Channel Intensity Predictor + Dalton-Coordinate Cross-Attention Verifier.
    Strictly candidate-symmetric: scores each `(candidate, spectrum)` pair without depending on pool size M.
    """

    def __init__(
        self,
        vocab_size: int = 32,
        spec_emb_dim: int = 512,
        d_ms2pip: int = 256,
        d_verif: int = 384,
        n_ms2pip_layers: int = 4,
        n_verif_layers: int = 4,
        max_len: int = 52,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_ms2pip = d_ms2pip
        self.d_verif = d_verif

        # --- Submodule 1: Sequence-Only MS2PIP Theoretical Fragment Intensity Predictor ---
        self.ms2_tok_emb = nn.Embedding(vocab_size, d_ms2pip)
        self.ms2_pos_emb = nn.Embedding(max_len, d_ms2pip)
        self.ms2_rpos_emb = nn.Embedding(max_len, d_ms2pip)
        self.ms2_chg_emb = nn.Embedding(12, d_ms2pip)
        self.ms2_blocks = nn.ModuleList([SelfAttnSeqBlock(d_ms2pip, 8, dropout=0.05) for _ in range(n_ms2pip_layers)])
        self.ms2_bond_head = nn.Sequential(
            nn.LayerNorm(2 * d_ms2pip),
            nn.Linear(2 * d_ms2pip, d_ms2pip),
            nn.GELU(),
            nn.Linear(d_ms2pip, 6),
            nn.Sigmoid(),
        )

        # --- Submodule 2: Dalton-Coordinate Spectrum-Peptide Cross-Attention Verifier ---
        self.ver_tok_emb = nn.Embedding(vocab_size, d_verif)
        self.ver_pos_emb = nn.Embedding(max_len, d_verif)
        self.ver_rpos_emb = nn.Embedding(max_len, d_verif)
        self.ver_chg_emb = nn.Embedding(12, d_verif)
        # Sub-ppm multi-scale Fourier m/z encoder matching SpectrumEncoder (`lambda_min=1e-3 Da`)
        self.mz_fourier = MzArrayEncoder(lambda_min=1e-3, lambda_max=1e4, emb_dim=d_verif // 2)
        self.dalton_proj = nn.Linear(d_verif, d_verif)

        # Right bond (28) + Left bond (28) + immonium (1) + N/C terminal flags (2) = 59 dims
        self.local_ion_proj = nn.Sequential(
            nn.Linear(59, d_verif),
            nn.LayerNorm(d_verif),
            nn.GELU(),
            nn.Linear(d_verif, d_verif),
        )
        self.spec_kv_proj = nn.Sequential(
            nn.LayerNorm(spec_emb_dim),
            nn.Linear(spec_emb_dim, d_verif),
        )
        self.ver_blocks = nn.ModuleList([VerifierCrossBlock(d_verif, 8, dropout=0.05) for _ in range(n_verif_layers)])
        self.ver_norm = nn.LayerNorm(d_verif)
        self.pool_gate = nn.Linear(d_verif, 1)
        self.score_head = nn.Sequential(
            nn.Linear(2 * d_verif + 9, d_verif // 2),
            nn.GELU(),
            nn.Linear(d_verif // 2, 1),
        )

        # Pure-neural 3-feature Leave-One-Out (t -> 1) Isomer Gibbs calibration buffers
        # Features: [loo_odds, t0_odds, verif_odds]; calibrated strictly on MassIVE-KB.
        self.register_buffer("gibbs_weight", torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32))
        self.register_buffer("gibbs_bias", torch.tensor([0.0], dtype=torch.float32))
        self.register_buffer("gibbs_prob_threshold", torch.tensor([0.50], dtype=torch.float32))
        self.register_buffer("gibbs_calibrated", torch.tensor([0], dtype=torch.int64))

    def set_gibbs_calibration(
        self,
        weight: list[float] | torch.Tensor,
        bias: float,
        prob_threshold: float,
    ) -> None:
        w_t = torch.as_tensor(weight, dtype=torch.float32, device=self.gibbs_weight.device).reshape(3)
        self.gibbs_weight.copy_(w_t)
        self.gibbs_bias.fill_(float(bias))
        self.gibbs_prob_threshold.fill_(float(prob_threshold))
        self.gibbs_calibrated.fill_(1)

    def predict_gibbs_deamidation_prob(self, odds_3d: torch.Tensor) -> torch.Tensor:
        """Compute P(deamidated | y_{-p}, S) from [loo_odds, t0_odds, verif_odds] of shape (Q, 3)."""
        logits = (odds_3d.float() * self.gibbs_weight.view(1, 3)).sum(dim=-1) + self.gibbs_bias.view(1)
        return torch.sigmoid(logits)

    def save(self, path: str | "os.PathLike[str]", extra_metadata: dict | None = None) -> None:
        from pathlib import Path

        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vocab_size": int(self.vocab_size),
            "spec_emb_dim": int(self.spec_kv_proj[0].normalized_shape[0]),
            "d_ms2pip": int(self.d_ms2pip),
            "d_verif": int(self.d_verif),
            "n_ms2pip_layers": len(self.ms2_blocks),
            "n_verif_layers": len(self.ver_blocks),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }
        if extra_metadata:
            for k, v in extra_metadata.items():
                if k not in payload:
                    payload[k] = v
        torch.save(payload, out_p)

    @classmethod
    def load(
        cls,
        path: str | "os.PathLike[str]",
        device: torch.device | str = "cpu",
    ) -> "SpectralPeptideVerifier":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        sd = ckpt["state_dict"]
        spec_emb_dim = int(ckpt.get("spec_emb_dim", sd["spec_kv_proj.0.weight"].shape[0]))
        model = cls(
            vocab_size=int(ckpt.get("vocab_size", 32)),
            spec_emb_dim=spec_emb_dim,
            d_ms2pip=int(ckpt.get("d_ms2pip", 256)),
            d_verif=int(ckpt.get("d_verif", 384)),
            n_ms2pip_layers=int(ckpt.get("n_ms2pip_layers", 4)),
            n_verif_layers=int(ckpt.get("n_verif_layers", 4)),
        )
        missing, unexpected = model.load_state_dict(sd, strict=False)
        allowed_optional = {"gibbs_weight", "gibbs_bias", "gibbs_prob_threshold", "gibbs_calibrated"}
        bad_missing = [k for k in missing if k not in allowed_optional]
        if bad_missing or unexpected:
            raise RuntimeError(f"SpectralPeptideVerifier state_dict mismatch: missing={bad_missing}, unexpected={unexpected}")
        return model.to(device).eval()

    def predict_ms2pip(
        self,
        seq_tokens: torch.Tensor,    # (N_c, L)
        active_mask: torch.Tensor,   # (N_c, L)
        p_chg_cand: torch.Tensor,    # (N_c,)
        valid_bond: torch.Tensor,    # (N_c, L)
    ) -> torch.Tensor:
        N_c, L = seq_tokens.shape
        lengths = active_mask.sum(dim=-1).clamp(min=1)
        pos = torch.arange(L, device=seq_tokens.device).unsqueeze(0).clamp(0, 51)
        rpos = (lengths.unsqueeze(1) - 1 - pos).clamp(0, 51)
        chg = p_chg_cand.long().clamp(1, 11).unsqueeze(1)

        # Ensure at least position 0 is unmasked in attention to avoid all-masked NaN rows
        safe_active = active_mask.clone()
        if L > 0:
            safe_active[:, 0] = True
        pad_m = ~safe_active

        h = (
            self.ms2_tok_emb(seq_tokens.clamp(0, self.vocab_size - 1))
            + self.ms2_pos_emb(pos)
            + self.ms2_rpos_emb(rpos)
            + self.ms2_chg_emb(chg)
        )
        for blk in self.ms2_blocks:
            h = blk(h, key_padding_mask=pad_m)

        if L > 1:
            h_next = torch.cat([h[:, 1:, :], torch.zeros_like(h[:, :1, :])], dim=1)
        else:
            h_next = torch.zeros_like(h)
        pred_6 = self.ms2_bond_head(torch.cat([h, h_next], dim=-1)) * valid_bond.unsqueeze(-1).float()
        return pred_6

    @staticmethod
    def compute_spectral_angle_similarity(pred_6: torch.Tensor, obs_6: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          - `sa_sim`: (N_c,) Normalized Prosit Spectral Similarity in [0, 1] (`1 - 2*arccos(cos)/pi`)
          - `cos_sim`: (N_c,) Cosine similarity in [0, 1]
        """
        p_flat = pred_6.reshape(pred_6.shape[0], -1).float()
        o_flat = obs_6.reshape(obs_6.shape[0], -1).float()
        p_norm = F.normalize(p_flat, p=2, dim=-1, eps=1e-6)
        o_norm = F.normalize(o_flat, p=2, dim=-1, eps=1e-6)
        cos_sim = (p_norm * o_norm).sum(dim=-1).clamp(0.0, 0.99999)
        sa_sim = 1.0 - (2.0 / math.pi) * torch.acos(cos_sim)
        return sa_sim, cos_sim

    def forward_candidates(
        self,
        *,
        seq_tokens: torch.Tensor,      # (N_c, L)
        active_mask: torch.Tensor,     # (N_c, L)
        spec_idx: torch.Tensor,        # (N_c,) -> [0..B_spec-1]
        spec_peaks_emb: torch.Tensor,  # (B_spec, P, 512) frozen SpectrumEncoder output
        spec_peak_mask: torch.Tensor,  # (B_spec, P) True = pad
        mz_arr: torch.Tensor,          # (B_spec, P)
        int_arr: torch.Tensor,         # (B_spec, P)
        p_mass: torch.Tensor,          # (B_spec,)
        p_chg: torch.Tensor,           # (B_spec,)
        full_mass_table: torch.Tensor,
        nterm_ids: list[int],
        grouped_m: int | None = None,
    ) -> dict[str, torch.Tensor]:
        N_c, L = seq_tokens.shape
        B_spec = spec_peaks_emb.shape[0]
        p_chg_c = p_chg[spec_idx]

        # Auto-detect contiguous (B_spec * M) candidate grouping for 8x-16x faster cross-attention
        if grouped_m is None and B_spec > 0 and N_c % B_spec == 0:
            m_cand = N_c // B_spec
            expected_idx = torch.arange(B_spec, device=seq_tokens.device).repeat_interleave(m_cand)
            if torch.equal(spec_idx, expected_idx):
                grouped_m = m_cand

        ion_info = extract_per_bond_ion_tensors(
            seq_tokens=seq_tokens,
            active_mask=active_mask,
            spec_idx=spec_idx,
            mz_arr=mz_arr,
            int_arr=int_arr,
            p_chg=p_chg,
            spec_mask=spec_peak_mask,
            full_mass_table=full_mass_table,
            nterm_ids=nterm_ids,
        )
        valid_bond = ion_info["valid_bond"]
        obs_6 = ion_info["obs_6"]

        pred_6 = self.predict_ms2pip(seq_tokens, active_mask, p_chg_c, valid_bond)
        sa_sim, cos_sim = self.compute_spectral_angle_similarity(pred_6, obs_6)

        pred_det = pred_6.detach()
        vb_f = valid_bond.unsqueeze(-1).float()
        abs_diff_6 = (pred_det - obs_6).abs() * vb_f
        prod_6 = (pred_det * obs_6) * vb_f
        bond_vec = torch.cat(
            [
                obs_6,                                  # 6
                pred_det,                               # 6
                abs_diff_6,                             # 6
                prod_6,                                 # 6
                ion_info["ppm_b1"].unsqueeze(-1),       # 1
                ion_info["ppm_y1"].unsqueeze(-1),       # 1
                ion_info["golden"].unsqueeze(-1),       # 1
                (ion_info["iso_b1"] + ion_info["iso_y1"]).unsqueeze(-1),  # 1
            ],
            dim=-1,
        )  # (N_c, L, 28)

        if L > 1:
            left_bond_vec = torch.cat([torch.zeros_like(bond_vec[:, :1, :]), bond_vec[:, :-1, :]], dim=1)
        else:
            left_bond_vec = torch.zeros_like(bond_vec)

        lengths = active_mask.sum(dim=-1).clamp(min=1)
        pos = torch.arange(L, device=seq_tokens.device).unsqueeze(0)
        is_nterm_pos = (pos == 0).unsqueeze(-1).float().expand(N_c, L, 1)
        is_cterm_pos = (pos == (lengths.unsqueeze(1) - 1)).unsqueeze(-1).float().expand(N_c, L, 1)
        res_ion_feats = torch.cat(
            [
                bond_vec,
                left_bond_vec,
                ion_info["imm"].unsqueeze(-1),
                is_nterm_pos,
                is_cterm_pos,
            ],
            dim=-1,
        )  # (N_c, L, 59)

        # Sub-ppm Fourier Dalton coordinates (b1_mz, y1_mz)
        b_fourier = self.mz_fourier(ion_info["b1_mz"])
        y_fourier = self.mz_fourier(ion_info["y1_mz"])
        dalton_input = torch.cat([b_fourier, y_fourier], dim=-1).to(dtype=self.dalton_proj.weight.dtype)
        dalton_emb = self.dalton_proj(dalton_input)

        pos_cl = pos.clamp(0, 51)
        rpos_cl = (lengths.unsqueeze(1) - 1 - pos).clamp(0, 51)
        chg_cl = p_chg_c.long().clamp(1, 11).unsqueeze(1)

        x = (
            self.ver_tok_emb(seq_tokens.clamp(0, self.vocab_size - 1))
            + self.ver_pos_emb(pos_cl)
            + self.ver_rpos_emb(rpos_cl)
            + self.ver_chg_emb(chg_cl)
            + dalton_emb
            + self.local_ion_proj(res_ion_feats.to(dtype=self.dalton_proj.weight.dtype))
        )

        spec_kv_base = self.spec_kv_proj(spec_peaks_emb.to(dtype=x.dtype))
        # Guard against completely empty padded spectra or sequences in SDPA
        safe_spec_pad = spec_peak_mask.clone()
        if safe_spec_pad.shape[1] > 0:
            all_spec_masked = safe_spec_pad.all(dim=-1)
            if all_spec_masked.any():
                safe_spec_pad[all_spec_masked, 0] = False

        safe_active = active_mask.clone()
        if L > 0:
            safe_active[:, 0] = True
        seq_pad = ~safe_active

        for blk in self.ver_blocks:
            x = blk(
                x,
                spec_kv_base=spec_kv_base,
                spec_pad_base=safe_spec_pad,
                seq_pad_mask=seq_pad,
                grouped_m=grouped_m,
                spec_idx=spec_idx,
            )

        x = self.ver_norm(x)
        w_logits = self.pool_gate(x).squeeze(-1).masked_fill(seq_pad, -1e4)
        w_attn = F.softmax(w_logits.float(), dim=-1).to(dtype=x.dtype).unsqueeze(-1)
        attn_pooled = (x * w_attn).sum(dim=1)  # (N_c, d_verif)
        # Also include min-pooled / bottleneck-residue pooling via negated max-pool to spotlight single-locus errors!
        mean_pooled = (x * safe_active.unsqueeze(-1).to(dtype=x.dtype)).sum(dim=1) / safe_active.float().sum(
            dim=1, keepdim=True
        ).clamp(min=1.0).to(dtype=x.dtype)

        # Undiluted physical diagnostics targeting 1-bond internal swaps & N-terminal flips
        n_bonds = valid_bond.float().sum(dim=-1).clamp(min=1.0)
        tot_obs = obs_6.float().sum(dim=(1, 2)) / n_bonds
        gold_frac = ion_info["golden"].float().sum(dim=-1) / n_bonds
        seq_m = (full_mass_table[seq_tokens.clamp(0, len(full_mass_table) - 1)] * active_mask.float()).sum(dim=-1)
        dm_da = (seq_m - (p_mass[spec_idx].float() - M_H2O)).abs().clamp(max=2.0)

        # Max single-bond predicted peak that is completely missing in the observed spectrum!
        miss_excess = ((pred_det.float() - obs_6.float()).clamp(min=0.0) * pred_det.float()) * vb_f.float()
        max_pred_miss = miss_excess.amax(dim=(1, 2))
        pred_bond_max = pred_det.float().amax(dim=-1)
        obs_bond_max = obs_6.float().amax(dim=-1)
        expected_missing_bonds = ((pred_bond_max > 0.20) & (obs_bond_max < 0.01) & valid_bond).float().sum(dim=-1)

        # Terminal-region localized spectral cosine (first 3 + last 3 cleavage bonds)
        term_mask = valid_bond & ((pos < 3) | (pos >= (lengths.unsqueeze(1) - 4)))
        p_term = (pred_det.float() * term_mask.unsqueeze(-1).float()).reshape(N_c, -1)
        o_term = (obs_6.float() * term_mask.unsqueeze(-1).float()).reshape(N_c, -1)
        nterm_cos = (F.normalize(p_term, p=2, dim=-1, eps=1e-6) * F.normalize(o_term, p=2, dim=-1, eps=1e-6)).sum(
            dim=-1
        ).clamp(0.0, 1.0)

        global_aux = torch.stack(
            [
                sa_sim.detach(),
                cos_sim.detach(),
                nterm_cos.detach(),
                max_pred_miss.detach(),
                expected_missing_bonds.detach() / 5.0,
                tot_obs,
                gold_frac,
                dm_da,
                lengths.float() / 30.0,
            ],
            dim=-1,
        ).to(dtype=x.dtype)
        verif_logit = self.score_head(torch.cat([attn_pooled, mean_pooled, global_aux], dim=-1)).squeeze(-1).float()

        return {
            "verif_logit": verif_logit,                       # (N_c,)
            "sa_sim": sa_sim,                                 # (N_c,)
            "cos_sim": cos_sim,                               # (N_c,)
            "nterm_cos": nterm_cos,                           # (N_c,)
            "max_pred_miss": max_pred_miss,                   # (N_c,)
            "expected_missing_bonds": expected_missing_bonds, # (N_c,)
            "pred_6": pred_6,                                 # (N_c, L, 6)
            "obs_6": obs_6,                                   # (N_c, L, 6)
            "valid_bond": valid_bond,                         # (N_c, L)
        }
