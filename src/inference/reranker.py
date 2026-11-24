# Candidate reranker for de novo peptide sequencing.
# Supports:
#   1. Legacy 16-feature Linear / MLP ListNet reranker (`mode="linear"` / `mode="mlp"`), and
#   2. Contrastive Hybrid Set-Transformer + Pointwise & Pairwise GBDT Ensemble (`mode="contrastive_hybrid"`),
#      combining simultaneous disagreement-locus decoder verification, t=0 marginal log-likelihoods,
#      sub-15ppm Gaussian + +13C isotope MS/MS physics, nested isobaric split alignment (Q<->AG/GA, N<->GG),
#      and trajectory MBR consensus. All tree predictors are exported to pure PyTorch tensors so
#      `torch.load(..., weights_only=True)` works safely with zero pickle/sklearn runtime dependency.

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURE_NAMES = [
    "cand_length_log_prob",
    "mean_log_prob",
    "total_log_prob",
    "frag_score",
    "explained_intensity",
    "ladder_score",
    "theo_coverage",
    "ion_balance",
    "unmatched_penalty",
    "term_bonus",
    "ppm_error",
    "mass_gate_20ppm",
    "mass_gate_10ppm",
    "mass_gaussian",
    "len_diff_expected",
    "cand_length",
]

CONTRASTIVE_FEATURE_NAMES = [
    "cand_length_log_prob",       # 0
    "cand_length_prob",           # 1
    "mean_log_prob",              # 2
    "total_log_prob",             # 3
    "neg_log_err_rate",           # 4
    "min1_unmask_lp",             # 5
    "min2_unmask_lp",             # 6
    "step0_marginal_mean_ll",     # 7
    "step0_marginal_min_ll",      # 8
    "step0_split_locus_ll",       # 9
    "contender_disagree_ll_diff", # 10
    "vote_frac_il",               # 11
    "posterior_mass_il",          # 12
    "len_trajectory_mass",        # 13
    "mbr_cleav_consensus",        # 14
    "is_greedy_branch",           # 15
    "frag_score_50mda",           # 16
    "gauss_cleav_score_12mda",    # 17
    "gauss_cleav_unnorm_12mda",   # 18
    "cleav_cov_15ppm",            # 19
    "n_cleav_15ppm",              # 20
    "bracket_cov_15ppm",          # 21
    "isotope_confirmed_frac",     # 22
    "expl_sqrt_int_15ppm",        # 23
    "expl_sqrt_int_50mda",        # 24
    "ladder_score_50mda",         # 25
    "theo_coverage_50mda",        # 26
    "ion_balance",                # 27
    "unmatched_penalty",          # 28
    "term_bonus",                 # 29
    "pairwise_diag_15ppm_win",    # 30
    "is_longer_nested_split",     # 31
    "is_shorter_nested_split",    # 32
    "nested_split_ion_evidence",  # 33
    "nested_split_mlp_gain",      # 34
    "cal_ppm_error_clamped",      # 35
    "mass_gate_cal_15ppm",        # 36
    "mass_ok_01da",               # 37
    "cand_length",                # 38
]

MASS_OK_COL = CONTRASTIVE_FEATURE_NAMES.index("mass_ok_01da")


def extract_candidate_features(
    candidate_records: List[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract legacy 16-feature matrix (N, M, 16) and ground-truth I/L match matrix (N, M).
    """
    N = len(candidate_records)
    M = len(candidate_records[0]["candidates"])
    D = len(FEATURE_NAMES)

    features = np.zeros((N, M, D), dtype=np.float32)
    match_il = np.zeros((N, M), dtype=bool)

    for i, r in enumerate(candidate_records):
        tgt = str(r.get("target", ""))
        tgt_il = tgt.replace("I", "L")
        p_m = float(r.get("precursor_mass", 1000.0))
        expected_len = round((p_m - 18.015) / 111.1)

        c_seqs = r["candidates"]
        c_lens = r["cand_lengths"]
        c_len_lp = r.get("cand_length_log_prob", [0.0] * M)
        c_mean_lp = r.get("mean_log_prob", [0.0] * M)
        c_frag = r.get("frag_score", [0.0] * M)
        c_expl = r.get("explained_intensity", [0.0] * M)
        c_ladd = r.get("ladder_score", [0.0] * M)
        c_cov = r.get("theo_coverage", [0.0] * M)
        c_bal = r.get("ion_balance", [0.0] * M)
        c_unm = r.get("unmatched_penalty", [0.0] * M)
        c_term = r.get("term_bonus", [0.0] * M)
        c_ppm = r.get("ppm_error", [0.0] * M)

        for j in range(min(M, len(c_seqs))):
            seq = c_seqs[j]
            seq_il = seq.replace("I", "L")
            match_il[i, j] = (seq_il == tgt_il)

            l_j = float(c_lens[j])
            mean_lp = float(c_mean_lp[j])
            total_lp = mean_lp * l_j
            ppm = float(c_ppm[j])

            features[i, j, 0] = float(c_len_lp[j])
            features[i, j, 1] = mean_lp
            features[i, j, 2] = total_lp
            features[i, j, 3] = float(c_frag[j])
            features[i, j, 4] = float(c_expl[j])
            features[i, j, 5] = float(c_ladd[j])
            features[i, j, 6] = float(c_cov[j])
            features[i, j, 7] = float(c_bal[j])
            features[i, j, 8] = float(c_unm[j])
            features[i, j, 9] = float(c_term[j])
            features[i, j, 10] = ppm
            features[i, j, 11] = 1.0 if ppm <= 20.0 else 0.0
            features[i, j, 12] = 1.0 if ppm <= 10.0 else 0.0
            features[i, j, 13] = float(np.exp(-0.5 * (ppm / 10.0) ** 2))
            features[i, j, 14] = abs(l_j - expected_len)
            features[i, j, 15] = l_j

    return features, match_il


def extract_contrastive_features_from_records(
    candidate_records: List[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract pre-computed (N, M, 39) contrastive features and (N, M) I/L match matrix from candidate records.
    """
    N = len(candidate_records)
    M = len(candidate_records[0]["candidates"])
    D = len(CONTRASTIVE_FEATURE_NAMES)
    features = np.zeros((N, M, D), dtype=np.float32)
    match_il = np.zeros((N, M), dtype=bool)

    for i, r in enumerate(candidate_records):
        tgt_il = str(r.get("target", "")).replace("I", "L")
        c_seqs = r["candidates"]
        for j in range(min(M, len(c_seqs))):
            match_il[i, j] = (c_seqs[j].replace("I", "L") == tgt_il)
        cf = r["contrastive_features"]
        if torch.is_tensor(cf):
            features[i] = cf.detach().cpu().numpy()
        else:
            features[i] = np.asarray(cf, dtype=np.float32)
    return features, match_il


def build_relational_features(X: np.ndarray, mass_ok: np.ndarray | None = None) -> np.ndarray:
    """
    Construct candidate-count-invariant within-spectrum relational features of shape (N, M, 5*D):
      1. Raw features X
      2. Difference from valid-beam leader: X - max_valid(X)
      3. Margin vs best competing candidate: (X - second_best) for leader, (X - best) for others
      4. Within-beam Z-score over mass-valid candidates
      5. Within-beam percentile rank in [0, 1]
    """
    N, M, D = X.shape
    if mass_ok is None:
        mass_ok = X[:, :, MASS_OK_COL] > 0.5
    valid = mass_ok[:, :, None]
    any_v = valid.any(axis=1, keepdims=True)
    mask = np.where(any_v, valid, np.ones_like(valid, dtype=bool))

    xm = np.where(mask, X, -1e9)
    if M >= 2:
        part = np.partition(xm, -2, axis=1)
        top1 = part[:, -1:, :]
        top2 = part[:, -2:-1, :]
    else:
        top1 = xm
        top2 = xm

    diff_top1 = np.clip(X - top1, -20.0, 20.0)
    margin = np.clip(
        np.where(X >= top1 - 1e-7, X - np.maximum(top2, -1e5), X - top1),
        -20.0,
        20.0,
    )
    cnt = np.maximum(1.0, mask.sum(axis=1, keepdims=True).astype(np.float32))
    mean_v = (X * mask).sum(axis=1, keepdims=True) / cnt
    std_v = np.sqrt((((X - mean_v) * mask) ** 2).sum(axis=1, keepdims=True) / cnt + 1e-5)
    z_v = np.clip((X - mean_v) / std_v, -5.0, 5.0)
    if M >= 2:
        order = np.empty_like(X, dtype=np.float32)
        inv_denom = 1.0 / float(M - 1)
        for i0 in range(0, N, 4096):
            i1 = min(N, i0 + 4096)
            xc = xm[i0:i1]
            gt = (xc[:, :, None, :] > xc[:, None, :, :]).sum(axis=2, dtype=np.float32)
            eq = (xc[:, :, None, :] == xc[:, None, :, :]).sum(axis=2, dtype=np.float32) - 1.0
            order[i0:i1] = (gt + 0.5 * eq) * inv_denom
    else:
        order = np.zeros_like(X, dtype=np.float32)
    return np.concatenate([X, diff_top1, margin, z_v, order], axis=-1).astype(np.float32)


class DeepSetRerankerNet(nn.Module):
    """
    2-Layer Pre-LN Permutation-Equivariant Candidate-Set Transformer + Residual Linear Skip.
    """

    def __init__(self, in_dim: int, d_model: int = 96, n_heads: int = 4, dropout: float = 0.25):
        super().__init__()
        self.feat_drop = nn.Dropout(0.10)
        self.lin_skip = nn.Linear(in_dim, 1)
        self.proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.norm1a = nn.LayerNorm(d_model)
        self.attn1 = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1b = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2a = nn.LayerNorm(d_model)
        self.attn2 = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2b = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        xd = self.feat_drop(x)
        h = self.proj(xd)
        hn1 = self.norm1a(h)
        a1, _ = self.attn1(hn1, hn1, hn1, key_padding_mask=key_padding_mask, need_weights=False)
        h = h + a1
        h = h + self.ffn1(self.norm1b(h))
        hn2 = self.norm2a(h)
        a2, _ = self.attn2(hn2, hn2, hn2, key_padding_mask=key_padding_mask, need_weights=False)
        h = h + a2
        h = h + self.ffn2(self.norm2b(h))
        return (self.lin_skip(xd) + self.head(h)).squeeze(-1)


class TensorTreeEnsemble(nn.Module):
    """
    Pure PyTorch tensor representation of a fitted HistGradientBoostingClassifier ensemble.
    Enables `weights_only=True` serialization, zero runtime scikit-learn dependency, and
    fast vectorized GPU/CPU batch evaluation with 0.0 numerical drift vs sklearn._raw_predict.
    """

    def __init__(
        self,
        baseline: float = 0.0,
        max_steps: int = 1,
        feature_idx: torch.Tensor | None = None,
        num_threshold: torch.Tensor | None = None,
        left: torch.Tensor | None = None,
        right: torch.Tensor | None = None,
        is_leaf: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
        missing_go_to_left: torch.Tensor | None = None,
    ):
        super().__init__()
        self.max_steps = int(max_steps)
        self.register_buffer("baseline", torch.tensor(float(baseline), dtype=torch.float32))
        self.register_buffer("feature_idx", feature_idx if feature_idx is not None else torch.zeros((1, 1), dtype=torch.long))
        self.register_buffer("num_threshold", num_threshold if num_threshold is not None else torch.zeros((1, 1), dtype=torch.float32))
        self.register_buffer("left", left if left is not None else torch.zeros((1, 1), dtype=torch.long))
        self.register_buffer("right", right if right is not None else torch.zeros((1, 1), dtype=torch.long))
        self.register_buffer("is_leaf", is_leaf if is_leaf is not None else torch.ones((1, 1), dtype=torch.bool))
        self.register_buffer("value", value if value is not None else torch.zeros((1, 1), dtype=torch.float32))
        self.register_buffer(
            "missing_go_to_left",
            missing_go_to_left if missing_go_to_left is not None else torch.ones((1, 1), dtype=torch.bool),
        )

    @classmethod
    def from_sklearn_gbdt_list(cls, models: Sequence[Any]) -> "TensorTreeEnsemble":
        all_nodes = []
        base_sum = 0.0
        max_depth = 1
        for m in models:
            base_sum += float(np.asarray(m._baseline_prediction).ravel()[0])
            for iter_preds in m._predictors:
                nd = iter_preds[0].nodes
                all_nodes.append(nd)
                max_depth = max(max_depth, int(nd["depth"].max()) + 1)
        base_avg = base_sum / max(1, len(models))
        scale = 1.0 / max(1, len(models))

        T = len(all_nodes)
        max_n = max(len(nd) for nd in all_nodes)
        f_idx = torch.zeros((T, max_n), dtype=torch.long)
        thresh = torch.zeros((T, max_n), dtype=torch.float32)
        left = torch.zeros((T, max_n), dtype=torch.long)
        right = torch.zeros((T, max_n), dtype=torch.long)
        leaf = torch.ones((T, max_n), dtype=torch.bool)
        val = torch.zeros((T, max_n), dtype=torch.float32)
        miss_l = torch.ones((T, max_n), dtype=torch.bool)

        for t_i, nd in enumerate(all_nodes):
            k = len(nd)
            f_idx[t_i, :k] = torch.from_numpy(np.clip(nd["feature_idx"].astype(np.int64), 0, None))
            thresh[t_i, :k] = torch.from_numpy(nd["num_threshold"].astype(np.float32))
            left[t_i, :k] = torch.from_numpy(np.clip(nd["left"].astype(np.int64), 0, max_n - 1))
            right[t_i, :k] = torch.from_numpy(np.clip(nd["right"].astype(np.int64), 0, max_n - 1))
            leaf[t_i, :k] = torch.from_numpy(nd["is_leaf"].astype(bool))
            val[t_i, :k] = torch.from_numpy((nd["value"] * scale).astype(np.float32))
            miss_l[t_i, :k] = torch.from_numpy(nd["missing_go_to_left"].astype(bool))

        return cls(
            baseline=base_avg,
            max_steps=max_depth,
            feature_idx=f_idx,
            num_threshold=thresh,
            left=left,
            right=right,
            is_leaf=leaf,
            value=val,
            missing_go_to_left=miss_l,
        )

    @torch.no_grad()
    def forward(self, X: torch.Tensor, row_chunk: int = 8192) -> torch.Tensor:
        """
        Evaluate raw log-odds prediction on 2D tensor X of shape (R, F) -> (R,).
        """
        R = X.shape[0]
        T = self.feature_idx.shape[0]
        device = self.feature_idx.device
        out = torch.empty(R, dtype=torch.float32, device=X.device)
        t_arange = torch.arange(T, device=device).unsqueeze(0)  # (1, T)

        for r0 in range(0, R, row_chunk):
            r1 = min(R, r0 + row_chunk)
            xc = X[r0:r1].to(device=device, dtype=torch.float32)  # (C, F)
            C = xc.shape[0]
            node_idx = torch.zeros((C, T), dtype=torch.long, device=device)
            for _ in range(self.max_steps):
                is_lf = self.is_leaf[t_arange, node_idx]
                if bool(is_lf.all()):
                    break
                f_i = self.feature_idx[t_arange, node_idx]  # (C, T)
                th = self.num_threshold[t_arange, node_idx]
                lf = self.left[t_arange, node_idx]
                rt = self.right[t_arange, node_idx]
                ml = self.missing_go_to_left[t_arange, node_idx]
                xv = xc.gather(1, f_i)
                go_left = torch.where(torch.isnan(xv), ml, xv <= th)
                nxt = torch.where(go_left, lf, rt)
                node_idx = torch.where(is_lf, node_idx, nxt)
            leaf_vals = self.value[t_arange, node_idx].sum(dim=-1) + self.baseline
            out[r0:r1] = leaf_vals.to(X.device)
        return out


class CandidateReranker(nn.Module):
    """
    Physics-informed & Neural Contrastive Candidate Reranker for DFlowNovo.
    Supports:
      - `mode="linear"` / `mode="mlp"` (16-feature legacy schema)
      - `mode="contrastive_hybrid"` (39-feature Set-Transformer + Pointwise & Pairwise GBDT Ensemble)
    """

    def __init__(
        self,
        mode: str = "linear",
        hidden_dim: int = 32,
        n_set_models: int = 4,
        d_model: int = 96,
        raw_d: int | None = None,
    ):
        super().__init__()
        self.mode = mode
        self.hidden_dim = hidden_dim
        self.n_set_models = n_set_models
        self.d_model = d_model
        self.raw_d = int(raw_d) if raw_d is not None else len(CONTRASTIVE_FEATURE_NAMES)

        if mode == "linear":
            in_dim = len(FEATURE_NAMES)
            self.raw_d = in_dim
            self.net = nn.Linear(in_dim, 1, bias=False)
            with torch.no_grad():
                w = torch.zeros(1, in_dim)
                w[0, FEATURE_NAMES.index("cand_length_log_prob")] = 0.1
                w[0, FEATURE_NAMES.index("mean_log_prob")] = 1.0
                w[0, FEATURE_NAMES.index("frag_score")] = 4.0
                w[0, FEATURE_NAMES.index("ladder_score")] = 2.0
                w[0, FEATURE_NAMES.index("theo_coverage")] = 1.5
                w[0, FEATURE_NAMES.index("term_bonus")] = 1.0
                w[0, FEATURE_NAMES.index("mass_gate_20ppm")] = 2.0
                w[0, FEATURE_NAMES.index("mass_gaussian")] = 1.0
                w[0, FEATURE_NAMES.index("ppm_error")] = -0.05
                self.net.weight.copy_(w)
        elif mode == "mlp":
            in_dim = len(FEATURE_NAMES)
            self.raw_d = in_dim
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )
        elif mode == "contrastive_hybrid":
            rel_d = 5 * self.raw_d
            self.set_models = nn.ModuleList(
                [DeepSetRerankerNet(rel_d, d_model=d_model, n_heads=4, dropout=0.25) for _ in range(n_set_models)]
            )
            self.register_buffer("rel_mu", torch.zeros((1, 1, rel_d), dtype=torch.float32))
            self.register_buffer("rel_sd", torch.ones((1, 1, rel_d), dtype=torch.float32))
            self.register_buffer("blend_weights", torch.tensor([0.35, 0.45, 0.20], dtype=torch.float32))
            self.pointwise_trees: TensorTreeEnsemble | None = None
            self.pairwise_trees: TensorTreeEnsemble | None = None
        else:
            raise ValueError(f"Unsupported CandidateReranker mode: {mode}")

    @property
    def expects_contrastive_features(self) -> bool:
        return self.mode == "contrastive_hybrid"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode in ("linear", "mlp"):
            return self.net(x).squeeze(-1)
        scores_np = self.score_numpy(x.detach().cpu().numpy())
        return torch.from_numpy(scores_np).to(device=x.device, dtype=torch.float32)

    @torch.no_grad()
    def score_numpy(self, features: np.ndarray) -> np.ndarray:
        """
        Score candidate feature array:
          - (N, M, 16) for `linear` / `mlp`
          - (N, M, 39) for `contrastive_hybrid`
        Returns score matrix of shape (N, M).
        """
        self.eval()
        if self.mode in ("linear", "mlp"):
            dev = next(self.parameters()).device
            t_feat = torch.from_numpy(np.asarray(features, dtype=np.float32)).to(dev)
            return self.net(t_feat).squeeze(-1).cpu().numpy()

        X = np.asarray(features, dtype=np.float32)
        N, M, D = X.shape
        mok = X[:, :, MASS_OK_COL] > 0.5
        has_ok = mok.any(axis=-1, keepdims=True)
        pad_np = (~mok) & has_ok

        F_rel = build_relational_features(X, mok)
        dev = self.rel_mu.device
        mu_np = self.rel_mu.cpu().numpy()
        sd_np = self.rel_sd.cpu().numpy()
        F_norm = np.clip((F_rel - mu_np) / sd_np, -8.0, 8.0).astype(np.float32)

        t_norm = torch.from_numpy(F_norm).to(dev)
        t_pad = torch.from_numpy(pad_np).to(dev)

        set_sc = torch.zeros((N, M), dtype=torch.float32, device=dev)
        for sm in self.set_models:
            sm.eval()
            chunks = []
            for i0 in range(0, N, 2048):
                i1 = min(N, i0 + 2048)
                chunks.append(sm(t_norm[i0:i1], key_padding_mask=t_pad[i0:i1]))
            set_sc += torch.cat(chunks, dim=0) / float(max(1, len(self.set_models)))

        w_set, w_gb, w_pair = [float(v) for v in self.blend_weights.cpu().tolist()]
        combined = w_set * set_sc

        if self.pointwise_trees is not None and w_gb > 0.0:
            gb_flat = self.pointwise_trees(t_norm.reshape(N * M, -1)).view(N, M)
            combined = combined + w_gb * gb_flat

        if self.pairwise_trees is not None and w_pair > 0.0 and M >= 2:
            top_k = min(5, M)
            valid_t = torch.from_numpy(mok | (~has_ok)).to(dev)
            gated_init = torch.where(valid_t, combined, torch.full_like(combined, -1e6))
            X_raw_t = torch.from_numpy(X).to(dev)

            # Fast path check: identify rows with ties straddling rank top_k or duplicate finalists
            sorted_vals = torch.sort(gated_init, dim=-1, descending=True).values
            tau_k = sorted_vals[:, top_k - 1 : top_k]
            is_fin = valid_t & (gated_init >= tau_k - 1e-6)
            topk_idx = torch.topk(gated_init, k=top_k, dim=-1).indices  # (N, K)
            X_top = torch.gather(X_raw_t, 1, topk_idx.unsqueeze(-1).expand(N, top_k, D))  # (N, K, D)

            pa_list, pb_list = [], []
            for a in range(top_k):
                for b in range(a + 1, top_k):
                    pa_list.append(a)
                    pb_list.append(b)
            pa = torch.tensor(pa_list, device=dev, dtype=torch.long)
            pb = torch.tensor(pb_list, device=dev, dtype=torch.long)
            Xa = X_top[:, pa, :]
            Xb = X_top[:, pb, :]
            # Detect any duplicate feature vectors among top-k or tie straddling rank top_k
            has_dup_in_top = ((Xa - Xb).abs().amax(dim=-1) <= 1e-6).any(dim=-1)
            has_tie_straddle = is_fin.sum(dim=-1) != top_k
            needs_tie_path = has_dup_in_top | has_tie_straddle

            avg_ab = 0.5 * (Xa + Xb)
            diff_ab = Xa - Xb
            P_fwd = torch.cat([diff_ab, avg_ab], dim=-1).reshape(-1, 2 * D)
            P_rev = torch.cat([-diff_ab, avg_ab], dim=-1).reshape(-1, 2 * D)
            n_upairs = len(pa_list)
            logits_fwd = self.pairwise_trees(P_fwd).view(N, n_upairs)
            logits_rev = self.pairwise_trees(P_rev).view(N, n_upairs)
            # Exact antisymmetrization in float64 accumulation so permutation of distinct finalists is bit-exact
            anti_logits = 0.5 * (logits_fwd.to(torch.float64) - logits_rev.to(torch.float64))

            bt_top64 = torch.zeros((N, top_k), dtype=torch.float64, device=dev)
            inv_k1 = 1.0 / float(max(1, top_k - 1))
            for p_i, (a_i, b_i) in enumerate(zip(pa_list, pb_list)):
                margin_ab = anti_logits[:, p_i] * inv_k1
                bt_top64[:, a_i] += margin_ab
                bt_top64[:, b_i] -= margin_ab
            bt_top = bt_top64.to(torch.float32)

            # Assign non-finalist candidates the minimum finalist score minus 2.0 so top-K ordering is clean
            min_bt = bt_top.min(dim=-1, keepdim=True).values - 2.0
            bt_full = min_bt.expand(N, M).clone()
            bt_full.scatter_(1, topk_idx, bt_top)

            # Exact tie-inclusive unique-finalist handling for rows with duplicate trajectories or rank-k ties
            if bool(needs_tie_path.any().item()):
                tie_rows = torch.nonzero(needs_tie_path, as_tuple=False).squeeze(-1).tolist()
                if isinstance(tie_rows, int):
                    tie_rows = [tie_rows]
                for r in tie_rows:
                    v_idx = torch.nonzero(valid_t[r], as_tuple=False).squeeze(-1)
                    if v_idx.numel() == 0:
                        v_idx = torch.arange(M, device=dev)
                    Xr = X_raw_t[r, v_idx]  # (V, D)
                    gr = gated_init[r, v_idx]  # (V,)
                    # Partition valid candidates into unique contender equivalence classes (L_inf <= 1e-6)
                    same = (Xr.unsqueeze(1) - Xr.unsqueeze(0)).abs().amax(dim=-1) <= 1e-6  # (V, V)
                    assigned = torch.zeros(v_idx.numel(), dtype=torch.bool, device=dev)
                    groups = []
                    group_scores = []
                    for i_v in range(v_idx.numel()):
                        if bool(assigned[i_v].item()):
                            continue
                        eq_mask = same[i_v]
                        assigned = assigned | eq_mask
                        mem = v_idx[eq_mask]
                        groups.append(mem)
                        group_scores.append(float(gr[eq_mask].max().item()))
                    # Keep up to top_k unique contender groups, including all ties at the top_k-th group score
                    g_sc_np = np.array(group_scores, dtype=np.float64)
                    if len(groups) <= top_k:
                        fin_g_idx = list(range(len(groups)))
                    else:
                        g_cut = np.sort(g_sc_np)[::-1][top_k - 1]
                        fin_g_idx = [gi for gi, gv in enumerate(g_sc_np) if gv >= g_cut - 1e-6]
                    U = len(fin_g_idx)
                    if U <= 1:
                        bt_u = torch.zeros(U, dtype=torch.float32, device=dev)
                    else:
                        reps = torch.stack([X_raw_t[r, groups[gi][0]] for gi in fin_g_idx], dim=0)  # (U, D)
                        ua, ub = [], []
                        for a in range(U):
                            for b in range(a + 1, U):
                                ua.append(a)
                                ub.append(b)
                        Ra = reps[ua]
                        Rb = reps[ub]
                        u_avg = 0.5 * (Ra + Rb)
                        u_dif = Ra - Rb
                        uf = self.pairwise_trees(torch.cat([u_dif, u_avg], dim=-1)).to(torch.float64)
                        ur = self.pairwise_trees(torch.cat([-u_dif, u_avg], dim=-1)).to(torch.float64)
                        u_anti = 0.5 * (uf - ur)
                        bt_u64 = torch.zeros(U, dtype=torch.float64, device=dev)
                        inv_u1 = 1.0 / float(U - 1)
                        for p_i, (a_i, b_i) in enumerate(zip(ua, ub)):
                            m_ab = u_anti[p_i] * inv_u1
                            bt_u64[a_i] += m_ab
                            bt_u64[b_i] -= m_ab
                        bt_u = bt_u64.to(torch.float32)
                    row_min = float(bt_u.min().item()) - 2.0 if U > 0 else -2.0
                    bt_full[r].fill_(row_min)
                    for u_pos, gi in enumerate(fin_g_idx):
                        bt_full[r, groups[gi]] = bt_u[u_pos]

            combined = combined + w_pair * bt_full

        scores = combined.cpu().numpy()
        scores = np.where(has_ok & (~mok), scores - 1e6, scores)
        return scores

    def extract_and_score_records(self, candidate_records: List[Dict[str, Any]]) -> np.ndarray:
        if self.expects_contrastive_features:
            feats, _ = extract_contrastive_features_from_records(candidate_records)
        else:
            feats, _ = extract_candidate_features(candidate_records)
        return self.score_numpy(feats)

    def rerank(self, features: np.ndarray) -> np.ndarray:
        scores = self.score_numpy(features)
        return np.argmax(scores, axis=-1)

    def fit_listnet(
        self,
        features: np.ndarray,
        match_il: np.ndarray,
        val_features: np.ndarray | None = None,
        val_match_il: np.ndarray | None = None,
        epochs: int = 150,
        lr: float = 0.01,
        weight_decay: float = 1e-4,
        device: str = "cpu",
    ) -> Dict[str, float]:
        if self.mode == "contrastive_hybrid":
            return self.fit_contrastive_hybrid(
                features=features,
                match_il=match_il,
                val_features=val_features,
                val_match_il=val_match_il,
                device=device,
            )

        self.to(device)
        self.train()
        has_pos = match_il.any(axis=-1)
        if not has_pos.any():
            return {"train_exact_il": 0.0, "val_exact_il": 0.0}

        t_feat = torch.from_numpy(features).float().to(device)
        t_labels = torch.from_numpy(match_il.astype(np.float32)).to(device)
        t_feat_train = t_feat[has_pos]
        t_labels_train = t_labels[has_pos]
        t_target_probs = t_labels_train / t_labels_train.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        best_val_exact = -1.0
        best_state = None
        v_feat = torch.from_numpy(val_features).float().to(device) if val_features is not None else None

        for _ in range(epochs):
            self.train()
            optimizer.zero_grad()
            pred_scores = self.forward(t_feat_train)
            log_pred_probs = F.log_softmax(pred_scores, dim=-1)
            loss = -(t_target_probs * log_pred_probs).sum(dim=-1).mean()
            loss.backward()
            optimizer.step()

            self.eval()
            with torch.no_grad():
                train_preds = self.forward(t_feat).argmax(dim=-1).cpu().numpy()
                train_exact = np.mean(match_il[np.arange(len(match_il)), train_preds])
                val_exact = train_exact
                if v_feat is not None and val_match_il is not None:
                    v_preds = self.forward(v_feat).argmax(dim=-1).cpu().numpy()
                    val_exact = np.mean(val_match_il[np.arange(len(val_match_il)), v_preds])
                if val_exact > best_val_exact:
                    best_val_exact = val_exact
                    best_state = {k: v.cpu().clone() for k, v in self.state_dict().items()}

        if best_state is not None:
            self.load_state_dict(best_state)

        self.eval()
        self.to("cpu")
        final_train_preds = self.rerank(features)
        final_train_exact = float(np.mean(match_il[np.arange(len(match_il)), final_train_preds]))
        final_val_exact = final_train_exact
        if val_features is not None and val_match_il is not None:
            final_val_preds = self.rerank(val_features)
            final_val_exact = float(np.mean(val_match_il[np.arange(len(val_match_il)), final_val_preds]))

        return {"train_exact_il": final_train_exact, "val_exact_il": final_val_exact}

    def fit_contrastive_hybrid(
        self,
        features: np.ndarray,
        match_il: np.ndarray,
        val_features: np.ndarray | None = None,
        val_match_il: np.ndarray | None = None,
        extra_train_views: List[Tuple[np.ndarray, np.ndarray]] | None = None,
        extra_val_views: List[Tuple[np.ndarray, np.ndarray]] | None = None,
        fixed_blend_weights: Sequence[float] | None = None,
        epochs: int = 38,
        device: str = "cuda:0" if torch.cuda.is_available() else "cpu",
    ) -> Dict[str, float]:
        """
        Fit Set-Transformer + Multi-Depth Pointwise HistGBDT + Pairwise Round-Robin HistGBDT
        strictly on held-out MassIVE-KB spectra, then export trees to pure PyTorch tensors.
        Supports multi-scale candidate views (e.g. Hybrid-16 + Hybrid-6) so one reranker excels across all beam widths!
        """
        from sklearn.ensemble import HistGradientBoostingClassifier

        dev = torch.device(device)
        self.to(dev)

        all_tr_views = [(np.asarray(features, dtype=np.float32), np.asarray(match_il, dtype=bool))]
        if extra_train_views:
            for xf, ym in extra_train_views:
                all_tr_views.append((np.asarray(xf, dtype=np.float32), np.asarray(ym, dtype=bool)))

        all_va_views = []
        if val_features is not None and val_match_il is not None:
            all_va_views.append((np.asarray(val_features, dtype=np.float32), np.asarray(val_match_il, dtype=bool)))
        if extra_val_views:
            for xf, ym in extra_val_views:
                all_va_views.append((np.asarray(xf, dtype=np.float32), np.asarray(ym, dtype=bool)))
        if not all_va_views:
            all_va_views = [all_tr_views[0]]

        # 1. Compute relational normalization statistics across primary training set
        F_tr0 = build_relational_features(all_tr_views[0][0])
        mu = F_tr0.mean(axis=(0, 1), keepdims=True).astype(np.float32)
        sd = (F_tr0.std(axis=(0, 1), keepdims=True) + 1e-5).astype(np.float32)
        self.rel_mu.copy_(torch.from_numpy(mu).to(dev))
        self.rel_sd.copy_(torch.from_numpy(sd).to(dev))

        prep_tr = []
        for x_v, y_v in all_tr_views:
            mok_v = x_v[:, :, MASS_OK_COL] > 0.5
            f_v = np.clip((build_relational_features(x_v, mok_v) - mu) / sd, -8.0, 8.0).astype(np.float32)
            inf_v = y_v.any(axis=-1) & (~y_v.all(axis=-1))
            prep_tr.append((x_v, y_v, mok_v, f_v, inf_v))

        prep_va = []
        for x_v, y_v in all_va_views:
            mok_v = x_v[:, :, MASS_OK_COL] > 0.5
            f_v = np.clip((build_relational_features(x_v, mok_v) - mu) / sd, -8.0, 8.0).astype(np.float32)
            prep_va.append((x_v, y_v, mok_v, f_v))

        def eval_np(sc_np: np.ndarray, y_np: np.ndarray, mok_np: np.ndarray) -> float:
            hok = mok_np.any(axis=-1, keepdims=True)
            g = np.where(hok & (~mok_np), sc_np - 1e6, sc_np)
            return float(np.mean(y_np[np.arange(len(y_np)), g.argmax(axis=-1)]))

        # 2. Fit Set-Transformer ensemble across all training views (e.g. Hybrid-16 + Hybrid-6)
        for m_idx, sm in enumerate(self.set_models):
            torch.manual_seed(2027 + m_idx)
            opt = torch.optim.AdamW(sm.parameters(), lr=1.0e-3, weight_decay=0.10)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            best_crit = -1e9
            best_st = None

            tr_tensors = []
            for _, y_v, mok_v, f_v, inf_v in prep_tr:
                xf_t = torch.from_numpy(f_v[inf_v]).to(dev)
                yf_t = torch.from_numpy(y_v[inf_v].astype(np.float32)).to(dev)
                mk_t = torch.from_numpy(mok_v[inf_v]).to(dev)
                pd_t = (~mk_t) & mk_t.any(dim=-1, keepdim=True)
                pf_t = yf_t / yf_t.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                tr_tensors.append((xf_t, yf_t, pd_t, pf_t))

            for ep in range(epochs):
                sm.train()
                for xf_t, yf_t, pd_t, pf_t in tr_tensors:
                    perm = torch.randperm(xf_t.shape[0], device=dev)
                    for b0 in range(0, xf_t.shape[0], 256):
                        idx = perm[b0 : b0 + 256]
                        opt.zero_grad()
                        sc = sm(xf_t[idx], key_padding_mask=pd_t[idx])
                        scm = sc.masked_fill(pd_t[idx], -1e4)
                        ll = -(pf_t[idx] * F.log_softmax(scm, dim=-1)).sum(dim=-1).mean()
                        pos_m = yf_t[idx] > 0.5
                        neg_m = (~pos_m) & (~pd_t[idx])
                        dij = sc.unsqueeze(2) - sc.unsqueeze(1)
                        pm = pos_m.unsqueeze(2) & neg_m.unsqueeze(1)
                        pl = F.softplus(-dij[pm] + 0.5).mean() if bool(pm.any()) else 0.0
                        (ll + 0.4 * pl).backward()
                        torch.nn.utils.clip_grad_norm_(sm.parameters(), 1.0)
                        opt.step()
                sched.step()

                if (ep + 1) % 2 == 0:
                    sm.eval()
                    with torch.no_grad():
                        crits = []
                        for _, y_v, mok_v, f_v in prep_va:
                            xvt = torch.from_numpy(f_v).to(dev)
                            mkvt = torch.from_numpy(mok_v).to(dev)
                            pdvt = (~mkvt) & mkvt.any(dim=-1, keepdim=True)
                            sv = sm(xvt, key_padding_mask=pdvt)
                            svm = sv.masked_fill(pdvt, -1e4)
                            iva = y_v.any(-1) & (~y_v.all(-1))
                            yvt = torch.from_numpy(y_v[iva].astype(np.float32)).to(dev)
                            pvt = yvt / yvt.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                            vnll = float((-(pvt * F.log_softmax(svm[iva], dim=-1)).sum(dim=-1).mean()).item())
                            vacc = eval_np(sv.cpu().numpy(), y_v, mok_v)
                            crits.append(vacc - 0.005 * vnll)
                        mean_crit = float(np.mean(crits))
                        if mean_crit > best_crit:
                            best_crit = mean_crit
                            best_st = {k: v.detach().cpu().clone() for k, v in sm.state_dict().items()}
            if best_st is not None:
                sm.load_state_dict({k: v.to(dev) for k, v in best_st.items()})

        # 3. Fit 3-Model Pointwise HistGBDT Ensemble across informative mass-valid rows
        X_gb_list, y_gb_list = [], []
        for _, y_v, mok_v, f_v, inf_v in prep_tr:
            f_sub = f_v[inf_v].reshape(-1, f_v.shape[-1])
            y_sub = y_v[inf_v].reshape(-1).astype(np.int32)
            m_sub = mok_v[inf_v].reshape(-1)
            X_gb_list.append(f_sub[m_sub])
            y_gb_list.append(y_sub[m_sub])
        X_gb = np.concatenate(X_gb_list, axis=0)
        y_gb = np.concatenate(y_gb_list, axis=0)

        pw_models = []
        for seed, depth, lr, l2 in [(42, 4, 0.04, 8.0), (43, 5, 0.04, 6.0), (44, 6, 0.03, 10.0)]:
            clf = HistGradientBoostingClassifier(
                max_iter=300,
                max_depth=depth,
                learning_rate=lr,
                l2_regularization=l2,
                min_samples_leaf=40,
                random_state=seed,
            )
            clf.fit(X_gb, y_gb)
            pw_models.append(clf)
        self.pointwise_trees = TensorTreeEnsemble.from_sklearn_gbdt_list(pw_models).to(dev)

        # 4. Fit Antisymmetric Pairwise Round-Robin Tournament HistGBDT
        pair_X, pair_y = [], []
        for x_v, y_v, mok_v, _, inf_v in prep_tr:
            M_v = x_v.shape[1]
            for i in np.where(inf_v)[0]:
                pos_js = [j for j in range(M_v) if y_v[i, j] and mok_v[i, j]]
                neg_js = [j for j in range(M_v) if (not y_v[i, j]) and mok_v[i, j]]
                if not pos_js or not neg_js:
                    continue
                seen_pos = set()
                uniq_pos_vecs = []
                for pj in pos_js:
                    xp_cand = x_v[i, pj]
                    pkey = (round(float(xp_cand[0]), 3), round(float(xp_cand[2]), 4), round(float(xp_cand[16]), 4))
                    if pkey not in seen_pos:
                        seen_pos.add(pkey)
                        uniq_pos_vecs.append(xp_cand)
                seen_neg = set()
                uniq_neg_vecs = []
                for nj in neg_js:
                    xn = x_v[i, nj]
                    key = (round(float(xn[0]), 3), round(float(xn[2]), 4), round(float(xn[16]), 4))
                    if key not in seen_neg:
                        seen_neg.add(key)
                        uniq_neg_vecs.append(xn)
                for xp in uniq_pos_vecs:
                    for xn in uniq_neg_vecs:
                        dpn = xp - xn
                        apn = 0.5 * (xp + xn)
                        pair_X.append(np.concatenate([dpn, apn]))
                        pair_y.append(1)
                        pair_X.append(np.concatenate([-dpn, apn]))
                        pair_y.append(0)
        pair_X_arr = np.asarray(pair_X, dtype=np.float32)
        pair_y_arr = np.asarray(pair_y, dtype=np.int32)
        pair_clf = HistGradientBoostingClassifier(
            max_iter=320,
            max_depth=5,
            learning_rate=0.04,
            l2_regularization=8.0,
            min_samples_leaf=50,
            random_state=101,
        )
        pair_clf.fit(pair_X_arr, pair_y_arr)
        self.pairwise_trees = TensorTreeEnsemble.from_sklearn_gbdt_list([pair_clf]).to(dev)

        # 5. Calibrate normalized convex blend weights (w_set + w_pw + w_pair == 1.0) strictly on MassIVE-KB val
        if fixed_blend_weights is not None:
            s_tot = max(1e-8, float(sum(fixed_blend_weights)))
            best_w = [round(float(v) / s_tot, 4) for v in fixed_blend_weights]
            best_w[-1] = round(1.0 - sum(best_w[:-1]), 4)
        else:
            best_val_acc = -1.0
            best_w = [0.50, 0.40, 0.10]
            for w_s in [0.35, 0.40, 0.45, 0.50, 0.55]:
                for w_g in [0.30, 0.35, 0.40, 0.45, 0.50]:
                    w_p = round(1.0 - w_s - w_g, 4)
                    if w_p < 0.05 or w_p > 0.30:
                        continue
                    self.blend_weights.copy_(torch.tensor([w_s, w_g, w_p], dtype=torch.float32, device=dev))
                    accs = [eval_np(self.score_numpy(xv), yv, mkv) for xv, yv, mkv, _ in prep_va]
                    m_acc = float(np.mean(accs))
                    if m_acc > best_val_acc:
                        best_val_acc = m_acc
                        best_w = [w_s, w_g, w_p]
        self.blend_weights.copy_(torch.tensor(best_w, dtype=torch.float32, device=dev))

        self.eval()
        tr_acc = eval_np(self.score_numpy(all_tr_views[0][0]), all_tr_views[0][1], prep_tr[0][2])
        va_acc = eval_np(self.score_numpy(all_va_views[0][0]), all_va_views[0][1], prep_va[0][2])
        self.to("cpu")
        return {
            "train_exact_il": tr_acc,
            "val_exact_il": va_acc,
            "blend_weights": best_w,
        }

    def get_feature_weights(self) -> Dict[str, float]:
        if self.mode != "linear":
            if self.mode == "contrastive_hybrid":
                bw = self.blend_weights.detach().cpu().tolist()
                return {
                    "blend_set_transformer": float(bw[0]),
                    "blend_pointwise_gbdt": float(bw[1]),
                    "blend_pairwise_gbdt": float(bw[2]),
                }
            return {}
        w = self.net.weight.detach().cpu().squeeze().numpy()
        return {name: float(w[i]) for i, name in enumerate(FEATURE_NAMES)}

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.mode == "contrastive_hybrid":
            if self.raw_d == len(CONTRASTIVE_FEATURE_NAMES) + 10:
                from inference.flow_pmc import VERIFIER_FEATURE_NAMES
                f_names = list(CONTRASTIVE_FEATURE_NAMES) + list(VERIFIER_FEATURE_NAMES)
            else:
                f_names = list(CONTRASTIVE_FEATURE_NAMES[: self.raw_d])
        else:
            f_names = list(FEATURE_NAMES)
        payload: Dict[str, Any] = {
            "mode": self.mode,
            "hidden_dim": self.hidden_dim,
            "n_set_models": self.n_set_models,
            "d_model": self.d_model,
            "raw_d": self.raw_d,
            "feature_names": f_names,
            "has_pointwise_trees": self.pointwise_trees is not None if self.mode == "contrastive_hybrid" else False,
            "has_pairwise_trees": self.pairwise_trees is not None if self.mode == "contrastive_hybrid" else False,
            "pw_max_steps": self.pointwise_trees.max_steps if (self.mode == "contrastive_hybrid" and self.pointwise_trees is not None) else 1,
            "pair_max_steps": self.pairwise_trees.max_steps if (self.mode == "contrastive_hybrid" and self.pairwise_trees is not None) else 1,
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "CandidateReranker":
        resolved_path = Path(path)
        if not resolved_path.is_file():
            from train.io import ensure_checkpoint
            resolved_path = ensure_checkpoint(path)
        data = torch.load(resolved_path, map_location="cpu", weights_only=True)
        mode = data["mode"]
        if mode == "contrastive_hybrid":
            model = cls(
                mode=mode,
                n_set_models=int(data.get("n_set_models", 4)),
                d_model=int(data.get("d_model", 96)),
                raw_d=int(data.get("raw_d", len(CONTRASTIVE_FEATURE_NAMES))),
            )
            sd = data["state_dict"]
            if data.get("has_pointwise_trees", False):
                t_pw, n_pw = sd["pointwise_trees.feature_idx"].shape
                model.pointwise_trees = TensorTreeEnsemble(
                    max_steps=int(data.get("pw_max_steps", 6)),
                    feature_idx=torch.zeros((t_pw, n_pw), dtype=torch.long),
                    num_threshold=torch.zeros((t_pw, n_pw), dtype=torch.float32),
                    left=torch.zeros((t_pw, n_pw), dtype=torch.long),
                    right=torch.zeros((t_pw, n_pw), dtype=torch.long),
                    is_leaf=torch.ones((t_pw, n_pw), dtype=torch.bool),
                    value=torch.zeros((t_pw, n_pw), dtype=torch.float32),
                    missing_go_to_left=torch.ones((t_pw, n_pw), dtype=torch.bool),
                )
            if data.get("has_pairwise_trees", False):
                t_pr, n_pr = sd["pairwise_trees.feature_idx"].shape
                model.pairwise_trees = TensorTreeEnsemble(
                    max_steps=int(data.get("pair_max_steps", 6)),
                    feature_idx=torch.zeros((t_pr, n_pr), dtype=torch.long),
                    num_threshold=torch.zeros((t_pr, n_pr), dtype=torch.float32),
                    left=torch.zeros((t_pr, n_pr), dtype=torch.long),
                    right=torch.zeros((t_pr, n_pr), dtype=torch.long),
                    is_leaf=torch.ones((t_pr, n_pr), dtype=torch.bool),
                    value=torch.zeros((t_pr, n_pr), dtype=torch.float32),
                    missing_go_to_left=torch.ones((t_pr, n_pr), dtype=torch.bool),
                )
            model.load_state_dict(sd)
        else:
            model = cls(mode=mode, hidden_dim=int(data.get("hidden_dim", 32)))
            model.load_state_dict(data["state_dict"])
        model.to(device)
        model.eval()
        return model
