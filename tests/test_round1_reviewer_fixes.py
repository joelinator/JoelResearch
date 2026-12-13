"""Regression tests verifying all Round-1 reviewer mathematical, physics, and reproducibility fixes."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.constants import AA_MASSES_DICT, M_H, M_H2O, STANDARD_AMINO_ACIDS
from data.data import build_vocabulary
from inference.knapsack_dp import ExactReachabilityDP
from inference.predict import (
    _build_positional_vocab_masks,
    compute_fragment_matching_scores,
    decode_tokens,
)
from inference.reranker import (
    CONTRASTIVE_FEATURE_NAMES,
    CandidateReranker,
    TensorTreeEnsemble,
    build_relational_features,
)


def test_prop_b2_k2_boundary_and_k24_nterm_headroom():
    dp = ExactReachabilityDP(max_len=50, max_mass=5500.0, min_mass=-50.0, bin_size=0.01, tol_da=0.10, device="cpu")

    # 1. Exact k == 2 boundary counterexamples flagged in Round-1 Theory review:
    # (A, V) -> S = 170.1055298 Da; at R = 170.2055206 Da, |S - R| = 0.09999084 <= 0.10
    assert bool(dp.is_reachable(2, torch.tensor([170.2055206], dtype=torch.float32), allow_nterm=False).item())
    # ((-17.03), A) -> S = 54.0105648 Da; at R = 54.1105652 Da, |S - R| = 0.09999847 <= 0.10
    assert bool(dp.is_reachable(2, torch.tensor([54.1105652], dtype=torch.float32), allow_nterm=True).item())

    # 2. High-mass N-terminal (-17.03) induction witness at k = 24 near 5500 Da:
    # seq = [(-17.03), S(ph)] + [Y(ph)] * 22 -> S = 5496.6243 Da, b* = 554663
    seq = ["(-17.03)", "S(ph)"] + ["Y(ph)"] * 22
    b_star = dp.bin_offset + sum(int(round(AA_MASSES_DICT[t] / dp.bin_size)) for t in seq)
    assert b_star == 554663
    assert bool(dp.dp_nterm_table[24, b_star].item())
    s_true = sum(AA_MASSES_DICT[t] for t in seq)
    for delta in (-0.095, -0.05, 0.0, 0.05, 0.095):
        assert bool(dp.is_reachable(24, torch.tensor([s_true + delta], dtype=torch.float32), allow_nterm=True).item())


def test_fragment_cleavage_complementarity_and_nterm_bonds():
    vocab = build_vocabulary(include_ptms=True)
    # Peptide "AGWV" (L = 4 -> 3 backbone bonds: k=0 (A|GWV), k=1 (AG|WV), k=2 (AGW|V))
    toks = torch.tensor([[vocab["A"], vocab["G"], vocab["W"], vocab["V"]]], dtype=torch.long)
    act = torch.ones((1, 4), dtype=torch.bool)
    m_a, m_g, m_w, m_v = [AA_MASSES_DICT[c] for c in ("A", "G", "W", "V")]
    b1 = m_a + M_H
    y3 = (m_g + m_w + m_v) + M_H2O + M_H
    y1 = m_v + M_H2O + M_H

    # Case 1: Only bond 0 cleaved (both b1 and complementary y3 present) -> 1/3 cleavage coverage!
    mz_same_bond = torch.tensor([[b1, y3]], dtype=torch.float32)
    inten = torch.ones_like(mz_same_bond)
    smask = torch.zeros_like(mz_same_bond, dtype=torch.bool)
    out1 = compute_fragment_matching_scores(
        toks, act, mz_same_bond, inten, smask, vocab, use_composite_ladders=True, return_components=True
    )
    assert out1["cleavage_coverage"].item() == pytest.approx(1.0 / 3.0, abs=1e-5)

    # Case 2: Two distinct bonds cleaved (b1 at bond 0, y1 at bond 2) -> 2/3 cleavage coverage!
    mz_two_bonds = torch.tensor([[b1, y1]], dtype=torch.float32)
    out2 = compute_fragment_matching_scores(
        toks, act, mz_two_bonds, inten, smask, vocab, use_composite_ladders=True, return_components=True
    )
    assert out2["cleavage_coverage"].item() == pytest.approx(2.0 / 3.0, abs=1e-5)

    # Case 3: N-terminal ammonia loss "(-17.03)QGK" (4 tokens, 3 residues -> 2 real peptide bonds, NOT 3!)
    nt_toks = torch.tensor([[vocab["(-17.03)"], vocab["Q"], vocab["G"], vocab["K"]]], dtype=torch.long)
    b1_nt = AA_MASSES_DICT["(-17.03)"] + AA_MASSES_DICT["Q"] + M_H
    b2_nt = b1_nt + AA_MASSES_DICT["G"]
    mz_nt = torch.tensor([[b1_nt, b2_nt]], dtype=torch.float32)
    out_nt = compute_fragment_matching_scores(
        nt_toks, act, mz_nt, inten, smask, vocab, use_composite_ladders=True, return_components=True
    )
    assert out_nt["cleavage_coverage"].item() == pytest.approx(1.0, abs=1e-5)
    assert out_nt["bracket_coverage"].item() == pytest.approx(1.0, abs=1e-5)


def test_reranker_exact_permutation_equivariance_and_pairwise_antisymmetry():
    rng = np.random.default_rng(123)
    N, M, D = 4, 16, len(CONTRASTIVE_FEATURE_NAMES)
    X = rng.normal(size=(N, M, D)).astype(np.float32)
    # Inject tied columns (mass_ok_01da = 1.0, term_bonus = 0.0) and duplicate candidates
    X[:, :, CONTRASTIVE_FEATURE_NAMES.index("mass_ok_01da")] = 1.0
    X[:, :, CONTRASTIVE_FEATURE_NAMES.index("term_bonus")] = 0.0
    X[:, 1, :] = X[:, 0, :]
    X[:, 5, :] = X[:, 3, :]

    perm = rng.permutation(M)
    F_orig = build_relational_features(X)
    F_perm = build_relational_features(X[:, perm, :])
    np.testing.assert_allclose(F_perm, F_orig[:, perm, :], rtol=0.0, atol=1e-6)

    rr = CandidateReranker(mode="contrastive_hybrid", n_set_models=2, d_model=32)
    # Attach non-symmetric single-split pairwise tree to verify exact antisymmetrization wrapper
    rr.pairwise_trees = TensorTreeEnsemble(
        baseline=0.25,
        max_steps=2,
        feature_idx=torch.tensor([[0, 0, 0]], dtype=torch.long),
        num_threshold=torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32),
        left=torch.tensor([[1, 1, 2]], dtype=torch.long),
        right=torch.tensor([[2, 1, 2]], dtype=torch.long),
        is_leaf=torch.tensor([[False, True, True]], dtype=torch.bool),
        value=torch.tensor([[0.0, -1.2, 1.7]], dtype=torch.float32),
        missing_go_to_left=torch.ones((1, 3), dtype=torch.bool),
    )
    rr.blend_weights.copy_(torch.tensor([0.50, 0.35, 0.15], dtype=torch.float32))
    rr.eval()

    sc_orig = rr.score_numpy(X)
    sc_perm = rr.score_numpy(X[:, perm, :])
    inv_perm = np.argsort(perm)
    np.testing.assert_allclose(sc_perm[:, inv_perm], sc_orig, rtol=0.0, atol=1e-5)
    # Duplicate trajectories must receive identical scores
    np.testing.assert_allclose(sc_orig[:, 0], sc_orig[:, 1], rtol=0.0, atol=1e-5)
    assert sum(rr.blend_weights.tolist()) == pytest.approx(1.0, abs=1e-6)


def test_decode_tokens_cysteine_canonicalization_and_vocab_fallback():
    vocab_ptm = build_vocabulary(include_ptms=True)
    toks = torch.tensor([[vocab_ptm["A"], vocab_ptm["C"], vocab_ptm["K"]]], dtype=torch.long)
    assert decode_tokens(toks, vocab_ptm) == ["AC(cam)K"]

    vocab_plain = {aa: i for i, aa in enumerate(STANDARD_AMINO_ACIDS)}
    vocab_plain["<pad>"] = len(vocab_plain)
    vocab_plain["<mask_token>"] = len(vocab_plain)
    toks_plain = torch.tensor([[vocab_plain["A"], vocab_plain["C"], vocab_plain["K"]]], dtype=torch.long)
    assert decode_tokens(toks_plain, vocab_plain) == ["ACK"]

    # Fallback positional vocab mask without vocabulary must forbid (+42.01)/(+43.01) (< 50 Da) at interior positions
    V = len(vocab_ptm)
    mass_table = torch.zeros(V, dtype=torch.float32)
    for tok, idx in vocab_ptm.items():
        mass_table[idx] = AA_MASSES_DICT.get(tok, 0.0)
    valid_int, valid_p0 = _build_positional_vocab_masks(V, mass_table, vocabulary=None)
    assert not bool(valid_int[0, 0, vocab_ptm["(+42.01)"]].item())
    assert not bool(valid_int[0, 0, vocab_ptm["(+43.01)"]].item())
    assert bool(valid_p0[0, 0, vocab_ptm["(+42.01)"]].item())


def test_backbone_checkpoint_weights_only_and_species_leakage_guard():
    ckpt_path = ROOT / "models" / "dfm_massive_kb_v3_final_ema.ckpt"
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert isinstance(ckpt["vocabulary"], dict)
        assert len(ckpt["vocabulary"]) == 32

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "eval_beam_rerank.py"),
            "--split",
            "validation",
            "--species",
            "saccharomyces_cerevisiae",
            "--fit-reranker",
            "--num-samples",
            "8",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "Data leakage guard" in (proc.stderr + proc.stdout)


def test_reranker_topk_tie_straddle_equivariance():
    """Verify exact permutation equivariance when duplicate trajectories straddle rank 5 vs rank 6."""
    reranker_pt = ROOT / "models" / "listnet_reranker.pt"
    if not reranker_pt.is_file():
        pytest.skip("Production reranker not present")
    rr = CandidateReranker.load(reranker_pt, device="cpu")
    rng = np.random.default_rng(123)
    D = len(CONTRASTIVE_FEATURE_NAMES)
    X = np.zeros((2, 16, D), dtype=np.float32)
    seqA = rng.normal(size=(D,)).astype(np.float32)
    seqA[0] = 0.0
    seqA[CONTRASTIVE_FEATURE_NAMES.index("mass_ok_01da")] = 1.0
    seqB = seqA.copy()
    seqB[0] = -0.3
    seqB[2] -= 0.5
    decoy = seqA.copy()
    decoy[0] = -3.0
    decoy[2] -= 3.0
    X[0, 0:3] = seqA
    X[0, 3:6] = seqB
    X[0, 6:16] = decoy
    X[0, :, CONTRASTIVE_FEATURE_NAMES.index("mass_ok_01da")] = 1.0
    X[1] = X[0]

    s_orig = rr.score_numpy(X)
    # All 3 copies of seqA and all 3 copies of seqB (straddling rank 4, 5, 6) must receive identical scores
    np.testing.assert_allclose(s_orig[0, 0:3], s_orig[0, 0], rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(s_orig[0, 3:6], s_orig[0, 3], rtol=0.0, atol=1e-6)

    for _ in range(10):
        perm = rng.permutation(16)
        inv = np.argsort(perm)
        s_perm = rr.score_numpy(X[:, perm, :])
        np.testing.assert_allclose(s_perm[:, inv], s_orig, rtol=0.0, atol=1e-6)


def test_prop_b2_bound_and_unmodified_cysteine_eval_mass():
    """Verify Proposition B.2 |R_f32 - R| <= 4.8e-4 Da bound has zero k=2 counterexamples and free 'C' mass."""
    from eval.metrics import peptide_neutral_mass, precursor_mass_matches

    dp = ExactReachabilityDP(max_mass=5500.0, bin_size=0.01, max_len=50, tol_da=0.10)
    assert len(dp.masses) == 25  # 27 interior tokens minus I==L and C==C(cam)

    # Check boundary witnesses ('G','G') and ('(+42.01)','A') under |R_f32 - R| <= 4.8e-4 Da
    for allow_nt, t1, t2 in [(False, "G", "G"), (True, "(+42.01)", "A")]:
        s_exact = AA_MASSES_DICT[t1] + AA_MASSES_DICT[t2]
        for sign in (-1.0, 1.0):
            r_exact = s_exact + sign * 0.10
            r_f32 = torch.tensor([r_exact + sign * 4.8e-4], dtype=torch.float32)
            assert bool(dp.is_reachable(2, r_f32, allow_nterm=allow_nt).item())

    # Unmodified Cysteine 'C' (103.0091845 Da) vs carbamidomethylated 'C(cam)' (160.0306482 Da) in metrics.py
    assert abs(peptide_neutral_mass("AC") - (71.0371138 + 103.0091845 + M_H2O)) < 1e-4
    assert abs(peptide_neutral_mass("AC(cam)") - (71.0371138 + 160.0306482 + M_H2O)) < 1e-4
    assert precursor_mass_matches("AC", 71.0371138 + 103.0091845 + M_H2O, tol_da=0.01)
