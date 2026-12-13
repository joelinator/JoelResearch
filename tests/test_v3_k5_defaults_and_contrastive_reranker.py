"""Unit tests for DFlowNovo v3 K=5 defaults and Contrastive Hybrid Reranker."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.defaults import DEFAULTS
from data.data import build_vocabulary
from eval.metrics import peptide_neutral_mass
from inference.predict import predict_peptide
from inference.reranker import (
    CONTRASTIVE_FEATURE_NAMES,
    MASS_OK_COL,
    CandidateReranker,
    TensorTreeEnsemble,
)
from train.factory import build_models
from train.io import resolve_default_checkpoint


def test_v3_k5_defaults_and_checkpoint_resolution():
    assert DEFAULTS.data.top_k_peaks == 400
    assert DEFAULTS.eval.inference_steps == 5
    assert DEFAULTS.train.inference_steps == 5
    assert DEFAULTS.eval.top_k_lengths == 4
    assert DEFAULTS.eval.num_samples_per_length == 4

    rel = resolve_default_checkpoint(ROOT)
    if (ROOT / "models/dfm_massive_kb_v3_final_ema.ckpt").is_file():
        assert rel == "models/dfm_massive_kb_v3_final_ema.ckpt"


def test_tensor_tree_ensemble_exact_parity_with_sklearn():
    from sklearn.ensemble import HistGradientBoostingClassifier

    rng = np.random.default_rng(123)
    X = rng.standard_normal((256, 12)).astype(np.float32)
    y = ((X[:, 0] - 0.7 * X[:, 1] + 0.3 * (X[:, 2] > 0)) > 0).astype(np.int32)
    clf1 = HistGradientBoostingClassifier(max_iter=15, max_depth=4, random_state=1).fit(X, y)
    clf2 = HistGradientBoostingClassifier(max_iter=15, max_depth=5, random_state=2).fit(X, y)

    tree_ens = TensorTreeEnsemble.from_sklearn_gbdt_list([clf1, clf2])
    expected = 0.5 * (clf1._raw_predict(X).squeeze(-1) + clf2._raw_predict(X).squeeze(-1))
    actual = tree_ens(torch.from_numpy(X)).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_contrastive_hybrid_reranker_fit_save_load_weights_only(tmp_path: Path):
    rng = np.random.default_rng(2027)
    D = len(CONTRASTIVE_FEATURE_NAMES)
    N, M = 120, 8
    X = rng.standard_normal((N, M, D)).astype(np.float32) * 0.5
    X[:, :, MASS_OK_COL] = 1.0
    # Make candidate 2 strongly favored by signal features on half, candidate 1 on half
    Y = np.zeros((N, M), dtype=bool)
    for i in range(N):
        win = 2 if (i % 2 == 0) else 1
        Y[i, win] = True
        X[i, win, 4] += 3.0   # neg_log_err_rate
        X[i, win, 10] += 2.5  # contender_disagree_ll_diff
        X[i, win, 17] += 1.5  # gauss_cleav_score_12mda

    rr = CandidateReranker(mode="contrastive_hybrid", n_set_models=2, d_model=32)
    stats = rr.fit_contrastive_hybrid(
        features=X[:90],
        match_il=Y[:90],
        val_features=X[90:],
        val_match_il=Y[90:],
        epochs=8,
        device="cpu",
    )
    assert stats["val_exact_il"] >= 0.85

    ckpt_file = tmp_path / "contrastive_rr.pt"
    rr.save(ckpt_file)

    # Must load strictly with weights_only=True inside CandidateReranker.load
    reloaded = CandidateReranker.load(ckpt_file, device="cpu")
    sc_orig = rr.score_numpy(X[90:])
    sc_rel = reloaded.score_numpy(X[90:])
    np.testing.assert_allclose(sc_orig, sc_rel, rtol=1e-5, atol=1e-5)

    # Multi-scale candidate count invariance: also scores M=6 cleanly!
    sc_m6 = reloaded.score_numpy(X[90:, :6, :])
    assert sc_m6.shape == (30, 6)


def test_legacy_reranker_backward_compatibility_and_live_predict_peptide(tmp_path: Path):
    legacy_path = ROOT / "models/listnet_reranker_v3_final_ema_with_trypsin.pt"
    if legacy_path.is_file():
        leg = CandidateReranker.load(legacy_path)
        assert leg.mode in ("linear", "mlp")
        assert not leg.expects_contrastive_features

    vocab = build_vocabulary(include_ptms=True)
    device = torch.device("cpu")
    model_cfg = {
        "model_dim": 64,
        "encoder_layers": 1,
        "decoder_blocks": 1,
        "encoder_heads": 4,
        "decoder_heads": 4,
        "encoder_ff_dim": 128,
        "mlp_hidden_dim": 128,
        "max_length": 30,
    }
    torch.manual_seed(11)
    enc, lp, dec, guid = build_models(vocab, device, model_cfg=model_cfg)

    peptides = ["PEPTIDEK", "TVVNLTSGAAK"]
    B = len(peptides)
    pm = torch.tensor([peptide_neutral_mass(p) for p in peptides], dtype=torch.float32)
    pc = torch.tensor([2, 2], dtype=torch.long)
    mz = torch.linspace(120.0, 880.0, 24).unsqueeze(0).repeat(B, 1)
    inten = torch.ones_like(mz)
    mzc = pm.unsqueeze(1) + 2.0 * 1.007276 - mz
    smask = torch.zeros_like(mz, dtype=torch.bool)

    rr = CandidateReranker(mode="contrastive_hybrid", n_set_models=1, d_model=32)
    _, sel_lens, seqs, scores, cdata = predict_peptide(
        mz, inten, pm, pc, mzc, smask, vocab,
        enc, lp, dec, guid, scheduler="cosine",
        num_steps=5, top_k_lengths=3, num_samples_per_length=2,
        hybrid_beam=True, reranker=rr,
        return_scores=True, return_all_candidates=True,
    )
    assert len(seqs) == B
    assert sel_lens.shape == (B,)
    assert scores.shape == (B,)
    cf = cdata["contrastive_features"]
    assert cf is not None and cf.shape == (B, 6, len(CONTRASTIVE_FEATURE_NAMES))
    assert torch.isfinite(cf).all()
