# DFlowNovo: ICML 2027 Reproducibility Guide

This guide documents the exact environment, checkpoints, commands, and zero-leakage safeguards used to produce every table and figure in the ICML 2027 submission (`paper.pdf` / `arxiv_paper/main.tex`).

---

## 1. Experimental Integrity & MassIVE-KB Isolation Protocol

1. **From-Scratch MassIVE-KB Foundation Model (`models/dfm_massive_kb_v3_final_ema.ckpt`)**:
   - Architecture: `59,496,144` trainable parameters (`SpectrumEncoder`: `16,293,888`; `DFMPeptideDecoder`: `42,845,214`; `PeptideLengthClassifier`: `356,530`; `ClfGuidance`: `512`), plus `576` sinusoidal frequency buffer values and `30` monoisotopic residue mass buffer values. Loads natively with `torch.load(..., weights_only=True)`.
   - Pretraining corpus: Human **MassIVE-KB** (`MSV000081142`, $N = 28{,}508{,}636$ human MS/MS spectra across 256 shards, unfiltered across $1 \le L \le 50$, $P \le 400$ peaks; $20.5$ passes [$6.5$ peak + $14$ WSD] from random initialization under the Beta-time coupled Rao-Blackwellized CTMC objective + SUBS precursor/prefix mass losses, Warmup-Stable-Decay cosine annealing `3e-4 -> 3e-6`, `EMA = 0.9996`).
2. **MassIVE-KB-Only Contrastive Reranker Calibration (Zero Nine-Species Exposure)**:
   - Protease-agnostic 39-feature Contrastive Hybrid Reranker weights (`models/listnet_reranker.pt` / `models/listnet_reranker_v3_contrastive_no_trypsin.pt`: 4-seed Set Transformer `676,244` [`0.68M`] params + `1,220` pointwise/antisymmetrized-pairwise boosted trees with convex blend `[0.45, 0.35, 0.20]`) are fit **exclusively on held-out human MassIVE-KB shards** (`test_001..006`, $N = 23{,}133$ train with $\sigma_{\text{MS1}} = 3.5\,\text{ppm}$ precursor jitter; `test_007`, $N = 3{,}905$ validation) via `scripts/fit_massivekb_reranker.py`.
   - All gradient-boosted tree structures are compiled to pure PyTorch tensors (`TensorTreeEnsemble`) for safe `torch.load(..., weights_only=True)` execution with `0.0` numerical drift.
   - Zero spectra from any split (`train`, `validation`, or `test`) or species partition of Nine-Species or ProteomeTools are used during backbone pretraining or reranker fitting.
   - `scripts/eval_beam_rerank.py` enforces a strict runtime guard raising `ValueError` if `--fit-reranker` is invoked with `--split test`, `--species`, `--ipc-path`, or any non-validation Nine-Species slice.
3. **Prospective Validation-to-Test Empirical FDR Calibration**:
   - Confidence thresholds $\tau_q$ ($q \in \{1\%, 5\%, 10\%, 15\%, 20\%\}$) in Tables 9 and 10 (`tab:app_fdr_transfer`, `tab:app_fdr_multimodel`) are calibrated strictly on the held-out Nine-Species `validation` split ($N = 28{,}570$) and evaluated frozen on the held-out *S. cerevisiae* `test` split ($N = 111{,}029$) across all seven models.

---

## 2. Hardware & Software Environment

- **Benchmark GPU**: 1× NVIDIA H100 80GB HBM3 (`batch_size = 512` across all models).
- **Python / PyTorch**: Python 3.12, PyTorch 2.x with CUDA (`bfloat16` / `float16` mixed precision).
- **Unit Test Verification**:
  ```bash
  .venv/bin/pytest -v   # 97 passed, 0 failed
  ```

---

## 3. Exact Commands to Reproduce All Manuscript Results

### Step 1: Fit MassIVE-KB-Only Contrastive Hybrid Reranker (`test_001..007`, Zero Nine-Species Exposure)
```bash
.venv/bin/python scripts/fit_massivekb_reranker.py \
    --checkpoint models/dfm_massive_kb_v3_final_ema.ckpt \
    --no-trypsin-prior \
    --ms1-jitter-ppm 3.5 \
    --fixed-blend-weights 0.45,0.35,0.20 \
    --save-reranker models/listnet_reranker.pt \
    --output-json artifacts/icml2027/v3/massivekb_reranker_v3_contrastive_no_trypsin.json
```

### Step 2: Run Complete `DFlowNovo v3` Benchmark, Ablation ($K, C, P$, Dynamics), Multi-Model FDR & 9-Species Suite
```bash
bash scripts/run_icml2027_v3_paper_suite.sh
```

### Step 3: Regenerate 100% Type-1 Figures, Statistical Tests, LaTeX Macros & PDF
```bash
.venv/bin/python scripts/update_v3_figures_and_stats.py
.venv/bin/python scripts/populate_paper_macros.py
(cd arxiv_paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex)
cp arxiv_paper/main.pdf paper.pdf
```

### Step 4: From-Scratch 2-Phase (`6.5 + 14 = 20.5` Passes) Rao-Blackwellized MassIVE-KB Training (`256` Shards)
```bash
bash scripts/launch_massive_kb_v3.sh
```
