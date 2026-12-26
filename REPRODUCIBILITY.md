# DFlowNovo: Reproducibility Guide

This guide documents the exact environment, checkpoints, commands, and zero-leakage safeguards used to produce every table and figure in `paper.pdf` (`arxiv_paper/main.tex`).

---

## 1. Experimental Integrity & MassIVE-KB Isolation Protocol

1. **From-Scratch MassIVE-KB Generative Backbone (`models/dfm_massive_kb_v3_final_ema.ckpt`)**:
   - Architecture: `59,496,144` (`59.50M`) trainable parameters (`SpectrumEncoder`: `16,293,888`; `DFMPeptideDecoder`: `42,845,214`; `PeptideLengthClassifier`: `356,530`; `ClassifierFreeGuidance`: `512`), plus `576` sinusoidal frequency buffer values. Deserializes safely via `torch.load(..., weights_only=True)`.
   - Pretraining corpus: Human **MassIVE-KB** (`MSV000081142`, $N = 28{,}508{,}636$ human MS/MS spectra across 256 shards, unfiltered across $1 \le L \le 50$, $P \le 400$ peaks; $20.5$ passes [$6.5$ peak + $14$ WSD] from random initialization under the Beta-time coupled Rao-Blackwellized CTMC objective + SUBS precursor/prefix mass losses, Warmup-Stable-Decay cosine annealing `3e-4 -> 3e-6`, `EMA = 0.9996`).
2. **MassIVE-KB-Only Symmetric Spectral Verifier, Contrastive Reranker & 1-Step LOO Gibbs (Zero Nine-Species Exposure)**:
   - **Candidate-Symmetric `SpectralPeptideVerifier` (`models/spectral_verifier.pt`)**: `14,361,416` (`14.36M`) trainable parameters combining a 4-layer sequence-only 6-channel HCD fragment intensity predictor ($d=256$) and a 4-layer sub-ppm Fourier cleavage-coordinate shared-KV cross-attention verifier ($d=384$) reusing the frozen `SpectrumEncoder` memory $H_{\text{spec}}$ (`0` extra spectrum encoder passes), trained strictly on MassIVE-KB training shards (`train_000..035`, $36.86\text{M}$ hard-isomer pairs across $4.01\text{M}$ unique spectra). Also stores the `5` non-trainable Leave-One-Out ($t \to 1$) isomer Gibbs calibration scalars (`w = [0.3344, 0.1690, 0.3607], b = 0.5384, thr = 0.45`, plus `1` calibration flag = `6` buffer elements) calibrated strictly on MassIVE-KB.
   - **49-Feature Forward–Inverse Contrastive Reranker (`models/reranker_flow_pmc.pt`)**: Protease-agnostic 6-seed Pre-LN Set Transformer (`1,784,010` [`1.78M`] trainable parameters) + `1,220` pure-tensor boosted trees (`900` pointwise + `320` antisymmetrized-pairwise `TensorTreeEnsemble`, convex blend `[0.40, 0.30, 0.30]`) fit **exclusively on held-out human MassIVE-KB shards** (`test_001..006`, $N = 23{,}133$ with $3.5\,\text{ppm}$ and $6.0\,\text{ppm}$ MS1 jitter views; `test_007`, $N = 3{,}905$ validation including $N = 1{,}122$ strictly peptide-disjoint spectra) via `scripts/fit_massivekb_flow_pmc_reranker.py`.
   - Total active inference neural parameters: **`75,641,570` (`75.64M`)** (`59.50M` backbone + `14.36M` verifier + `1.78M` Set Transformer; backbone-only 39-feature `Flow-PMC` without verifier [`models/reranker_flow_pmc_39feat.pt`, `60.17M`] is also bundled for direct ablation).
   - Every checkpoint loads natively with `torch.load(..., weights_only=True)` (`0.0` numerical drift). Zero spectra from any split (`train`, `validation`, or `test`) or species partition of Nine-Species or ProteomeTools are ever used during backbone pretraining, verifier training, reranker fitting, or Gibbs calibration.
3. **Prospective Validation-to-Test Empirical FDR Calibration**:
   - Confidence thresholds $\tau_q$ ($q \in \{1\%, 5\%, 10\%, 15\%, 20\%\}$) in Tables 9 and 10 (`tab:app_fdr_transfer`, `tab:app_fdr_multimodel`) are calibrated strictly on the held-out Nine-Species `validation` split ($N = 28{,}570$) and evaluated frozen on the held-out *S. cerevisiae* `test` split ($N = 111{,}029$) across all seven models.

---

## 2. Hardware & Software Environment

- **Benchmark GPU**: 1× NVIDIA H100 80GB HBM3 (`batch_size = 512` across all models; `ExactPMCDecoder` dynamically scales CUDA worker memory on smaller GPUs and provides an exact CPU fallback when `nvcc`/CUDA is absent).
- **Python / PyTorch**: Python 3.12, PyTorch 2.x with CUDA (`bfloat16` / `float16` mixed precision).
- **Unit Test Verification**:
  ```bash
  .venv/bin/pytest -v   # 104 passed, 0 failed
  ```

---

## 3. Exact Commands to Reproduce All Manuscript Results

### Step 1: Fit MassIVE-KB-Only `Flow-PMC` Rerankers & LOO Gibbs Calibration (`test_001..007`, Zero Nine-Species Exposure)
```bash
.venv/bin/python scripts/fit_massivekb_flow_pmc_reranker.py \
    --checkpoint models/dfm_massive_kb_v3_final_ema.ckpt \
    --raw-verifier-ckpt models/spectral_verifier.pt \
    --output-json artifacts/icml2027/v3/massivekb_flow_pmc_reranker_summary.json
```

### Step 2: Run Complete `DFlowNovo` (`Flow-PMC` + Verifier + LOO Gibbs) Benchmark, Ablation ($K, C, P$, Dynamics, Loss), Multi-Model FDR & 9-Species Suite
```bash
bash scripts/run_icml2027_flow_pmc_suite.sh
.venv/bin/python scripts/eval_multi_objective_loss_ablation.py --probe-only
```

### Step 3: Regenerate 100% Type-1 Vector Figures, Statistical Tests, LaTeX Macros, PDF & Executed Notebook
```bash
.venv/bin/python scripts/update_v3_figures_and_stats.py
.venv/bin/python scripts/populate_paper_macros.py
(cd arxiv_paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex)
cp arxiv_paper/main.pdf paper.pdf
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/reproducibility.ipynb
```

### Step 4: Standalone Inference on Custom `MGF` / `mzML` / `mzXML` Files
```bash
.venv/bin/python scripts/infer.py \
    --input path/to/spectra.mgf \
    --checkpoint models/dfm_massive_kb_v3_final_ema.ckpt \
    --verifier models/spectral_verifier.pt \
    --reranker models/reranker_flow_pmc.pt \
    --output predictions.csv
```

### Step 5: From-Scratch 2-Phase (`6.5 + 14 = 20.5` Passes) Rao-Blackwellized MassIVE-KB Backbone Training (`256` Shards)
```bash
bash scripts/launch_massive_kb_v3.sh
```
