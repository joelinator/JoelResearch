# DFlowNovo: Few-Step Discrete Flow Matching with Mass Guidance for De Novo Peptide Sequencing

[![PyPI - novoflow](https://img.shields.io/pypi/v/novoflow?label=PyPI%20%7C%20novoflow&color=0f766e)](https://pypi.org/project/novoflow/)
[![HF Space](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Space-Live%20Demo-FFD21E?labelColor=1e293b)](https://huggingface.co/spaces/joelinator/dflow-novo)
[![HF Model](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Hub-Pretrained%20Weights-FFD21E?labelColor=1e293b)](https://huggingface.co/joelinator/dflow-novo-model)
[![SDK Repo](https://img.shields.io/badge/GitHub-novoflow%20SDK-181717?logo=github)](https://github.com/joelinator/novoflow)
[![Paper (PDF)](https://img.shields.io/badge/Preprint-PDF-b31b1b.svg)](paper.pdf)
[![Reproducibility Notebook](https://img.shields.io/badge/Jupyter-Reproducibility%20Notebook-F37626?logo=jupyter&logoColor=white)](notebooks/reproducibility.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/joelinator/JoelResearch/blob/main/notebooks/reproducibility.ipynb)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/pytest-97%20passed-success)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**DFlowNovo** is a 59.5M-parameter non-autoregressive generative model for *de novo* peptide sequencing directly from tandem mass spectrometry (MS/MS) spectra. Rather than decoding left-to-right in $\mathcal{O}(L)$ sequential Transformer passes or applying post-hoc dynamic programming over frozen one-shot marginals, DFlowNovo models sequence generation as an absorbing Continuous-Time Markov Chain (CTMC) Discrete Flow Matching process coupled with within-step precursor mass reachability filtering (`KnapsackDP`) and a lightweight MassIVE-KB contrastive reranker.

> **Production CLI & Python SDK (`novoflow`):** To run standalone inference directly on `.mgf` / `.mzML` files with `mzTab` export, install `pip install novoflow` ([`joelinator/novoflow`](https://github.com/joelinator/novoflow)) or try the interactive [Hugging Face Space (`dflow-novo`)](https://huggingface.co/spaces/joelinator/dflow-novo).

<p align="center">
  <img src="docs/figures/dflow_architecture_pipeline.png" width="96%" alt="DFlowNovo Architecture and 5-Step Mass-Guided Decoding Pipeline"/>
</p>

---

## Architecture & Core Components

Full mathematical derivations and module-to-code mappings are documented in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`paper.pdf`](paper.pdf).

| Component | Code Module | Trainable Params | Key Design Details |
| :--- | :--- | :---: | :--- |
| **Spectrum Encoder** | `src/model/model.py` (`SpectrumEncoder`) | `16,293,888` (`16.29M`) | 6 Pre-LN Transformer layers ($d=512$, 8 heads, $d_{\text{ffn}}=1536$); top $P \le 400$ peaks ($\pm 1.5\,\text{Th}$ precursor removal), $\sqrt{I_j/\max I}$ intensities, dual sinusoidal $(m_j, m_{\text{comp},j})$ embeddings |
| **Length Classifier** | `src/model/model.py` (`PeptideLengthClassifier`) | `356,530` (`0.36M`) | 3-layer SiLU/LayerNorm MLP ($768 \to 256 \to 512 \to 50$) on $[h_{[\text{CLS}]} \,\|\, \psi(M_{\text{prec}}, z \le 10)]$ over $1 \le L \le 50$, masked at inference by `KnapsackDP` |
| **Discrete Flow Decoder** | `src/model/model.py` (`DFMPeptideDecoder`) | `42,845,214` (`42.85M`) | 6 bidirectional SwiGLU blocks ($d=512$, 8 heads) with 9-way AdaLN-Zero conditioning on $(t, M_{\text{prec}}, z \le 6, L)$; 32-token input $\mathcal{X}$, 30-token PTM output $\mathcal{V}_{\text{tok}}$ (25 distinct interior masses) |
| **CFG Guidance Vector** | `src/model/guidance.py` (`ClassifierFreeGuidance`) | `512` | Learned unconditional embedding (10% spectral dropout during pretraining; single-pass $w=1.0$ default at inference) |
| **Generative Backbone Total** | `models/dfm_massive_kb_v3_final_ema.ckpt` | **`59,496,144` (`59.50M`)** | Trained from scratch on 28.51M human MassIVE-KB spectra (`MSV000081142`, $20.5$ passes, WSD schedule, EMA $0.9996$) |
| **Contrastive Reranker** | `src/inference/reranker.py` / `models/listnet_reranker.pt` | `+676,244` (`0.68M`) + `1,220` GBDTs | 4-seed Set Transformer ($d=96$, 4 heads) + 900 pointwise & 320 antisymmetrized-pairwise boosted trees (`[0.45, 0.35, 0.20]`) over 39 generative, fragment-ion, and disagreement-locus features |

### Method Highlights
1. **Exact Beta-Binomial Rao-Blackwellized CTMC Pretraining (`src/train/loss.py`):** Analytically integrates out continuous time via $m \sim \text{Uniform}\{1,\dots,L\}$ and $u \sim \text{Beta}(m, L-m+1)$, removing the $(1 - \kappa_t)^{-1}$ hazard singularity near $t=1$ and zero-mask forward passes, paired with SUBS carry-over precursor and prefix Huber mass losses.
2. **Sequential Within-Step Drift-Compensated `KnapsackDP` (`src/inference/knapsack_dp.py`):** Precomputes separate interior and N-terminal boolean reachability tables at $\Delta m = 0.01\,\text{Da}$ across $[-50, 5500]\,\text{Da}$ (`557,051` bins including $+20.5\,\text{Da}$ headroom for `(-17.03)` pyro-Glu shifts), dilated by $W_k = \lceil(\tau + k\epsilon_{\max} + 0.5\Delta m + \epsilon_{\text{f32}})/\Delta m\rceil$ for $k \ge 3$ with exact float64-precomputed single/pair checks at $k \in \{0,1,2\}$. Updating the remaining mass budget $R'$ sequentially *within* each of the $K=5$ steps costs zero extra Transformer passes and raises un-snapped $C=1$ precursor compliance from **`76.87%` to `99.47%`** (`+22.60%`, $\chi^2 = 25{,}092.0$), reaching **`99.99%`** across 16 candidates.
3. **5-Step Hybrid Trajectory Decoding & Contrastive Reranking (`src/inference/predict.py`, `src/inference/reranker.py`):** Decodes 16 paths across the top-4 `KnapsackDP`-reachable lengths ($1$ greedy $T=0.0$ + $3$ stochastic $T=0.7$ paths per length, $\eta = 0.15$ detailed-balance re-masking) and scores candidates using 39 protease-agnostic features—including simultaneous multi-slot disagreement-locus masking (`GA <-> AG`, `Q <-> K`) and nested cross-length cleavage split checks (`Q/K <-> AG/GA`, `N <-> GG`)—trained strictly on held-out human MassIVE-KB shards (`test_001..007`, $\sigma_{\text{MS1}} = 3.5\,\text{ppm}$).

---

## Zero-Shot Nine-Species Benchmark (`N = 111,029`, 1× NVIDIA H100 80GB)

All models below are trained exclusively on human MassIVE-KB (`MSV000081142`, zero Nine-Species exposure) and evaluated on the held-out *S. cerevisiae* test split ($1 \le L \le 50$, `batch_size = 512`) under identical ProForma/UNIMOD canonicalization:

| Model | Decoding Paradigm | Params | Pep. Acc. (I/L) | Mass Match (0.1 Da) | Bidir. AA F1 | Prec. Mass $\le 0.1\,\text{Da}$ | $\text{AUC}_{\text{pep}}$ | Speed (spec/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Casanovo v5.2.1 | AR Beam ($B=5$) | 47.9M | 59.96% ± 0.14% | 61.18% | 77.33% ± 0.11% | 75.35% | 0.863 | 79.0 |
| InstaNovo v1.2.0 | AR Knapsack ($B=5$) | 94.6M | 66.99% ± 0.14% | 68.71% | 78.54% ± 0.12% | 82.69% | 0.883 | 43.8 |
| InstaNovo+ v1.1.0 | Diffusion (20 Steps, $B=5$) | 172.6M | 66.39% ± 0.14% | 67.65% | 81.61% ± 0.11% | 79.44% | 0.885 | 105.5 |
| $\pi$-PrimeNovo (CTC) | 1-Step CTC ($B=40$) | 32.5M | 64.89% ± 0.14% | 66.20% | **81.69% ± 0.10%** | 71.09% | 0.901 | **869.8** |
| $\pi$-PrimeNovo (PMC) | 1-Step + CUDA Knapsack | 32.5M | **68.95% ± 0.14%** | **70.51%** | 79.56% ± 0.11% | 99.88% | **0.921** | 328.1 |
| **DFlowNovo ($K=5$ Default)** | **CTMC + `KnapsackDP` ($C=16$)** | 59.5M (+0.68M) | 66.30% ± 0.14% | 67.99% | 81.58% ± 0.10% | **99.99%** | 0.887 | 211.4 |
| *InstaNovo + InstaNovo+* | *2-Model AR $\to$ Diff. ($B=5$)* | *267.2M* | *68.95% ± 0.14%* | *70.07%* | *80.69% ± 0.12%* | *81.76%* | *0.901* | *32.3* |

### Key Empirical Findings
- **Diffusion & Autoregressive Comparison:** 5-step DFlowNovo matches 20-step standalone InstaNovo+ in exact peptide accuracy (`66.30%` vs. `66.39%`, McNemar $p = 0.381$) while running **`2.0×` faster** with **`2.9×` fewer parameters**, and outperforms it on `0.1 Da` Mass Match (`67.99%` vs. `67.65%`, $p = 0.001$) and precursor compliance (`99.99%` vs. `79.44%`). Among the `1,874` spectra where DFlowNovo achieves Mass Match without string `I/L` identity, **`98.1%` (`1,838 / 1,874`)** are exact elemental deamidation isomers (`D <-> N(deam)` and `E <-> Q(deam)`, $\Delta m = 0.0000\,\text{Da}$).
- **Partial Sequence Tag Fidelity vs. One-Shot CTC Knapsack:** Enforcing precursor mass post-hoc over frozen CTC marginals lowers $\pi$-PrimeNovo's AA F1 by `-2.13%` (`81.69% -> 79.56%`). Updating mass reachability inside a 5-step flow preserves **`81.58%`** AA F1 overall, **`52.71%` vs. `46.45%` (`+6.26%`)** on the unbiased `N = 29,702` shared-failure subset where both models miss exact match, and **`43.78%` vs. `37.31%` (`+6.47%`)** on long peptides ($L > 30$).
- **Throughput–Accuracy Operating Points:** Fast 6-candidate beam ($C=6$) reaches `65.75%` at **`472.8` spec/s**; 16-feature ListNet (without 39-feature overhead) reaches `64.76%` at **`354.0` spec/s**; 20-step DFlowNovo ($K=20, C=16$) reaches **`66.88%`** exact accuracy (`68.56%` Mass Match) and **`82.52%`** AA F1 at `93.9` spec/s.
- **Prospective Empirical FDR Control:** When score cutoffs $\tau_q$ are calibrated strictly on Nine-Species validation ($N = 28{,}570$) and applied frozen to yeast test ($N = 111{,}029$), DFlowNovo is the **only model among all seven** that keeps realized test FDR within the stringent $q = 5\%$ budget (`4.66% ± 0.13%`), while all six external baselines overshoot (`5.20%–6.28%`).

<p align="center">
  <img src="docs/figures/fig_length_stratified_accuracy.png" width="49%" alt="Length-Stratified Accuracy and AA F1"/>
  <img src="docs/figures/fig_precision_coverage_curves.png" width="49%" alt="Precision-Coverage Curves"/>
</p>

---

## Installation

```bash
git clone https://github.com/joelinator/JoelResearch.git
cd JoelResearch

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# Run all 97 unit and regression tests
pytest -v
```

Pretrained backbone (`dfm_massive_kb_v3_final_ema.ckpt`, `238 MB`) and contrastive reranker (`listnet_reranker.pt`, `5.3 MB`) weights are published on [**GitHub Release `v0.4.0`**](https://github.com/joelinator/JoelResearch/releases/tag/v0.4.0) and mirrored on [`huggingface.co/joelinator/dflow-novo-model`](https://huggingface.co/joelinator/dflow-novo-model). All scripts (`scripts/infer.py`, `scripts/eval_beam_rerank.py`) and [`notebooks/reproducibility.ipynb`](notebooks/reproducibility.ipynb) **automatically download missing checkpoints and benchmark splits** on first run, and all checkpoints deserialize safely with `torch.load(..., weights_only=True)`.

---

## Quickstart & Reproducibility

### 1. Interactive Reproducibility Notebook (Local & Google Colab — All 13 Tables & Figures)
Open [`notebooks/reproducibility.ipynb`](notebooks/reproducibility.ipynb) locally or click [**Open in Colab**](https://colab.research.google.com/github/joelinator/JoelResearch/blob/main/notebooks/reproducibility.ipynb) to run the self-bootstrapping parameter audit, mathematical/physical unit checks, automatic checkpoint & Nine-Species dataset download, live inference & determinism tests, and complete reproduction of Tables 1–13 and Figures 2–3.

### 2. Standalone MS/MS Inference (`MGF` / `mzML` / `mzXML`)
```bash
# Default 5-step hybrid decoding + MassIVE-KB contrastive reranker (K=5, C=16)
python scripts/infer.py \
    --input path/to/spectra.mgf \
    --checkpoint models/dfm_massive_kb_v3_final_ema.ckpt \
    --reranker models/listnet_reranker.pt \
    --output predictions.csv \
    --num-steps 5 \
    --batch-size 512

# Fast single-trajectory greedy mode (~1,844 spectra/s on H100)
python scripts/infer.py \
    --input path/to/spectra.mgf \
    --checkpoint models/dfm_massive_kb_v3_final_ema.ckpt \
    --greedy \
    --output predictions_greedy.csv
```

### 3. Nine-Species Evaluation, Reranker Fitting & From-Scratch Training
```bash
# Evaluate default DFlowNovo (K=5, C=16, protease-agnostic) on Nine-Species test (N = 111,029)
python scripts/eval_beam_rerank.py \
    --checkpoint models/dfm_massive_kb_v3_final_ema.ckpt \
    --split test \
    --scheduler cosine \
    --num-steps 5 \
    --guidance-scale 1.0 \
    --knapsack-tol-da 0.10 \
    --eta 0.15 \
    --top-k-lengths 4 \
    --num-samples-per-length 4 \
    --hybrid-beam \
    --no-trypsin-prior \
    --seed 42 \
    --batch-size 512 \
    --trained-reranker models/listnet_reranker.pt \
    --output-json artifacts/icml2027/v3/dflownovo_v3_default_k5_c16_test.json

# Fit the 39-feature contrastive reranker on held-out human MassIVE-KB shards (zero Nine-Species exposure)
python scripts/fit_massivekb_reranker.py \
    --checkpoint models/dfm_massive_kb_v3_final_ema.ckpt \
    --no-trypsin-prior \
    --ms1-jitter-ppm 3.5 \
    --save-reranker models/listnet_reranker.pt

# Train DFlowNovo from scratch on MassIVE-KB Parquet shards (Rao-Blackwellized Beta-CTMC + WSD)
bash scripts/launch_massive_kb_v3.sh
```
See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the full multi-baseline, ablation, and 9-species benchmark suite (`scripts/run_icml2027_v3_paper_suite.sh`, `scripts/run_icml2027_v3_all9_species.sh`).

---

## Repository Layout

```text
JoelResearch/
├── paper.pdf                       # Full 19-page preprint PDF (main text + Appendices A–F)
├── README.md                       # Overview, benchmark summary, and quickstart
├── REPRODUCIBILITY.md              # Step-by-step protocol for reproducing all tables & figures
├── docs/
│   ├── ARCHITECTURE.md             # Mathematical specification & module-level code guide
│   └── figures/                    # Architecture, length-stratified, and precision-coverage plots
├── notebooks/
│   └── reproducibility.ipynb       # Executed notebook reproducing all 13 tables, claims, & figures
├── src/
│   ├── config/defaults.py          # Canonical architecture, training, and K=5 inference defaults
│   ├── data/                       # Mass constants, ProForma parser, Nine-Species & MassIVE-KB loaders
│   ├── flow_matching/              # Offset cosine schedule, Beta-time inversion, reverse CTMC sampler
│   ├── model/                      # SpectrumEncoder, PeptideLengthClassifier, DFMPeptideDecoder, CFG
│   ├── inference/                  # Drift-compensated KnapsackDP, 5-step predictor, 39-feat reranker
│   ├── train/                      # Rao-Blackwellized CTMC & SUBS mass losses, Lightning trainer, I/O
│   └── eval/                       # Exact (I/L), 0.1 Da mass match, bidir. AA F1, FDR calibration
├── scripts/                        # Training, MassIVE-KB reranker fitting, baseline & ablation runners
├── models/                         # Pure-tensor reranker weights (.pt) & checkpoint documentation
├── artifacts/icml2027/             # Verified JSON summaries across all baselines, ablations, & 9 species
└── tests/                          # 97 unit & regression tests (KnapsackDP, CTMCs, physics, equivariance)
```

---

## Citation

```bibtex
@article{asa2026dflownovo,
  title   = {DFlowNovo: Few-Step Discrete Flow Matching with Mass Guidance for De Novo Peptide Sequencing},
  author  = {Asa, Jo{\"e}l G{\'e}d{\'e}on},
  year    = {2026},
  note    = {Preprint},
  url     = {https://github.com/joelinator/JoelResearch}
}
```

---

## License

Released under the MIT License. See [`LICENSE`](LICENSE) for details.
