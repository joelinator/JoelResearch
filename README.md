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
[![Tests](https://img.shields.io/badge/pytest-104%20passed-success)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**DFlowNovo** is a non-autoregressive discrete flow matching framework for *de novo* peptide sequencing directly from tandem mass spectrometry (MS/MS) spectra. Rather than decoding left-to-right in $\mathcal{O}(L)$ sequential Transformer passes or applying dynamic programming over conditionally independent one-shot marginals, DFlowNovo trains a `59.5M` Continuous-Time Markov Chain (CTMC) flow backbone from scratch on `28.5M` human MassIVE-KB spectra and decodes via single-trajectory **`Flow-PMC`** (one $K=5$ trajectory per length + sequential within-step `KnapsackDP` + exact CUDA Top-$S$ Viterbi knapsack decoding), paired with a candidate-symmetric **`14.4M` forward–inverse spectral verifier** (sharing the cached spectrum encoding) and a 1-step Leave-One-Out ($t \to 1$) isomer Gibbs update.

> **Production CLI & Python SDK (`novoflow`):** To run standalone inference directly on `.mgf` / `.mzML` files with `mzTab` export, install `pip install novoflow` ([`joelinator/novoflow`](https://github.com/joelinator/novoflow)) or try the interactive [Hugging Face Space (`dflow-novo`)](https://huggingface.co/spaces/joelinator/dflow-novo).

<p align="center">
  <img src="docs/figures/dflow_architecture_pipeline.png" width="96%" alt="DFlowNovo Architecture and Flow-PMC + Symmetric Gibbs Decoding Pipeline"/>
</p>

---

## Architecture & Core Components

Full mathematical derivations and module-to-code mappings are documented in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`paper.pdf`](paper.pdf).

| Component | Code Module | Trainable Params | Key Design Details |
| :--- | :--- | :---: | :--- |
| **Spectrum Encoder** | `src/model/model.py` (`SpectrumEncoder`) | `16,293,888` (`16.29M`) | 6 Pre-LN Transformer layers ($d=512$, 8 heads, $d_{\text{ffn}}=1536$); top $P \le 400$ peaks ($\pm 1.5\,\text{Th}$ precursor removal), encoded **once** per spectrum and shared across all downstream modules |
| **Length Classifier** | `src/model/model.py` (`PeptideLengthClassifier`) | `356,530` (`0.36M`) | 3-layer SiLU/LayerNorm MLP ($768 \to 256 \to 512 \to 50$) on $[h_{[\text{CLS}]} \,\|\, \psi(M_{\text{prec}}, z \le 10)]$ over $1 \le L \le 50$, masked at inference by `KnapsackDP` |
| **Discrete Flow Decoder** | `src/model/model.py` (`DFMPeptideDecoder`) | `42,845,214` (`42.85M`) | 6 bidirectional SwiGLU blocks ($d=512$, 8 heads) with 9-way AdaLN-Zero conditioning on $(t, M_{\text{prec}}, z \le 6, L)$; 32-token input $\mathcal{X}$, 30-token PTM output $\mathcal{V}_{\text{tok}}$ (25 distinct interior masses) |
| **CFG Guidance Vector** | `src/model/guidance.py` (`ClfGuidance`) | `512` | Learned unconditional embedding (10% spectral dropout during pretraining; single-pass $w=1.0$ default at inference) |
| **Generative Backbone Total** | `models/dfm_massive_kb_v3_final_ema.ckpt` | **`59,496,144` (`59.50M`)** | Trained from scratch on 28.51M human MassIVE-KB spectra (`MSV000081142`, $20.5$ passes, WSD schedule, EMA $0.9996$) |
| **Symmetric Spectral Verifier** | `src/model/spectral_verifier.py` / `models/spectral_verifier.pt` | `+14,361,416` (`14.36M`) | 4-layer 6-channel HCD MS2PIP intensity net ($d=256$) + 4-layer sub-ppm shared-KV cross-attention verifier ($d=384$) reusing cached $H_{\text{spec}}$, plus 5 non-trainable LOO Gibbs calibration scalars (`6` buffer elements) |
| **Contrastive Reranker** | `src/inference/reranker.py` / `models/reranker_flow_pmc.pt` | `+1,784,010` (`1.78M`) + `1,220` GBDTs | 6-seed Pre-LN Set Transformer ($d=128$, 4 heads) + 900 pointwise & 320 antisymmetrized-pairwise `TensorTreeEnsemble` GBDTs (`[0.40, 0.30, 0.30]`) over $49 \times 5 = 245$ relational features (**`75.64M` total neural params**) |

### Method Highlights
1. **Exact Beta-Binomial Rao-Blackwellized CTMC Pretraining (`src/train/loss.py`):** Analytically integrates out continuous time via $m \sim \text{Uniform}\{1,\dots,L\}$ and $u \sim \text{Beta}(m, L-m+1)$, removing the $(1 - \kappa_t)^{-1}$ hazard singularity near $t=1$ and zero-mask forward passes, paired with SUBS carry-over precursor and prefix Huber mass losses.
2. **Sequential Within-Step `KnapsackDP` & Single-Trajectory CUDA `Flow-PMC` (`src/inference/knapsack_dp.py`, `src/inference/pmc_dp.py`):** Precomputes drift-compensated boolean reachability tables at $\Delta m = 0.01\,\text{Da}$ across $[-50, 5500]\,\text{Da}$ (`557,051` bins; `+22.60%` 5-step compliance gain from sequential within-step updates). Running **1 deterministic $K=5$ trajectory per length** across the top-4 lengths (`20` decoder passes total, anchor cap $\kappa_{\max} = 0.72$) and solving exact CUDA Top-$4$ Viterbi Knapsack PMC over unmask-time logits $Z^{\text{cond}}$ (with `I/L` collapsing, MAP-preserving `D <-> N(deam)` / `E <-> Q(deam)` isomer deduplication, and `float64` terminal verification) lifts the 16-candidate oracle to **`72.52%`** at **`496.2 spectra/s`**.
3. **Symmetric Forward–Inverse Verification & 1-Step Leave-One-Out Isomer Gibbs (`src/model/spectral_verifier.py`, `src/inference/flow_pmc.py`):** Trained strictly on MassIVE-KB, `SpectralPeptideVerifier` eliminates single-trajectory unmasking order asymmetry (`+0.79%` over 39-feature generative reranking), while one $t \to 1$ Leave-One-Out Gibbs step over 3 pure neural log-odds features (`[\Delta\ell_{\text{LOO}}, \Delta\ell_{t=0}, \Delta v_\psi]`) resolves early-unmasked deamidation isomers (`+0.40%`) with zero hardcoded motif heuristics.

---

## Zero-Shot Nine-Species Benchmark (`N = 111,029`, 1× NVIDIA H100 80GB)

All models below are trained exclusively on human MassIVE-KB (`MSV000081142`, zero Nine-Species exposure) and evaluated on the held-out *S. cerevisiae* test split ($1 \le L \le 50$, `batch_size = 512`) under identical ProForma/UNIMOD canonicalization:

| Model | Decoding Paradigm | Params | Pep. Acc. (I/L) | Mass Match (0.1 Da) | Bidir. AA F1 | Prec. Mass $\le 0.1\,\text{Da}$ | $\text{AUC}_{\text{pep}}$ | Speed (spec/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Casanovo v5.2.1 | AR Beam ($B=5$) | 47.9M | 59.96% ± 0.14% | 61.18% | 77.33% ± 0.11% | 75.35% | 0.863 | 79.0 |
| InstaNovo v1.2.0 | AR Knapsack ($B=5$) | 94.6M | 66.99% ± 0.14% | 68.71% | 78.54% ± 0.12% | 82.69% | 0.883 | 43.8 |
| InstaNovo+ v1.1.0 | Diffusion (20 Steps, $B=5$) | 172.6M | 66.39% ± 0.14% | 67.65% | 81.61% ± 0.11% | 79.44% | 0.885 | 105.5 |
| $\pi$-PrimeNovo (CTC) | 1-Step CTC ($B=40$) | 32.5M | 64.89% ± 0.14% | 66.20% | 81.69% ± 0.10% | 71.09% | 0.901 | **869.8** |
| $\pi$-PrimeNovo (PMC) | 1-Step + CUDA Knapsack | 32.5M | **68.95% ± 0.14%** | **70.51%** | 79.56% ± 0.11% | 99.88% | **0.921** | 328.1 |
| **DFlowNovo ($K=5$ Default)** | **Flow-PMC + Verifier ($C=16$)** | 75.6M* | 68.08% ± 0.14% | 69.67% | **82.04% ± 0.10%** | **99.93%** | 0.914 | 185.2 |
| *InstaNovo + InstaNovo+* | *2-Model AR $\to$ Diff. ($B=5$)* | *267.2M* | *68.95% ± 0.14%* | *70.07%* | *80.69% ± 0.11%* | *81.76%* | *0.901* | *32.3* |

*\*`75.6M` active neural parameters (`59.5M` flow backbone + `14.4M` spectral verifier + `1.8M` Set Transformer & `1,220` GBDTs); backbone-only 39-feature `Flow-PMC` without verifier (`60.2M`) reaches **`66.89%`** at **`230.8` spec/s**.*

### Key Empirical Findings
- **Surpassing Diffusion & Autoregressive Sequencers:** 5-step DFlowNovo beats standalone 20-step diffusion InstaNovo+ (`172.6M`) by **`+1.69%`** in exact peptide accuracy (`68.08%` vs. `66.39%`, paired McNemar $p = 8.5\times 10^{-56}$) and **`+2.02%`** in Mass Match while running **`1.8×` faster** (`185.2` vs. `105.5` spec/s), and beats knapsack-beam InstaNovo v1.2.0 (`94.6M`) by **`+1.08%`** in exact accuracy ($p = 3.2\times 10^{-24}$) and **`+3.50%`** in AA F1 at **`4.2×` higher speed**. Among the `1,766` spectra where DFlowNovo achieves `0.1 Da` Mass Match without string `I/L` identity, **`98.7%` (`1,743 / 1,766`)** are exact elemental deamidation isomers (`D <-> N(deam)` and `E <-> Q(deam)`, $\Delta m = 0.0000\,\text{Da}$), giving **`69.65%`** physical elemental-isomer accuracy and **`69.65%`** `0.02 Da` Orbitrap match (`23` near-isobars total).
- **Causal Resolution of One-Shot Knapsack Tag Degradation:** Forcing frozen one-shot CTC marginals to fit precursor mass drops $\pi$-PrimeNovo's AA F1 by `-2.13%` (`81.69% -> 79.56%`). Restricting DFlowNovo itself to $K=1$ one-shot marginals inside the *exact same* CUDA PMC + verifier pipeline likewise drops AA F1 to **`79.56%`** (`66.53%` exact match), whereas $K=5$ iterative flow reaches **`82.04%` AA F1 (`+2.48%`, highest across all 7 models)** and **`68.08%` exact match (`+1.55%`)**—retaining **`52.36%` vs. `45.96%` (`+6.40%`)** AA F1 on the unbiased `N = 29,095` shared-failure subset and **`43.61%` vs. `37.31%` (`+6.30%`)** on long peptides ($L > 30$).
- **Throughput–Accuracy Operating Points:** Fast $3\times 2 = 6$ pool (`15` passes) reaches **`67.49%`** at **`280.4` spec/s** (already beating InstaNovo and InstaNovo+); 16-feature ListNet reaches `65.00%` at **`466.1` spec/s**; 20-step DFlowNovo ($K=20, C=16$) reaches **`68.37%`** exact accuracy (`69.98%` Mass Match) and **`82.58%`** AA F1 at **`142.4` spec/s**.
- **Prospective Empirical FDR Control:** When score cutoffs $\tau_q$ are calibrated strictly on Nine-Species validation ($N = 28{,}570$) and applied frozen to yeast test ($N = 111{,}029$), DFlowNovo keeps realized Exact Match test FDR below nominal budget across **all five targets $q \in \{1\%, 5\%, 10\%, 15\%, 20\%\}$** and is the **only model among all seven** within budget at $q = 5\%$ (`4.25% ± 0.08%` realized FDR at **`54.04%`** test yield vs. `5.20%–6.28%` overshoot for all six baselines).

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

# Run all 104 unit and regression tests
pytest -v
```

Pretrained backbone (`dfm_massive_kb_v3_final_ema.ckpt`, `238 MB`), symmetric verifier (`spectral_verifier.pt`, `55 MB`), and contrastive reranker (`reranker_flow_pmc.pt`, `9.3 MB`) weights deserialize safely with `torch.load(..., weights_only=True)`, and all scripts (`scripts/infer.py`, `scripts/eval_flow_pmc.py`) plus [`notebooks/reproducibility.ipynb`](notebooks/reproducibility.ipynb) automatically resolve or download missing checkpoints and benchmark splits.

---

## Quickstart & Reproducibility

### 1. Interactive Reproducibility Notebook (Local & Google Colab — All 14 Tables & Figures)
Open [`notebooks/reproducibility.ipynb`](notebooks/reproducibility.ipynb) locally or click [**Open in Colab**](https://colab.research.google.com/github/joelinator/JoelResearch/blob/main/notebooks/reproducibility.ipynb) to run the self-bootstrapping parameter audit, mathematical/physical unit checks, automatic checkpoint & Nine-Species dataset download, live `Flow-PMC` + Verifier + LOO Gibbs inference & determinism tests, and complete reproduction of Tables 1–14 and Figures 2–3.

### 2. Standalone MS/MS Inference (`MGF` / `mzML` / `mzXML`)
```bash
# Default 5-step Flow-PMC + Symmetric Verifier + 1-Step LOO Gibbs (K=5, C=16)
python scripts/infer.py \
    --input path/to/spectra.mgf \
    --checkpoint models/dfm_massive_kb_v3_final_ema.ckpt \
    --verifier models/spectral_verifier.pt \
    --reranker models/reranker_flow_pmc.pt \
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
# Evaluate default DFlowNovo (K=5, 4x4=16, protease-agnostic) on Nine-Species test (N = 111,029)
python scripts/eval_flow_pmc.py \
    --checkpoint models/dfm_massive_kb_v3_final_ema.ckpt \
    --verifier models/spectral_verifier.pt \
    --trained-reranker models/reranker_flow_pmc.pt \
    --split test \
    --scheduler cosine \
    --num-steps 5 \
    --max-anchor-frac 0.72 \
    --top-k-lengths 4 \
    --num-samples-per-length 4 \
    --collapse-isomers \
    --no-trypsin-prior \
    --use-verifier \
    --use-loo-gibbs \
    --batch-size 512 \
    --output-json artifacts/icml2027/v3/dflownovo_v3_default_k5_c16_test.json

# Fit Flow-PMC rerankers & 5-scalar LOO Gibbs calibration on human MassIVE-KB shards (zero Nine-Species exposure)
python scripts/fit_massivekb_flow_pmc_reranker.py \
    --checkpoint models/dfm_massive_kb_v3_final_ema.ckpt \
    --raw-verifier-ckpt models/spectral_verifier.pt \
    --output-json artifacts/icml2027/v3/massivekb_flow_pmc_reranker_summary.json

# Train DFlowNovo backbone from scratch on MassIVE-KB Parquet shards (Rao-Blackwellized Beta-CTMC + WSD)
bash scripts/launch_massive_kb_v3.sh
```
See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the complete one-command benchmark & ablation suite (`scripts/run_icml2027_flow_pmc_suite.sh`).

---

## Repository Layout

```text
JoelResearch/
├── paper.pdf                       # Full preprint PDF (8-page main text + Appendices A–F)
├── README.md                       # Overview, benchmark summary, and quickstart
├── REPRODUCIBILITY.md              # Step-by-step protocol for reproducing all tables & figures
├── docs/
│   ├── ARCHITECTURE.md             # Mathematical specification & module-level code guide
│   └── figures/                    # Architecture, length-stratified, and precision-coverage plots
├── notebooks/
│   └── reproducibility.ipynb       # Executed notebook reproducing all 14 tables, claims, & figures
├── src/
│   ├── config/defaults.py          # Canonical architecture, training, and K=5 Flow-PMC defaults
│   ├── data/                       # Mass constants, ProForma parser, Nine-Species & MassIVE-KB loaders
│   ├── flow_matching/              # Offset cosine schedule, Beta-time inversion, reverse CTMC sampler
│   ├── model/                      # SpectrumEncoder, PeptideLengthClassifier, DFMPeptideDecoder, SpectralPeptideVerifier
│   ├── inference/                  # KnapsackDP, CUDA ExactPMCDecoder, Flow-PMC + LOO Gibbs engine, 49-feat reranker
│   ├── train/                      # Rao-Blackwellized CTMC & SUBS mass losses, Lightning trainer, I/O
│   └── eval/                       # Exact (I/L), 0.1 Da mass match, bidir. AA F1, McNemar, FDR calibration
├── scripts/                        # Training, MassIVE-KB verifier/reranker fitting, benchmark & macro runners
├── models/                         # Pure-tensor backbone, verifier, and reranker weights (weights_only=True)
├── artifacts/icml2027/             # Verified JSON summaries across all baselines, ablations, & 9 species
└── tests/                          # 104 unit & regression tests (KnapsackDP, CUDA PMC, verifier symmetry, CTMCs)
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
