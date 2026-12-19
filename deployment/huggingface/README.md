---
title: DFlowNovo De Novo Peptide Sequencing
emoji: 🧬
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
license: mit
short_description: Few-Step Discrete Flow Matching + Mass Guidance for MS/MS
---

# DFlowNovo: De Novo Peptide Sequencing

Fast, mass-compliant *de novo* peptide sequencing from tandem mass spectrometry (MS/MS) using Continuous-Time Markov Chain (CTMC) Discrete Flow Matching, `Flow-PMC` Viterbi knapsack decoding, and symmetric forward–inverse spectral verification.

- **Preprint PDF & Code:** [github.com/joelinator/JoelResearch](https://github.com/joelinator/JoelResearch)
- **Model Weights:** [huggingface.co/joelinator/dflow-novo-model](https://huggingface.co/joelinator/dflow-novo-model)

## How to Use

1. **Upload Spectrum File** (`.mgz`, `.mgf`, `.gz`, or click the built-in example below).
2. **Choose Decoding Mode**:
   - `Flow-PMC + Symmetric Verifier (C=16, Default)`: Full 5-step trajectory + Top-4 Viterbi Knapsack PMC + `SpectralPeptideVerifier` + 49-feature contrastive reranker + 1-step LOO isomer Gibbs (`68.08%` exact peptide accuracy, `82.04%` AA F1 on Nine-Species).
   - `Fast Greedy KnapsackDP (C=1)`: Single-pass sequential `KnapsackDP` decoding for rapid multi-spectrum CPU previews.
3. **Run Sequencing** and download results as CSV or TSV.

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
