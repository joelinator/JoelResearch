# Pretrained Model Checkpoints

This directory stores pretrained DFlowNovo backbone, symmetric spectral verifier, and candidate reranker weights for *de novo* peptide sequencing from tandem mass spectrometry (MS/MS). Every `.ckpt` and `.pt` file stores plain Python primitives and PyTorch tensors and deserializes safely with `torch.load(..., weights_only=True)`.

### Default Production Pipeline (`K = 5` `Flow-PMC` + Symmetric Verifier + 1-Step LOO Gibbs)

1. **From-Scratch MassIVE-KB Generative Backbone (`dfm_massive_kb_v3_final_ema.ckpt`)**:
   - **Size & Parameters**: `238,054,179` bytes; `59,496,144` (`59.50M`) trainable parameters (`SpectrumEncoder`: `16,293,888`; `DFMPeptideDecoder`: `42,845,214`; `PeptideLengthClassifier`: `356,530`; `ClfGuidance`: `512`) + `576` sinusoidal frequency buffer values (`dfm_massive_kb_v3.ckpt` preserves the mid-WSD checkpoint).
   - **Training**: Trained from random initialization (`20.5` passes = `6.5` peak + `14` WSD) on `28,508,636` human HCD MS/MS spectra (`256` shards, `top_k_peaks = 400`, `1 <= L <= 50`) from MassIVE-KB (`MSV000081142`) with **zero Nine-Species or ProteomeTools exposure**.

2. **Candidate-Symmetric Forward–Inverse Verifier & LOO Gibbs Buffers (`spectral_verifier.pt`)**:
   - **Size & Parameters**: `57,492,019` bytes; `14,361,416` (`14.36M`) trainable parameters (4-layer 6-channel HCD MS2PIP intensity predictor + 4-layer sub-ppm Dalton cross-attention verifier reusing cached `SpectrumEncoder` memory) + `6` non-trainable Leave-One-Out Gibbs buffer elements (`3` log-odds weights `w = [0.3344, 0.1690, 0.3607]`, `1` intercept `b = 0.5384`, `1` decision threshold `0.45`, and `1` calibration flag), trained strictly on MassIVE-KB (`train_000..035`, `test_001..007`).

3. **49-Feature Forward–Inverse Contrastive Rerankers (`reranker_flow_pmc*.pt`, Pure-Tensor Ensemble)**:
   - **`reranker_flow_pmc.pt` (Default Protease-Agnostic, 49 Features)**: `1,784,010` (`1.78M`) 6-seed Set Transformer ($d=128$) + `900` pointwise & `320` antisymmetrized-pairwise `TensorTreeEnsemble` GBDTs (`blend = [0.40, 0.30, 0.30]`), bringing active inference neural parameters to **`75,641,570` (`75.64M`)**.
   - **`reranker_flow_pmc_39feat.pt` (No-Verifier Option A Ablation, 39 Features)**: `676,244` (`0.68M`) 4-seed Set Transformer ($d=96$) + `1,220` GBDTs (`60.17M` total with backbone).
   - **`reranker_flow_pmc_with_trypsin.pt`**, **`reranker_flow_pmc_linear16.pt`**, **`reranker_flow_pmc_mlp16.pt`**, and legacy `listnet_reranker*.pt`: Bundled for matched tryptic-prior, lightweight 16-feature, and historical ablations.

### Verification
```bash
ls -lh models/dfm_massive_kb_v3_final_ema.ckpt models/spectral_verifier.pt models/reranker_flow_pmc.pt models/reranker_flow_pmc_39feat.pt
```
