# Pretrained Model Checkpoints

This directory houses pretrained DFlowNovo model weights and frozen MassIVE-KB-calibrated candidate reranker weights for *de novo* peptide sequencing from tandem mass spectrometry (MS/MS). Both backbone `.ckpt` and reranker `.pt` files use plain Python primitives and PyTorch tensors so they load safely with `torch.load(..., weights_only=True)`.

### Default Production Checkpoint & Rerankers (`DFlowNovo v3`, `K = 5` Reverse Steps)

1. **Primary From-Scratch MassIVE-KB Foundation Checkpoint (`DFlowNovo v3`)**:
   - **File Names**: `dfm_massive_kb_v3_final_ema.ckpt` (default full-WSD EMA checkpoint, `238,054,179` bytes, `59,496,144` trainable parameters) and `dfm_massive_kb_v3.ckpt` (Phase-1 / mid-WSD checkpoint).
   - **Training**: Trained from random initialization (`20.5` passes = `6.5` peak + `14` WSD, `~585M` spectra processed) on `28,508,636` human HCD MS/MS spectra (`256` shards, `top_k_peaks = 400`, `1 <= L <= 50`) from MassIVE-KB (UCSD MassIVE accession `MSV000081142`) using the Beta-time coupled Rao-Blackwellized absorbing-CTMC objective + SUBS carry-over mass losses and WSD cosine decay (`3e-4 -> 3e-6`, `EMA = 0.9996`), with **zero Nine-Species or ProteomeTools exposure**.
   - **Default Decoding**: `num_steps = 5` (`K = 5` steps), `top_k_peaks = 400`, `4 x 4 = 16` hybrid candidate trajectories, sequential within-step drift-compensated `KnapsackDP`.

2. **MassIVE-KB-Only Contrastive Hybrid Rerankers (`mode="contrastive_hybrid"`, `weights_only=True` Pure-Tensor Ensemble)**:
   - **File Names**: `listnet_reranker.pt` / `listnet_reranker_no_trypsin.pt` (canonical protease-agnostic default: `listnet_reranker_v3_contrastive_no_trypsin.pt`) and optional matched-blend tryptic variant `listnet_reranker_with_trypsin.pt` (`listnet_reranker_v3_contrastive_with_trypsin.pt`).
   - **Architecture & Training**: 39-feature 4-seed permutation-equivariant Set Transformer (`676,244` [`0.68M`] parameters) + Multi-Depth Pointwise GBDTs (`900` trees) + Antisymmetrized Pairwise Tournament GBDTs (`320` trees), combined via convex blend `[0.45, 0.35, 0.20]` and exported to pure PyTorch tensors (`TensorTreeEnsemble`). Fit on held-out human MassIVE-KB shards (`test_001..006` train with $\sigma_{\text{MS1}} = 3.5\,\text{ppm}$ precursor jitter; `test_007` validation).

3. **Additional Ablation Checkpoints**:
   - `listnet_reranker_v3_final_ema_no_trypsin_linear.pt` (16-feature Linear ListNet) and `listnet_reranker_v3_final_ema_no_trypsin_mlp.pt` (16-feature 2-Layer MLP ListNet), plus earlier `dfm_massive_kb_v2.ckpt` and `dfm_massive_kb.ckpt` checkpoints preserved for historical reproducibility.

### Verification
```bash
ls -lh models/dfm_massive_kb_v3_final_ema.ckpt models/listnet_reranker.pt models/listnet_reranker_no_trypsin.pt
```
