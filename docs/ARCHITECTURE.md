# DFlowNovo Technical Architecture & Implementation Reference

This document maps the mathematical formulation of **DFlowNovo** directly to its implementation in `src/`. Every parameter count, tensor shape, physical constant, and decoding stage below reflects the production codebase and pure-tensor checkpoints (`models/dfm_massive_kb_v3_final_ema.ckpt`, `models/spectral_verifier.pt`, and `models/reranker_flow_pmc.pt`).

---

## 1. Vocabulary, Tokenization, and Physical Mass Constants

Implemented in `src/data/constants.py`, `src/data/data.py`, and `src/inference/predict.py`:

- **Input Alphabet (`|\mathcal{X}| = 32`):**
  - **20 standard amino acids** (`A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y`), with Cysteine fixed as carbamidomethylated (`160.0306482 Da`).
  - **7 interior modification tokens:** `C(cam)` (`160.0306482 Da`, canonicalized from `C` in `decode_tokens`), `M(ox)` (`147.035400 Da`), `N(deam)` (`115.026943 Da`), `Q(deam)` (`129.042593 Da`), `S(ph)` (`166.998359 Da`), `T(ph)` (`181.014009 Da`), `Y(ph)` (`243.029659 Da`).
  - **3 N-terminal modification tokens (`\mathcal{V}_{\text{nt}}`):** `(+42.01)` acetylation (`+42.010565 Da`), `(+43.01)` carbamylation (`+43.005814 Da`), and `(-17.03)` pyro-Glu ammonia loss (`-17.026549 Da`).
  - **2 special input tokens:** `<pad>` (index `30`) and `<mask_token>` $[M]$ (index `31`).
- **Active Output Classes (`|\mathcal{V}_{\text{tok}}| = 30`):** The decoder output projection predicts logits over indices `0..29` ($\mathcal{V}_{\text{int}} \cup \mathcal{V}_{\text{nt}}$). Because `I` and `L` share `113.084064 Da` and `C` and `C(cam)` share `160.030648 Da`, the 27 interior-eligible tokens $\mathcal{V}_{\text{int}}$ span **25 unique monoisotopic interior masses** (`len(dp.masses) == 25` in `ExactReachabilityDP`).
- **Peptide Mass Conservation:** Neutral peptide mass equals $M(\mathbf{y}) = \sum_{i=1}^L m(y^i) + m_{\text{H}_2\text{O}}$ ($m_{\text{H}_2\text{O}} = 18.0105647\,\text{Da}$, $m_{\text{H}} = 1.0072765\,\text{Da}$). When $y^1 \in \mathcal{V}_{\text{nt}}$, $y^1$ modifies the N-terminal amine of $y^2$, forming a single N-terminal residue of mass $m(y^1) + m(y^2)$ and leaving $L - 2$ internal amide bonds.

---

## 2. Generative Backbone (`59,496,144` Trainable Parameters)

Implemented in `src/model/model.py`, `src/model/layers.py`, and `src/model/guidance.py` (`model_dim = 512`, `num_heads = 8`, `d_ffn = 1536`, `dropout = 0.10`):

### 2.1 `SpectrumEncoder` (`16,293,888` parameters — `27.39%`)
- **Preprocessing (`src/data/data.py`, `src/data/massive_kb.py`):** Removes residual precursor peaks within $\pm 1.5\,\text{Th}$ $m/z$, retains the top $P \le 400$ most intense centroided peaks, normalizes intensities via $\tilde{I}_j = \sqrt{I_j / \max_p I_p}$, and computes complementary ion mass $m_{\text{comp}, j} = M_{\text{prec}} + 2 m_{\text{H}} - m_j$.
- **Dual Sinusoidal Peak Embedding (`SinusoidalMzEmbedding`):** Concatenates log-spaced multi-scale sinusoidal encodings of $m_j$ and $m_{\text{comp}, j}$ with projected root intensity, prepends a learnable `[CLS]` token, and processes the sequence through **6 Pre-LayerNorm Transformer encoder layers** (`F.scaled_dot_product_attention`, GELU FFN $512 \to 1536 \to 512$).
- **Shared Spectral Memory:** Global summary $h_{[\text{CLS}]} \in \mathbb{R}^{512}$ and peak memory $H_{\text{spec}} \in \mathbb{R}^{P \times 512}$ are computed **once per spectrum** and reused across `PeptideLengthClassifier`, all $K=5$ steps of `DFMPeptideDecoder`, `SpectralPeptideVerifier`, and 1-step Leave-One-Out Isomer Gibbs refinement.

### 2.2 `PeptideLengthClassifier` (`356,530` parameters — `0.60%`)
- Concatenates $h_{[\text{CLS}]}$ with sinusoidal precursor mass and charge embeddings ($z \le 10$, total input dim `768`) into a 3-layer SiLU + LayerNorm MLP (`768 -> 256 -> 512 -> 50`, dropout `0.15`) predicting categorical probabilities $p_{\text{len}}(L \mid \mathcal{S})$ across unfiltered lengths $1 \le L \le 50$.

### 2.3 `DFMPeptideDecoder` (`42,845,214` parameters — `72.01%`) + `ClassifierFreeGuidance` (`512` parameters)
- **Conditioning Vector:** Combines continuous flow time $t \in [0, 1]$, precursor mass $M_{\text{prec}}$, charge $z \le 6$, and sequence length $L$ into a conditioning vector modulating every block via **9-way AdaLN-Zero** (`scale, shift, gate` across self-attention, spectral cross-attention, and FFN, zero-initialized at residual gates).
- **Blocks:** **6 bidirectional decoder blocks** alternating full sequence self-attention, cross-attention to $H_{\text{spec}}$, and gated **SwiGLU** feed-forward layers ($d_{\text{ffn}} = 1536$), followed by an AdaLN output norm and linear projection to $30$ active token classes.

---

## 3. Absorbing-CTMC Flow & Rao-Blackwellized Training Objective

Implemented in `src/flow_matching/scheduler.py`, `src/train/loss.py`, `src/train/lightning.py`, and `scripts/train_massive_kb_v3.py`:

1. **Forward Absorbing Path & Offset Cosine Schedule:** At clean rate $\kappa_t = \sin^2\!\big(\frac{t+s}{1+s}\frac{\pi}{2}\big)$ ($s = 0.008$), each position $d \in \{1,\dots,L\}$ independently equals $y^d$ with probability $\kappa_t$ or absorbing mask $[M]$ with probability $1 - \kappa_t$.
2. **Exact Beta-Binomial Rao-Blackwellized CTMC Objective:** Substituting $u = 1 - \tilde{\kappa}_t$ and conditioning on mask count $m \in \{1,\dots,L\}$ collapses the time integral via $\frac{1}{L}\binom{L}{m}\text{B}(m, L - m + 1) = \frac{1}{L}\cdot\frac{1}{m}$: draw stratified $m \sim \text{Uniform}\{1, \dots, L\}$, draw $u \sim \text{Beta}(m, L - m + 1)$, mask a uniform $m$-subset $\mathcal{M}_m$, and evaluate sparse cross-entropy on masked slots ($\varepsilon_{\text{ls}} = 0.005$) plus anchor cross-entropy on unmasked slots ($\beta_{\text{anc}} = 0.02$).
3. **SUBS Precursor & Prefix Mass Regularization:** Using SUBS carry-over ($\bar{m}_d = m(x_t^d)$ on unmasked slots and $\sum_a m(a)\operatorname{Softmax}(Z_\theta^d / 0.5)_a$ on masked slots), Huber losses ($\delta = 10^{-2}$) penalize relative precursor error $\mathcal{L}_{\text{mass}}$ and prefix error $\mathcal{L}_{\text{cum}}$. Pretraining ran from random initialization across 256 human MassIVE-KB shards (`MSV000081142`, $N = 28{,}508{,}636$ spectra, $1 \le L \le 50$) for $20.5$ passes (`batch_size = 2048` in `bfloat16`, WSD `3e-4 -> 3e-6`, EMA `0.9996`).

---

## 4. Single-Trajectory `Flow-PMC` & Exact CUDA Viterbi Knapsack Decoding

Implemented in `src/inference/knapsack_dp.py`, `src/inference/pmc_dp.py`, and `src/inference/flow_pmc.py`:

### 4.1 Sequential Drift-Compensated `KnapsackDP` (`ExactReachabilityDP`)
- **Grid & Soundness:** $\Delta m = 0.01\,\text{Da}$ across $[-50.00, +5520.50]\,\text{Da}$ (`557,051` bins, zero-mass offset $b_0 = 5{,}000$), separating interior transitions $T_{\text{int}}$ from N-terminal transitions $T_{\text{nt}}$. Depths $k \ge 3$ apply 1D max-pooling with half-window $W_k = \lceil(\tau + k\epsilon_{\max} + 0.5\Delta m + \epsilon_{\text{f32}})/\Delta m\rceil$ ($\epsilon_{\max} = 0.004963\,\text{Da}$, $\epsilon_{\text{f32}} = 5\times 10^{-4}\,\text{Da}$), while terminal depths $k \in \{0, 1, 2\}$ verify $|R_{\text{f32}} - S_{\text{f32}}| \le \tau + \epsilon_{\text{f32}}$ directly against float64-precomputed single and pair sums.
- **Single-Trajectory Unmask-Time Logit Extraction (`run_single_traj_flow_logits`):** Across the top-$K_{\text{len}} = 4$ reachable lengths, DFlowNovo runs **1 deterministic ($T=0, \eta=0$) trajectory per length** ($4 \times 5 = 20$ decoder passes total vs. $80$ in multi-rollout sampling), capping the pre-final unmasked fraction at $\kappa_{\max} = 0.72$, updating the remaining mass budget $R'$ sequentially within each step, and recording each slot's unmask-time conditional logit vector $Z^{\text{cond}}[d, \cdot]$ alongside cached $t=0$ logits $Z_{t=0}$.

### 4.2 Exact CUDA Top-$S$ Viterbi Knapsack PMC (`ExactPMCDecoder`)
- Custom persistent-worker CUDA C++ kernel (`viterbi_knapsack_top4_kernel`, with automatic VRAM worker scaling and exact CPU fallback) solving global dynamic programming over $Z^{\text{cond}}$ at $\Delta m = 0.01\,\text{Da}$ with `1`-byte bit-packed `(tok << 2) | prev_rank` backpointers, tight forward + backward mass cones, $\text{I}\equiv\text{L}$ probability collapsing ($p_{\text{IL}} = p_I + p_L$), MAP-preserving elemental-isomer deduplication (`D <-> N(deam)`, `E <-> Q(deam)`), and continuous `float64` terminal verification, returning $4 \times 4 = 16$ distinct mass-exact candidates.

---

## 5. Symmetric Forward–Inverse Verification & 1-Step Leave-One-Out Isomer Gibbs

Implemented in `src/model/spectral_verifier.py`, `src/inference/reranker.py`, `src/inference/flow_pmc.py`, `scripts/train_spectral_verifier.py`, and `scripts/fit_massivekb_flow_pmc_reranker.py`:

### 5.1 `SpectralPeptideVerifier` (`14,361,416` Trainable Parameters)
- Trained strictly on human MassIVE-KB training shards (`train_000..035`, $36.8\text{M}$ hard-isomer candidate pairs, zero Nine-Species exposure) with two coupled submodules:
  1. **Sequence-Only 6-Channel HCD MS2PIP Intensity Predictor:** 4 bidirectional SwiGLU self-attention blocks ($d = 256$, 8 heads) predicting normalized root intensities of $(b^+, y^+, b^{2+}, y^{2+}, a^+, \text{NL})$ at every internal amide bond from `(sequence, charge)` alone, yielding Prosit Spectral Contrast Angle (`sa_sim`) and undiluted worst-bond missing-expected-peak diagnostics (`max_pred_miss`).
  2. **Sub-ppm Dalton-Coordinate Shared-KV Cross-Attention Verifier:** 4 SwiGLU self + shared-KV candidate-batched SDPA cross-attention blocks ($d = 384$, 8 heads) combining multi-scale Fourier cleavage coordinates (`MzArrayEncoder(lambda_min=1e-3)`), observed vs. MS2PIP-predicted bond discrepancies, and zero-duplication candidate-batched cross-attention `(B_spec, M * L, D)` into the cached `SpectrumEncoder` peak memory $H_{\text{spec}}$.

### 5.2 49-Feature Forward–Inverse Contrastive Reranker (`models/reranker_flow_pmc.pt`)
- Concatenates the 39 GPU generative/fragment/disagreement features with 10 candidate-symmetric & pool-relational `SpectralPeptideVerifier` features (`49` raw $\times 5$ relational transforms $= 245$ inputs/candidate), scored by a 6-seed Pre-LN Set Transformer (`1,784,010` [`1.78M`] params, $d=128$, 4 heads) + `1,220` `TensorTreeEnsemble` trees (`[0.40, 0.30, 0.30]`) fit strictly on `MassIVE-KB test_001..006` and validated on `test_007` (`weights_only=True`).

### 5.3 1-Step Leave-One-Out ($t \to 1$) Isomer Gibbs Refinement (`apply_loo_isomer_gibbs_batch`)
- Single-trajectory decoding can unmask `115.03 Da` (`D` vs. `N(deam)`) or `129.04 Da` (`E` vs. `Q(deam)`) loci at $t = 0$ before flanking context is revealed. Across all `{D/N(deam), E/Q(deam)}` loci $p$ in the top-1 candidate $\hat{\mathbf{y}}_0$, DFlowNovo synchronously masks each slot $p$ alone (1-step Jacobi sweep) at $t_{\text{LOO}} = \kappa^{-1}(\operatorname{clip}(1 - 1/L, 0.05, 0.985))$ and evaluates full-context decoder log-odds $\Delta \ell_{\text{LOO}}(p)$, cached $t=0$ log-odds $\Delta \ell_{t=0}(p)$ (`0` extra passes), and symmetric verifier log-odds $\Delta v_\psi(p)$, applying 5 calibrated scalars (`w = [0.334, 0.169, 0.361], b_Gibbs = 0.538, thr = 0.45`, plus `1` flag = `6` buffer elements inside `models/spectral_verifier.pt`) without altering precursor mass ($\Delta m = 0.0000\,\text{Da}$).
