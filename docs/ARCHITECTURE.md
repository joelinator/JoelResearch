# DFlowNovo Technical Architecture & Implementation Reference

This document maps the mathematical formulation of **DFlowNovo** directly to its implementation in `src/`. Every parameter count, tensor shape, physical constant, and decoding rule below reflects the production codebase and checkpoint (`models/dfm_massive_kb_v3_final_ema.ckpt` + `models/listnet_reranker.pt`).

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
- **Outputs:** Global summary $h_{[\text{CLS}]} \in \mathbb{R}^{512}$ and cached spectral memory $H_{\text{spec}} \in \mathbb{R}^{P \times 512}$ (encoded **once** per spectrum and reused across all 16 candidate trajectories, all $K=5$ flow steps, and disagreement-locus checks).

### 2.2 `PeptideLengthClassifier` (`356,530` parameters — `0.60%`)
- Concatenates $h_{[\text{CLS}]}$ with sinusoidal precursor mass and charge embeddings ($z \le 10$, total input dim `768`) into a 3-layer SiLU + LayerNorm MLP (`768 -> 256 -> 512 -> 50`, dropout `0.15`) predicting categorical probabilities $p_{\text{len}}(L \mid \mathcal{S})$ across unfiltered lengths $1 \le L \le 50$.

### 2.3 `DFMPeptideDecoder` (`42,845,214` parameters — `72.01%`) + `ClassifierFreeGuidance` (`512` parameters)
- **Conditioning Vector:** Combines continuous flow time $t \in [0, 1]$, precursor mass $M_{\text{prec}}$, charge $z \le 6$, and sequence length $L$ into a conditioning vector modulating every block via **9-way AdaLN-Zero** (`scale, shift, gate` across self-attention, spectral cross-attention, and FFN, zero-initialized at residual gates).
- **Blocks:** **6 bidirectional decoder blocks** alternating full sequence self-attention, cross-attention to $H_{\text{spec}}$, and gated **SwiGLU** feed-forward layers ($d_{\text{ffn}} = 1536$), followed by an AdaLN output norm and linear projection to $30$ active token classes.

---

## 3. Absorbing-CTMC Flow & Rao-Blackwellized Training Objective

Implemented in `src/flow_matching/scheduler.py`, `src/train/loss.py`, `src/train/lightning.py`, and `scripts/train_massive_kb_v3.py`:

### 3.1 Forward Absorbing Path & Offset Cosine Schedule
At clean rate $\kappa_t = \sin^2\!\big(\frac{t+s}{1+s}\frac{\pi}{2}\big)$ ($s = 0.008$), each position $d \in \{1,\dots,L\}$ independently equals $y^d$ with probability $\kappa_t$ or absorbing mask $[M]$ with probability $1 - \kappa_t$ (inference initializes explicitly at $\mathbf{x}_0 = [M]^L$).

### 3.2 Exact Beta-Binomial Rao-Blackwellized CTMC Objective
Sampling $t \sim \mathcal{U}(0, 1)$ directly suffers unbounded variance from $(1 - \kappa_t)^{-1}$ as $t \to 1$ and wastes forward passes when zero tokens are masked. Substituting $u = 1 - \tilde{\kappa}_t$ and conditioning on mask count $m \in \{1,\dots,L\}$ collapses the time integral via $\frac{1}{L}\binom{L}{m}\text{B}(m, L - m + 1) = \frac{1}{L}\cdot\frac{1}{m}$:
1. Draw stratified mask count $m \sim \text{Uniform}\{1, \dots, L\}$ (allocating $\min(1, 2/L)$ of every batch to $m \in \{1, 2\}$ nearly complete sequences).
2. Draw mask rate $u \sim \text{Beta}(m, L - m + 1)$, mask a uniform $m$-subset $\mathcal{M}_m$, and invert $\tilde{t}(u) = \operatorname{clip}(\kappa^{-1}(\max(1 - u, \kappa_0)), 10^{-5}, 1 - 10^{-5})$.
3. Compute sparse cross-entropy on masked slots ($\varepsilon_{\text{ls}} = 0.005$ label smoothing) plus anchor cross-entropy on unmasked slots ($\beta_{\text{anc}} = 0.02$ for $m < L$).

### 3.3 SUBS Precursor & Prefix Mass Regularization + Pretraining Protocol
Using SUBS carry-over ($\bar{m}_d = m(x_t^d)$ on unmasked slots and $\sum_a m(a)\operatorname{Softmax}(Z_\theta^d / 0.5)_a$ on masked slots), Huber losses ($\delta = 10^{-2}$) penalize relative total precursor error $\mathcal{L}_{\text{mass}}$ and token-averaged prefix error $\mathcal{L}_{\text{cum}}$ ($\lambda_{\max} = 0.15$ length CE, $\gamma_{\max} = 0.08$ mass/prefix). Pretraining ran from random initialization across 256 human MassIVE-KB shards (`MSV000081142`, $N = 28{,}508{,}636$ spectra, $1 \le L \le 50$) for $20.5$ passes ($\sim 285\text{k}$ steps, length-bucketed `batch_size = 2048` in `bfloat16`, fused AdamW `3e-4 -> 3e-6` WSD schedule, EMA `0.9996`, 10% peak/CFG dropout, 10% AdaLN $L \pm 1$ conditioning noise).

---

## 4. Sequential Drift-Compensated `KnapsackDP` & 5-Step Decoding

Implemented in `src/inference/knapsack_dp.py`, `src/flow_matching/sampling.py`, and `src/inference/predict.py`:

### 4.1 Position-Aware Reachability Tables & Zero False Pruning (`ExactReachabilityDP`)
- **Grid:** $\Delta m = 0.01\,\text{Da}$ spanning $[-50.00, +5520.50]\,\text{Da}$ (`557,051` bins, zero-mass offset $b_0 = 5{,}000$), where the $+20.50\,\text{Da}$ upper headroom prevents intermediate interior sums $\le 5517.03\,\text{Da}$ from clipping prior to subtracting `-17.03 Da` at $d = 1$.
- **Separate Recurrences:** `dp_table` ($T_{\text{int}}[k, b]$) transitions exclusively over $\mathcal{V}_{\text{int}}$, while `dp_nterm_table` ($T_{\text{nt}}[k, b]$) permits $\mathcal{V}_{\text{nt}}$ only on the final N-terminal step ($d = 1$), forbidding interior N-terminal modifiers by construction.
- **Rounding-Drift Dilation & Exact Terminal Checks:** With worst-case per-token quantization error $\epsilon_{\max} = 0.004963\,\text{Da}$ (Lysine) and float32 cushion $\epsilon_{\text{f32}} = 5\times 10^{-4}\,\text{Da}$, depths $k \ge 3$ apply 1D max-pooling with half-window $W_k = \lceil(\tau + k\epsilon_{\max} + 0.5\Delta m + \epsilon_{\text{f32}})/\Delta m\rceil$, while terminal depths $k \in \{0, 1, 2\}$ check $|R_{\text{f32}} - S_{\text{f32}}| \le \tau + \epsilon_{\text{f32}}$ directly against $0$, single masses, and float64-precomputed pair sums (`< 4 KB` on GPU).

### 4.2 Deterministic Step Quota & Within-Step Budget Loop (`K = 5`, `0` Extra NFEs)
1. **Length Filtering & Hybrid Pool:** Mask unreachable lengths $L \in \{1,\dots,50\}$ via $\widetilde{T}[L, \max(0, M_{\text{prec}} - m_{\text{H}_2\text{O}})]$, keep the top-4 lengths $\mathcal{L}_{\text{cand}}$, and launch 16 trajectories ($1$ greedy $T_m=0$ + $3$ stochastic $T_m=0.7$ per length).
2. **Within-Step Sequential Unmasking:** At each step $k \in \{0,\dots,4\}$, compute decoder logits $Z_t$ once, compute deterministic quota $N_k = \min(|U_k|, \max(0, \lfloor \lfloor L\kappa_{(k+1)\Delta t}\rceil - C_k + C_k\eta_t\Delta t\rceil))$ ($N_{K-1} = |U_{K-1}|$), and iterate $r = 1 \dots N_k$ on GPU:
   - Mask $Z_t \to \tilde{Z}_t$ using PTM grammar and $\widetilde{T}[|U|-1, R' - m(a)]$;
   - Select slot $d^* \in U$ maximizing $\max_a \operatorname{Softmax}(\tilde{Z}_t[d,\cdot]/\tau_m)_a + 0.25\,\mathbf{1}_{b/y\text{-hit}}(d)$;
   - Commit $x_t^{d^*}$, subtract $m(x_t^{d^*})$ from $R'$, and remove $d^*$ from $U$.
3. **Detailed-Balance Re-masking & Terminal Snap:** On stochastic paths ($T_m > 0$) for $t \in \{0.2, 0.4, 0.6\}$ ($k < K - 1$), independently re-mask pre-step unmasked slots $d \notin U_{\text{init}}$ with probability $\eta \Delta t = 0.03$, followed after $k = 4$ by a 1/2-token terminal mass snap if $|\Delta M| > \tau$.

---

## 5. 39-Feature Contrastive Hybrid Reranker

Implemented in `src/inference/predict.py` (`compute_contrastive_rerank_features_gpu`), `src/inference/reranker.py` (`CandidateReranker`), and `scripts/fit_massivekb_reranker.py`:

- **Feature Groups (`39` raw $\times 5$ relational transforms $= 195$ inputs/candidate):**
  1. *Length & Stepwise Unmasking Likelihoods (8):* $\log p_{\text{len}}$, $p_{\text{len}}$, mean/sum unmasking log-prob, smooth log-error, $\min_1/\min_2$ worst-slot unmasking log-probs, and greedy indicator.
  2. *Cached $t=0$ Marginals & Simultaneous Disagreement-Locus Check (4):* Step-0 $\text{I}/\text{L}$-summed marginals plus a shared single-pass masked query over all disputed slots $\mathcal{D}$ among up to 4 same-length contenders at $t = \kappa^{-1}(\operatorname{clip}(1 - |\mathcal{D}|/\ell, 0.02, 0.98))$ so mass subtraction cannot leak equal-length swaps (`GA <-> AG`, `Q <-> K`).
  3. *16-Trajectory MBR Consensus (4):* Isobaric vote fraction, posterior-weighted trajectory support, length mass, and internal cleavage mass consensus.
  4. *High-Resolution Fragment & Nested Isobaric Split Physics (19):* N-term-aware ($L-2$ internal bonds when $y^1 \in \mathcal{V}_{\text{nt}}$) $50\,\text{mDa}$ ladder continuity, $12\,\text{mDa}$ Gaussian and $15\,\text{ppm}$ cleavage support, $+{}^{13}\text{C}$ isotope confirmation, root-intensity explained fraction, rival cleavage margin, and cross-length nested split features (`Q/K <-> AG/GA/GG`, `N <-> GG`, `R <-> GV/VG`; enzymatic C-term slot fixed to `0.0` in default protease-agnostic mode).
  5. *Fragment-Calibrated Precursor Error (4):* Calibrated precursor ppm error, $15\,\text{ppm}$ gate, $|\Delta M| \le 0.10\,\text{Da}$ indicator, and token length $\ell_m$.
- **Tie-Equivariant Ensemble (`models/listnet_reranker.pt`):** Combines tie-averaged normalized midranks with a 4-seed Pre-LN Set Transformer (`w_set = 0.45`, $d=96$, 4 heads, `676,244` params), 3 depth-diversified pointwise GBDT ensembles (`w_pw = 0.35`, `900` trees), and an antisymmetrized pairwise tournament GBDT (`w_pair = 0.20`, `320` trees) evaluated over tie-inclusive unique top-5 contender equivalence classes (`L_inf <= 1e-6`) in `float64` accumulation for strict permutation equivariance. Trained exclusively on held-out human MassIVE-KB shards (`test_001..006`, $N = 23{,}133$ with $\sigma_{\text{MS1}} = 3.5\,\text{ppm}$ precursor jitter) and validated on `test_007` (`76.16% -> 81.82%` overall; `70.77% -> 76.47%` on the peptide-disjoint subset $N = 1{,}122$).
