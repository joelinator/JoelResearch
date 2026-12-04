#!/usr/bin/env bash
# End-to-End MassIVE-KB Training & Calibration Pipeline for DFlowNovo
# 1. Pretrains the 59.50M CTMC backbone from scratch (Rao-Blackwellized Beta-ELBO + WSD EMA)
# 2. Trains the 14.36M symmetric forward-inverse SpectralPeptideVerifier on MassIVE-KB shards
# 3. Fits the 49-feature Flow-PMC contrastive reranker and 5-scalar LOO Gibbs calibration
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"
export OMP_NUM_THREADS="2"

DATA_DIR="${MASSIVE_KB_DIR:-/dev/shm/massive_kb}"
RUN_DIR="${RUN_DIR:-/dev/shm/massive_kb_v3_run}"
LOG_DIR="${LOG_DIR:-$REPO_DIR/artifacts/massive_kb_v3_logs}"
mkdir -p "$RUN_DIR" "$LOG_DIR/tb_logs"

echo "[1/3] Pretraining DFlowNovo backbone on human MassIVE-KB (256 shards, 1<=L<=50, P=400, WSD EMA)..."
# Stage 1a: 7-epoch warmup/plateau (~6.5 passes -> models/dfm_massive_kb_v3.ckpt)
.venv/bin/python scripts/train_massive_kb_v3.py \
    --data-dir "$DATA_DIR" \
    --train-shards 256 \
    --valid-shards 1 \
    --resume-from "" \
    --export-best-to models/dfm_massive_kb_v3.ckpt \
    --output-dir "$RUN_DIR" \
    --log-dir "$LOG_DIR" \
    --min-length 1 \
    --max-length 50 \
    --top-k-peaks 400 \
    --epochs 7 \
    --batch-size 2048 \
    --no-auto-batch-size \
    --lr 3.0e-4 \
    --lr-schedule wsd \
    --warmup-ratio 0.04 \
    --stable-ratio 0.90 \
    --ema-decay 0.9996 \
    --length-bucketed \
    --compile \
    "$@" 2>&1 | tee -a "$LOG_DIR/train_v3_phase1_stdout.log"

# Stage 1b: 14-epoch WSD stable + cosine-decay annealing -> models/dfm_massive_kb_v3_final_ema.ckpt (20.5 total passes)
.venv/bin/python scripts/train_massive_kb_v3.py \
    --data-dir "$DATA_DIR" \
    --train-shards 256 \
    --valid-shards 1 \
    --resume-from models/dfm_massive_kb_v3.ckpt \
    --export-best-to models/dfm_massive_kb_v3_final_ema.ckpt \
    --output-dir "$RUN_DIR" \
    --log-dir "$LOG_DIR" \
    --min-length 1 \
    --max-length 50 \
    --top-k-peaks 400 \
    --epochs 14 \
    --batch-size 2048 \
    --no-auto-batch-size \
    --lr 3.0e-4 \
    --lr-schedule wsd \
    --warmup-ratio 0.015 \
    --stable-ratio 0.555 \
    --ema-decay 0.9996 \
    --length-bucketed \
    --compile \
    "$@" 2>&1 | tee -a "$LOG_DIR/train_v3_stdout.log"

echo "[2/3] Training candidate-symmetric SpectralPeptideVerifier on MassIVE-KB train_000..035..."
.venv/bin/python scripts/train_spectral_verifier.py \
    --backbone-ckpt models/dfm_massive_kb_v3_final_ema.ckpt \
    --data-dir "$DATA_DIR" \
    --save-path models/spectral_verifier.pt

echo "[3/3] Fitting Flow-PMC contrastive rerankers & LOO Gibbs calibration on MassIVE-KB test_001..007..."
.venv/bin/python scripts/fit_massivekb_flow_pmc_reranker.py \
    --checkpoint models/dfm_massive_kb_v3_final_ema.ckpt \
    --raw-verifier-ckpt models/spectral_verifier.pt \
    --output-json artifacts/icml2027/v3/massivekb_flow_pmc_reranker_summary.json
