#!/usr/bin/env bash
# End-to-End Launcher for DFlowNovo v3 (From-Scratch Rao-Blackwellized MassIVE-KB Training + TensorBoard Tunnel + ListNet Calibration)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"
export OMP_NUM_THREADS="2"

if ! nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: NVIDIA kernel module is not loaded for current kernel ($(uname -r))."
    echo "Run once with sudo to load the matching GCP H100 kernel module:"
    echo "  sudo apt-get update && sudo apt-get install -y linux-modules-nvidia-580-server-open-$(uname -r) && sudo modprobe nvidia"
    exit 1
fi

RUN_DIR="/dev/shm/massive_kb_v3_run"
LOG_DIR="$REPO_DIR/artifacts/massive_kb_v3_logs"
mkdir -p "$RUN_DIR" "$LOG_DIR/tb_logs"

echo "[1/3] Starting TensorBoard & Cloudflared public HTTPS tunnel..."
pkill -f "tensorboard.*6006" 2>/dev/null || true
pkill -f "cloudflared tunnel.*6006" 2>/dev/null || true
nohup .venv/bin/tensorboard --logdir "$LOG_DIR/tb_logs" --host 127.0.0.1 --port 6006 --reload_interval 10 > "$LOG_DIR/tensorboard.log" 2>&1 &
if [ -x "$HOME/.local/bin/cloudflared" ]; then
    nohup "$HOME/.local/bin/cloudflared" tunnel --url http://127.0.0.1:6006 --no-autoupdate > "$LOG_DIR/cloudflared.log" 2>&1 &
    sleep 5
    grep -oE "https://[-a-zA-Z0-9]+\.trycloudflare\.com" "$LOG_DIR/cloudflared.log" | head -n 1 || true
fi

echo "[2/3] Launching DFlowNovo v3 From-Scratch Training on Full MassIVE-KB (256 shards, 1<=L<=50, P=400, Rao-Blackwellized ELBO + WSD EMA)..."
# Phase 1: Initial 7-epoch plateau warmup/exploration (~6.5 passes -> models/dfm_massive_kb_v3.ckpt)
.venv/bin/python scripts/train_massive_kb_v3.py \
    --data-dir /dev/shm/massive_kb \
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

# Phase 2: 14-epoch WSD stable + cosine-decay annealing -> models/dfm_massive_kb_v3_final_ema.ckpt (20.5 total passes)
.venv/bin/python scripts/train_massive_kb_v3.py \
    --data-dir /dev/shm/massive_kb \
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

echo "[3/3] Fitting MassIVE-KB-only Contrastive Hybrid Rerankers on held-out human shards (test_001..006 -> test_007)..."
.venv/bin/python scripts/fit_massivekb_reranker.py \
    --checkpoint models/dfm_massive_kb_v3_final_ema.ckpt \
    --data-dir /dev/shm/massive_kb \
    --mode contrastive_hybrid \
    --num-steps 5 \
    --top-k-lengths 4 \
    --num-samples-per-length 4 \
    --top-k-peaks 400 \
    --no-trypsin-prior \
    --ms1-jitter-ppm 3.5 \
    --save-reranker models/listnet_reranker_v3_contrastive_no_trypsin.pt \
    --output-json artifacts/icml2027/v3/massivekb_reranker_v3_contrastive_no_trypsin.json
cp -f models/listnet_reranker_v3_contrastive_no_trypsin.pt models/listnet_reranker.pt
cp -f models/listnet_reranker_v3_contrastive_no_trypsin.pt models/listnet_reranker_no_trypsin.pt

BLEND_W=$(.venv/bin/python -c 'import json; d=json.load(open("artifacts/icml2027/v3/massivekb_reranker_v3_contrastive_no_trypsin.json")); print(",".join(str(x) for x in d["blend_weights"]))')
.venv/bin/python scripts/fit_massivekb_reranker.py \
    --checkpoint models/dfm_massive_kb_v3_final_ema.ckpt \
    --data-dir /dev/shm/massive_kb \
    --mode contrastive_hybrid \
    --num-steps 5 \
    --top-k-lengths 4 \
    --num-samples-per-length 4 \
    --top-k-peaks 400 \
    --trypsin-prior \
    --ms1-jitter-ppm 3.5 \
    --fixed-blend-weights "$BLEND_W" \
    --save-reranker models/listnet_reranker_v3_contrastive_with_trypsin.pt \
    --output-json artifacts/icml2027/v3/massivekb_reranker_v3_contrastive_with_trypsin.json
cp -f models/listnet_reranker_v3_contrastive_with_trypsin.pt models/listnet_reranker_with_trypsin.pt
