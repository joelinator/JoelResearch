#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

PY=".venv/bin/python"
PRIMENOVO_PY="/dev/shm/primenovo_venv/bin/python"
CKPT="models/dfm_massive_kb_v3_final_ema.ckpt"
RERANK="models/listnet_reranker.pt"
RERANK_TRYP="models/listnet_reranker_with_trypsin.pt"
RERANK_LIN="models/listnet_reranker_v3_final_ema_no_trypsin_linear.pt"
RERANK_MLP="models/listnet_reranker_v3_final_ema_no_trypsin_mlp.pt"
OUT_DIR="artifacts/icml2027/v3"
PRED_DIR="artifacts/icml2027/v3/predictions"
SHM_DIR="/dev/shm/icml2027_v3_preds"

mkdir -p "${OUT_DIR}" "${PRED_DIR}" "${SHM_DIR}"

echo "=================================================================="
echo "[Stage A] Official External Baselines on Nine-Species Validation & Test (Persistent .csv.gz)"
echo "=================================================================="
if [ ! -f "${PRED_DIR}/casanovo_v52_test.csv.gz" ]; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval_casanovo_v52.py \
    --split test \
    --batch-size 512 \
    --n-beams 5 \
    --max-length 100 \
    --bootstrap-samples 1000 \
    --out-json "artifacts/icml2027/casanovo_v52_ninespecies_test.json" \
    --save-csv "${PRED_DIR}/casanovo_v52_test.csv.gz"
fi

if [ ! -f "${PRED_DIR}/casanovo_v52_validation.csv.gz" ]; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval_casanovo_v52.py \
    --split validation \
    --batch-size 512 \
    --n-beams 5 \
    --max-length 100 \
    --bootstrap-samples 400 \
    --out-json "artifacts/icml2027/casanovo_v52_ninespecies_validation.json" \
    --save-csv "${PRED_DIR}/casanovo_v52_validation.csv.gz"
fi

if [ -x "${PRIMENOVO_PY}" ]; then
  if [ ! -f "${PRED_DIR}/primenovo_pmc_validation.csv.gz" ]; then
    HF_DATASETS_OFFLINE=1 $PRIMENOVO_PY scripts/eval_primenovo.py \
      --split validation \
      --batch-size 512 \
      --n-beams 40 \
      --mass-tol-da 0.10 \
      --bootstrap-samples 400 \
      --out-ctc-json "artifacts/icml2027/primenovo_ctc_ninespecies_validation.json" \
      --out-pmc-json "artifacts/icml2027/primenovo_pmc_ninespecies_validation.json" \
      --save-ctc-csv "${PRED_DIR}/primenovo_ctc_validation.csv.gz" \
      --save-pmc-csv "${PRED_DIR}/primenovo_pmc_validation.csv.gz"
  fi
  if [ ! -f "${PRED_DIR}/primenovo_pmc_test.csv.gz" ]; then
    HF_DATASETS_OFFLINE=1 $PRIMENOVO_PY scripts/eval_primenovo.py \
      --split test \
      --batch-size 512 \
      --n-beams 40 \
      --mass-tol-da 0.10 \
      --bootstrap-samples 1000 \
      --out-ctc-json "artifacts/icml2027/primenovo_ctc_ninespecies_test.json" \
      --out-pmc-json "artifacts/icml2027/primenovo_pmc_ninespecies_test.json" \
      --save-ctc-csv "${PRED_DIR}/primenovo_ctc_test.csv.gz" \
      --save-pmc-csv "${PRED_DIR}/primenovo_pmc_test.csv.gz"
  fi
  if [ ! -f "${PRED_DIR}/primenovo_pmc_200peaks_test.csv.gz" ]; then
    HF_DATASETS_OFFLINE=1 $PRIMENOVO_PY scripts/eval_primenovo.py \
      --split test \
      --n-peaks 200 \
      --batch-size 512 \
      --n-beams 40 \
      --mass-tol-da 0.10 \
      --bootstrap-samples 400 \
      --out-ctc-json "artifacts/icml2027/primenovo_ctc_200peaks_test.json" \
      --out-pmc-json "artifacts/icml2027/primenovo_pmc_200peaks_test.json" \
      --save-ctc-csv "${PRED_DIR}/primenovo_ctc_200peaks_test.csv.gz" \
      --save-pmc-csv "${PRED_DIR}/primenovo_pmc_200peaks_test.csv.gz"
  fi
fi

if [ ! -f "${PRED_DIR}/instanovoplus_standalone_validation.csv.gz" ]; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval_instanovo_suite.py \
    --split validation \
    --batch-size 512 \
    --beam-size 5 \
    --ar-max-length 50 \
    --diff-max-length 40 \
    --bootstrap-samples 400 \
    --out-dir "artifacts/icml2027" \
    --csv-dir "${PRED_DIR}" \
    --csv-ext ".csv.gz"
fi

if [ ! -f "${PRED_DIR}/instanovoplus_standalone_test.csv.gz" ]; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval_instanovo_suite.py \
    --split test \
    --batch-size 512 \
    --beam-size 5 \
    --ar-max-length 50 \
    --diff-max-length 40 \
    --bootstrap-samples 1000 \
    --out-dir "artifacts/icml2027" \
    --csv-dir "${PRED_DIR}" \
    --csv-ext ".csv.gz"
fi

echo "=================================================================="
echo "[Stage B.1] Canonical Default DFlowNovo v3 (K=5, 4x4=16, Protease-Agnostic) on Test & Validation"
echo "=================================================================="
if [ ! -f "${OUT_DIR}/dflownovo_v3_default_k5_c16_test.json" ] || [ ! -f "${PRED_DIR}/dflownovo_v3_default_test.csv.gz" ] || { [ ! -f "${SHM_DIR}/v3_k5_c16_cands.pt" ] && { [ ! -f "${OUT_DIR}/abl_reranker_architecture_k5_c16_test.json" ] || [ ! -f "${OUT_DIR}/fdr_calibration_and_forensics.json" ]; }; }; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval_beam_rerank.py \
    --checkpoint "${CKPT}" \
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
    --batch-size 512 \
    --trained-reranker "${RERANK}" \
    --bootstrap-samples 1000 \
    --dump-records "${SHM_DIR}/v3_k5_c16_cands.pt" \
    --save-predictions "${PRED_DIR}/dflownovo_v3_default_test.csv.gz" \
    --output-json "${OUT_DIR}/dflownovo_v3_default_k5_c16_test.json"
fi

if [ ! -f "${OUT_DIR}/dflownovo_v3_default_k5_c16_val.json" ] || [ ! -f "${PRED_DIR}/dflownovo_v3_default_val.csv.gz" ]; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval_beam_rerank.py \
    --checkpoint "${CKPT}" \
    --split validation \
    --scheduler cosine \
    --num-steps 5 \
    --guidance-scale 1.0 \
    --knapsack-tol-da 0.10 \
    --eta 0.15 \
    --top-k-lengths 4 \
    --num-samples-per-length 4 \
    --hybrid-beam \
    --no-trypsin-prior \
    --batch-size 512 \
    --trained-reranker "${RERANK}" \
    --bootstrap-samples 400 \
    --save-predictions "${PRED_DIR}/dflownovo_v3_default_val.csv.gz" \
    --output-json "${OUT_DIR}/dflownovo_v3_default_k5_c16_val.json"
fi

echo "=================================================================="
echo "[Stage B.2] Live H100 End-to-End Throughput Runs for Lightweight Rerankers (No 39-Feat Overhead)"
echo "=================================================================="
if [ ! -f "${OUT_DIR}/abl_rerank_heuristic_live_k5_c16_test.json" ]; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval_beam_rerank.py \
    --checkpoint "${CKPT}" \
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
    --no-compute-contrastive-features \
    --trained-reranker "" \
    --batch-size 512 \
    --bootstrap-samples 0 \
    --output-json "${OUT_DIR}/abl_rerank_heuristic_live_k5_c16_test.json"
fi

if [ ! -f "${OUT_DIR}/abl_rerank_lin16_live_k5_c16_test.json" ]; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval_beam_rerank.py \
    --checkpoint "${CKPT}" \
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
    --no-compute-contrastive-features \
    --trained-reranker "${RERANK_LIN}" \
    --batch-size 512 \
    --bootstrap-samples 0 \
    --output-json "${OUT_DIR}/abl_rerank_lin16_live_k5_c16_test.json"
fi

if [ ! -f "${OUT_DIR}/abl_rerank_mlp16_live_k5_c16_test.json" ]; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval_beam_rerank.py \
    --checkpoint "${CKPT}" \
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
    --no-compute-contrastive-features \
    --trained-reranker "${RERANK_MLP}" \
    --batch-size 512 \
    --bootstrap-samples 0 \
    --output-json "${OUT_DIR}/abl_rerank_mlp16_live_k5_c16_test.json"
fi

echo "=================================================================="
echo "[Stage B.3] Unconfounded 5-Row KnapsackDP Component Ablations + Greedy Step Sweep (C=1)"
echo "=================================================================="
if [ ! -f "${OUT_DIR}/abl_unconstrained_greedy_k5_test.json" ]; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval.py \
    --checkpoint "${CKPT}" \
    --dataset-name InstaDeepAI/ms_ninespecies_benchmark \
    --split test \
    --scheduler cosine \
    --num-steps 5 \
    --guidance-scale 1.0 \
    --top-k-lengths 1 \
    --num-samples-per-length 1 \
    --no-hybrid-beam \
    --decoding-temperature 0.0 \
    --eta 0.0 \
    --no-trypsin-prior \
    --reranker none \
    --no-knapsack-filter \
    --no-use-sequential-knapsack \
    --no-use-post-mass-snap \
    --no-enforce-ptm-grammar \
    --batch-size 512 \
    --save-predictions "${PRED_DIR}/v3_uncon_greedy_k5_test.csv.gz" \
    --output-json "${OUT_DIR}/abl_unconstrained_greedy_k5_test.json"
fi

if [ ! -f "${OUT_DIR}/abl_parallel_knapsack_greedy_k5_test.json" ]; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval.py \
    --checkpoint "${CKPT}" \
    --dataset-name InstaDeepAI/ms_ninespecies_benchmark \
    --split test \
    --scheduler cosine \
    --num-steps 5 \
    --guidance-scale 1.0 \
    --top-k-lengths 1 \
    --num-samples-per-length 1 \
    --no-hybrid-beam \
    --decoding-temperature 0.0 \
    --eta 0.0 \
    --no-trypsin-prior \
    --reranker none \
    --use-knapsack-filter \
    --use-exact-dp-knapsack \
    --no-use-sequential-knapsack \
    --no-use-post-mass-snap \
    --enforce-ptm-grammar \
    --knapsack-tol-da 0.10 \
    --batch-size 512 \
    --save-predictions "${PRED_DIR}/v3_par_knap_nosnap_k5_test.csv.gz" \
    --output-json "${OUT_DIR}/abl_parallel_knapsack_greedy_k5_test.json"
fi

if [ ! -f "${OUT_DIR}/abl_parallel_knapsack_snap_greedy_k5_test.json" ]; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval.py \
    --checkpoint "${CKPT}" \
    --dataset-name InstaDeepAI/ms_ninespecies_benchmark \
    --split test \
    --scheduler cosine \
    --num-steps 5 \
    --guidance-scale 1.0 \
    --top-k-lengths 1 \
    --num-samples-per-length 1 \
    --no-hybrid-beam \
    --decoding-temperature 0.0 \
    --eta 0.0 \
    --no-trypsin-prior \
    --reranker none \
    --use-knapsack-filter \
    --use-exact-dp-knapsack \
    --no-use-sequential-knapsack \
    --use-post-mass-snap \
    --enforce-ptm-grammar \
    --knapsack-tol-da 0.10 \
    --batch-size 512 \
    --save-predictions "${PRED_DIR}/v3_par_knap_snap_k5_test.csv.gz" \
    --output-json "${OUT_DIR}/abl_parallel_knapsack_snap_greedy_k5_test.json"
fi

if [ ! -f "${OUT_DIR}/abl_seq_knapsack_nosnap_greedy_k5_test.json" ]; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval.py \
    --checkpoint "${CKPT}" \
    --dataset-name InstaDeepAI/ms_ninespecies_benchmark \
    --split test \
    --scheduler cosine \
    --num-steps 5 \
    --guidance-scale 1.0 \
    --top-k-lengths 1 \
    --num-samples-per-length 1 \
    --no-hybrid-beam \
    --decoding-temperature 0.0 \
    --eta 0.0 \
    --no-trypsin-prior \
    --reranker none \
    --use-knapsack-filter \
    --use-exact-dp-knapsack \
    --use-sequential-knapsack \
    --no-use-post-mass-snap \
    --enforce-ptm-grammar \
    --knapsack-tol-da 0.10 \
    --batch-size 512 \
    --save-predictions "${PRED_DIR}/v3_seq_knap_nosnap_k5_test.csv.gz" \
    --output-json "${OUT_DIR}/abl_seq_knapsack_nosnap_greedy_k5_test.json"
fi

if [ ! -f "${OUT_DIR}/abl_seq_knapsack_greedy_k5_test.json" ]; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval.py \
    --checkpoint "${CKPT}" \
    --dataset-name InstaDeepAI/ms_ninespecies_benchmark \
    --split test \
    --scheduler cosine \
    --num-steps 5 \
    --guidance-scale 1.0 \
    --top-k-lengths 1 \
    --num-samples-per-length 1 \
    --no-hybrid-beam \
    --decoding-temperature 0.0 \
    --eta 0.0 \
    --no-trypsin-prior \
    --reranker none \
    --use-knapsack-filter \
    --use-exact-dp-knapsack \
    --use-sequential-knapsack \
    --use-post-mass-snap \
    --enforce-ptm-grammar \
    --knapsack-tol-da 0.10 \
    --batch-size 512 \
    --save-predictions "${PRED_DIR}/v3_seq_knap_k5_test.csv.gz" \
    --output-json "${OUT_DIR}/abl_seq_knapsack_greedy_k5_test.json"
fi

for KSTEP in 1 2 10 20; do
  if [ ! -f "${OUT_DIR}/abl_greedy_k${KSTEP}_test.json" ]; then
    HF_DATASETS_OFFLINE=1 $PY scripts/eval.py \
      --checkpoint "${CKPT}" \
      --dataset-name InstaDeepAI/ms_ninespecies_benchmark \
      --split test \
      --scheduler cosine \
      --num-steps "${KSTEP}" \
      --guidance-scale 1.0 \
      --top-k-lengths 1 \
      --num-samples-per-length 1 \
      --no-hybrid-beam \
      --decoding-temperature 0.0 \
      --eta 0.0 \
      --no-trypsin-prior \
      --reranker none \
      --use-knapsack-filter \
      --use-exact-dp-knapsack \
      --use-sequential-knapsack \
      --use-post-mass-snap \
      --enforce-ptm-grammar \
      --knapsack-tol-da 0.10 \
      --batch-size 512 \
      --output-json "${OUT_DIR}/abl_greedy_k${KSTEP}_test.json"
  fi
done

echo "=================================================================="
echo "[Stage B.4] Live-Timed Reranker Architecture Ablations, Isomer Forensics & Multi-Model FDR Transfer"
echo "=================================================================="
if [ -f "${SHM_DIR}/v3_k5_c16_cands.pt" ]; then
  $PY scripts/analyze_v3_reranker_and_fdr.py \
    --records "${SHM_DIR}/v3_k5_c16_cands.pt" \
    --val-csv "${PRED_DIR}/dflownovo_v3_default_val.csv.gz" \
    --test-csv "${PRED_DIR}/dflownovo_v3_default_test.csv.gz" \
    --default-eval-json "${OUT_DIR}/dflownovo_v3_default_k5_c16_test.json" \
    --heur-eval-json "${OUT_DIR}/abl_rerank_heuristic_live_k5_c16_test.json" \
    --lin16-eval-json "${OUT_DIR}/abl_rerank_lin16_live_k5_c16_test.json" \
    --mlp16-eval-json "${OUT_DIR}/abl_rerank_mlp16_live_k5_c16_test.json" \
    --greedy-eval-json "${OUT_DIR}/abl_seq_knapsack_greedy_k5_test.json" \
    --pred-dir "${PRED_DIR}" \
    --out-rerank-json "${OUT_DIR}/abl_reranker_architecture_k5_c16_test.json" \
    --out-fdr-json "${OUT_DIR}/fdr_calibration_and_forensics.json"
  rm -f "${SHM_DIR}/v3_k5_c16_cands.pt"
fi

echo "=================================================================="
echo "[Stage C] Cross-Kingdom 9-Species Multi-Model Benchmark (MSV000090982, 1<=L<=50)"
echo "=================================================================="
bash scripts/run_icml2027_v3_all9_species.sh

echo "=================================================================="
echo "[Stage D] Appendix C Candidate Beam, Step Count, Flow Dynamics & Peak Sweeps"
echo "=================================================================="
for spec in "6 3 2" "8 4 2" "12 4 3" "25 5 5"; do
  set -- $spec
  CW=$1; KL=$2; SL=$3
  if [ ! -f "${OUT_DIR}/abl_beam_c${CW}_k5_test.json" ]; then
    HF_DATASETS_OFFLINE=1 $PY scripts/eval_beam_rerank.py \
      --checkpoint "${CKPT}" \
      --split test \
      --scheduler cosine \
      --num-steps 5 \
      --guidance-scale 1.0 \
      --knapsack-tol-da 0.10 \
      --eta 0.15 \
      --top-k-lengths "${KL}" \
      --num-samples-per-length "${SL}" \
      --hybrid-beam \
      --no-trypsin-prior \
      --batch-size 512 \
      --trained-reranker "${RERANK}" \
      --bootstrap-samples 200 \
      --output-json "${OUT_DIR}/abl_beam_c${CW}_k5_test.json"
  fi
done

for KSTEP in 1 2 10 20; do
  if [ ! -f "${OUT_DIR}/abl_steps_k${KSTEP}_c16_test.json" ]; then
    HF_DATASETS_OFFLINE=1 $PY scripts/eval_beam_rerank.py \
      --checkpoint "${CKPT}" \
      --split test \
      --scheduler cosine \
      --num-steps "${KSTEP}" \
      --guidance-scale 1.0 \
      --knapsack-tol-da 0.10 \
      --eta 0.15 \
      --top-k-lengths 4 \
      --num-samples-per-length 4 \
      --hybrid-beam \
      --no-trypsin-prior \
      --batch-size 512 \
      --trained-reranker "${RERANK}" \
      --bootstrap-samples 200 \
      --output-json "${OUT_DIR}/abl_steps_k${KSTEP}_c16_test.json"
  fi
done

if [ ! -f "${OUT_DIR}/abl_random_unmasking_k5_c16_test.json" ]; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval_beam_rerank.py \
    --checkpoint "${CKPT}" \
    --split test \
    --scheduler cosine \
    --num-steps 5 \
    --decoding-strategy random \
    --guidance-scale 1.0 \
    --knapsack-tol-da 0.10 \
    --eta 0.15 \
    --top-k-lengths 4 \
    --num-samples-per-length 4 \
    --hybrid-beam \
    --no-trypsin-prior \
    --batch-size 512 \
    --trained-reranker "${RERANK}" \
    --bootstrap-samples 200 \
    --output-json "${OUT_DIR}/abl_random_unmasking_k5_c16_test.json"
fi

if [ ! -f "${OUT_DIR}/abl_eta0_k5_c16_test.json" ]; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval_beam_rerank.py \
    --checkpoint "${CKPT}" \
    --split test \
    --scheduler cosine \
    --num-steps 5 \
    --guidance-scale 1.0 \
    --knapsack-tol-da 0.10 \
    --eta 0.0 \
    --top-k-lengths 4 \
    --num-samples-per-length 4 \
    --hybrid-beam \
    --no-trypsin-prior \
    --batch-size 512 \
    --trained-reranker "${RERANK}" \
    --bootstrap-samples 200 \
    --output-json "${OUT_DIR}/abl_eta0_k5_c16_test.json"
fi

if [ ! -f "${OUT_DIR}/abl_linear_sched_k5_c16_test.json" ]; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval_beam_rerank.py \
    --checkpoint "${CKPT}" \
    --split test \
    --scheduler linear \
    --num-steps 5 \
    --guidance-scale 1.0 \
    --knapsack-tol-da 0.10 \
    --eta 0.15 \
    --top-k-lengths 4 \
    --num-samples-per-length 4 \
    --hybrid-beam \
    --no-trypsin-prior \
    --batch-size 512 \
    --trained-reranker "${RERANK}" \
    --bootstrap-samples 200 \
    --output-json "${OUT_DIR}/abl_linear_sched_k5_c16_test.json"
fi

if [ ! -f "${OUT_DIR}/abl_cfg18_k5_c16_test.json" ]; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval_beam_rerank.py \
    --checkpoint "${CKPT}" \
    --split test \
    --scheduler cosine \
    --num-steps 5 \
    --guidance-scale 1.8 \
    --knapsack-tol-da 0.10 \
    --eta 0.15 \
    --top-k-lengths 4 \
    --num-samples-per-length 4 \
    --hybrid-beam \
    --no-trypsin-prior \
    --batch-size 512 \
    --trained-reranker "${RERANK}" \
    --bootstrap-samples 200 \
    --output-json "${OUT_DIR}/abl_cfg18_k5_c16_test.json"
fi

if [ ! -f "${OUT_DIR}/dflownovo_v3_k5_hybrid16_contrastive_test.json" ]; then
  HF_DATASETS_OFFLINE=1 $PY scripts/eval_beam_rerank.py \
    --checkpoint "${CKPT}" \
    --split test \
    --scheduler cosine \
    --num-steps 5 \
    --guidance-scale 1.0 \
    --knapsack-tol-da 0.10 \
    --eta 0.15 \
    --top-k-lengths 4 \
    --num-samples-per-length 4 \
    --hybrid-beam \
    --trypsin-prior \
    --batch-size 512 \
    --trained-reranker "${RERANK_TRYP}" \
    --bootstrap-samples 200 \
    --output-json "${OUT_DIR}/dflownovo_v3_k5_hybrid16_contrastive_test.json"
fi

for PK in 200 800; do
  if [ ! -f "${OUT_DIR}/abl_peaks${PK}_k5_c16_test.json" ]; then
    HF_DATASETS_OFFLINE=1 $PY scripts/eval_beam_rerank.py \
      --checkpoint "${CKPT}" \
      --split test \
      --scheduler cosine \
      --num-steps 5 \
      --top-k-peaks "${PK}" \
      --guidance-scale 1.0 \
      --knapsack-tol-da 0.10 \
      --eta 0.15 \
      --top-k-lengths 4 \
      --num-samples-per-length 4 \
      --hybrid-beam \
      --no-trypsin-prior \
      --batch-size 512 \
      --trained-reranker "${RERANK}" \
      --bootstrap-samples 200 \
      --output-json "${OUT_DIR}/abl_peaks${PK}_k5_c16_test.json"
  fi
done

echo "ALL ICML 2027 V3 ROUND-2 BENCHMARK, ABLATION, FDR & 9-SPECIES RUNS COMPLETED!"
