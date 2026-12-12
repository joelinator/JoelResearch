#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

PY=".venv/bin/python"
CKPT="models/dfm_massive_kb_v3_final_ema.ckpt"
VERIF="models/spectral_verifier.pt"
RERANK="models/reranker_flow_pmc.pt"
RERANK_39="models/reranker_flow_pmc_39feat.pt"
RERANK_TRYP="models/reranker_flow_pmc_with_trypsin.pt"
RERANK_LIN="models/reranker_flow_pmc_linear16.pt"
RERANK_MLP="models/reranker_flow_pmc_mlp16.pt"
OUT_DIR="artifacts/icml2027/v3"
PRED_DIR="artifacts/icml2027/v3/predictions"
SP_DIR="artifacts/icml2027/v3/species"
SHM_DIR="/dev/shm/icml2027_flow_pmc_preds"

mkdir -p "${OUT_DIR}" "${PRED_DIR}" "${SP_DIR}" "${SHM_DIR}"

echo "=================================================================="
echo "[1/7] Default DFlowNovo (K=5, 4x4=16 Flow-PMC + Verifier + LOO Gibbs) on Nine-Species Test & Val"
echo "=================================================================="
$PY scripts/eval_flow_pmc.py \
  --checkpoint "${CKPT}" \
  --verifier "${VERIF}" \
  --trained-reranker "${RERANK}" \
  --split test \
  --scheduler cosine \
  --num-steps 5 \
  --max-anchor-frac 0.72 \
  --guidance-scale 1.0 \
  --knapsack-tol-da 0.10 \
  --top-k-lengths 4 \
  --num-samples-per-length 4 \
  --collapse-isomers \
  --no-trypsin-prior \
  --use-verifier \
  --use-loo-gibbs \
  --batch-size 512 \
  --bootstrap-samples 1000 \
  --dump-records "${SHM_DIR}/flow_pmc_k5_c16_cands_test.pt" \
  --save-predictions "${PRED_DIR}/dflownovo_v3_default_test.csv.gz" \
  --output-json "${OUT_DIR}/dflownovo_v3_default_k5_c16_test.json"

$PY scripts/eval_flow_pmc.py \
  --checkpoint "${CKPT}" \
  --verifier "${VERIF}" \
  --trained-reranker "${RERANK}" \
  --split validation \
  --scheduler cosine \
  --num-steps 5 \
  --max-anchor-frac 0.72 \
  --guidance-scale 1.0 \
  --knapsack-tol-da 0.10 \
  --top-k-lengths 4 \
  --num-samples-per-length 4 \
  --collapse-isomers \
  --no-trypsin-prior \
  --use-verifier \
  --use-loo-gibbs \
  --batch-size 512 \
  --bootstrap-samples 400 \
  --save-predictions "${PRED_DIR}/dflownovo_v3_default_val.csv.gz" \
  --output-json "${OUT_DIR}/dflownovo_v3_default_k5_c16_val.json"

echo "=================================================================="
echo "[2/7] Component & Lightweight Reranker Live-Timed Runs (Heuristic, Lin16, MLP16, Option A 39-Feat)"
echo "=================================================================="
$PY scripts/eval_flow_pmc.py \
  --checkpoint "${CKPT}" \
  --verifier none \
  --trained-reranker none \
  --split test \
  --num-steps 5 \
  --max-anchor-frac 0.72 \
  --top-k-lengths 4 \
  --num-samples-per-length 4 \
  --no-use-verifier \
  --no-use-loo-gibbs \
  --no-compute-contrastive-features \
  --batch-size 512 \
  --bootstrap-samples 0 \
  --output-json "${OUT_DIR}/abl_rerank_heuristic_live_k5_c16_test.json"

$PY scripts/eval_flow_pmc.py \
  --checkpoint "${CKPT}" \
  --verifier none \
  --trained-reranker "${RERANK_LIN}" \
  --split test \
  --num-steps 5 \
  --max-anchor-frac 0.72 \
  --top-k-lengths 4 \
  --num-samples-per-length 4 \
  --no-use-verifier \
  --no-use-loo-gibbs \
  --no-compute-contrastive-features \
  --batch-size 512 \
  --bootstrap-samples 0 \
  --output-json "${OUT_DIR}/abl_rerank_lin16_live_k5_c16_test.json"

$PY scripts/eval_flow_pmc.py \
  --checkpoint "${CKPT}" \
  --verifier none \
  --trained-reranker "${RERANK_MLP}" \
  --split test \
  --num-steps 5 \
  --max-anchor-frac 0.72 \
  --top-k-lengths 4 \
  --num-samples-per-length 4 \
  --no-use-verifier \
  --no-use-loo-gibbs \
  --no-compute-contrastive-features \
  --batch-size 512 \
  --bootstrap-samples 0 \
  --output-json "${OUT_DIR}/abl_rerank_mlp16_live_k5_c16_test.json"

$PY scripts/eval_flow_pmc.py \
  --checkpoint "${CKPT}" \
  --verifier none \
  --trained-reranker "${RERANK_39}" \
  --split test \
  --num-steps 5 \
  --max-anchor-frac 0.72 \
  --top-k-lengths 4 \
  --num-samples-per-length 4 \
  --no-use-verifier \
  --no-use-loo-gibbs \
  --batch-size 512 \
  --bootstrap-samples 400 \
  --save-predictions "${SHM_DIR}/flow_pmc_optA_39feat_test.csv.gz" \
  --output-json "${OUT_DIR}/abl_flow_pmc_39feat_k5_c16_test.json"

echo "=================================================================="
echo "[3/7] Integration Step Sweep K in {1, 2, 10, 20} (C=16)"
echo "=================================================================="
for K_VAL in 1 2 10 20; do
  $PY scripts/eval_flow_pmc.py \
    --checkpoint "${CKPT}" \
    --verifier "${VERIF}" \
    --trained-reranker "${RERANK}" \
    --split test \
    --num-steps "${K_VAL}" \
    --max-anchor-frac 0.72 \
    --top-k-lengths 4 \
    --num-samples-per-length 4 \
    --batch-size 512 \
    --bootstrap-samples 400 \
    --output-json "${OUT_DIR}/abl_steps_k${K_VAL}_c16_test.json"
done

echo "=================================================================="
echo "[4/7] Candidate Pool Width Scaling C in {3x2=6, 4x2=8, 4x3=12, 5x4=20} (K=5)"
echo "=================================================================="
$PY scripts/eval_flow_pmc.py \
  --checkpoint "${CKPT}" --verifier "${VERIF}" --trained-reranker "${RERANK}" \
  --split test --num-steps 5 --top-k-lengths 3 --num-samples-per-length 2 \
  --batch-size 512 --bootstrap-samples 400 \
  --output-json "${OUT_DIR}/abl_beam_c6_k5_test.json"

$PY scripts/eval_flow_pmc.py \
  --checkpoint "${CKPT}" --verifier "${VERIF}" --trained-reranker "${RERANK}" \
  --split test --num-steps 5 --top-k-lengths 4 --num-samples-per-length 2 \
  --batch-size 512 --bootstrap-samples 400 \
  --output-json "${OUT_DIR}/abl_beam_c8_k5_test.json"

$PY scripts/eval_flow_pmc.py \
  --checkpoint "${CKPT}" --verifier "${VERIF}" --trained-reranker "${RERANK}" \
  --split test --num-steps 5 --top-k-lengths 4 --num-samples-per-length 3 \
  --batch-size 512 --bootstrap-samples 400 \
  --output-json "${OUT_DIR}/abl_beam_c12_k5_test.json"

$PY scripts/eval_flow_pmc.py \
  --checkpoint "${CKPT}" --verifier "${VERIF}" --trained-reranker "${RERANK}" \
  --split test --num-steps 5 --top-k-lengths 5 --num-samples-per-length 4 \
  --batch-size 512 --bootstrap-samples 400 \
  --output-json "${OUT_DIR}/abl_beam_c25_k5_test.json"

echo "=================================================================="
echo "[5/7] Dynamics, Anchor Cap, Isomer Dedup, Enzymatic Prior & Peak Budget (P=200, 800)"
echo "=================================================================="
$PY scripts/eval_flow_pmc.py \
  --checkpoint "${CKPT}" --verifier "${VERIF}" --trained-reranker "${RERANK}" \
  --split test --num-steps 5 --decoding-strategy random \
  --batch-size 512 --bootstrap-samples 400 \
  --output-json "${OUT_DIR}/abl_random_unmasking_k5_c16_test.json"

$PY scripts/eval_flow_pmc.py \
  --checkpoint "${CKPT}" --verifier "${VERIF}" --trained-reranker "${RERANK}" \
  --split test --num-steps 5 --max-anchor-frac 1.0 \
  --batch-size 512 --bootstrap-samples 400 \
  --output-json "${OUT_DIR}/abl_eta0_k5_c16_test.json"

$PY scripts/eval_flow_pmc.py \
  --checkpoint "${CKPT}" --verifier "${VERIF}" --trained-reranker "${RERANK}" \
  --split test --num-steps 5 --no-collapse-isomers \
  --batch-size 512 --bootstrap-samples 400 \
  --output-json "${OUT_DIR}/abl_no_isomer_dedup_k5_c16_test.json"

$PY scripts/eval_flow_pmc.py \
  --checkpoint "${CKPT}" --verifier "${VERIF}" --trained-reranker "${RERANK}" \
  --split test --num-steps 5 --scheduler linear \
  --batch-size 512 --bootstrap-samples 400 \
  --output-json "${OUT_DIR}/abl_linear_sched_k5_c16_test.json"

$PY scripts/eval_flow_pmc.py \
  --checkpoint "${CKPT}" --verifier "${VERIF}" --trained-reranker "${RERANK}" \
  --split test --num-steps 5 --guidance-scale 1.8 \
  --batch-size 512 --bootstrap-samples 400 \
  --output-json "${OUT_DIR}/abl_cfg18_k5_c16_test.json"

$PY scripts/eval_flow_pmc.py \
  --checkpoint "${CKPT}" --verifier "${VERIF}" --trained-reranker "${RERANK_TRYP}" \
  --split test --num-steps 5 --trypsin-prior \
  --batch-size 512 --bootstrap-samples 400 \
  --output-json "${OUT_DIR}/dflownovo_v3_k5_hybrid16_contrastive_test.json"

$PY scripts/eval_flow_pmc.py \
  --checkpoint "${CKPT}" --verifier "${VERIF}" --trained-reranker "${RERANK}" \
  --split test --num-steps 5 --top-k-peaks 200 \
  --batch-size 512 --bootstrap-samples 400 \
  --output-json "${OUT_DIR}/abl_peaks200_k5_c16_test.json"

$PY scripts/eval_flow_pmc.py \
  --checkpoint "${CKPT}" --verifier "${VERIF}" --trained-reranker "${RERANK}" \
  --split test --num-steps 5 --top-k-peaks 800 \
  --batch-size 512 --bootstrap-samples 400 \
  --output-json "${OUT_DIR}/abl_peaks800_k5_c16_test.json"

echo "=================================================================="
echo "[6/7] Cross-Kingdom 9-Species Generalization (MSV000090982, Uniform-Stride N=5,000/species)"
echo "=================================================================="
SPECIES_LIST=(
  "h_sapiens"
  "mus_musculus"
  "candidatus_endoloripes"
  "vigna_mungo"
  "solanum_lycopersicum"
  "apis_mellifera"
  "methanosarcina_mazei"
  "saccharomyces_cerevisiae"
  "bacillus_subtilis"
)
TMP_IPC="/dev/shm/temp_species_cache"
mkdir -p "${TMP_IPC}"
for SP in "${SPECIES_LIST[@]}"; do
  HF_DATASETS_CACHE="${TMP_IPC}/hf_arrow_cache" $PY scripts/eval_flow_pmc.py \
    --checkpoint "${CKPT}" \
    --verifier "${VERIF}" \
    --trained-reranker "${RERANK}" \
    --species "${SP}" \
    --num-samples 5000 \
    --uniform-stride \
    --batch-size 512 \
    --bootstrap-samples 200 \
    --output-json "${SP_DIR}/dflownovo_v3_${SP}.json"
  rm -rf "${TMP_IPC:?}"/*
done

echo "=================================================================="
echo "[7/7] Reranker/Verifier Sub-Head Analysis, Prospective FDR Transfer, Figures & Paired McNemar Tests"
echo "=================================================================="
$PY scripts/analyze_flow_pmc_reranker_and_fdr.py \
  --records "${SHM_DIR}/flow_pmc_k5_c16_cands_test.pt" \
  --val-csv "${PRED_DIR}/dflownovo_v3_default_val.csv.gz" \
  --test-csv "${PRED_DIR}/dflownovo_v3_default_test.csv.gz" \
  --default-eval-json "${OUT_DIR}/dflownovo_v3_default_k5_c16_test.json" \
  --opt-a-eval-json "${OUT_DIR}/abl_flow_pmc_39feat_k5_c16_test.json" \
  --heur-eval-json "${OUT_DIR}/abl_rerank_heuristic_live_k5_c16_test.json" \
  --lin16-eval-json "${OUT_DIR}/abl_rerank_lin16_live_k5_c16_test.json" \
  --mlp16-eval-json "${OUT_DIR}/abl_rerank_mlp16_live_k5_c16_test.json" \
  --pred-dir "${PRED_DIR}" \
  --out-rerank-json "${OUT_DIR}/abl_reranker_architecture_k5_c16_test.json" \
  --out-fdr-json "${OUT_DIR}/fdr_calibration_and_forensics.json"

$PY scripts/update_v3_figures_and_stats.py

rm -f "${SHM_DIR}/flow_pmc_k5_c16_cands_test.pt"
echo "ALL ICML 2027 FLOW-PMC + VERIFIER + LOO GIBBS BENCHMARKS & ABLATIONS COMPLETED!"
