#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

PY=".venv/bin/python"
PRIMENOVO_PY="/dev/shm/primenovo_venv/bin/python"
CKPT="models/dfm_massive_kb_v3_final_ema.ckpt"
RERANK="models/listnet_reranker.pt"
OUT_DIR="artifacts/icml2027/v3/species"
TMP_IPC="/dev/shm/temp_species_cache"
NSAMP=5000

mkdir -p "${OUT_DIR}" "${TMP_IPC}"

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

for SP in "${SPECIES_LIST[@]}"; do
  echo "=================================================================="
  echo "[Species=${SP}] Deterministic Uniform-Stride Multi-Model Evaluation (N=min(N_s, ${NSAMP}), 1<=L<=50)"
  echo "=================================================================="

  if [ ! -f "${OUT_DIR}/dflownovo_v3_${SP}.json" ]; then
    $PY scripts/eval_beam_rerank.py \
      --checkpoint "${CKPT}" \
      --species "${SP}" \
      --scheduler cosine \
      --num-steps 5 \
      --guidance-scale 1.0 \
      --knapsack-tol-da 0.10 \
      --eta 0.15 \
      --top-k-lengths 4 \
      --num-samples-per-length 4 \
      --hybrid-beam \
      --no-trypsin-prior \
      --num-samples "${NSAMP}" \
      --uniform-stride \
      --batch-size 512 \
      --trained-reranker "${RERANK}" \
      --bootstrap-samples 200 \
      --output-json "${OUT_DIR}/dflownovo_v3_${SP}.json"
  fi

  if [ -x "${PRIMENOVO_PY}" ] && [ ! -f "${OUT_DIR}/primenovo_pmc_${SP}.json" ]; then
    $PRIMENOVO_PY scripts/eval_primenovo.py \
      --species "${SP}" \
      --num-samples "${NSAMP}" \
      --uniform-stride \
      --batch-size 512 \
      --n-beams 40 \
      --mass-tol-da 0.10 \
      --bootstrap-samples 200 \
      --out-ctc-json "${OUT_DIR}/primenovo_ctc_${SP}.json" \
      --out-pmc-json "${OUT_DIR}/primenovo_pmc_${SP}.json" \
      --save-ctc-csv "" \
      --save-pmc-csv ""
  fi

  if [ ! -f "${OUT_DIR}/instanovoplus_standalone_ninespecies_${SP}.json" ]; then
    $PY scripts/eval_instanovo_suite.py \
      --species "${SP}" \
      --num-samples "${NSAMP}" \
      --uniform-stride \
      --batch-size 512 \
      --beam-size 5 \
      --ar-max-length 50 \
      --diff-max-length 40 \
      --skip-refinement \
      --bootstrap-samples 200 \
      --out-dir "${OUT_DIR}" \
      --csv-dir ""
  fi

  if [ ! -f "${OUT_DIR}/casanovo_v52_${SP}.json" ]; then
    $PY scripts/eval_casanovo_v52.py \
      --species "${SP}" \
      --num-samples "${NSAMP}" \
      --uniform-stride \
      --batch-size 512 \
      --n-beams 5 \
      --max-length 100 \
      --bootstrap-samples 200 \
      --out-json "${OUT_DIR}/casanovo_v52_${SP}.json"
  fi

  rm -rf "${TMP_IPC:?}"/*
done

echo "All 9 species multi-model evaluations completed!"
