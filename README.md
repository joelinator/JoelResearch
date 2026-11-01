# DFlowNovo: Discrete Flow Matching with Dynamic Knapsack Guidance for De Novo Peptide Sequencing

DFlowNovo models *de novo* peptide sequencing from tandem mass spectrometry (MS/MS) spectra using absorbing Continuous-Time Markov Chain (CTMC) Discrete Flow Matching with drift-compensated dynamic programming mass reachability (`KnapsackDP`).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

## Training & Evaluation

```bash
python scripts/train.py --dataset ninespecies
python scripts/eval.py --checkpoint models/dfm_massive_kb_v3_final_ema.ckpt --split test
```
