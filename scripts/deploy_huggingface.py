#!/usr/bin/env python3
"""Synchronize DFlowNovo model checkpoints, model card, and Gradio demo Space on Hugging Face."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

from dotenv import load_dotenv
from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

env_path = PROJECT_ROOT / ".env"
if env_path.exists():
    load_dotenv(env_path)

HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise RuntimeError("HF_TOKEN not found in environment or .env file.")

api = HfApi(token=HF_TOKEN)

MODEL_REPO_ID = os.getenv("HF_MODEL_REPO_ID", "joelinator/dflow-novo-model")
SPACE_REPO_ID = os.getenv("HF_SPACE_REPO_ID", "joelinator/dflow-novo")

RELEASE_CHECKPOINTS = [
    ("dfm_massive_kb_v3_final_ema.ckpt", "feat(model): sync MassIVE-KB v3 EMA flow backbone"),
    ("spectral_verifier.pt", "feat(model): add candidate-symmetric SpectralPeptideVerifier + LOO Gibbs weights"),
    ("reranker_flow_pmc.pt", "feat(model): add 49-feature Flow-PMC contrastive reranker"),
    ("reranker_flow_pmc_39feat.pt", "feat(model): add 39-feature Flow-PMC backbone-only reranker"),
    ("reranker_flow_pmc_with_trypsin.pt", "feat(model): add tryptic-prior Flow-PMC reranker"),
    ("reranker_flow_pmc_linear16.pt", "feat(model): add 16-feature linear ListNet reranker"),
    ("reranker_flow_pmc_mlp16.pt", "feat(model): add 16-feature MLP ListNet reranker"),
    ("listnet_reranker.pt", "chore(model): sync trajectory ListNet reranker"),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")


def check_auth() -> str:
    log("Checking Hugging Face authentication...")
    user = api.whoami()
    username = user.get("name", "unknown")
    print(f"  Authenticated as @{username}")
    return username


def update_model_repo() -> None:
    log(f"Synchronizing model repository: {MODEL_REPO_ID}")
    api.create_repo(repo_id=MODEL_REPO_ID, repo_type="model", exist_ok=True)
    existing_files = set(api.list_repo_files(repo_id=MODEL_REPO_ID, repo_type="model"))

    # Remove any legacy VM env file if present on Hub
    if "config/gcp_vm.env" in existing_files:
        api.delete_file(
            path_in_repo="config/gcp_vm.env",
            repo_id=MODEL_REPO_ID,
            repo_type="model",
            commit_message="chore: remove unused vm config stub",
        )

    # Sync src/ modules and paper.pdf
    api.upload_folder(
        folder_path=str(PROJECT_ROOT / "src"),
        path_in_repo="src",
        repo_id=MODEL_REPO_ID,
        repo_type="model",
        commit_message="sync src modules for Flow-PMC and SpectralPeptideVerifier",
        ignore_patterns=["*.pyc", "__pycache__/*", "*.pth", "*.so"],
    )

    if (PROJECT_ROOT / "paper.pdf").exists():
        api.upload_file(
            path_or_fileobj=str(PROJECT_ROOT / "paper.pdf"),
            path_in_repo="paper.pdf",
            repo_id=MODEL_REPO_ID,
            repo_type="model",
            commit_message="docs: update DFlowNovo preprint PDF",
        )

    # Upload production checkpoints
    for fname, msg in RELEASE_CHECKPOINTS:
        local_p = PROJECT_ROOT / "models" / fname
        if not local_p.exists():
            continue
        size_mb = local_p.stat().st_size / (1024 * 1024)
        print(f"  Uploading {fname} ({size_mb:.2f} MB)...")
        api.upload_file(
            path_or_fileobj=str(local_p),
            path_in_repo=fname,
            repo_id=MODEL_REPO_ID,
            repo_type="model",
            commit_message=msg,
        )

    model_card = f"""---
language:
- en
license: mit
tags:
- proteomics
- mass-spectrometry
- de-novo-peptide-sequencing
- discrete-flow-matching
- ctmc
- dynamic-programming
- pytorch
datasets:
- InstaDeepAI/ms_ninespecies_benchmark
metrics:
- peptide_accuracy
- amino_acid_f1
pipeline_tag: other
---

# DFlowNovo: Few-Step Discrete Flow Matching with Mass Guidance for De Novo Peptide Sequencing

[![Live Demo](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Space-Live%20Demo-FFD21E?labelColor=1e293b)](https://huggingface.co/spaces/{SPACE_REPO_ID})
[![GitHub](https://img.shields.io/badge/GitHub-JoelResearch-181717?logo=github)](https://github.com/joelinator/JoelResearch)
[![Preprint](https://img.shields.io/badge/Preprint-PDF-b31b1b.svg)](https://huggingface.co/{MODEL_REPO_ID}/blob/main/paper.pdf)

**DFlowNovo** (`75.6M` total active neural parameters) combines a `59.50M` Continuous-Time Markov Chain (CTMC) discrete flow matching backbone trained from scratch on `28.5M` human MassIVE-KB MS/MS spectra (`MSV000081142`) with single-trajectory **`Flow-PMC`** (5-step flow unmasking + sequential within-step `KnapsackDP` + CUDA Top-$4$ Viterbi Knapsack Precursor Mass Control), a candidate-symmetric **`14.36M` forward–inverse spectral verifier**, a `1.78M` Set Transformer + GBDT contrastive reranker, and a 1-step Leave-One-Out ($t \\to 1$) isomer Gibbs update.

Across all `111,029` held-out *S. cerevisiae* test spectra of the Nine-Species benchmark (`1x NVIDIA H100 80GB`, zero Nine-Species exposure), 5-step DFlowNovo reaches **`68.08%` exact peptide accuracy (`I=L`)**, **`69.67%` 0.1 Da mass match**, **`82.04%` bidirectional AA F1** (highest across all evaluated models), and **`99.93%` precursor mass compliance** at **`185.2 spectra/s`**.

## Released Weights (`weights_only=True`)

| File | Params | Description |
| :--- | :---: | :--- |
| `dfm_massive_kb_v3_final_ema.ckpt` | `59.50M` | Canonical MassIVE-KB v3 EMA generative flow backbone (`1 <= L <= 50`, `P <= 400` peaks) |
| `spectral_verifier.pt` | `14.36M` | Candidate-symmetric forward–inverse `SpectralPeptideVerifier` + 5-scalar LOO Gibbs calibration |
| `reranker_flow_pmc.pt` | `1.78M` + `1,220` trees | Default protease-agnostic 49-feature contrastive reranker |
| `reranker_flow_pmc_39feat.pt` | `0.68M` + `1,220` trees | Lightweight 39-feature backbone-only `Flow-PMC` reranker (no verifier, `66.89%` at `230.8 spec/s`) |
| `reranker_flow_pmc_with_trypsin.pt` | `1.78M` + `1,220` trees | Optional tryptic-prior 49-feature contrastive reranker |

## Python Quickstart

```python
import torch
from huggingface_hub import hf_hub_download
from model.spectral_verifier import SpectralPeptideVerifier
from inference.reranker import CandidateReranker
from train.factory import build_models
from train.io import load_checkpoint, load_models_from_checkpoint

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ckpt_path = hf_hub_download("{MODEL_REPO_ID}", "dfm_massive_kb_v3_final_ema.ckpt")
verif_path = hf_hub_download("{MODEL_REPO_ID}", "spectral_verifier.pt")
rerank_path = hf_hub_download("{MODEL_REPO_ID}", "reranker_flow_pmc.pt")

ckpt = load_checkpoint(ckpt_path, map_location=device)
vocab = ckpt["vocabulary"]
encoder, len_pred, decoder, guidance = build_models(vocab, device, model_cfg=ckpt.get("model_cfg"))
load_models_from_checkpoint(ckpt, encoder, len_pred, decoder, guidance, use_ema=True)

verifier = SpectralPeptideVerifier.from_checkpoint_dict(
    torch.load(verif_path, map_location=device, weights_only=True), device=device
)
reranker = CandidateReranker.load(rerank_path, device=device)
```

## Citation

```bibtex
@article{{asa2026dflownovo,
  title   = {{DFlowNovo: Few-Step Discrete Flow Matching with Mass Guidance for De Novo Peptide Sequencing}},
  author  = {{Asa, Jo{{\\"e}}l G{{\\'e}}d{{\\'e}}on}},
  year    = {{2026}},
  note    = {{Preprint}},
  url     = {{https://github.com/joelinator/JoelResearch}}
}}
```
"""
    api.upload_file(
        path_or_fileobj=model_card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=MODEL_REPO_ID,
        repo_type="model",
        commit_message="docs: update model card for DFlowNovo v0.5.0 Flow-PMC + Verifier release",
    )
    print("  Model repository synchronized.")


def deploy_gradio_space() -> str:
    log(f"Deploying Gradio web application to Space: {SPACE_REPO_ID}")
    api.create_repo(
        repo_id=SPACE_REPO_ID,
        repo_type="space",
        space_sdk="gradio",
        space_hardware="cpu-basic",
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(prefix="dflow_hf_space_") as stage_dir:
        stage = Path(stage_dir)
        for fname in ("app.py", "requirements.txt", "README.md", "sample_spectra.mgz", "sample_spectra.mgf", "vocabulary.json"):
            src_f = PROJECT_ROOT / "deployment" / "huggingface" / fname
            if src_f.exists():
                shutil.copy2(src_f, stage / fname)
        shutil.copytree(PROJECT_ROOT / "config", stage / "config", dirs_exist_ok=True)
        shutil.copytree(
            PROJECT_ROOT / "src",
            stage / "src",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("*.pyc", "__pycache__", "*.pth", "*.so"),
        )

        api.upload_folder(
            folder_path=str(stage),
            repo_id=SPACE_REPO_ID,
            repo_type="space",
            commit_message="feat(space): upgrade Gradio app to DFlowNovo v3 Flow-PMC + SpectralPeptideVerifier",
        )

    space_url = f"https://huggingface.co/spaces/{SPACE_REPO_ID}"
    print(f"  Space uploaded: {space_url}")
    return space_url


def main() -> None:
    check_auth()
    update_model_repo()
    deploy_gradio_space()


if __name__ == "__main__":
    main()
