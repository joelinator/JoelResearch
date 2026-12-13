#!/usr/bin/env python3
"""Official InstaNovo v1.2, Standalone InstaNovo+, and InstaNovo v1.2 + InstaNovo+ Iterative Refinement benchmark."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from config.defaults import DEFAULTS
from data.constants import M_H
from data.data import build_vocabulary, canonicalize_peptide, get_dataset, parse_peptide
from eval.metrics import (
    bootstrap_confidence_interval,
    compute_denovo_metrics,
    count_matching_amino_acids,
    peptide_matches_mass_based,
    precursor_mass_matches,
)

from instanovo.diffusion.data import DiffusionDataProcessor
from instanovo.diffusion.multinomial_diffusion import InstaNovoPlus
from instanovo.inference.beam_search import BeamSearchDecoder
from instanovo.inference.diffusion import DiffusionDecoder
from instanovo.transformer.data import TransformerDataProcessor
from instanovo.transformer.model import InstaNovo


def extract_canonical_target(row: dict, vocab: dict[str, int]) -> tuple[str, int]:
    raw_sequence = row.get("modified_sequence") or row["sequence"]
    tokens = parse_peptide(raw_sequence)
    if any(token not in vocab for token in tokens):
        plain_seq = row.get("sequence", "")
        if row.get("modified_sequence", "").startswith(".") and len(plain_seq) >= 2:
            plain_seq = plain_seq[1:-1]
        tokens = [t for t in list(plain_seq) if t in vocab]
    return "".join(tokens), len(tokens)


class InstaNovoWrappedDataset(Dataset):
    """Wraps get_dataset() rows so precursor_mz is derived identically to DFlowNovo."""

    def __init__(self, hf_ds, processor, vocab: dict[str, int]):
        self.ds = hf_ds
        self.processor = processor
        self.vocab = vocab

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> dict:
        row = dict(self.ds[idx])
        prec_ch = int(row.get("precursor_charge") or row.get("charge") or 1)
        if "precursor_mass" in row and row["precursor_mass"] is not None:
            prec_mass = float(row["precursor_mass"])
            if "precursor_mz" in row and row["precursor_mz"] is not None:
                pmz_chk = float(row["precursor_mz"])
                if abs(prec_mass - pmz_chk) < 1.0 and prec_ch > 1:
                    prec_mass = pmz_chk * prec_ch - prec_ch * M_H
        else:
            prec_mass = float(row["precursor_mz"]) * prec_ch - prec_ch * M_H
        prec_mz = float(row.get("precursor_mz") or ((prec_mass + prec_ch * M_H) / max(prec_ch, 1)))
        prec_ch_enc = min(max(prec_ch, 1), 10)
        prec_mz_enc = prec_mz if prec_ch_enc == prec_ch else ((prec_mass + prec_ch_enc * M_H) / prec_ch_enc)
        row["precursor_mz"] = prec_mz_enc
        row["precursor_charge"] = prec_ch_enc
        res = self.processor.process_row(row)
        res["precursor_mz"] = prec_mz_enc
        res["precursor_charge"] = prec_ch_enc
        res["_prec_mass"] = prec_mass
        tgt_str, tgt_len = extract_canonical_target(row, self.vocab)
        res["_target"] = tgt_str
        res["_target_len"] = tgt_len
        return res


def make_collate(base_collate):
    def _collate(batch):
        prec_masses = [b.pop("_prec_mass") for b in batch]
        targets = [b.pop("_target") for b in batch]
        target_lens = [b.pop("_target_len") for b in batch]
        collated = base_collate(batch)
        collated["_prec_masses"] = prec_masses
        collated["_targets"] = targets
        collated["_target_lens"] = target_lens
        return collated
    return _collate


def save_model_outputs(
    model_label: str,
    params_count: int,
    split: str,
    batch_size: int,
    beam_size: int,
    elapsed_s: float,
    preds: list[str],
    scores: list[float],
    targets: list[str],
    target_lens: list[int],
    prec_masses: list[float],
    out_json: str,
    out_csv: str,
    bootstrap_samples: int = 1000,
):
    n_total = len(targets)
    p_lens = [len(parse_peptide(p)) for p in preds]
    metrics = compute_denovo_metrics(
        predictions=preds,
        targets=targets,
        predicted_lengths=p_lens,
        target_lengths=target_lens,
        scores=scores,
        precursor_masses=prec_masses,
        precursor_tol_da=0.10,
    )
    exact_il_flags = [
        canonicalize_peptide(p).replace("I", "L") == canonicalize_peptide(t).replace("I", "L")
        for p, t in zip(preds, targets)
    ]
    ci_info = None
    aa_f1_se_pct = None
    if bootstrap_samples > 0:
        ci_info = bootstrap_confidence_interval(exact_il_flags, n_boot=bootstrap_samples, seed=42)

    m_arr = np.array(
        [count_matching_amino_acids(parse_peptide(p), parse_peptide(t), 0.1, 0.5, mode="prefix_suffix") for p, t in zip(preds, targets)],
        dtype=np.int32,
    )
    np_arr = np.asarray(p_lens, dtype=np.int32)
    nt_arr = np.asarray(target_lens, dtype=np.int32)
    ex_arr = np.asarray(exact_il_flags, dtype=bool)
    nonex = ~ex_arr
    non_exact_aa_f1_pct = float(2.0 * m_arr[nonex].sum() / max(1.0, np_arr[nonex].sum() + nt_arr[nonex].sum())) * 100.0 if nonex.any() else 100.0

    sc_arr = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-sc_arr, kind="mergesort")
    cov = np.arange(1, n_total + 1, dtype=np.float64) / max(1, n_total)
    res_prec = np.cumsum(m_arr[order], dtype=np.float64) / np.maximum(1.0, np.cumsum(np_arr[order], dtype=np.float64))
    auc_residue = float(np.trapezoid(res_prec, cov) if hasattr(np, "trapezoid") else np.trapz(res_prec, cov))

    if bootstrap_samples > 0:
        rng_b = np.random.default_rng(42)
        bf1 = np.empty(min(500, bootstrap_samples), dtype=np.float64)
        for b in range(len(bf1)):
            bi = rng_b.integers(0, n_total, size=n_total)
            bf1[b] = (2.0 * m_arr[bi].sum() / max(1.0, np_arr[bi].sum() + nt_arr[bi].sum())) * 100.0
        aa_f1_se_pct = float(np.std(bf1, ddof=1))

    throughput = n_total / max(elapsed_s, 1e-6)
    print(
        f"\n[{model_label}] N={n_total:,} | PepAcc(I/L)={metrics.exact_peptide_accuracy_il*100:.2f}% | "
        f"AA_F1={metrics.aa_f1*100:.2f}% | PrecMass<=0.10={metrics.precursor_mass_accuracy*100:.2f}% | "
        f"AUC_pep={metrics.auc_exact_il:.4f} | AUC_aa={auc_residue:.4f} | Speed={throughput:.1f} spec/s"
    )
    m_dict = metrics.to_dict()
    m_dict["auc_residue"] = auc_residue
    m_dict["non_exact_aa_f1_pct"] = round(non_exact_aa_f1_pct, 2)
    if aa_f1_se_pct is not None:
        m_dict["aa_f1_se_pct"] = round(aa_f1_se_pct, 2)

    res = {
        "model": model_label,
        "parameters": params_count,
        "split": split,
        "num_spectra": n_total,
        "beam_size": beam_size,
        "batch_size": batch_size,
        "elapsed_seconds": elapsed_s,
        "throughput_spec_per_s": throughput,
        "metrics": m_dict,
        "bootstrap_95ci_peptide_acc_il": ci_info,
    }
    if out_json:
        op = Path(out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res, indent=2) + "\n")
    if out_csv:
        import pandas as pd
        cp_p = Path(out_csv)
        cp_p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "target": targets,
            "prediction": preds,
            "score": scores,
            "exact_match_il": exact_il_flags,
            "mass_match": [
                peptide_matches_mass_based(p, t, DEFAULTS.eval.aa_mass_tolerance, DEFAULTS.eval.prefix_mass_tolerance)
                for p, t in zip(preds, targets)
            ],
            "precursor_mass_ok": [
                precursor_mass_matches(p, pm, tol_da=0.10) for p, pm in zip(preds, prec_masses)
            ],
            "precursor_mass": prec_masses,
            "target_length": target_lens,
            "pred_length": p_lens,
        }).to_csv(cp_p, index=False)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate InstaNovo v1.2, InstaNovo+, and Iterative Refinement.")
    p.add_argument("--dataset-name", default="InstaDeepAI/ms_ninespecies_benchmark")
    p.add_argument("--split", default="test")
    p.add_argument("--species", default="", help="Optional species partition from data/ninespecies_updated/<species>.ipc")
    p.add_argument("--ipc-path", default="", help="Optional explicit Arrow IPC path.")
    p.add_argument("--uniform-stride", action="store_true", default=False)
    p.add_argument("--skip-refinement", action="store_true", default=False)
    p.add_argument("--csv-ext", default=".csv.gz", help="CSV extension (.csv or .csv.gz).")
    p.add_argument("--cache-dir", default="data/cache")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--ar-max-length", type=int, default=50)
    p.add_argument("--diff-max-length", type=int, default=50, help="40 (native) or 50 (relative-pos override).")
    p.add_argument("--num-samples", type=int, default=-1)
    p.add_argument("--skip-standalone-plus", action="store_true", default=False)
    p.add_argument("--out-dir", default="artifacts/icml2027")
    p.add_argument("--csv-dir", default="/dev/shm/icml2027_preds")
    p.add_argument("--bootstrap-samples", type=int, default=1000)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)
    vocab = build_vocabulary(include_ptms=True)

    if args.species or args.ipc_path:
        from datasets import load_dataset as hf_load_dataset
        from data.data import filter_valid_peptide_lengths
        if args.ipc_path:
            local_ipc = Path(args.ipc_path)
        else:
            sp_name = args.species.lower().strip().replace(" ", "_").replace("-", "_")
            ipc_fn = sp_name if sp_name.endswith(".ipc") else f"{sp_name}.ipc"
            ipc_dir = Path("/dev/shm/temp_species_cache")
            ipc_dir.mkdir(parents=True, exist_ok=True)
            cand1 = ipc_dir / ipc_fn
            cand2 = ipc_dir / "data" / "ninespecies_updated" / ipc_fn
            if cand1.exists():
                local_ipc = cand1
            elif cand2.exists():
                local_ipc = cand2
            else:
                from huggingface_hub import hf_hub_download
                local_ipc = Path(
                    hf_hub_download(
                        repo_id=args.dataset_name,
                        filename=f"data/ninespecies_updated/{ipc_fn}",
                        repo_type="dataset",
                        local_dir=str(ipc_dir),
                    )
                )
        ds = hf_load_dataset("arrow", data_files={"test": str(local_ipc)}, split="test")
        ds = filter_valid_peptide_lengths(ds)
    else:
        ds = get_dataset(repo_id=args.dataset_name, split=args.split, cache_dir=args.cache_dir)
    if args.num_samples > 0 and args.num_samples < len(ds):
        if args.uniform_stride:
            ds = ds.select(np.linspace(0, len(ds) - 1, args.num_samples, dtype=int).tolist())
        else:
            ds = ds.select(range(args.num_samples))
    n_total = len(ds)
    tag = (args.species.lower().strip().replace(".ipc", "") if args.species else args.split)
    ext = args.csv_ext
    print("=" * 95)
    print(f"OFFICIAL INSTANOVO SUITE EVALUATION (split={args.split}, N={n_total:,}, BS={args.batch_size}, B={args.beam_size})")
    print("=" * 95)

    # -------------------------------------------------------------------------
    # STAGE 1: InstaNovo v1.2 (Autoregressive Knapsack Beam Search, max_length=50)
    # -------------------------------------------------------------------------
    ckpt_ar = str(Path.home() / ".cache/instanovo/instanovo-v1.2.0.ckpt")
    model_ar, config_ar = InstaNovo.load(ckpt_ar)
    model_ar = model_ar.to(device).eval()
    params_ar = sum(p.numel() for p in model_ar.parameters())
    proc_ar = TransformerDataProcessor(
        model_ar.residue_set,
        n_peaks=config_ar.get("n_peaks", 200),
        use_spectrum_utils=False,
        annotated=False,
    )
    decoder_ar = BeamSearchDecoder(model=model_ar)

    ar_ds = InstaNovoWrappedDataset(ds, proc_ar, vocab)
    ar_loader = DataLoader(
        ar_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=make_collate(proc_ar.collate_fn),
    )

    # Warmup AR
    with torch.no_grad():
        for b in ar_loader:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                _ = decoder_ar.decode(
                    spectra=b["spectra"][:32].to(device),
                    precursors=b["precursors"][:32].to(device),
                    beam_size=args.beam_size,
                    max_length=args.ar_max_length,
                )
            break
    torch.cuda.synchronize(device)

    ar_raw_token_lists: list[list[str]] = []
    ar_preds: list[str] = []
    ar_log_probs: list[float] = []
    all_targets: list[str] = []
    all_target_lens: list[int] = []
    all_prec_masses: list[float] = []
    ar_seconds = 0.0

    print(f"\n[1/3] Running InstaNovo v1.2 (params={params_ar/1e6:.2f}M, max_length={args.ar_max_length}, B={args.beam_size})...")
    with torch.no_grad():
        for b_idx, batch in enumerate(ar_loader):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                dec_out = decoder_ar.decode(
                    spectra=batch["spectra"].to(device, non_blocking=True),
                    precursors=batch["precursors"].to(device, non_blocking=True),
                    beam_size=args.beam_size,
                    max_length=args.ar_max_length,
                )
            torch.cuda.synchronize(device)
            ar_seconds += time.perf_counter() - t0

            if isinstance(dec_out, dict):
                b_toks_list, b_lps = dec_out["predictions"], dec_out["prediction_log_probability"]
            elif isinstance(dec_out, tuple):
                b_toks_list, b_lps = dec_out[0], dec_out[1]
            else:
                b_toks_list = [list(x.sequence) if hasattr(x, "sequence") else [] for x in dec_out]
                b_lps = [float(x.sequence_log_probability) if hasattr(x, "sequence_log_probability") else -100.0 for x in dec_out]

            for toks, lp in zip(b_toks_list, b_lps):
                toks_clean = list(toks) if toks else []
                ar_raw_token_lists.append(toks_clean)
                ar_preds.append(canonicalize_peptide("".join(toks_clean)))
                ar_log_probs.append(float(lp))

            all_targets.extend(batch["_targets"])
            all_target_lens.extend(batch["_target_lens"])
            all_prec_masses.extend(batch["_prec_masses"])

            if (b_idx + 1) % 20 == 0 or (b_idx + 1) == len(ar_loader):
                n_done = len(ar_preds)
                acc = sum(
                    p.replace("I", "L") == t.replace("I", "L") for p, t in zip(ar_preds, all_targets)
                ) / n_done * 100.0
                print(f"  [{n_done:,}/{n_total:,}] InstaNovo v1.2 Acc(I/L): {acc:.2f}% ({n_done/max(ar_seconds,1e-6):.1f} spec/s)", flush=True)

    ar_conf_scores = [float(np.exp(np.clip(lp, -80.0, 0.0))) for lp in ar_log_probs]
    save_model_outputs(
        model_label="InstaNovo v1.2.0 (Beam Search B=5)",
        params_count=params_ar,
        split=args.split,
        batch_size=args.batch_size,
        beam_size=args.beam_size,
        elapsed_s=ar_seconds,
        preds=ar_preds,
        scores=ar_conf_scores,
        targets=all_targets,
        target_lens=all_target_lens,
        prec_masses=all_prec_masses,
        out_json=f"{args.out_dir}/instanovo_v12_ninespecies_{tag}.json",
        out_csv=f"{args.csv_dir}/instanovo_v12_{tag}{ext}" if args.csv_dir else "",
        bootstrap_samples=args.bootstrap_samples,
    )

    del model_ar, decoder_ar, ar_loader, ar_ds
    torch.cuda.empty_cache()
    gc.collect()

    # -------------------------------------------------------------------------
    # STAGE 2: InstaNovo v1.2 + InstaNovo+ Iterative Refinement (start_step=15, B=5)
    # -------------------------------------------------------------------------
    ckpt_diff = str(Path.home() / ".cache/instanovo/instanovoplus-v1.1.0.ckpt")
    override = {"max_length": args.diff_max_length} if args.diff_max_length != 40 else None
    model_diff, config_diff = InstaNovoPlus.load(ckpt_diff, override_config=override)
    model_diff = model_diff.to(device).eval()
    params_diff = sum(p.numel() for p in model_diff.parameters())
    proc_diff = DiffusionDataProcessor(
        model_diff.residue_set,
        n_peaks=config_diff.get("n_peaks", 200),
        use_spectrum_utils=False,
        annotated=False,
    )
    decoder_diff = DiffusionDecoder(model=model_diff)
    diff_max_len = int(model_diff.config.max_length)
    pad_idx = int(model_diff.residue_set.PAD_INDEX)

    diff_ds = InstaNovoWrappedDataset(ds, proc_diff, vocab)
    diff_loader = DataLoader(
        diff_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=make_collate(proc_diff.collate_fn),
    )

    if not args.skip_refinement:
        # Warmup Diffusion refinement
        with torch.no_grad():
            for b in diff_loader:
                init_w = torch.full((min(16, b["spectra"].shape[0]), diff_max_len), fill_value=pad_idx, dtype=torch.long, device=device)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    _ = decoder_diff.decode(
                        spectra=b["spectra"][:16].to(device),
                        precursors=b["precursors"][:16].to(device),
                        spectra_padding_mask=b["spectra_mask"][:16].to(device),
                        initial_sequence=init_w,
                        start_step=15,
                        beam_size=args.beam_size,
                    )
                break
        torch.cuda.synchronize(device)

        ref_raw_preds: list[str] = []
        ref_gated_preds: list[str] = []
        ref_raw_scores: list[float] = []
        ref_gated_scores: list[float] = []
        refine_only_seconds = 0.0
        offset = 0

        print(
            f"\n[2/3] Running InstaNovo v1.2 + InstaNovo+ Iterative Refinement "
            f"(combined params={(params_ar+params_diff)/1e6:.2f}M, diff_max_len={diff_max_len}, start_step=15, B={args.beam_size})..."
        )
        log_90 = float(np.log(0.9))
        with torch.no_grad():
            for b_idx, batch in enumerate(diff_loader):
                bsz = batch["spectra"].shape[0]
                batch_ar_toks = ar_raw_token_lists[offset : offset + bsz]
                batch_ar_preds = ar_preds[offset : offset + bsz]
                batch_ar_lps = ar_log_probs[offset : offset + bsz]
                batch_pms = batch["_prec_masses"]

                torch.cuda.synchronize(device)
                t0 = time.perf_counter()

                init_seq = torch.full((bsz, diff_max_len), fill_value=pad_idx, dtype=torch.long)
                for i, toks in enumerate(batch_ar_toks):
                    if toks:
                        enc = model_diff.residue_set.encode(toks, add_eos=False, return_tensor="pt")
                        enc = enc[:diff_max_len]
                        init_seq[i, : enc.shape[0]] = enc

                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    r_out = decoder_diff.decode(
                        spectra=batch["spectra"].to(device, non_blocking=True),
                        precursors=batch["precursors"].to(device, non_blocking=True),
                        spectra_padding_mask=batch["spectra_mask"].to(device, non_blocking=True),
                        initial_sequence=init_seq.to(device, non_blocking=True),
                        start_step=15,
                        beam_size=args.beam_size,
                    )
                torch.cuda.synchronize(device)
                refine_only_seconds += time.perf_counter() - t0
                r_toks_list = r_out["predictions"] if isinstance(r_out, dict) else r_out[0]
                r_lps = r_out["prediction_log_probability"] if isinstance(r_out, dict) else r_out[1]

                for i in range(bsz):
                    r_toks = list(r_toks_list[i]) if r_toks_list[i] else []
                    r_str = canonicalize_peptide("".join(r_toks))
                    r_lp = float(r_lps[i])
                    r_sc = float(np.exp(np.clip(r_lp, -80.0, 0.0)))

                    ar_str = batch_ar_preds[i]
                    ar_lp = float(batch_ar_lps[i])
                    ar_sc = float(np.exp(np.clip(ar_lp, -80.0, 0.0)))
                    pm = float(batch_pms[i])

                    if len(batch_ar_toks[i]) > diff_max_len:
                        r_str = ar_str
                        r_sc = ar_sc
                        r_lp = ar_lp

                    ref_raw_preds.append(r_str)
                    ref_raw_scores.append(r_sc)

                    # Exact official InstaNovo CombinedPredictor post-refinement logic (diffusion/predict.py:219-249):
                    ar_ok = precursor_mass_matches(ar_str, pm, tol_ppm=20.0, max_isotope=1)
                    ref_ok = precursor_mass_matches(r_str, pm, tol_ppm=20.0, max_isotope=1)
                    if ar_lp < log_90 and ar_ok and (not ref_ok) and (ar_lp > r_lp):
                        ref_gated_preds.append(ar_str)
                        ref_gated_scores.append(ar_sc)
                    else:
                        ref_gated_preds.append(r_str)
                        ref_gated_scores.append(r_sc)

                offset += bsz
                if (b_idx + 1) % 20 == 0 or (b_idx + 1) == len(diff_loader):
                    n_done = len(ref_gated_preds)
                    acc_raw = sum(
                        p.replace("I", "L") == t.replace("I", "L") for p, t in zip(ref_raw_preds, all_targets[:n_done])
                    ) / n_done * 100.0
                    acc_gat = sum(
                        p.replace("I", "L") == t.replace("I", "L") for p, t in zip(ref_gated_preds, all_targets[:n_done])
                    ) / n_done * 100.0
                    tot_s = (ar_seconds * (n_done / n_total)) + refine_only_seconds
                    print(
                        f"  [{n_done:,}/{n_total:,}] Refinement Gated: {acc_gat:.2f}% | All-Refined: {acc_raw:.2f}% "
                        f"(Combined {n_done/max(tot_s,1e-6):.1f} spec/s)",
                        flush=True,
                    )

        combined_seconds = ar_seconds + refine_only_seconds
        save_model_outputs(
            model_label="InstaNovo v1.2 + InstaNovo+ (Iterative Refinement, Gated)",
            params_count=params_ar + params_diff,
            split=tag,
            batch_size=args.batch_size,
            beam_size=args.beam_size,
            elapsed_s=combined_seconds,
            preds=ref_gated_preds,
            scores=ref_gated_scores,
            targets=all_targets,
            target_lens=all_target_lens,
            prec_masses=all_prec_masses,
            out_json=f"{args.out_dir}/instanovo_refined_gated_ninespecies_{tag}.json",
            out_csv=f"{args.csv_dir}/instanovo_refined_gated_{tag}{ext}" if args.csv_dir else "",
            bootstrap_samples=args.bootstrap_samples,
        )
        save_model_outputs(
            model_label="InstaNovo v1.2 + InstaNovo+ (Iterative Refinement, Refine-All)",
            params_count=params_ar + params_diff,
            split=tag,
            batch_size=args.batch_size,
            beam_size=args.beam_size,
            elapsed_s=combined_seconds,
            preds=ref_raw_preds,
            scores=ref_raw_scores,
            targets=all_targets,
            target_lens=all_target_lens,
            prec_masses=all_prec_masses,
            out_json=f"{args.out_dir}/instanovo_refined_all_ninespecies_{tag}.json",
            out_csv=f"{args.csv_dir}/instanovo_refined_all_{tag}{ext}" if args.csv_dir else "",
            bootstrap_samples=args.bootstrap_samples,
        )

    if args.skip_standalone_plus:
        return

    # -------------------------------------------------------------------------
    # STAGE 3: Standalone InstaNovo+ (20-step Multinomial Diffusion from scratch, B=5)
    # -------------------------------------------------------------------------
    plus_preds: list[str] = []
    plus_scores: list[float] = []
    plus_seconds = 0.0

    print(f"\n[3/3] Running Standalone InstaNovo+ (params={params_diff/1e6:.2f}M, 20 steps, B={args.beam_size})...")
    with torch.no_grad():
        for b_idx, batch in enumerate(diff_loader):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                p_out = decoder_diff.decode(
                    spectra=batch["spectra"].to(device, non_blocking=True),
                    precursors=batch["precursors"].to(device, non_blocking=True),
                    spectra_padding_mask=batch["spectra_mask"].to(device, non_blocking=True),
                    initial_sequence=None,
                    beam_size=args.beam_size,
                )
            torch.cuda.synchronize(device)
            plus_seconds += time.perf_counter() - t0
            p_toks_list = p_out["predictions"] if isinstance(p_out, dict) else p_out[0]
            p_lps = p_out["prediction_log_probability"] if isinstance(p_out, dict) else p_out[1]

            for toks, lp in zip(p_toks_list, p_lps):
                t_clean = list(toks) if toks else []
                plus_preds.append(canonicalize_peptide("".join(t_clean)))
                plus_scores.append(float(np.exp(np.clip(float(lp), -80.0, 0.0))))

            if (b_idx + 1) % 20 == 0 or (b_idx + 1) == len(diff_loader):
                n_done = len(plus_preds)
                acc = sum(
                    p.replace("I", "L") == t.replace("I", "L") for p, t in zip(plus_preds, all_targets[:n_done])
                ) / n_done * 100.0
                print(f"  [{n_done:,}/{n_total:,}] Standalone InstaNovo+ Acc(I/L): {acc:.2f}% ({n_done/max(plus_seconds,1e-6):.1f} spec/s)", flush=True)

    save_model_outputs(
        model_label="InstaNovo+ v1.1.0 (Standalone Diffusion, B=5)",
        params_count=params_diff,
        split=tag,
        batch_size=args.batch_size,
        beam_size=args.beam_size,
        elapsed_s=plus_seconds,
        preds=plus_preds,
        scores=plus_scores,
        targets=all_targets,
        target_lens=all_target_lens,
        prec_masses=all_prec_masses,
        out_json=f"{args.out_dir}/instanovoplus_standalone_ninespecies_{tag}.json",
        out_csv=f"{args.csv_dir}/instanovoplus_standalone_{tag}{ext}" if args.csv_dir else "",
        bootstrap_samples=args.bootstrap_samples,
    )


if __name__ == "__main__":
    main()
