#!/usr/bin/env python3
"""Official Casanovo v5.2.1 GPU evaluation (Beam Search B=5) across Nine-Species splits and species."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd
import spectrum_utils.spectrum as sus
import torch
from torch.utils.data import DataLoader, Dataset

from casanovo.denovo.model import Spec2Pep
from config.defaults import DEFAULTS
from data.constants import M_H
from data.data import build_vocabulary, canonicalize_peptide, filter_valid_peptide_lengths, get_dataset, parse_peptide
from eval.metrics import (
    bootstrap_confidence_interval,
    compute_denovo_metrics,
    count_matching_amino_acids,
    peptide_matches_mass_based,
    precursor_mass_matches,
)


def extract_canonical_target(row: dict, vocab: dict[str, int]) -> tuple[str, int]:
    raw_sequence = row.get("modified_sequence") or row["sequence"]
    tokens = parse_peptide(raw_sequence)
    if any(token not in vocab for token in tokens):
        plain_seq = row.get("sequence", "")
        if row.get("modified_sequence", "").startswith(".") and len(plain_seq) >= 2:
            plain_seq = plain_seq[1:-1]
        tokens = [t for t in list(plain_seq) if t in vocab]
    return "".join(tokens), len(tokens)


class CasanovoBenchmarkDataset(Dataset):
    """Exact Casanovo DeNovoDataModule spectrum preprocessing over HuggingFace / IPC rows."""

    def __init__(
        self,
        hf_ds,
        vocab: dict[str, int],
        max_peaks: int = 150,
        min_mz: float = 50.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol: float = 2.0,
    ):
        self.ds = hf_ds
        self.vocab = vocab
        self.max_peaks = max_peaks
        self.min_mz = min_mz
        self.max_mz = max_mz
        self.min_intensity = min_intensity
        self.remove_precursor_tol = remove_precursor_tol

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        row = self.ds[idx]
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
        tgt_str, tgt_len = extract_canonical_target(row, self.vocab)

        spec = sus.MsmsSpectrum(
            "",
            prec_mz,
            prec_ch,
            np.asarray(row["mz_array"], dtype=np.float64),
            np.asarray(row["intensity_array"], dtype=np.float32),
        )
        try:
            spec.set_mz_range(self.min_mz, self.max_mz)
            if len(spec.mz) == 0:
                raise ValueError
            spec.remove_precursor_peak(self.remove_precursor_tol, "Da")
            if len(spec.mz) == 0:
                raise ValueError
            spec.scale_intensity("root", 1)
            spec.filter_intensity(self.min_intensity, self.max_peaks)
            if len(spec.mz) == 0:
                raise ValueError
            norm = float(np.linalg.norm(spec.intensity))
            intens = spec.intensity / max(norm, 1e-8)
            mz_t = torch.tensor(np.asarray(spec.mz, dtype=np.float32), dtype=torch.float32)
            in_t = torch.tensor(np.asarray(intens, dtype=np.float32), dtype=torch.float32)
        except ValueError:
            mz_t = torch.tensor([100.0], dtype=torch.float32)
            in_t = torch.tensor([1.0], dtype=torch.float32)

        return mz_t, in_t, prec_mz, prec_ch, prec_mass, tgt_str, tgt_len


def collate_casanovo(batch):
    mzs, ins, pmzs, pchs, pmasses, tgts, tlens = zip(*batch)
    mz_pad = torch.nn.utils.rnn.pad_sequence(mzs, batch_first=True, padding_value=0.0)
    in_pad = torch.nn.utils.rnn.pad_sequence(ins, batch_first=True, padding_value=0.0)
    pmz_t = torch.tensor(pmzs, dtype=torch.float32)
    pch_raw = torch.tensor(pchs, dtype=torch.float32)
    pm_t = (pmz_t - 1.007276) * pch_raw.clamp(min=1.0)
    pch_enc = pch_raw.clamp(1.0, 4.0)
    valid_ch = (pch_raw >= 1.0) & (pch_raw <= 4.0)
    precursors = torch.vstack([pm_t, pch_enc, pmz_t]).T.float()
    return mz_pad, in_pad, precursors, valid_ch, list(pmasses), list(tgts), list(tlens)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate official Casanovo v5.2.1 (Beam Search B=5).")
    p.add_argument("--checkpoint", default=str(Path.home() / ".cache/casanovo/casanovo_orbitrap_v5-2-0.ckpt"))
    p.add_argument("--dataset-name", default="InstaDeepAI/ms_ninespecies_benchmark")
    p.add_argument("--split", default="test")
    p.add_argument("--species", default="")
    p.add_argument("--ipc-path", default="")
    p.add_argument("--uniform-stride", action="store_true", default=False)
    p.add_argument("--cache-dir", default="data/cache")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--n-beams", type=int, default=5)
    p.add_argument("--max-length", type=int, default=100)
    p.add_argument("--num-samples", type=int, default=-1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-json", required=True)
    p.add_argument("--save-csv", default="")
    p.add_argument("--bootstrap-samples", type=int, default=1000)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)

    model = Spec2Pep.load_from_checkpoint(
        args.checkpoint,
        map_location=device,
        weights_only=False,
        n_beams=args.n_beams,
        top_match=1,
        max_peptide_len=args.max_length,
    ).eval().to(device)
    total_params = sum(p.numel() for p in model.parameters())

    vocab = build_vocabulary(include_ptms=True)
    if args.species or args.ipc_path:
        from datasets import load_dataset as hf_load_dataset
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

    total_available = len(ds)
    if args.num_samples > 0 and args.num_samples < len(ds):
        if args.uniform_stride:
            ds = ds.select(np.linspace(0, len(ds) - 1, args.num_samples, dtype=int).tolist())
        else:
            ds = ds.select(range(args.num_samples))
    n_total = len(ds)
    print(f"[Casanovo v5.2.1] Loaded {total_params/1e6:.2f}M params | Evaluating {n_total:,}/{total_available:,} spectra (B={args.n_beams}, BS={args.batch_size})...")

    bench_ds = CasanovoBenchmarkDataset(ds, vocab=vocab)
    loader = DataLoader(
        bench_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_casanovo,
    )

    with torch.no_grad():
        for mzw, inw, prw, *_ in loader:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _ = model.beam_search_decode(mzw[:16].to(device), inw[:16].to(device), prw[:16].to(device))
            break
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    preds: list[str] = []
    scores: list[float] = []
    targets: list[str] = []
    target_lens: list[int] = []
    prec_masses: list[float] = []
    elapsed = 0.0

    with torch.no_grad():
        for b_idx, (mz_b, in_b, prec_b, valid_ch_b, pms, tgts, tlens) in enumerate(loader):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            if bool(valid_ch_b.any()):
                v_idx = torch.nonzero(valid_ch_b, as_tuple=False).squeeze(-1)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    dec_valid = model.beam_search_decode(
                        mz_b[v_idx].to(device, non_blocking=True),
                        in_b[v_idx].to(device, non_blocking=True),
                        prec_b[v_idx].to(device, non_blocking=True),
                    )
            else:
                dec_valid = []
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed += time.perf_counter() - t0

            v_ptr = 0
            for is_v in valid_ch_b.tolist():
                if is_v:
                    spec_cands = dec_valid[v_ptr]
                    v_ptr += 1
                    if spec_cands:
                        sc, _aa_sc, pep = spec_cands[0]
                        preds.append(canonicalize_peptide(str(pep or "")))
                        scores.append(float(sc) if np.isfinite(sc) else 0.0)
                    else:
                        preds.append("")
                        scores.append(0.0)
                else:
                    # Matches official Casanovo DeNovoDataModule (max_charge=4 drops charge>4 spectra)
                    preds.append("")
                    scores.append(0.0)
            targets.extend(tgts)
            target_lens.extend(tlens)
            prec_masses.extend(pms)

            if (b_idx + 1) % 20 == 0 or (b_idx + 1) == len(loader):
                n_done = len(preds)
                acc = sum(p.replace("I", "L") == t.replace("I", "L") for p, t in zip(preds, targets)) / n_done * 100.0
                print(f"  [{n_done:,}/{n_total:,}] Casanovo v5.2.1 Acc(I/L): {acc:.2f}% ({n_done/max(elapsed,1e-6):.1f} spec/s)", flush=True)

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
    ci_info = bootstrap_confidence_interval(exact_il_flags, n_boot=args.bootstrap_samples, seed=42) if args.bootstrap_samples > 0 else None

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

    aa_f1_se_pct = None
    if args.bootstrap_samples > 0:
        rng_b = np.random.default_rng(42)
        bf1 = np.empty(min(500, args.bootstrap_samples), dtype=np.float64)
        for b in range(len(bf1)):
            bi = rng_b.integers(0, n_total, size=n_total)
            bf1[b] = (2.0 * m_arr[bi].sum() / max(1.0, np_arr[bi].sum() + nt_arr[bi].sum())) * 100.0
        aa_f1_se_pct = float(np.std(bf1, ddof=1))

    throughput = n_total / max(elapsed, 1e-6)
    m_dict = metrics.to_dict()
    m_dict["auc_residue"] = auc_residue
    m_dict["non_exact_aa_f1_pct"] = round(non_exact_aa_f1_pct, 2)
    if aa_f1_se_pct is not None:
        m_dict["aa_f1_se_pct"] = round(aa_f1_se_pct, 2)

    out = {
        "model": "Casanovo v5.2.1 (Beam Search B=5)",
        "parameters": total_params,
        "split": args.species or args.split,
        "total_available_spectra": total_available,
        "num_spectra": n_total,
        "beam_size": args.n_beams,
        "batch_size": args.batch_size,
        "precision": "bfloat16",
        "elapsed_seconds": elapsed,
        "throughput_spec_per_s": throughput,
        "metrics": m_dict,
        "bootstrap_95ci_peptide_acc_il": ci_info,
    }
    op = Path(args.out_json)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2) + "\n")

    if args.save_csv:
        cp_p = Path(args.save_csv)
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

    print(
        f"[Casanovo v5.2.1] N={n_total:,} | PepAcc(I/L)={metrics.exact_peptide_accuracy_il*100:.2f}% | "
        f"AA_F1={metrics.aa_f1*100:.2f}% | PrecMass<=0.10={metrics.precursor_mass_accuracy*100:.2f}% | "
        f"AUC_pep={metrics.auc_exact_il:.4f} | AUC_aa={auc_residue:.4f} | Speed={throughput:.1f} spec/s"
    )


if __name__ == "__main__":
    main()
