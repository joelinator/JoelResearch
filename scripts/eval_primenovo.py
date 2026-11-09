#!/usr/bin/env python3
"""Official pi-PrimeNovo (CTC & CUDA-PMC) evaluation on Nine-Species with unified metrics."""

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

import cupy as cp
import numpy as np
import spectrum_utils.spectrum as sus
import torch
import torch.nn.functional as F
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

from PrimeNovo.denovo import mass_con
from PrimeNovo.denovo.model import Spec2Pep, ctc_post_processing, mass_cal

PRIMENOVO_TO_CANONICAL = {
    "C+57.021": "C(cam)",
    "M+15.995": "M(ox)",
    "N+0.984": "N(deam)",
    "Q+0.984": "Q(deam)",
    "+42.011": "(+42.01)",
    "+43.006": "(+43.01)",
    "-17.027": "(-17.03)",
    "+43.006-17.027": "(+43.01)(-17.03)",
}


def primenovo_tokens_to_canonical(tokens: list[str]) -> str:
    return canonicalize_peptide("".join(PRIMENOVO_TO_CANONICAL.get(t, t) for t in tokens))


def extract_canonical_target(row: dict, vocab: dict[str, int]) -> tuple[str, int]:
    raw_sequence = row.get("modified_sequence") or row["sequence"]
    tokens = parse_peptide(raw_sequence)
    if any(token not in vocab for token in tokens):
        plain_seq = row.get("sequence", "")
        if row.get("modified_sequence", "").startswith(".") and len(plain_seq) >= 2:
            plain_seq = plain_seq[1:-1]
        tokens = [t for t in list(plain_seq) if t in vocab]
    return "".join(tokens), len(tokens)


class PrimeNovoBenchmarkDataset(Dataset):
    """Exact PrimeNovo DbDataset._process_peaks wrapper over get_dataset() rows."""

    def __init__(
        self,
        hf_ds,
        vocab: dict[str, int],
        n_peaks: int = 800,
        min_mz: float = 1.0,
        max_mz: float = 6500.0,
        min_intensity: float = 0.0,
        remove_precursor_tol: float = 1.0,
    ):
        self.ds = hf_ds
        self.vocab = vocab
        self.n_peaks = n_peaks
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
            spec.filter_intensity(self.min_intensity, self.n_peaks)
            if len(spec.mz) == 0:
                raise ValueError
            spec.scale_intensity("root", 1)
            intensities = spec.intensity / np.linalg.norm(spec.intensity)
            peaks = torch.tensor(np.array([spec.mz, intensities]), dtype=torch.float32).T
        except ValueError:
            peaks = torch.tensor([[100.0, 1.0]], dtype=torch.float32)

        return peaks, prec_mz, prec_ch, prec_mass, tgt_str, tgt_len


def collate_primenovo(batch):
    peaks, mzs, chs, masses, tgts, t_lens = zip(*batch)
    spectra = torch.nn.utils.rnn.pad_sequence(peaks, batch_first=True)
    mz_t = torch.tensor(mzs, dtype=torch.float32)
    ch_raw = torch.tensor(chs, dtype=torch.float32).clamp(min=1.0)
    mass_t = (mz_t - 1.007276) * ch_raw
    ch_t = ch_raw.clamp(1.0, 10.0)
    precursors = torch.vstack([mass_t, ch_t, mz_t]).T.float()
    return spectra, precursors, list(masses), list(tgts), list(t_lens)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate official pi-PrimeNovo (CTC and CUDA-PMC).")
    p.add_argument("--checkpoint", default="/dev/shm/pi_primenovo/model_massive.ckpt")
    p.add_argument("--dataset-name", default="InstaDeepAI/ms_ninespecies_benchmark")
    p.add_argument("--split", default="test")
    p.add_argument("--species", default="", help="Optional species partition from data/ninespecies_updated/<species>.ipc")
    p.add_argument("--ipc-path", default="", help="Optional explicit Arrow IPC path.")
    p.add_argument("--uniform-stride", action="store_true", default=False)
    p.add_argument("--cache-dir", default="data/cache")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--n-beams", type=int, default=40)
    p.add_argument("--n-peaks", type=int, default=800)
    p.add_argument("--mass-tol-da", type=float, default=0.10)
    p.add_argument("--num-samples", type=int, default=-1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-ctc-json", default="artifacts/icml2027/primenovo_ctc_ninespecies_test.json")
    p.add_argument("--out-pmc-json", default="artifacts/icml2027/primenovo_pmc_ninespecies_test.json")
    p.add_argument("--save-ctc-csv", default="/dev/shm/icml2027_preds/primenovo_ctc_test.csv")
    p.add_argument("--save-pmc-csv", default="/dev/shm/icml2027_preds/primenovo_pmc_test.csv")
    p.add_argument("--bootstrap-samples", type=int, default=1000)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    torch.set_float32_matmul_precision("high")
    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)
    cp.cuda.Device(device.index or 0).use()

    print("=" * 90)
    print(
        f"OFFICIAL pi-PRIMENOVO EVALUATION (split={args.split}, n_peaks={args.n_peaks}, "
        f"n_beams={args.n_beams}, batch={args.batch_size})"
    )
    print("=" * 90)

    model = Spec2Pep.load_from_checkpoint(
        args.checkpoint,
        map_location=device,
        weights_only=False,
        PMC_enable=False,
        mass_control_tol=args.mass_tol_da,
        n_beams=args.n_beams,
    ).eval().to(device)
    for mod in model.modules():
        if isinstance(mod, torch.nn.TransformerEncoder):
            mod.enable_nested_tensor = False
            mod.use_nested_tensor = False
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {args.checkpoint} | Parameters: {total_params:,} ({total_params/1e6:.2f}M)")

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
    total_available = len(ds)
    if args.num_samples > 0 and args.num_samples < len(ds):
        if args.uniform_stride:
            ds = ds.select(np.linspace(0, len(ds) - 1, args.num_samples, dtype=int).tolist())
        else:
            ds = ds.select(range(args.num_samples))
    print(f"Evaluating {len(ds):,} / {total_available:,} spectra...")

    bench_ds = PrimeNovoBenchmarkDataset(ds, vocab=vocab, n_peaks=args.n_peaks)
    loader = DataLoader(
        bench_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_primenovo,
    )

    # Warmup GPU + CuPy kernel on first batch
    with torch.no_grad():
        for spectra_w, precursors_w, *_ in loader:
            spectra_w = spectra_w.to(device, non_blocking=True)
            precursors_w = precursors_w.to(device, non_blocking=True)
            out_w, _, _ = model.decoder(None, precursors_w[:16], *model.encoder(spectra_w[:16]))
            _ = model.ctc_decoder.decode(F.softmax(out_w, dim=-1))
            lp_w = F.log_softmax(out_w[:1], dim=-1)
            _ = mass_con.knapDecode(lp_w, precursors_w[:1, 0], args.mass_tol_da)
            break
    torch.cuda.synchronize(device)
    cp.cuda.Stream.null.synchronize()

    ctc_preds: list[str] = []
    pmc_preds: list[str] = []
    all_scores: list[float] = []
    all_targets: list[str] = []
    all_target_lengths: list[int] = []
    all_prec_masses: list[float] = []

    ctc_seconds = 0.0
    pmc_extra_seconds = 0.0
    pad_idx = model.decoder.get_pad_idx()

    with torch.no_grad():
        for b_idx, (spectra, precursors, prec_masses, tgts, t_lens) in enumerate(loader):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            spectra = spectra.to(device, non_blocking=True)
            precursors = precursors.to(device, non_blocking=True)
            output_logits, _, _ = model.decoder(None, precursors, *model.encoder(spectra))
            probs = F.softmax(output_logits, dim=-1)
            top_tokens, beamscores = model.ctc_decoder.decode(probs)
            scores = (1.0 / torch.exp(beamscores)).tolist()
            top_tokens_list = top_tokens.tolist()
            batch_ctc = [
                primenovo_tokens_to_canonical(model.decoder.detokenize_truth(t, True))
                for t in top_tokens_list
            ]
            torch.cuda.synchronize(device)
            ctc_seconds += time.perf_counter() - t0

            # PMC step (exact official logic: check mass_true vs pred_mass, else CUDA knapDecode)
            t1 = time.perf_counter()
            log_prob = F.log_softmax(output_logits, dim=-1)
            batch_pmc_tokens = []
            for i in range(output_logits.shape[0]):
                mass_true = precursors[i, 0].item() - 18.01
                seq_idx = [x for x in top_tokens_list[i] if x != pad_idx]
                c_to_n_toks = [model.decoder._idx2aa[x] for x in seq_idx]
                pred_mass, _ = mass_cal("".join(c_to_n_toks))
                if abs(mass_true - pred_mass) < args.mass_tol_da or mass_true <= 50.0:
                    batch_pmc_tokens.append(top_tokens_list[i])
                else:
                    temp = mass_con.knapDecode(log_prob[[i], :, :], precursors[[i], 0], args.mass_tol_da)
                    temp = ctc_post_processing(temp)
                    batch_pmc_tokens.append(temp if temp else top_tokens_list[i])
            batch_pmc = [
                primenovo_tokens_to_canonical(model.decoder.detokenize_truth(t, True))
                for t in batch_pmc_tokens
            ]
            torch.cuda.synchronize(device)
            cp.cuda.Stream.null.synchronize()
            pmc_extra_seconds += time.perf_counter() - t1

            ctc_preds.extend(batch_ctc)
            pmc_preds.extend(batch_pmc)
            all_scores.extend(float(s) for s in scores)
            all_targets.extend(tgts)
            all_target_lengths.extend(t_lens)
            all_prec_masses.extend(prec_masses)

            if (b_idx + 1) % 20 == 0 or (b_idx + 1) == len(loader):
                n_done = len(ctc_preds)
                ctc_acc = sum(
                    p.replace("I", "L") == t.replace("I", "L") for p, t in zip(ctc_preds, all_targets)
                ) / n_done * 100.0
                pmc_acc = sum(
                    p.replace("I", "L") == t.replace("I", "L") for p, t in zip(pmc_preds, all_targets)
                ) / n_done * 100.0
                print(
                    f"  [{n_done:,}/{len(ds):,}] CTC: {ctc_acc:.2f}% ({n_done/max(ctc_seconds,1e-6):.1f} spec/s) | "
                    f"PMC: {pmc_acc:.2f}% ({n_done/max(ctc_seconds+pmc_extra_seconds,1e-6):.1f} spec/s)",
                    flush=True,
                )

    n_total = len(all_targets)
    pmc_total_seconds = ctc_seconds + pmc_extra_seconds

    for label, preds, elapsed, out_json, out_csv in [
        ("pi-PrimeNovo (CTC Beam Search)", ctc_preds, ctc_seconds, args.out_ctc_json, args.save_ctc_csv),
        ("pi-PrimeNovo (CUDA-PMC)", pmc_preds, pmc_total_seconds, args.out_pmc_json, args.save_pmc_csv),
    ]:
        p_lens = [len(parse_peptide(p)) for p in preds]
        metrics = compute_denovo_metrics(
            predictions=preds,
            targets=all_targets,
            predicted_lengths=p_lens,
            target_lengths=all_target_lengths,
            scores=all_scores,
            precursor_masses=all_prec_masses,
            precursor_tol_da=args.mass_tol_da,
        )
        exact_il_flags = [
            canonicalize_peptide(p).replace("I", "L") == canonicalize_peptide(t).replace("I", "L")
            for p, t in zip(preds, all_targets)
        ]
        ci_info = None
        aa_f1_se_pct = None
        if args.bootstrap_samples > 0:
            ci_info = bootstrap_confidence_interval(
                exact_il_flags, n_boot=args.bootstrap_samples, seed=42
            )

        # Compute per-spectrum AA matches for auc_residue, non_exact_aa_f1, and bootstrap AA F1 SE
        m_arr = np.array(
            [count_matching_amino_acids(parse_peptide(p), parse_peptide(t), 0.1, 0.5, mode="prefix_suffix") for p, t in zip(preds, all_targets)],
            dtype=np.int32,
        )
        np_arr = np.array([len(parse_peptide(p)) for p in preds], dtype=np.int32)
        nt_arr = np.array(all_target_lengths, dtype=np.int32)
        ex_arr = np.asarray(exact_il_flags, dtype=bool)
        nonex = ~ex_arr
        non_exact_aa_f1_pct = float(2.0 * m_arr[nonex].sum() / max(1.0, np_arr[nonex].sum() + nt_arr[nonex].sum())) * 100.0 if nonex.any() else 100.0

        sc_arr = np.asarray(all_scores, dtype=np.float64)
        order = np.argsort(-sc_arr, kind="mergesort")
        cov = np.arange(1, n_total + 1, dtype=np.float64) / max(1, n_total)
        res_prec = np.cumsum(m_arr[order], dtype=np.float64) / np.maximum(1.0, np.cumsum(np_arr[order], dtype=np.float64))
        auc_residue = float(np.trapezoid(res_prec, cov) if hasattr(np, "trapezoid") else np.trapz(res_prec, cov))

        if args.bootstrap_samples > 0:
            rng_b = np.random.default_rng(42)
            bf1 = np.empty(min(500, args.bootstrap_samples), dtype=np.float64)
            for b in range(len(bf1)):
                bi = rng_b.integers(0, n_total, size=n_total)
                bf1[b] = (2.0 * m_arr[bi].sum() / max(1.0, np_arr[bi].sum() + nt_arr[bi].sum())) * 100.0
            aa_f1_se_pct = float(np.std(bf1, ddof=1))

        throughput = n_total / max(elapsed, 1e-6)
        print(
            f"\n[{label}] N={n_total:,} | PepAcc(I/L)={metrics.exact_peptide_accuracy_il*100:.2f}% | "
            f"AA_F1={metrics.aa_f1*100:.2f}% | PrecMass<={args.mass_tol_da}={metrics.precursor_mass_accuracy*100:.2f}% | "
            f"AUC_pep={metrics.auc_exact_il:.4f} | AUC_aa={auc_residue:.4f} | Speed={throughput:.1f} spec/s"
        )

        m_dict = metrics.to_dict()
        m_dict["auc_residue"] = auc_residue
        m_dict["non_exact_aa_f1_pct"] = round(non_exact_aa_f1_pct, 2)
        if aa_f1_se_pct is not None:
            m_dict["aa_f1_se_pct"] = round(aa_f1_se_pct, 2)

        res = {
            "model": label,
            "parameters": total_params,
            "split": args.species or args.split,
            "total_available_spectra": total_available,
            "num_spectra": n_total,
            "n_peaks": args.n_peaks,
            "n_beams": args.n_beams,
            "batch_size": args.batch_size,
            "elapsed_seconds": elapsed,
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
            cp_path = Path(out_csv)
            cp_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({
                "target": all_targets,
                "prediction": preds,
                "score": all_scores,
                "exact_match_il": exact_il_flags,
                "mass_match": [
                    peptide_matches_mass_based(p, t, DEFAULTS.eval.aa_mass_tolerance, DEFAULTS.eval.prefix_mass_tolerance)
                    for p, t in zip(preds, all_targets)
                ],
                "precursor_mass_ok": [
                    precursor_mass_matches(p, pm, tol_da=args.mass_tol_da)
                    for p, pm in zip(preds, all_prec_masses)
                ],
                "precursor_mass": all_prec_masses,
                "target_length": all_target_lengths,
                "pred_length": p_lens,
            }).to_csv(cp_path, index=False)


if __name__ == "__main__":
    main()
