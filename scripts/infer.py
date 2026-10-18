#!/usr/bin/env python3
"""
Entry point for de novo peptide inference (supports .mgf, .mzML, .mzXML, and Hugging Face splits).
"""

from __future__ import annotations

import argparse
import os

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path = [p for p in sys.path if p != str(Path(__file__).resolve().parent)]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def move_batch_to_device(batch, device: torch.device):
    return tuple(
        tensor.to(device) if torch.is_tensor(tensor) else tensor
        for tensor in batch
    )

import torch

from functools import partial
import numpy as np
from torch.utils.data import DataLoader, Dataset

from config.defaults import DEFAULTS
from data.constants import M_H
from data.data import build_dataloader, build_vocabulary, get_dataset, spectrum_collate
from flow_matching.scheduler import cosine_scheduler
from inference.predict import predict_peptide
from train.factory import build_models
from train.io import (
    ensure_checkpoint,
    infer_model_config_from_checkpoint,
    load_checkpoint,
    load_models_from_checkpoint,
    resolve_default_checkpoint,
)


class MGFInferenceDataset(Dataset):
    """Dataset for loading experimental MS/MS spectra from MGF, mzML, or mzXML files."""

    def __init__(self, spectra_path: str | Path, max_spectra: int | None = None, top_k: int = 400):
        self.spectra = []
        self.spectrum_ids: list[str] = []
        path = Path(spectra_path)
        if not path.exists():
            raise FileNotFoundError(f"Input spectra file not found: {spectra_path}")

        suffix = path.suffix.lower()
        raw_records: list[tuple[str, float, int, np.ndarray, np.ndarray]] = []
        if suffix == ".mgf":
            import pyteomics.mgf
            with pyteomics.mgf.read(str(path), use_index=False) as reader:
                for idx, spec in enumerate(reader):
                    if max_spectra is not None and len(raw_records) >= max_spectra:
                        break
                    params = spec.get("params", {})
                    title = str(params.get("title", f"scan_{idx}"))
                    pepmass = params.get("pepmass", [0.0])
                    precursor_mz = float(pepmass[0]) if isinstance(pepmass, (list, tuple)) else float(pepmass)
                    charge_val = params.get("charge", [2])
                    charge_str = str(charge_val[0] if isinstance(charge_val, (list, tuple)) else charge_val).rstrip("+")
                    try:
                        charge = int(float(charge_str))
                    except ValueError:
                        charge = 2
                    raw_records.append((
                        title,
                        precursor_mz,
                        charge,
                        np.asarray(spec["m/z array"], dtype=np.float32),
                        np.asarray(spec["intensity array"], dtype=np.float32),
                    ))
        elif suffix == ".mzml":
            import pyteomics.mzml
            with pyteomics.mzml.read(str(path), use_index=False) as reader:
                for idx, spec in enumerate(reader):
                    if int(spec.get("ms level", 2)) != 2:
                        continue
                    if max_spectra is not None and len(raw_records) >= max_spectra:
                        break
                    spec_id = str(spec.get("id", f"scan_{idx}"))
                    prec_list = spec.get("precursorList", {}).get("precursor", [])
                    sel_ions = prec_list[0].get("selectedIonList", {}).get("selectedIon", [{}]) if prec_list else [{}]
                    ion = sel_ions[0] if sel_ions else {}
                    precursor_mz = float(ion.get("selected ion m/z", ion.get("m/z", 0.0)))
                    charge = int(ion.get("charge state", 2))
                    raw_records.append((
                        spec_id,
                        precursor_mz,
                        charge,
                        np.asarray(spec["m/z array"], dtype=np.float32),
                        np.asarray(spec["intensity array"], dtype=np.float32),
                    ))
        elif suffix == ".mzxml":
            import pyteomics.mzxml
            with pyteomics.mzxml.read(str(path), use_index=False) as reader:
                for idx, spec in enumerate(reader):
                    if int(spec.get("msLevel", 2)) != 2:
                        continue
                    if max_spectra is not None and len(raw_records) >= max_spectra:
                        break
                    spec_id = str(spec.get("num", spec.get("id", f"scan_{idx}")))
                    prec_list = spec.get("precursorMz", [{}])
                    p0 = prec_list[0] if prec_list else {}
                    precursor_mz = float(p0.get("precursorMz", 0.0) if isinstance(p0, dict) else p0)
                    charge = int(p0.get("precursorCharge", 2)) if isinstance(p0, dict) else 2
                    raw_records.append((
                        spec_id,
                        precursor_mz,
                        charge,
                        np.asarray(spec["m/z array"], dtype=np.float32),
                        np.asarray(spec["intensity array"], dtype=np.float32),
                    ))
        else:
            raise ValueError(f"Unsupported MS/MS file extension '{path.suffix}'. Supported formats: .mgf, .mzML, .mzXML")

        for spec_id, precursor_mz, charge, mz_arr, int_arr in raw_records:
            keep = np.abs(mz_arr - precursor_mz) > 1.5
            if np.any(keep):
                mz_arr = mz_arr[keep]
                int_arr = int_arr[keep]
            if len(mz_arr) == 0:
                continue
            top_idx = np.argsort(int_arr)[::-1][:top_k]
            mz_arr = mz_arr[top_idx]
            int_arr = int_arr[top_idx]
            precursor_mass = float(precursor_mz * charge - charge * M_H)
            mz_tensor = torch.from_numpy(mz_arr)
            int_tensor = torch.from_numpy(int_arr)
            mz_comp = torch.from_numpy(precursor_mass + 2 * M_H - mz_arr)
            self.spectrum_ids.append(spec_id)
            self.spectra.append((
                mz_tensor,
                int_tensor,
                precursor_mass,
                charge,
                torch.tensor([], dtype=torch.long),
                mz_comp,
                0,
            ))

        if len(self.spectra) == 0:
            raise ValueError(f"No valid MS2 spectra with fragment peaks found in {spectra_path}")

    def __len__(self):
        return len(self.spectra)

    def __getitem__(self, idx):
        return self.spectra[idx]


def parse_args():
    parser = argparse.ArgumentParser(description="Run DFM de novo peptide inference.")
    parser.add_argument("--input", default=os.environ.get("INPUT"), help="Optional path to custom MGF file for inference.")
    parser.add_argument("--split", default=os.environ.get("INFER_SPLIT", "test[:1%]"))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("BATCH_SIZE", "8")))
    parser.add_argument("--num-steps", type=int, default=int(os.environ.get("NUM_STEPS", "5")))
    parser.add_argument(
        "--noising-scheme",
        choices=["uniform", "mask"],
        default=os.environ.get("NOISING_SCHEME", "mask"),
        help="Noising scheme: 'mask' (recommended) or 'uniform'.",
    )
    parser.add_argument(
        "--strategy",
        "--decoding-strategy",
        dest="decoding_strategy",
        choices=["confidence", "random"],
        default=os.environ.get("DECODING_STRATEGY", "confidence"),
        help="Unmasking strategy: 'confidence' (guided) or 'random'.",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=float(os.environ.get("GUIDANCE_SCALE", "1.0")),
        help="Classifier-Free Guidance (CFG) scale (default: 1.0).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=float(os.environ.get("TEMPERATURE", "0.7")),
        help="Sampling temperature for stochastic hybrid trajectories (default: 0.7).",
    )
    parser.add_argument(
        "--eta",
        type=float,
        default=float(os.environ.get("ETA", "0.15")),
        help="Detailed balance re-masking stochasticity (default: 0.15).",
    )
    parser.add_argument(
        "--knapsack-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable exact dynamic programming knapsack mass pruning.",
    )
    parser.add_argument(
        "--knapsack-tol-da",
        type=float,
        default=float(os.environ.get("KNAPSACK_TOL_DA", "0.10")),
        help="Precursor mass tolerance for knapsack filter in Da (default: 0.10).",
    )
    parser.add_argument(
        "--flow-pmc",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable single-trajectory K=5 Flow + Exact CUDA Top-S Knapsack PMC decoding (default: True).",
    )
    parser.add_argument(
        "--max-anchor-frac",
        type=float,
        default=float(os.environ.get("MAX_ANCHOR_FRAC", "0.72")),
        help="Pre-final unmasked anchor fraction cap for Flow-PMC (default: 0.72).",
    )
    parser.add_argument(
        "--verifier",
        default=os.environ.get("VERIFIER", "models/spectral_verifier.pt"),
        help="Path to MassIVE-KB SpectralPeptideVerifier (.pt) or 'none'.",
    )
    parser.add_argument(
        "--loo-gibbs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable 1-step Leave-One-Out (t -> 1) Isomer Gibbs refinement (default: True).",
    )
    parser.add_argument(
        "--hybrid-beam",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable multi-candidate decoding when --no-flow-pmc is used (default: True).",
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        default=False,
        help="Convenience flag for single-trajectory deterministic greedy decoding (C=1, T=0.0, eta=0.0).",
    )
    parser.add_argument(
        "--reranker",
        default=os.environ.get("RERANKER", "models/reranker_flow_pmc.pt"),
        help="Optional path to MassIVE-KB candidate reranker (.pt).",
    )
    parser.add_argument(
        "--peak-evidence",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable physical b/y-ion peak evidence guidance.",
    )
    parser.add_argument(
        "--trypsin-prior",
        action=argparse.BooleanOptionalAction,
        default=DEFAULTS.eval.trypsin_prior,
        help="Enable C-terminal K/R cleavage prior in candidate scoring (default: False, protease-agnostic).",
    )
    parser.add_argument(
        "--top-k-lengths",
        type=int,
        default=int(os.environ.get("TOP_K_LENGTHS", str(DEFAULTS.eval.top_k_lengths))),
        help="Number of top length candidates to decode in parallel (default: 4).",
    )
    parser.add_argument(
        "--num-samples-per-length",
        type=int,
        default=int(os.environ.get("NUM_SAMPLES_PER_LENGTH", str(DEFAULTS.eval.num_samples_per_length))),
        help="Number of trajectories per length candidate (default: 4).",
    )
    parser.add_argument(
        "--top-k-peaks",
        type=int,
        default=int(os.environ.get("TOP_K_PEAKS", "0")),
        help="Peak budget per spectrum (0 = auto-infer from checkpoint, fallback 400).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=float(os.environ.get("LENGTH_BEAM_ALPHA", "0.5")),
        help="Weight for mass mismatch penalty in length beam score (default: 0.5).",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=float(os.environ.get("LENGTH_BEAM_BETA", "0.5")),
        help="Weight for fragment ladder matching in candidate score (default: 0.5).",
    )
    parser.add_argument(
        "--output",
        default=os.environ.get("OUTPUT"),
        help="Optional path to save predictions to CSV or TSV file.",
    )
    parser.add_argument("--cache-dir", default=os.environ.get("HF_DATASETS_CACHE", "data/cache"))
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    env_max_batches = os.environ.get("MAX_BATCHES")
    parser.add_argument(
        "--max-batches",
        type=int,
        default=int(env_max_batches) if env_max_batches is not None else None,
        help="Maximum batches to process (defaults to all batches for --input MGF, or 1 for demo dataset mode).",
    )
    default_ckpt = resolve_default_checkpoint(REPO_ROOT)
    parser.add_argument(
        "--checkpoint",
        default=os.environ.get("CHECKPOINT", default_ckpt),
        help=f"Path to a trained checkpoint (default: {default_ckpt}).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.greedy:
        args.flow_pmc = False
        args.hybrid_beam = False
        args.top_k_lengths = 1
        args.num_samples_per_length = 1
        args.temperature = 0.0
        args.eta = 0.0
        args.reranker = "none"
        args.verifier = "none"
        args.loo_gibbs = False
    device = torch.device(args.device)

    checkpoint = None
    if args.checkpoint:
        checkpoint = load_checkpoint(args.checkpoint, map_location=device)

    vocabulary = None
    if checkpoint is not None:
        vocabulary = checkpoint.get("vocabulary")
        if vocabulary is None and args.checkpoint:
            ckpt_p = Path(args.checkpoint).resolve()
            for cand in [ckpt_p.parent / "vocabulary.json", ckpt_p.parent.parent / "vocabulary.json"]:
                if cand.exists():
                    import json
                    with cand.open() as f:
                        vocabulary = json.load(f)
                    break

    ckpt_args = (
        checkpoint.get("hyper_parameters", {}).get("args", {})
        if (checkpoint is not None and isinstance(checkpoint.get("hyper_parameters"), dict))
        else {}
    )
    effective_top_k = (
        int(args.top_k_peaks)
        if args.top_k_peaks > 0
        else int(ckpt_args.get("top_k_peaks", DEFAULTS.data.top_k_peaks) or DEFAULTS.data.top_k_peaks)
    )

    if args.input:
        if vocabulary is None:
            vocabulary = build_vocabulary(ds=None)
        dataset = MGFInferenceDataset(args.input, top_k=effective_top_k)
        collate = partial(spectrum_collate, vocab=vocabulary, max_peptide_length=None)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    else:
        ds = get_dataset(split=args.split, cache_dir=args.cache_dir)
        if vocabulary is None:
            vocabulary = build_vocabulary(ds)
        loader = build_dataloader(
            ds,
            vocabulary,
            batch_size=args.batch_size,
            shuffle=False,
            top_k=effective_top_k,
            is_train=False,
        )
        loader.dataset.top_k = effective_top_k

    model_cfg = infer_model_config_from_checkpoint(checkpoint) if checkpoint is not None else None
    spectrum_encoder, length_predictor, decoder, guidance = build_models(
        vocabulary, device, model_cfg=model_cfg
    )

    if checkpoint is not None:
        load_models_from_checkpoint(
            checkpoint,
            spectrum_encoder,
            length_predictor,
            decoder,
            guidance,
        )
        print(f"Loaded checkpoint: {args.checkpoint}")

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    amp_dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )

    reranker_model = None
    if args.reranker and str(args.reranker).strip().lower() != "none":
        rp = Path(args.reranker)
        if not rp.is_absolute():
            rp = REPO_ROOT / rp
        if not rp.is_file():
            rp = ensure_checkpoint(args.reranker, repo_root=REPO_ROOT)
        from inference.reranker import CandidateReranker
        reranker_model = CandidateReranker.load(rp, device=device)

    verifier_model = None
    pmc_decoder = None
    reachability_dp = None
    mass_info = None
    if args.flow_pmc:
        from inference.flow_pmc import build_mass_tables
        from inference.knapsack_dp import ExactReachabilityDP
        from inference.pmc_dp import ExactPMCDecoder
        from model.spectral_verifier import SpectralPeptideVerifier

        for mod in (spectrum_encoder, length_predictor, decoder, guidance):
            mod.eval()
        reachability_dp = ExactReachabilityDP.get_default(device=device, tol_da=args.knapsack_tol_da)
        num_out_classes = decoder.head.weight.shape[0]
        pmc_decoder = ExactPMCDecoder(
            vocabulary=vocabulary,
            num_output_classes=num_out_classes,
            bin_size=0.01,
            max_len=50,
            device=device,
        )
        mass_info = build_mass_tables(vocabulary, num_out_classes, device)
        if args.verifier and str(args.verifier).strip().lower() != "none":
            vp = Path(args.verifier)
            if not vp.is_absolute():
                vp = REPO_ROOT / vp
            if not vp.is_file():
                vp = ensure_checkpoint(args.verifier, repo_root=REPO_ROOT)
            verifier_model = SpectralPeptideVerifier.load(vp, device=device)

    max_batches = args.max_batches if args.max_batches is not None else (None if args.input else 1)
    out_fmt = "kv"
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".csv":
            out_fmt = "csv"
            out_path.write_text("sample,spectrum_id,predicted_length,score,sequence\n")
        elif out_path.suffix.lower() == ".tsv":
            out_fmt = "tsv"
            out_path.write_text("sample\tspectrum_id\tpredicted_length\tscore\tsequence\n")
        else:
            out_path.write_text("")

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        (
            mz_array,
            intensity_array,
            precursor_mass,
            precursor_charge,
            _sequence,
            mz_complementary,
            _length,
            _padded_mask,
            spectrum_mask,
        ) = move_batch_to_device(batch, device)

        if args.flow_pmc:
            from data.data import parse_peptide
            from inference.flow_pmc import decode_batch_flow_pmc

            out = decode_batch_flow_pmc(
                mz_arr=mz_array,
                int_arr=intensity_array,
                p_mass=precursor_mass,
                p_chg=precursor_charge,
                mz_comp=mz_complementary,
                spec_mask=spectrum_mask,
                spectrum_encoder=spectrum_encoder,
                length_predictor=length_predictor,
                decoder=decoder,
                guidance=guidance,
                reachability_dp=reachability_dp,
                pmc_decoder=pmc_decoder,
                vocab=vocabulary,
                mass_info=mass_info,
                scheduler_fn=cosine_scheduler,
                reranker=reranker_model,
                verifier=verifier_model,
                num_steps=args.num_steps,
                top_k_lengths=args.top_k_lengths,
                num_samples_per_length=args.num_samples_per_length,
                max_anchor_frac=args.max_anchor_frac,
                knapsack_tol_da=args.knapsack_tol_da,
                decoding_strategy=args.decoding_strategy,
                guidance_scale=args.guidance_scale,
                trypsin_prior=args.trypsin_prior,
                use_loo_gibbs=args.loo_gibbs,
            )
            sequences = out["predictions"]
            scores = out["scores"]
            predicted_lengths = [len(parse_peptide(s)) for s in sequences]
        else:
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(device.type == "cuda"),
            ):
                _token_ids, predicted_lengths, sequences, scores = predict_peptide(
                    mz_array=mz_array,
                    intensity_array=intensity_array,
                    precursor_mass=precursor_mass,
                    precursor_charge=precursor_charge,
                    mz_complementary=mz_complementary,
                    spectrum_mask=spectrum_mask,
                    vocabulary=vocabulary,
                    spectrum_encoder=spectrum_encoder,
                    length_predictor=length_predictor,
                    decoder=decoder,
                    guidance=guidance,
                    scheduler=cosine_scheduler,
                    num_steps=args.num_steps,
                    noising_scheme=args.noising_scheme,
                    guidance_scale=args.guidance_scale,
                    top_k_lengths=args.top_k_lengths,
                    num_samples_per_length=args.num_samples_per_length,
                    alpha=args.alpha,
                    beta=args.beta,
                    decoding_strategy=args.decoding_strategy,
                    temperature=args.temperature,
                    eta=args.eta,
                    use_knapsack_filter=args.knapsack_filter,
                    knapsack_tol_da=args.knapsack_tol_da,
                    use_peak_evidence=args.peak_evidence,
                    trypsin_prior=args.trypsin_prior,
                    hybrid_beam=args.hybrid_beam,
                    reranker=reranker_model,
                    return_scores=True,
                )

        for idx, sequence in enumerate(sequences):
            global_idx = batch_idx * args.batch_size + idx
            spec_id = (
                loader.dataset.spectrum_ids[global_idx]
                if hasattr(loader.dataset, "spectrum_ids") and global_idx < len(loader.dataset.spectrum_ids)
                else f"sample_{global_idx}"
            )
            sc_val = float(scores[idx]) if scores is not None else 0.0
            out_line = (
                f"sample={global_idx}\t"
                f"predicted_length={int(predicted_lengths[idx])}\t"
                f"score={sc_val:.4f}\t"
                f"sequence={sequence}"
            )
            print(out_line)
            if args.output:
                import csv
                with open(args.output, "a", newline="") as f_out:
                    if out_fmt == "csv":
                        csv.writer(f_out).writerow([global_idx, spec_id, int(predicted_lengths[idx]), f"{sc_val:.4f}", sequence])
                    elif out_fmt == "tsv":
                        csv.writer(f_out, delimiter="\t").writerow([global_idx, spec_id, int(predicted_lengths[idx]), f"{sc_val:.4f}", sequence])
                    else:
                        f_out.write(out_line + "\n")


if __name__ == "__main__":
    main()
