import gzip
import os
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import gradio as gr
import pyteomics.mgf

try:
    import spaces
except ImportError:
    class _MockSpaces:
        def GPU(self, *args, **kwargs):
            def decorator(fn):
                return fn
            return decorator
    spaces = _MockSpaces()

# Ensure root and src/ are in sys.path
ROOT_DIR = Path(__file__).resolve().parent
for p in [str(ROOT_DIR), str(ROOT_DIR / "src"), str(ROOT_DIR.parent.parent), str(ROOT_DIR.parent.parent / "src")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from huggingface_hub import hf_hub_download

from data.constants import AA_MASSES_DICT, M_H, M_H2O
from data.data import build_vocabulary, parse_peptide, to_unimod_sequence
from flow_matching.scheduler import cosine_scheduler
from inference.flow_pmc import build_mass_tables, decode_batch_flow_pmc
from inference.knapsack_dp import ExactReachabilityDP
from inference.pmc_dp import ExactPMCDecoder
from inference.predict import predict_peptide
from inference.reranker import CandidateReranker
from model.spectral_verifier import SpectralPeptideVerifier
from train.factory import build_models
from train.io import load_checkpoint, load_models_from_checkpoint

# Global device and cached model instances
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CACHED_MODELS = {}
CACHED_AUX = {}
HF_MODEL_REPO = os.environ.get("DFM_HF_MODEL_REPO", "joelinator/dflow-novo-model")
CANONICAL_CKPT = "dfm_massive_kb_v3_final_ema.ckpt"
FALLBACK_CKPT = "dfm_massive_kb.ckpt"
VOCAB_FILENAME = "vocabulary.json"

DEFAULT_CHOICE = "DFlowNovo v3 (MassIVE-KB 28.5M, Rao-Blackwellized + WSD EMA)"
MODEL_CHOICES = {
    DEFAULT_CHOICE: "dfm_massive_kb_v3_final_ema.ckpt",
    "DFlowNovo v1 (MassIVE-KB Base)": "dfm_massive_kb.ckpt",
}

DECODE_MODES = [
    "Flow-PMC + Symmetric Verifier (C=16, Best Accuracy)",
    "Fast Greedy KnapsackDP (C=1, Fastest on CPU)",
]


def get_model(ckpt_name=CANONICAL_CKPT, target_device=None):
    """Load model weights and vocabulary, with local cache and Hub fallback."""
    global CACHED_MODELS
    if target_device is None:
        target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(target_device, str):
        target_device = torch.device(target_device)

    cache_key = (ckpt_name, target_device.type)
    if cache_key in CACHED_MODELS:
        return CACHED_MODELS[cache_key]

    other_type = "cpu" if target_device.type == "cuda" else "cuda"
    if (ckpt_name, other_type) in CACHED_MODELS:
        enc, lp, dec, guid, vocab = CACHED_MODELS[(ckpt_name, other_type)]
        enc = enc.to(target_device)
        lp = lp.to(target_device)
        dec = dec.to(target_device)
        if guid is not None:
            guid = guid.to(target_device)
        CACHED_MODELS[cache_key] = (enc, lp, dec, guid, vocab)
        return CACHED_MODELS[cache_key]

    # 1. Resolve checkpoint path
    env_ckpt = os.environ.get("CHECKPOINT")
    local_candidates = [
        Path(env_ckpt) if env_ckpt else None,
        ROOT_DIR / ckpt_name,
        ROOT_DIR / "checkpoints" / ckpt_name,
        ROOT_DIR.parent.parent / "models" / ckpt_name,
        ROOT_DIR.parent.parent / "models" / "frozen_production_model.ckpt",
        ROOT_DIR.parent.parent / "models" / "dfm_massive_kb.ckpt",
        ROOT_DIR.parent.parent / "artifacts" / "dfm_length_weighted_10ep" / "checkpoints" / "best-joint-gen-exact-epoch=01-exact=0.4746.ckpt",
        ROOT_DIR.parent.parent / "artifacts" / "dfm_joint_balanced_30ep" / "checkpoints" / "dfm_balanced_best.ckpt",
        ROOT_DIR / "checkpoints" / FALLBACK_CKPT,
        ROOT_DIR / FALLBACK_CKPT,
        ROOT_DIR.parent.parent / "artifacts" / "ptm_extended_warmstart" / FALLBACK_CKPT,
    ]
    ckpt_path = None
    for cand in local_candidates:
        if cand is not None and cand.exists():
            ckpt_path = str(cand)
            print(f"Loading checkpoint from local path: {ckpt_path}")
            break

    if ckpt_path is None:
        hf_token = os.environ.get("HF_TOKEN")
        print(f"Downloading checkpoint from Hugging Face Hub: {HF_MODEL_REPO}/{ckpt_name}...")
        try:
            ckpt_path = hf_hub_download(repo_id=HF_MODEL_REPO, filename=ckpt_name, token=hf_token)
        except Exception as e:
            print(f"Failed to download {ckpt_name}: {e}. Falling back to {FALLBACK_CKPT}...")
            ckpt_path = hf_hub_download(repo_id=HF_MODEL_REPO, filename=FALLBACK_CKPT, token=hf_token)
        print(f"Downloaded checkpoint to: {ckpt_path}")

    # 2. Instantiate model architecture and load weights
    ckpt = load_checkpoint(ckpt_path, map_location=target_device)
    vocab = ckpt.get("vocabulary") or build_vocabulary(include_ptms=True)
    enc, lp, dec, guid = build_models(vocab, target_device, model_cfg=ckpt.get("model_cfg"))
    load_models_from_checkpoint(ckpt, enc, lp, dec, guid, use_ema=True)
    enc.eval().to(target_device)
    lp.eval().to(target_device)
    dec.eval().to(target_device)
    if guid is not None:
        guid.eval().to(target_device)

    CACHED_MODELS[cache_key] = (enc, lp, dec, guid, vocab)
    return CACHED_MODELS[cache_key]


def get_flow_pmc_aux(vocab: dict, num_out_classes: int, target_device: torch.device):
    key = target_device.type
    if key in CACHED_AUX:
        return CACHED_AUX[key]

    hf_token = os.environ.get("HF_TOKEN")

    def _resolve_aux(fname: str) -> str:
        for cand in [ROOT_DIR / fname, ROOT_DIR / "models" / fname, ROOT_DIR.parent.parent / "models" / fname]:
            if cand.exists():
                return str(cand)
        return hf_hub_download(repo_id=HF_MODEL_REPO, filename=fname, token=hf_token)

    verif_path = _resolve_aux("spectral_verifier.pt")
    rerank_path = _resolve_aux("reranker_flow_pmc.pt")
    verifier = SpectralPeptideVerifier.load(verif_path, device=target_device)
    reranker = CandidateReranker.load(rerank_path, device=target_device)
    reach_dp = ExactReachabilityDP.get_default(device=target_device, tol_da=0.10)
    pmc_dp = ExactPMCDecoder(
        vocabulary=vocab,
        num_output_classes=num_out_classes,
        bin_size=0.01,
        max_len=50,
        device=target_device,
    )
    mass_info = build_mass_tables(vocab, num_out_classes, target_device)
    CACHED_AUX[key] = (reach_dp, pmc_dp, mass_info, verifier, reranker)
    return CACHED_AUX[key]


def parse_mgf_stream(stream):
    """Parse spectra from an open text stream in Mascot Generic Format (MGF) using standard pyteomics."""
    spectra = []
    for idx, spec in enumerate(pyteomics.mgf.read(stream, use_index=False)):
        params = spec.get("params", {})
        title = params.get("title", f"scan_{idx + 1}")
        pepmass = params.get("pepmass")
        if pepmass is None:
            continue
        if isinstance(pepmass, (list, tuple)):
            precursor_mz = float(pepmass[0])
        else:
            precursor_mz = float(pepmass)

        charge_val = params.get("charge", 2)
        if isinstance(charge_val, (list, tuple)):
            charge_val = charge_val[0]
        try:
            charge = int(str(charge_val).rstrip("+-"))
        except (ValueError, TypeError):
            charge = 2

        precursor_mass = precursor_mz * charge - charge * M_H
        mz_arr = spec.get("m/z array")
        intens_arr = spec.get("intensity array")

        if mz_arr is not None and len(mz_arr) > 0:
            target_seq = params.get("seq", "")
            if not target_seq:
                parts = title.split("_")
                if len(parts) >= 2 and parts[-1].isalpha():
                    target_seq = parts[-1]

            spectra.append(
                {
                    "title": title,
                    "sequence": target_seq,
                    "precursor_mz": float(precursor_mz),
                    "precursor_mass": float(precursor_mass),
                    "precursor_charge": int(charge),
                    "mz_array": np.array(mz_arr, dtype=np.float32),
                    "intensity_array": np.array(intens_arr, dtype=np.float32),
                }
            )
    return spectra


def load_spectra_file(file_path):
    """Load spectra from a file using pyteomics, automatically detecting gzip compression (.mgz / .mgf.gz)."""
    with open(file_path, "rb") as f:
        magic = f.read(2)
    if magic == b"\x1f\x8b":
        with gzip.open(file_path, "rt", encoding="utf-8", errors="replace") as f:
            return parse_mgf_stream(f)
    else:
        with open(file_path, "rt", encoding="utf-8", errors="replace") as f:
            return parse_mgf_stream(f)


def _do_sequencing(
    spectrum_file,
    model_choice: str = DEFAULT_CHOICE,
    decode_mode: str = DECODE_MODES[0],
    max_spectra: int = 25,
    num_steps: int = 5,
    top_k_lengths: int = 4,
    guidance_scale: float = 1.0,
    beta_frag: float = 0.5,
    trypsin_prior: bool = False,
    device_override: str = None,
    progress=gr.Progress(track_tqdm=True),
):
    """Core sequencing engine: parses uploaded .mgz/.mgf, runs de novo sequencing on specified device."""
    if spectrum_file is None:
        raise gr.Error("Please upload a .mgz or .mgf file first.")

    if device_override:
        curr_device = torch.device(device_override)
    else:
        curr_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_name = MODEL_CHOICES.get(str(model_choice), CANONICAL_CKPT)
    if progress:
        progress(0.05, desc=f"Loading DFlowNovo model ({ckpt_name})...")
    enc, lp, dec, guid, vocab = get_model(ckpt_name, target_device=curr_device)

    if progress:
        progress(0.15, desc="Parsing mass spectrometry file...")
    file_path = spectrum_file.name if hasattr(spectrum_file, "name") else str(spectrum_file)
    spectra = load_spectra_file(file_path)

    if not spectra:
        raise gr.Error(
            "No valid MS/MS spectra found in the uploaded file. Please ensure the file adheres to standard MGF / MGZ format."
        )

    total_in_file = len(spectra)
    if total_in_file > max_spectra:
        spectra = spectra[:max_spectra]

    n_samples = len(spectra)
    batch_size = 16 if curr_device.type == "cpu" else 64
    results = []

    if progress:
        progress(0.25, desc=f"Sequencing {n_samples} spectra on {curr_device.type.upper()}...")
    t0 = time.time()

    for start_idx in range(0, n_samples, batch_size):
        end_idx = min(start_idx + batch_size, n_samples)
        batch_spectra = spectra[start_idx:end_idx]
        cur_b = len(batch_spectra)

        top_k = 400
        mz_tensors = []
        intens_tensors = []
        prec_masses = []
        prec_charges = []
        batch_titles = []
        batch_orig_mzs = []

        for s in batch_spectra:
            mz_arr = torch.tensor(s["mz_array"], dtype=torch.float32)
            intens_arr = torch.tensor(s["intensity_array"], dtype=torch.float32)
            pm = s["precursor_mass"]
            pc = s["precursor_charge"]

            # Remove precursor peak
            keep = (mz_arr - s["precursor_mz"]).abs() > 1.5
            mz_arr = mz_arr[keep]
            intens_arr = intens_arr[keep]

            # Top-k peaks
            k = min(top_k, intens_arr.shape[0])
            if k > 0:
                intens_arr, indices = torch.topk(intens_arr, k)
                mz_arr = mz_arr[indices]

            batch_titles.append(s["title"])
            batch_orig_mzs.append(s["precursor_mz"])
            prec_masses.append(pm)
            prec_charges.append(pc)
            mz_tensors.append(mz_arr)
            intens_tensors.append(intens_arr)

        # Pad to max peaks
        max_p = max(len(m) for m in mz_tensors)
        padded_mz = torch.zeros((cur_b, max_p), dtype=torch.float32, device=curr_device)
        padded_intens = torch.zeros((cur_b, max_p), dtype=torch.float32, device=curr_device)
        padded_mask = torch.ones((cur_b, max_p), dtype=torch.bool, device=curr_device)

        for i in range(cur_b):
            n = len(mz_tensors[i])
            padded_mz[i, :n] = mz_tensors[i].to(curr_device)
            padded_intens[i, :n] = intens_tensors[i].to(curr_device)
            padded_mask[i, :n] = False

        t_prec_mass = torch.tensor(prec_masses, dtype=torch.float32, device=curr_device)
        t_prec_charge = torch.tensor(prec_charges, dtype=torch.long, device=curr_device)
        t_mz_comp = t_prec_mass.unsqueeze(-1) + 2 * M_H - padded_mz

        use_flow_pmc = str(decode_mode).startswith("Flow-PMC") and ckpt_name == CANONICAL_CKPT
        with torch.no_grad():
            if use_flow_pmc:
                reach_dp, pmc_dp, mass_info, verifier, reranker = get_flow_pmc_aux(
                    vocab, dec.head.weight.shape[0], curr_device
                )
                out = decode_batch_flow_pmc(
                    mz_arr=padded_mz,
                    int_arr=padded_intens,
                    p_mass=t_prec_mass,
                    p_chg=t_prec_charge,
                    mz_comp=t_mz_comp,
                    spec_mask=padded_mask,
                    spectrum_encoder=enc,
                    length_predictor=lp,
                    decoder=dec,
                    guidance=guid,
                    reachability_dp=reach_dp,
                    pmc_decoder=pmc_dp,
                    vocab=vocab,
                    mass_info=mass_info,
                    scheduler_fn=cosine_scheduler,
                    reranker=reranker,
                    verifier=verifier,
                    num_steps=int(num_steps),
                    top_k_lengths=int(top_k_lengths),
                    num_samples_per_length=4,
                    max_anchor_frac=0.72,
                    knapsack_tol_da=0.10,
                    guidance_scale=float(guidance_scale),
                    trypsin_prior=bool(trypsin_prior),
                    use_loo_gibbs=True,
                )
                seqs = out["predictions"]
                scores = out["scores"]
                lengths = [len(parse_peptide(sq)) for sq in seqs]
            else:
                x_t, lengths, seqs, scores = predict_peptide(
                    mz_array=padded_mz,
                    intensity_array=padded_intens,
                    precursor_mass=t_prec_mass,
                    precursor_charge=t_prec_charge,
                    mz_complementary=t_mz_comp,
                    spectrum_mask=padded_mask,
                    vocabulary=vocab,
                    spectrum_encoder=enc,
                    length_predictor=lp,
                    decoder=dec,
                    guidance=guid,
                    scheduler=cosine_scheduler,
                    num_steps=int(num_steps),
                    top_k_lengths=int(top_k_lengths),
                    guidance_scale=float(guidance_scale),
                    beta=float(beta_frag),
                    trypsin_prior=bool(trypsin_prior),
                    return_scores=True,
                )

        for i in range(cur_b):
            seq = seqs[i]
            tokens = parse_peptide(seq)
            calc_mass = sum(AA_MASSES_DICT.get(t, 0.0) for t in tokens) + M_H2O
            delta_da = calc_mass - prec_masses[i]
            delta_ppm = (delta_da / max(prec_masses[i], 1.0)) * 1e6
            unimod_seq = to_unimod_sequence(seq)

            results.append(
                {
                    "Scan / Title": batch_titles[i],
                    "Predicted Sequence": seq,
                    "UNIMOD Sequence": unimod_seq,
                    "Confidence Score": round(float(scores[i]), 4),
                    "Precursor m/z": round(float(batch_orig_mzs[i]), 4),
                    "Precursor Mass (Da)": round(float(prec_masses[i]), 4),
                    "Calculated Mass (Da)": round(float(calc_mass), 4),
                    "Delta Mass (Da)": round(float(delta_da), 4),
                    "Delta Mass (ppm)": round(float(delta_ppm), 1),
                    "Charge": int(prec_charges[i]),
                    "Length": int(lengths[i]),
                }
            )

        done_so_far = len(results)
        pct = 0.25 + 0.70 * (done_so_far / n_samples)
        if progress:
            progress(pct, desc=f"Sequenced {done_so_far}/{n_samples} spectra...")

    total_time = time.time() - t0
    throughput = n_samples / max(total_time, 0.001)

    df = pd.DataFrame(results)

    # Export CSV & TSV
    csv_file = tempfile.NamedTemporaryFile(delete=False, suffix=".csv", prefix="dflownovo_predictions_")
    tsv_file = tempfile.NamedTemporaryFile(delete=False, suffix=".tsv", prefix="dflownovo_predictions_")
    df.to_csv(csv_file.name, index=False)
    df.to_csv(tsv_file.name, sep="\t", index=False)
    csv_file.close()
    tsv_file.close()

    mean_score = df["Confidence Score"].mean() if not df.empty else 0.0
    mean_abs_ppm = df["Delta Mass (ppm)"].abs().mean() if not df.empty else 0.0

    summary_md = f"""
### 📊 Sequencing Run Complete
- **Model Checkpoint**: `{ckpt_name}`
- **Spectra Processed**: **{n_samples}** (out of {total_in_file} in file)
- **Runtime**: **{total_time:.2f} s** (**{throughput:.1f} spectra/sec** on `{curr_device.type.upper()}`)
- **Mean Confidence Score**: **{mean_score:.3f}**
- **Mean Precursor Mass Error**: **{mean_abs_ppm:.1f} ppm**
"""
    return summary_md, df, csv_file.name, tsv_file.name


@spaces.GPU(duration=15)
def _run_sequencing_gpu(*args, **kwargs):
    return _do_sequencing(*args, device_override="cuda", **kwargs)


def run_sequencing(*args, **kwargs):
    try:
        return _run_sequencing_gpu(*args, **kwargs)
    except Exception as e:
        err_msg = str(e)
        if "ZeroGPU" in err_msg or "quota" in err_msg.lower() or "cuda" in err_msg.lower():
            print(f"ZeroGPU unavailable or quota reached ({e}). Running on CPU fallback...")
            return _do_sequencing(*args, device_override="cpu", **kwargs)
        raise


# Gradio Web UI Layout
custom_css = """
.gradio-container { max-width: 1200px !important; margin: auto; }
"""

with gr.Blocks(title="DFlowNovo: De Novo Peptide Sequencing") as demo:
    gr.HTML("<style>.gradio-container { max-width: 1200px !important; margin: auto; }</style>")
    gr.Markdown(
        """
        # 🧬 DFlowNovo: De Novo Peptide Sequencing
        Fast *de novo* peptide sequencing from tandem mass spectrometry (MS/MS) using discrete flow matching over Continuous-Time Markov Chains (CTMC).
        Upload an **`.mgz`** or **`.mgf`** mass spectrometry file to predict peptide sequences with fast parallel decoding and dynamic programming reachability constraints.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📂 Input Spectrum & Configuration")
            input_file = gr.File(
                label="Upload .mgz, .mgf, or .mgf.gz file",
                file_types=[".mgz", ".mgf", ".gz", ".txt"],
                type="filepath",
            )

            model_dropdown = gr.Dropdown(
                choices=list(MODEL_CHOICES.keys()),
                value=DEFAULT_CHOICE,
                label="Model Checkpoint",
                info="Select the pretrained DFlowNovo checkpoint.",
            )

            mode_dropdown = gr.Dropdown(
                choices=DECODE_MODES,
                value=DECODE_MODES[0],
                label="Decoding Pipeline",
                info="Flow-PMC + Verifier (C=16) maximizes accuracy; Greedy KnapsackDP (C=1) is fastest on CPU.",
            )

            max_spec_slider = gr.Slider(
                label="Maximum Spectra to Sequence",
                minimum=1,
                maximum=250,
                value=10,
                step=1,
                info="Limit the number of spectra processed per submission.",
            )

            with gr.Accordion("Inference Parameters", open=False):
                num_steps_slider = gr.Slider(
                    label="Flow Matching Steps (K)",
                    minimum=1,
                    maximum=20,
                    value=5,
                    step=1,
                    info="Number of discrete unmasking steps (default: K=5).",
                )
                top_k_slider = gr.Slider(
                    label="Top-k Length Candidates",
                    minimum=1,
                    maximum=8,
                    value=4,
                    step=1,
                    info="KnapsackDP-reachable lengths evaluated in parallel (default: 4).",
                )
                guidance_slider = gr.Slider(
                    label="Classifier-Free Guidance Scale",
                    minimum=1.0,
                    maximum=2.5,
                    value=1.0,
                    step=0.1,
                    info="Spectral conditioning guidance multiplier (default: 1.0).",
                )
                beta_slider = gr.Slider(
                    label="Fragment Matching Weight (Greedy Mode)",
                    minimum=0.0,
                    maximum=1.0,
                    value=0.5,
                    step=0.05,
                    info="Weight of theoretical b/y ion matching in standalone greedy mode.",
                )
                trypsin_checkbox = gr.Checkbox(
                    label="Apply Trypsin Cleavage Prior (C-terminal K/R)",
                    value=False,
                )

            run_btn = gr.Button("Run De Novo Sequencing", variant="primary", size="lg")

            # Built-in sample file for 1-click testing
            sample_path = ROOT_DIR / "sample_spectra.mgz"
            if not sample_path.exists():
                sample_path = ROOT_DIR / "sample_spectra.mgf"
            if sample_path.exists():
                gr.Examples(
                    examples=[
                        [str(sample_path), DEFAULT_CHOICE, DECODE_MODES[0], 5, 5, 4, 1.0, 0.5, False],
                    ],
                    inputs=[
                        input_file,
                        model_dropdown,
                        mode_dropdown,
                        max_spec_slider,
                        num_steps_slider,
                        top_k_slider,
                        guidance_slider,
                        beta_slider,
                        trypsin_checkbox,
                    ],
                    label="Clickable Sample Spectra",
                )

        with gr.Column(scale=2):
            summary_output = gr.Markdown("### Sequencing Run Summary\n*Submit a file or click the sample below to run sequencing.*")
            table_output = gr.DataFrame(
                label="Predicted Peptide Sequences & Mass Spectrometry Metrics",
                interactive=False,
                wrap=True,
            )
            with gr.Row():
                csv_download = gr.File(label="Download Results as CSV", interactive=False)
                tsv_download = gr.File(label="Download Results as TSV", interactive=False)

    run_btn.click(
        fn=run_sequencing,
        inputs=[
            input_file,
            model_dropdown,
            mode_dropdown,
            max_spec_slider,
            num_steps_slider,
            top_k_slider,
            guidance_slider,
            beta_slider,
            trypsin_checkbox,
        ],
        outputs=[summary_output, table_output, csv_download, tsv_download],
    )

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DFlowNovo Gradio Web Interface")
    parser.add_argument("--host", default="0.0.0.0", help="Host interface")
    parser.add_argument("--port", type=int, default=7860, help="Port to listen on")
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link")
    cli_args = parser.parse_args()

    demo.launch(server_name=cli_args.host, server_port=cli_args.port, share=cli_args.share)
