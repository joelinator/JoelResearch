#!/usr/bin/env python3
"""
Leak-Free MassIVE-KB Calibration & Export for DFlowNovo Flow-PMC + SpectralPeptideVerifier + LOO Gibbs.

Strictly Zero Nine-Species Exposure:
  - `SpectralPeptideVerifier` weights are pretrained on `MassIVE-KB train_000..035`.
  - Candidate rerankers (`reranker_flow_pmc.pt`, `reranker_flow_pmc_39feat.pt`, `linear16`, `mlp16`,
    `with_trypsin`) and the 5 Leave-One-Out (`t -> 1`) Isomer Gibbs calibration scalars (3 log-odds
    weights, intercept, and probability cutoff) are fit exclusively on `MassIVE-KB test_001..006`
    (with 3.5 ppm & 6.0 ppm Orbitrap MS1 jitter) and evaluated on `MassIVE-KB test_007` (overall +
    strictly peptide-disjoint subset).
  - If pre-extracted candidate/feature caches do not exist yet, this script extracts them end-to-end
    directly from `MassIVE-KB test_001..007` using `decode_batch_flow_pmc` (zero external cache scripts needed).
  - All exported checkpoints deserialize safely under `torch.load(..., weights_only=True)`.
"""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path = [p for p in sys.path if p != str(Path(__file__).resolve().parent)]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from data.constants import AA_MASSES_DICT, M_H, N_TERM_MODIFICATIONS
from data.data import build_vocabulary, canonicalize_peptide, parse_peptide, spectrum_collate
from data.massive_kb import ensure_shards_available, load_and_preprocess_shards
from flow_matching.scheduler import cosine_scheduler, inverse_cosine_scheduler
from inference.flow_pmc import build_mass_tables, decode_batch_flow_pmc
from inference.knapsack_dp import ExactReachabilityDP
from inference.pmc_dp import ExactPMCDecoder
from inference.predict import compute_terminal_prior, decode_tokens
from inference.reranker import (
    CONTRASTIVE_FEATURE_NAMES,
    MASS_OK_COL,
    CandidateReranker,
    extract_candidate_features,
)
from model.spectral_verifier import SpectralPeptideVerifier
from train.factory import build_models
from train.io import (
    ensure_checkpoint,
    infer_model_config_from_checkpoint,
    load_checkpoint,
    load_models_from_checkpoint,
    resolve_default_checkpoint,
)


def il_key(s: str) -> str:
    return canonicalize_peptide(s).replace("I", "L")


def il_match(pred: str, target: str) -> bool:
    return il_key(pred) == il_key(target)


def pick_predictions(records: list[dict], scores_2d: np.ndarray, mok_2d: np.ndarray) -> tuple[list[str], np.ndarray]:
    hok = mok_2d.any(axis=-1, keepdims=True)
    gated = np.where(hok & (~mok_2d), scores_2d - 1e6, scores_2d)
    best_j = gated.argmax(axis=-1)
    preds = [records[i]["candidates"][int(best_j[i])] for i in range(len(records))]
    conf = gated[np.arange(len(records)), best_j].astype(np.float32)
    return preds, conf


@torch.no_grad()
def compute_trypsin_term_bonus_for_split(
    loader: DataLoader,
    records: list[dict],
    vocab: dict[str, int],
    device: torch.device,
) -> np.ndarray:
    N = len(records)
    M = len(records[0]["candidates"])
    pad_id = vocab["<pad>"]
    out = np.zeros((N, M), dtype=np.float32)
    offset = 0
    for batch in loader:
        mz_arr, _int_arr, _pm, _pc, _, _mc, _, _, spec_mask = batch
        B = int(mz_arr.shape[0])
        sub = records[offset : offset + B]
        tok_lists = []
        lens_list = []
        for rec in sub:
            for c_s in rec["candidates"]:
                tks = [vocab[t] for t in parse_peptide(c_s) if t in vocab] or [vocab["A"]]
                tok_lists.append(tks)
                lens_list.append(len(tks))
        L_max = max(max(lens_list), 2)
        x_c = torch.full((B * M, L_max), pad_id, dtype=torch.long, device=device)
        for idx, tks in enumerate(tok_lists):
            x_c[idx, : len(tks)] = torch.tensor(tks, dtype=torch.long, device=device)
        c_lens = torch.tensor(lens_list, dtype=torch.long, device=device)
        mz_exp = mz_arr.to(device, non_blocking=True).repeat_interleave(M, dim=0)
        sm_exp = spec_mask.to(device, non_blocking=True).repeat_interleave(M, dim=0)
        tb = compute_terminal_prior(
            x_t=x_c,
            cand_lengths=c_lens,
            vocabulary=vocab,
            enzyme="trypsin",
            mz_array_exp=mz_exp,
            spectrum_mask_exp=sm_exp,
        )
        out[offset : offset + B] = tb.view(B, M).cpu().numpy()
        offset += B
    return out


@torch.no_grad()
def extract_pure_neural_gibbs_3feat(
    *,
    loader: DataLoader,
    chosen_seqs: list[str],
    targets: list[str],
    spectrum_encoder,
    guidance,
    decoder,
    verifier: SpectralPeptideVerifier,
    vocab: dict[str, int],
    full_mass_table: torch.Tensor,
    nterm_ids: list[int],
    device: torch.device,
    ms1_jitter_ppm: float = 3.5,
    jitter_seed: int = 2027,
) -> dict:
    pad_id = vocab["<pad>"]
    mask_id = vocab.get("<mask_token>", vocab.get("<mask>"))
    d_id, nd_id = vocab["D"], vocab["N(deam)"]
    e_id, qd_id = vocab["E"], vocab["Q(deam)"]
    deam_set = {d_id, nd_id, e_id, qd_id}

    def _collapse_iso(toks: list[str]) -> list[str]:
        mp = {"I": "L", "N(deam)": "D", "Q(deam)": "E"}
        return [mp.get(t, t) for t in toks]

    jitter_gen = torch.Generator(device="cpu").manual_seed(jitter_seed)
    parsed = [parse_peptide(s) for s in chosen_seqs]

    spec_idx_out: list[int] = []
    pos_out: list[int] = []
    is_q_out: list[int] = []
    X_out: list[list[float]] = []
    y_out: list[int] = []

    offset = 0
    for batch in loader:
        mz_array, intensity_array, precursor_mass, precursor_charge, _, mz_complementary, _, _, spectrum_mask = batch
        B = int(mz_array.shape[0])
        if ms1_jitter_ppm > 0.0:
            ppm_noise = torch.randn(precursor_mass.shape, generator=jitter_gen, dtype=torch.float32) * float(ms1_jitter_ppm)
            precursor_mass = precursor_mass.float() * (1.0 + ppm_noise * 1e-6)
            mz_complementary = precursor_mass.unsqueeze(1) + 2.0 * M_H - mz_array.float()

        b_loc: list[int] = []
        b_glob: list[int] = []
        b_pos: list[int] = []
        b_is_q: list[int] = []
        b_acid: list[list[int]] = []
        b_deam: list[list[int]] = []
        b_mask: list[list[int]] = []
        b_lbl: list[int] = []

        for i in range(B):
            g_idx = offset + i
            ptoks = parsed[g_idx]
            tids = [vocab[t] for t in ptoks if t in vocab]
            if len(tids) != len(ptoks) or not tids:
                continue
            loci = [p for p, tid in enumerate(tids) if tid in deam_set]
            if not loci:
                continue
            tgt_toks = parse_peptide(targets[g_idx])
            bb_ok = len(tgt_toks) == len(ptoks) and _collapse_iso(ptoks) == _collapse_iso(tgt_toks)
            for p in loci:
                tid = tids[p]
                is_q = 1 if tid in (e_id, qd_id) else 0
                aid = e_id if is_q else d_id
                did = qd_id if is_q else nd_id
                sa, sd, sm = list(tids), list(tids), list(tids)
                sa[p] = aid
                sd[p] = did
                sm[p] = mask_id
                b_loc.append(i)
                b_glob.append(g_idx)
                b_pos.append(p)
                b_is_q.append(is_q)
                b_acid.append(sa)
                b_deam.append(sd)
                b_mask.append(sm)
                b_lbl.append((1 if tgt_toks[p] in ("N(deam)", "Q(deam)") else 0) if bb_ok else -1)

        if b_loc:
            mz_d = mz_array.to(device, non_blocking=True)
            int_d = intensity_array.to(device, non_blocking=True)
            pm_d = precursor_mass.to(device, non_blocking=True)
            pc_d = precursor_charge.to(device, non_blocking=True)
            mc_d = mz_complementary.to(device, non_blocking=True)
            sm_d = spectrum_mask.to(device, non_blocking=True)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, spec_peaks, peak_mask = spectrum_encoder(mz_d, mc_d, int_d, sm_d)
                cond_base = guidance(spec_peaks, guidance_prob=0.0, need_guidance=False)

            Q = len(b_loc)
            L_max = max(max(len(s) for s in b_mask), 2)
            sp_t = torch.tensor(b_loc, dtype=torch.long, device=device)
            len_t = torch.tensor([len(s) for s in b_mask], dtype=torch.long, device=device)

            seq_m_t = torch.full((Q, L_max), pad_id, dtype=torch.long, device=device)
            seq_0_t = torch.full((Q, L_max), mask_id, dtype=torch.long, device=device)
            seq_a_t = torch.full((Q, L_max), pad_id, dtype=torch.long, device=device)
            seq_d_t = torch.full((Q, L_max), pad_id, dtype=torch.long, device=device)
            act_t = torch.zeros((Q, L_max), dtype=torch.bool, device=device)
            t_loo = torch.zeros(Q, dtype=torch.float32, device=device)

            for q in range(Q):
                Lq = len(b_mask[q])
                seq_m_t[q, :Lq] = torch.tensor(b_mask[q], dtype=torch.long, device=device)
                seq_0_t[q, Lq:] = pad_id
                seq_a_t[q, :Lq] = torch.tensor(b_acid[q], dtype=torch.long, device=device)
                seq_d_t[q, :Lq] = torch.tensor(b_deam[q], dtype=torch.long, device=device)
                act_t[q, :Lq] = True
                fc = max(0.05, min(0.985, 1.0 - 1.0 / max(1.0, float(Lq))))
                t_loo[q] = float(inverse_cosine_scheduler(torch.tensor(fc)).item())

            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits_loo = decoder(t_loo, pm_d[sp_t], pc_d[sp_t], cond_base[sp_t], seq_m_t, len_t, peak_mask[sp_t], ~act_t)
                logits_t0 = decoder(
                    torch.zeros_like(t_loo), pm_d[sp_t], pc_d[sp_t], cond_base[sp_t], seq_0_t, len_t, peak_mask[sp_t], ~act_t
                )
                ver_out = verifier.forward_candidates(
                    seq_tokens=torch.cat([seq_a_t, seq_d_t], dim=0),
                    active_mask=torch.cat([act_t, act_t], dim=0),
                    spec_idx=torch.cat([sp_t, sp_t], dim=0),
                    spec_peaks_emb=spec_peaks,
                    spec_peak_mask=peak_mask,
                    mz_arr=mz_d,
                    int_arr=int_d,
                    p_mass=pm_d,
                    p_chg=pc_d,
                    full_mass_table=full_mass_table,
                    nterm_ids=nterm_ids,
                    grouped_m=0,
                )

            lp_loo = F.log_softmax(logits_loo.float(), dim=-1).cpu().numpy()
            lp_t0 = F.log_softmax(logits_t0.float(), dim=-1).cpu().numpy()
            v_2q = ver_out["verif_logit"].float().cpu().numpy()
            v_acid, v_deam = v_2q[:Q], v_2q[Q:]

            for q in range(Q):
                p = b_pos[q]
                is_q = b_is_q[q]
                aid = e_id if is_q else d_id
                did = qd_id if is_q else nd_id
                spec_idx_out.append(b_glob[q])
                pos_out.append(p)
                is_q_out.append(is_q)
                X_out.append(
                    [
                        float(lp_loo[q, p, did] - lp_loo[q, p, aid]),
                        float(lp_t0[q, p, did] - lp_t0[q, p, aid]),
                        float(v_deam[q] - v_acid[q]),
                    ]
                )
                y_out.append(b_lbl[q])

        offset += B

    return {
        "spec_idx": np.array(spec_idx_out, dtype=np.int32),
        "pos": np.array(pos_out, dtype=np.int32),
        "is_q": np.array(is_q_out, dtype=np.int32),
        "X": np.array(X_out, dtype=np.float32) if X_out else np.zeros((0, 3), dtype=np.float32),
        "y": np.array(y_out, dtype=np.int32),
    }


def apply_gibbs_decisions(seqs: list[str], bundle: dict, pred_deam: np.ndarray) -> list[str]:
    toks = [parse_peptide(s) for s in seqs]
    for k in range(len(pred_deam)):
        g = int(bundle["spec_idx"][k])
        p = int(bundle["pos"][k])
        iq = int(bundle["is_q"][k])
        wd = bool(pred_deam[k])
        if p < len(toks[g]):
            toks[g][p] = ("Q(deam)" if wd else "E") if iq else ("N(deam)" if wd else "D")
    return ["".join(t) for t in toks]


@torch.no_grad()
def extract_mkb_flow_pmc_49feat_split(
    *,
    loader: DataLoader,
    vocab: dict[str, int],
    enc,
    len_pred,
    dec,
    guid,
    verifier: SpectralPeptideVerifier,
    reach_dp: ExactReachabilityDP,
    pmc_dec: ExactPMCDecoder,
    mass_info: dict,
    device: torch.device,
    ms1_jitter_ppm: float = 3.5,
    jitter_seed: int = 2027,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Self-contained K=5, 4x4=16 Flow-PMC + 49-feature extraction over a MassIVE-KB DataLoader."""
    jitter_gen = torch.Generator(device="cpu").manual_seed(jitter_seed)
    all_recs: list[dict] = []
    x49_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []

    for batch in loader:
        mz_a, int_a, pm, pc, seq, mc, _ln, _pmk, smk = batch
        if ms1_jitter_ppm > 0.0:
            ppm_noise = torch.randn(pm.shape, generator=jitter_gen, dtype=torch.float32) * float(ms1_jitter_ppm)
            pm = pm.float() * (1.0 + ppm_noise * 1e-6)
            mc = pm.unsqueeze(1) + 2.0 * M_H - mz_a.float()

        targets = decode_tokens(seq, vocab)
        out = decode_batch_flow_pmc(
            mz_arr=mz_a.to(device, non_blocking=True),
            int_arr=int_a.to(device, non_blocking=True),
            p_mass=pm.to(device, non_blocking=True),
            p_chg=pc.to(device, non_blocking=True),
            mz_comp=mc.to(device, non_blocking=True),
            spec_mask=smk.to(device, non_blocking=True),
            spectrum_encoder=enc,
            length_predictor=len_pred,
            decoder=dec,
            guidance=guid,
            reachability_dp=reach_dp,
            pmc_decoder=pmc_dec,
            vocab=vocab,
            mass_info=mass_info,
            scheduler_fn=cosine_scheduler,
            reranker=None,
            verifier=verifier,
            num_steps=5,
            top_k_lengths=4,
            num_samples_per_length=4,
            max_anchor_frac=0.72,
            knapsack_tol_da=0.10,
            collapse_elemental_isomers=True,
            use_loo_gibbs=False,
            compute_contrastive_features=True,
            return_records=True,
        )
        recs = out["records"]
        B = len(recs)
        M = len(recs[0]["candidates"])
        yb = np.zeros((B, M), dtype=bool)
        for i in range(B):
            recs[i]["target"] = targets[i]
            t_il = il_key(targets[i])
            for j, c_s in enumerate(recs[i]["candidates"]):
                yb[i, j] = il_key(c_s) == t_il
        all_recs.extend(recs)
        x49_chunks.append(np.concatenate([out["X39_np"], out["X10_np"]], axis=-1).astype(np.float32))
        y_chunks.append(yb)

    return all_recs, np.concatenate(x49_chunks, axis=0), np.concatenate(y_chunks, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=resolve_default_checkpoint(PROJECT_ROOT))
    ap.add_argument("--raw-verifier-ckpt", default="models/spectral_verifier.pt")
    ap.add_argument("--save-verifier", default="models/spectral_verifier.pt")
    ap.add_argument("--save-reranker", default="models/reranker_flow_pmc.pt")
    ap.add_argument("--save-reranker-39", default="models/reranker_flow_pmc_39feat.pt")
    ap.add_argument("--save-reranker-tryp", default="models/reranker_flow_pmc_with_trypsin.pt")
    ap.add_argument("--save-reranker-lin16", default="models/reranker_flow_pmc_linear16.pt")
    ap.add_argument("--save-reranker-mlp16", default="models/reranker_flow_pmc_mlp16.pt")
    ap.add_argument("--mkb-shard-dir", default=str(PROJECT_ROOT / "data" / "cache" / "massive_kb"))
    ap.add_argument("--mkb-records", default=str(PROJECT_ROOT / "data" / "cache" / "massive_kb" / "mkb_k5_pmc_4x4_p800_dedup_records.pt"))
    ap.add_argument("--mkb-npz", default=str(PROJECT_ROOT / "data" / "cache" / "massive_kb" / "mkb_k5_pmc_4x4_feat49.npz"))
    ap.add_argument("--threshold-cv-folds", type=int, default=5, help="Peptide-grouped CV folds on test_001..006 for Gibbs threshold selection (0 = legacy val_shard grid).")
    ap.add_argument("--output-json", default="artifacts/icml2027/v3/massivekb_flow_pmc_reranker_summary.json")
    ap.add_argument("--refit-all", action="store_true", default=False)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    ckpt = load_checkpoint(ensure_checkpoint(args.checkpoint, repo_root=PROJECT_ROOT), map_location=device)
    vocab = ckpt.get("vocabulary") or build_vocabulary(include_ptms=True)
    m_cfg = infer_model_config_from_checkpoint(ckpt)
    enc, len_pred, dec, guid = build_models(vocab, device, model_cfg=m_cfg)
    load_models_from_checkpoint(ckpt, enc, len_pred, dec, guid, use_ema=True)
    for m in (enc, len_pred, dec, guid):
        m.eval()
    del ckpt

    shm_v = Path("/dev/shm/spectral_verifier_mkb_best.pt")
    v_src = Path(args.raw_verifier_ckpt) if Path(args.raw_verifier_ckpt).is_file() else (shm_v if shm_v.is_file() else Path(args.save_verifier))
    raw_v = torch.load(v_src, map_location="cpu", weights_only=True)
    verifier = SpectralPeptideVerifier.load(v_src, device=device)
    mass_info = build_mass_tables(vocab, dec.head.weight.shape[0], device)

    shard_dir = "/dev/shm/massive_kb" if Path("/dev/shm/massive_kb").is_dir() else args.mkb_shard_dir
    shards = ensure_shards_available("test", 8, shard_dir)
    tr_files = [s for s in shards if any(f"test_{i:03d}" in s for i in range(1, 7))]
    va_files = [s for s in shards if "test_007" in s]
    tr_ds_full = load_and_preprocess_shards(tr_files, vocab, is_train=False, min_length=1, max_length=50, top_k=800)
    va_ds = load_and_preprocess_shards(va_files, vocab, is_train=False, min_length=1, max_length=50, top_k=800)

    rec_path = Path(args.mkb_records)
    if not rec_path.is_file() and Path("/dev/shm/mkb_k5_pmc_4x4_p800_dedup_records.pt").is_file():
        rec_path = Path("/dev/shm/mkb_k5_pmc_4x4_p800_dedup_records.pt")
    npz_path = Path(args.mkb_npz)
    if not npz_path.is_file() and Path("/dev/shm/mkb_k5_pmc_4x4_feat67.npz").is_file():
        npz_path = Path("/dev/shm/mkb_k5_pmc_4x4_feat67.npz")

    if rec_path.is_file() and npz_path.is_file():
        mkb_data = torch.load(rec_path, map_location="cpu", weights_only=False)
        tr1_recs, tr2_recs, va_recs = mkb_data["train_v1"], mkb_data["train_v2"], mkb_data["val"]
        zm = np.load(npz_path)
        if "X49_tr1" in zm:
            X49_tr1, y_tr1 = zm["X49_tr1"], zm["y_tr1"]
            X49_tr2, y_tr2 = zm["X49_tr2"], zm["y_tr2"]
            X49_va, y_va = zm["X49_va"], zm["y_va"]
        else:
            cols49 = list(range(39)) + list(range(57, 67))
            X49_tr1, y_tr1 = zm["X67_tr1"][:, :, cols49], zm["y_tr1"]
            X49_tr2, y_tr2 = zm["X67_tr2"][:, :, cols49], zm["y_tr2"]
            X49_va, y_va = zm["X67_va"][:, :, cols49], zm["y_va"]
    else:
        print("[0/5] Extracting MassIVE-KB test_001..007 Flow-PMC 4x4=16 candidate & 49-feature caches from scratch...")
        reach_dp = ExactReachabilityDP.get_default(device=device, tol_da=0.10)
        pmc_dec = ExactPMCDecoder(vocabulary=vocab, num_output_classes=dec.head.weight.shape[0], bin_size=0.01, max_len=50, device=device)
        tr_loader_raw = DataLoader(tr_ds_full, batch_size=512, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"), collate_fn=partial(spectrum_collate, vocab=vocab))
        va_loader_raw = DataLoader(va_ds, batch_size=512, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"), collate_fn=partial(spectrum_collate, vocab=vocab))
        tr1_recs, X49_tr1, y_tr1 = extract_mkb_flow_pmc_49feat_split(
            loader=tr_loader_raw, vocab=vocab, enc=enc, len_pred=len_pred, dec=dec, guid=guid,
            verifier=verifier, reach_dp=reach_dp, pmc_dec=pmc_dec, mass_info=mass_info, device=device,
            ms1_jitter_ppm=3.5, jitter_seed=2027,
        )
        tr2_recs, X49_tr2, y_tr2 = extract_mkb_flow_pmc_49feat_split(
            loader=tr_loader_raw, vocab=vocab, enc=enc, len_pred=len_pred, dec=dec, guid=guid,
            verifier=verifier, reach_dp=reach_dp, pmc_dec=pmc_dec, mass_info=mass_info, device=device,
            ms1_jitter_ppm=6.0, jitter_seed=2028,
        )
        va_recs, X49_va, y_va = extract_mkb_flow_pmc_49feat_split(
            loader=va_loader_raw, vocab=vocab, enc=enc, len_pred=len_pred, dec=dec, guid=guid,
            verifier=verifier, reach_dp=reach_dp, pmc_dec=pmc_dec, mass_info=mass_info, device=device,
            ms1_jitter_ppm=3.5, jitter_seed=2027,
        )
        Path(args.mkb_records).parent.mkdir(parents=True, exist_ok=True)
        Path(args.mkb_npz).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"train_v1": tr1_recs, "train_v2": tr2_recs, "val": va_recs}, args.mkb_records)
        np.savez_compressed(
            args.mkb_npz,
            X49_tr1=X49_tr1, y_tr1=y_tr1,
            X49_tr2=X49_tr2, y_tr2=y_tr2,
            X49_va=X49_va, y_va=y_va,
        )

    inv_vocab = {v: k for k, v in vocab.items()}
    if len(tr_ds_full) != len(tr1_recs):
        ds_idx = 0
        matched_indices = []
        for rec in tr1_recs:
            t_rec = canonicalize_peptide(rec["target"])
            while ds_idx < len(tr_ds_full):
                tok_t = tr_ds_full.token_tensors[
                    tr_ds_full.valid_indices[ds_idx] if tr_ds_full.valid_indices is not None else ds_idx
                ]
                s_ds = "".join(inv_vocab[int(x)] for x in tok_t.tolist())
                ds_idx += 1
                if canonicalize_peptide(s_ds) == t_rec:
                    matched_indices.append(ds_idx - 1)
                    break
        assert len(matched_indices) == len(tr1_recs)
        tr_ds = Subset(tr_ds_full, matched_indices)
    else:
        tr_ds = tr_ds_full

    tr_loader = DataLoader(tr_ds, batch_size=512, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"), collate_fn=partial(spectrum_collate, vocab=vocab))
    va_loader = DataLoader(va_ds, batch_size=512, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"), collate_fn=partial(spectrum_collate, vocab=vocab))

    X39_tr1, X39_tr2, X39_va = X49_tr1[:, :, :39], X49_tr2[:, :, :39], X49_va[:, :, :39]

    # 1. Promote or fit 49-feature primary Flow-PMC+Verifier reranker
    legacy_49 = PROJECT_ROOT / "models/reranker_k5_pmc_4x4_fast49.pt"
    out_49 = PROJECT_ROOT / args.save_reranker
    if legacy_49.is_file() and not args.refit_all and legacy_49.resolve() != out_49.resolve():
        shutil.move(str(legacy_49), str(out_49))
        print(f"[1/5] Promoted existing 49-feat reranker -> {out_49}")
    elif not out_49.is_file() or args.refit_all:
        print(f"[1/5] Fitting 49-feat Flow-PMC+Verifier reranker -> {out_49}")
        rr49 = CandidateReranker(mode="contrastive_hybrid", n_set_models=6, d_model=128, raw_d=49)
        rr49.fit_contrastive_hybrid(
            features=X49_tr1, match_il=y_tr1, val_features=X49_va, val_match_il=y_va,
            extra_train_views=[(X49_tr2, y_tr2)], epochs=40, device=str(device),
        )
        rr49.save(out_49)
    rr49 = CandidateReranker.load(out_49, device=device)

    # 2. Promote or fit 39-feature Flow-PMC (Option A, no verifier) reranker
    legacy_39 = PROJECT_ROOT / "models/reranker_k5_flow_pmc_4x4_dedup.pt"
    out_39 = PROJECT_ROOT / args.save_reranker_39
    if legacy_39.is_file() and not args.refit_all and legacy_39.resolve() != out_39.resolve():
        shutil.move(str(legacy_39), str(out_39))
        print(f"[2/5] Promoted existing 39-feat Flow-PMC reranker -> {out_39}")
    elif not out_39.is_file() or args.refit_all:
        print(f"[2/5] Fitting 39-feat Flow-PMC reranker -> {out_39}")
        rr39 = CandidateReranker(mode="contrastive_hybrid", n_set_models=4, d_model=96, raw_d=39)
        rr39.fit_contrastive_hybrid(
            features=X39_tr1, match_il=y_tr1, val_features=X39_va, val_match_il=y_va,
            extra_train_views=[(X39_tr2, y_tr2)], epochs=40, device=str(device),
        )
        rr39.save(out_39)
    rr39 = CandidateReranker.load(out_39, device=device)

    # Also clean up tiny unused 3x2 experimental file if present
    legacy_3x2 = PROJECT_ROOT / "models/reranker_k5_flow_pmc_3x2.pt"
    if legacy_3x2.is_file():
        shutil.move(str(legacy_3x2), "/dev/shm/archive_exploratory_rd/models/reranker_k5_flow_pmc_3x2.pt")

    # 3. Fit lightweight 16-feature Linear & MLP ListNet rerankers on Flow-PMC candidates
    print("[3/5] Fitting 16-feature Linear & MLP ListNet rerankers on MassIVE-KB Flow-PMC pool...")
    X16_tr1, _ = extract_candidate_features(tr1_recs)
    X16_va, _ = extract_candidate_features(va_recs)
    rr_lin16 = CandidateReranker(mode="linear")
    rr_lin16.fit_listnet(X16_tr1, y_tr1, val_features=X16_va, val_match_il=y_va, epochs=150, lr=0.01, device=str(device))
    rr_lin16.save(PROJECT_ROOT / args.save_reranker_lin16)

    rr_mlp16 = CandidateReranker(mode="mlp", hidden_dim=32)
    rr_mlp16.fit_listnet(X16_tr1, y_tr1, val_features=X16_va, val_match_il=y_va, epochs=180, lr=0.008, device=str(device))
    rr_mlp16.save(PROJECT_ROOT / args.save_reranker_mlp16)

    # 4. Fit matched-blend 49-feature Tryptic C-terminal prior reranker (for Table 7 matched ablation)
    out_tryp = PROJECT_ROOT / args.save_reranker_tryp
    if not out_tryp.is_file() or args.refit_all:
        print(f"[4/5] Fitting matched-blend 49-feat Tryptic-prior reranker -> {out_tryp}...")
        term_col = CONTRASTIVE_FEATURE_NAMES.index("term_bonus")
        tb_tr1 = compute_trypsin_term_bonus_for_split(tr_loader, tr1_recs, vocab, device)
        tb_va = compute_trypsin_term_bonus_for_split(va_loader, va_recs, vocab, device)
        X49_tr1_t = X49_tr1.copy()
        X49_tr2_t = X49_tr2.copy()
        X49_va_t = X49_va.copy()
        X49_tr1_t[:, :, term_col] = tb_tr1
        X49_tr2_t[:, :, term_col] = tb_tr1
        X49_va_t[:, :, term_col] = tb_va

        w_match = tuple(float(v) for v in rr49.blend_weights.cpu().tolist())
        rr_tryp = CandidateReranker(mode="contrastive_hybrid", n_set_models=6, d_model=128, raw_d=49)
        rr_tryp.fit_contrastive_hybrid(
            features=X49_tr1_t, match_il=y_tr1, val_features=X49_va_t, val_match_il=y_va,
            extra_train_views=[(X49_tr2_t, y_tr2)], epochs=40, fixed_blend_weights=w_match, device=str(device),
        )
        rr_tryp.save(out_tryp)

    # 5. Calibrate Pure-Neural 3-Feature Leave-One-Out (`t -> 1`) Isomer Gibbs Head & Save `models/spectral_verifier.pt`
    print("[5/5] Calibrating pure-neural 3-feature LOO Isomer Gibbs log-odds head on MassIVE-KB...")
    mok_tr1 = X49_tr1[:, :, MASS_OK_COL] > 0.5
    mok_va = X49_va[:, :, MASS_OK_COL] > 0.5
    tr1_preds, _ = pick_predictions(tr1_recs, rr49.score_numpy(X49_tr1), mok_tr1)
    va_preds_pre, _ = pick_predictions(va_recs, rr49.score_numpy(X49_va), mok_va)

    g_tr = extract_pure_neural_gibbs_3feat(
        loader=tr_loader, chosen_seqs=tr1_preds, targets=[r["target"] for r in tr1_recs],
        spectrum_encoder=enc, guidance=guid, decoder=dec, verifier=verifier, vocab=vocab,
        full_mass_table=mass_info["full_mass_table"], nterm_ids=mass_info["nterm_ids"], device=device,
        ms1_jitter_ppm=3.5, jitter_seed=2027,
    )
    g_va = extract_pure_neural_gibbs_3feat(
        loader=va_loader, chosen_seqs=va_preds_pre, targets=[r["target"] for r in va_recs],
        spectrum_encoder=enc, guidance=guid, decoder=dec, verifier=verifier, vocab=vocab,
        full_mass_table=mass_info["full_mass_table"], nterm_ids=mass_info["nterm_ids"], device=device,
        ms1_jitter_ppm=3.5, jitter_seed=2027,
    )

    vm = g_tr["y"] >= 0
    clf = LogisticRegression(C=1.0, max_iter=500).fit(g_tr["X"][vm], g_tr["y"][vm])
    w_vec = [float(x) for x in clf.coef_[0].tolist()]
    b_val = float(clf.intercept_[0])

    va_probs = clf.predict_proba(g_va["X"])[:, 1]
    best_thr = 0.45
    if int(args.threshold_cv_folds) >= 2:
        # Select decision threshold strictly via peptide-grouped K-fold CV inside test_001..006
        groups = np.array([il_key(tr1_recs[int(g_tr["spec_idx"][k])]["target"]) for k in range(len(g_tr["y"]))])
        oof_probs = np.full(len(g_tr["y"]), 0.5, dtype=np.float64)
        gkf = GroupKFold(n_splits=int(args.threshold_cv_folds))
        valid_idx = np.where(vm)[0]
        for fold_tr, fold_va in gkf.split(g_tr["X"][vm], g_tr["y"][vm], groups[vm]):
            f_clf = LogisticRegression(C=1.0, max_iter=500).fit(g_tr["X"][valid_idx[fold_tr]], g_tr["y"][valid_idx[fold_tr]])
            oof_probs[valid_idx[fold_va]] = f_clf.predict_proba(g_tr["X"][valid_idx[fold_va]])[:, 1]
        # Evaluate full-spectrum accuracy across test_001..006 using OOF locus probabilities
        best_cv_acc = -1.0
        for thr in [0.40, 0.45, 0.50, 0.55, 0.60]:
            cand_tr_p = apply_gibbs_decisions(tr1_preds, g_tr, oof_probs > thr)
            cv_acc = sum(il_match(s, r["target"]) for s, r in zip(cand_tr_p, tr1_recs)) / len(tr1_recs)
            if cv_acc > best_cv_acc:
                best_cv_acc = cv_acc
                best_thr = thr
    else:
        best_va_acc = -1.0
        for thr in [0.40, 0.45, 0.50, 0.55, 0.60]:
            cand_p = apply_gibbs_decisions(va_preds_pre, g_va, va_probs > thr)
            acc = sum(il_match(s, r["target"]) for s, r in zip(cand_p, va_recs)) / len(va_recs)
            if acc > best_va_acc:
                best_va_acc = acc
                best_thr = thr

    verifier.set_gibbs_calibration(weight=w_vec, bias=b_val, prob_threshold=best_thr)
    verifier.save(
        PROJECT_ROOT / args.save_verifier,
        extra_metadata={
            "step": int(raw_v.get("step", 12000)),
            "val_metrics": raw_v.get("val_metrics", {}),
            "gibbs_calibration": {
                "features": ["loo_odds", "t0_odds", "verif_odds"],
                "weight": w_vec,
                "bias": b_val,
                "prob_threshold": best_thr,
                "train_shards": "MassIVE-KB test_001..006",
                "val_shard": "MassIVE-KB test_007",
            },
        },
    )

    # Verify `weights_only=True` deserialization on ALL exported checkpoints!
    _ = torch.load(PROJECT_ROOT / args.save_verifier, map_location="cpu", weights_only=True)
    _ = torch.load(PROJECT_ROOT / args.save_reranker, map_location="cpu", weights_only=True)
    _ = torch.load(PROJECT_ROOT / args.save_reranker_39, map_location="cpu", weights_only=True)
    _ = torch.load(PROJECT_ROOT / args.save_reranker_tryp, map_location="cpu", weights_only=True)
    _ = torch.load(PROJECT_ROOT / args.save_reranker_lin16, map_location="cpu", weights_only=True)
    _ = torch.load(PROJECT_ROOT / args.save_reranker_mlp16, map_location="cpu", weights_only=True)

    # Compute overall & strictly peptide-disjoint `test_007` validation numbers
    va_preds_final = apply_gibbs_decisions(va_preds_pre, g_va, va_probs > best_thr)
    va_preds_39, _ = pick_predictions(va_recs, rr39.score_numpy(X39_va), X39_va[:, :, MASS_OK_COL] > 0.5)
    va_rank0 = [r["candidates"][0] for r in va_recs]

    train_peps_all = set()
    for i in range(len(tr_ds_full)):
        tok_t = tr_ds_full.token_tensors[
            tr_ds_full.valid_indices[i] if tr_ds_full.valid_indices is not None else i
        ]
        s_ds = "".join(inv_vocab[int(x)] for x in tok_t.tolist())
        train_peps_all.add(il_key(s_ds))

    disj_mask = np.array([il_key(r["target"]) not in train_peps_all for r in va_recs], dtype=bool)
    n_disj = int(disj_mask.sum())

    def _acc(plist: list[str], sub_mask: np.ndarray | None = None) -> float:
        flags = np.array([il_match(p, r["target"]) for p, r in zip(plist, va_recs)], dtype=np.float64)
        return float(flags[sub_mask].mean()) if sub_mask is not None else float(flags.mean())

    summary = {
        "train_spectra": len(tr1_recs),
        "val_spectra": len(va_recs),
        "val_peptide_disjoint_spectra": n_disj,
        "val_rank0_exact_il": _acc(va_rank0),
        "val_39feat_exact_il": _acc(va_preds_39),
        "val_49feat_pre_gibbs_exact_il": _acc(va_preds_pre),
        "val_49feat_final_exact_il": _acc(va_preds_final),
        "val_oracle_exact_il": float(y_va.any(axis=-1).mean()),
        "disjoint_rank0_exact_il": _acc(va_rank0, disj_mask),
        "disjoint_39feat_exact_il": _acc(va_preds_39, disj_mask),
        "disjoint_49feat_pre_gibbs_exact_il": _acc(va_preds_pre, disj_mask),
        "disjoint_49feat_final_exact_il": _acc(va_preds_final, disj_mask),
        "disjoint_oracle_exact_il": float(y_va[disj_mask].any(axis=-1).mean()),
        "blend_weights_49feat": [float(v) for v in rr49.blend_weights.cpu().tolist()],
        "blend_weights_39feat": [float(v) for v in rr39.blend_weights.cpu().tolist()],
        "gibbs_3feat_calibration": {
            "features": ["loo_odds", "t0_odds", "verif_odds"],
            "weight": w_vec,
            "bias": b_val,
            "prob_threshold": best_thr,
        },
        "verifier_trainable_params": sum(p.numel() for p in verifier.parameters() if p.requires_grad),
        "reranker_49_set_params": sum(p.numel() for p in rr49.set_models.parameters() if p.requires_grad),
    }
    out_j = Path(PROJECT_ROOT / args.output_json)
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Saved calibration summary -> {out_j}")


if __name__ == "__main__":
    main()
