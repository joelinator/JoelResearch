#!/usr/bin/env python3
"""
Train `SpectralPeptideVerifier` (Joint MS2PIP 6-Channel Intensity Predictor + Dalton-Coordinate
Spectrum-Peptide Cross-Attention Verifier) strictly on MassIVE-KB training shards (`train_000..035`).

Zero Data Leakage Guarantee:
  - Training uses ONLY MassIVE-KB `train` shards (`train_000..train_035`, ~4.6M human HCD PSMs).
  - Online monitoring evaluates on held-out `MassIVE-KB test_007` (`N = 3,905`, real K=5 4x4=16 PMC pool).
  - Zero Nine-Species spectra (`validation` or `test`) and zero `MassIVE-KB test_001..006` spectra are touched.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path = [p for p in sys.path if p != str(Path(__file__).resolve().parent)]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.constants import AA_MASSES_DICT, M_H, M_H2O, N_TERM_MODIFICATIONS
from data.data import build_vocabulary, canonicalize_peptide, parse_peptide, spectrum_collate
from data.massive_kb import (
    MassIVEKBStreamingDataset,
    ensure_shards_available,
    load_and_preprocess_shards,
)
from inference.reranker import CandidateReranker, MASS_OK_COL, extract_contrastive_features_from_records
from model.spectral_verifier import SpectralPeptideVerifier
from train.factory import build_models
from train.io import (
    ensure_checkpoint,
    infer_model_config_from_checkpoint,
    load_checkpoint,
    load_models_from_checkpoint,
    resolve_default_checkpoint,
)


def build_hard_isomer_tables(vocab: dict[str, int]) -> dict:
    """
    Precompute exact/near-isobaric dipeptide tables, cross-length split/merge rules,
    and deamidation bijection maps in token-ID space for fast worker-side negative synthesis.
    """
    pad_id = vocab["<pad>"]
    mask_id = vocab.get("<mask_token>", vocab.get("<mask>", pad_id))
    nterm_set = {vocab[t] for t in N_TERM_MODIFICATIONS if t in vocab}

    # Canonical equivalence ID (collapsing I<->L and C<->C(cam)) to prevent false-negative labels!
    canon_id = list(range(len(vocab)))
    if "I" in vocab and "L" in vocab:
        canon_id[vocab["I"]] = vocab["L"]
    if "C(cam)" in vocab and "C" in vocab:
        canon_id[vocab["C(cam)"]] = vocab["C"]

    # Internal standard/PTM residue IDs (excluding pad, mask, N-term mods)
    internal_ids = [
        idx for tok, idx in vocab.items()
        if idx not in {pad_id, mask_id} and idx not in nterm_set and AA_MASSES_DICT.get(tok, 0.0) > 50.0
    ]

    # 1. Isobaric / near-isobaric ordered dipeptide substitutions (<= 0.038 Da, non-I/L-identical)
    # Deduplicate I vs L so table stays compact and unbiased
    rep_internal = [i for i in internal_ids if i == canon_id[i]]
    pair_masses: list[tuple[float, int, int]] = []
    for a in rep_internal:
        tok_a = next(k for k, v in vocab.items() if v == a)
        ma = AA_MASSES_DICT[tok_a]
        for b in rep_internal:
            tok_b = next(k for k, v in vocab.items() if v == b)
            mb = AA_MASSES_DICT[tok_b]
            pair_masses.append((ma + mb, a, b))

    dipep_subs: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for m1, a1, b1 in pair_masses:
        alts = []
        for m2, a2, b2 in pair_masses:
            if abs(m1 - m2) <= 0.038 and (a1, b1) != (a2, b2) and (b1, a1) != (a2, b2):
                alts.append((a2, b2))
        if alts:
            dipep_subs[(a1, b1)] = alts

    # Single-residue near-isobars (Q <-> K 0.036 Da, F <-> M(ox) 0.033 Da)
    single_near: dict[int, list[int]] = {}
    for a1 in rep_internal:
        m1 = AA_MASSES_DICT[next(k for k, v in vocab.items() if v == a1)]
        alts = []
        for a2 in rep_internal:
            if a1 != a2:
                m2 = AA_MASSES_DICT[next(k for k, v in vocab.items() if v == a2)]
                if 0.005 <= abs(m1 - m2) <= 0.040:
                    alts.append(a2)
        if alts:
            single_near[a1] = alts

    # 2. Cross-length splits (1 -> 2 tokens) and merges (2 -> 1 token)
    split_1to2: dict[int, list[tuple[int, int]]] = {}
    merge_2to1: dict[tuple[int, int], list[int]] = {}

    def _add_split_merge(t1: str, t2a: str, t2b: str, nterm_only: bool = False):
        if t1 in vocab and t2a in vocab and t2b in vocab:
            u = canon_id[vocab[t1]]
            va, vb = canon_id[vocab[t2a]], canon_id[vocab[t2b]]
            key_dict = nterm_split_1to2 if nterm_only else split_1to2
            mrg_dict = nterm_merge_2to1 if nterm_only else merge_2to1
            key_dict.setdefault(u, []).append((va, vb))
            mrg_dict.setdefault((va, vb), []).append(u)

    nterm_split_1to2: dict[int, list[tuple[int, int]]] = {}
    nterm_merge_2to1: dict[tuple[int, int], list[int]] = {}

    _add_split_merge("N", "G", "G")
    _add_split_merge("Q", "G", "A")
    _add_split_merge("Q", "A", "G")
    _add_split_merge("K", "G", "A")
    _add_split_merge("K", "A", "G")
    _add_split_merge("R", "G", "V")
    _add_split_merge("R", "V", "G")
    _add_split_merge("W", "G", "E")
    _add_split_merge("W", "E", "G")
    _add_split_merge("W", "A", "D")
    _add_split_merge("W", "D", "A")
    _add_split_merge("W", "S", "V")
    _add_split_merge("W", "V", "S")
    # N-terminal acetylation splits/merges!
    _add_split_merge("E", "(+42.01)", "S", nterm_only=True)
    _add_split_merge("Q(deam)", "(+42.01)", "S", nterm_only=True)
    _add_split_merge("V", "(+42.01)", "G", nterm_only=True)
    _add_split_merge("L", "(+42.01)", "A", nterm_only=True)

    # 3. Exact symmetric deamidation bijection {D <-> N(deam), E <-> Q(deam)}
    deam_flip: dict[int, int] = {}
    if "D" in vocab and "N(deam)" in vocab:
        deam_flip[vocab["D"]] = vocab["N(deam)"]
        deam_flip[vocab["N(deam)"]] = vocab["D"]
    if "E" in vocab and "Q(deam)" in vocab:
        deam_flip[vocab["E"]] = vocab["Q(deam)"]
        deam_flip[vocab["Q(deam)"]] = vocab["E"]

    return {
        "pad_id": pad_id,
        "nterm_set": nterm_set,
        "canon_id": canon_id,
        "rep_internal": rep_internal,
        "dipep_subs": dipep_subs,
        "single_near": single_near,
        "split_1to2": split_1to2,
        "merge_2to1": merge_2to1,
        "nterm_split_1to2": nterm_split_1to2,
        "nterm_merge_2to1": nterm_merge_2to1,
        "deam_flip": deam_flip,
    }


def _canon_tuple(seq: list[int], canon_id: list[int]) -> tuple[int, ...]:
    return tuple(canon_id[t] for t in seq)


def synthesize_7_hard_negatives(
    true_toks: list[int],
    tables: dict,
    rng: random.Random,
    max_len: int = 51,
) -> tuple[list[list[int]], list[bool], bool]:
    """
    Given ground-truth token list `true_toks`, generate 7 targeted hard-isomer candidates:
      [neg1_adj_swap, neg2_term_swap, neg3_split_merge, neg4_isobar_sub,
       neg5_deam_bijection, neg6_dist2_swap, neg7_compound]
    Returns:
      - `cands_8`: list of 8 token lists (`cands_8[0] == true_toks`)
      - `valid_neg_7`: bool list of length 7 (`True` iff candidate is strictly non-equivalent to `true_toks`)
      - `has_exact_deam_pair`: True iff `neg5` was generated by the exact symmetric single-site deamidation bijection!
    """
    canon_id = tables["canon_id"]
    nterm_set = tables["nterm_set"]
    true_canon = _canon_tuple(true_toks, canon_id)
    L = len(true_toks)
    start = 1 if (L > 0 and true_toks[0] in nterm_set) else 0

    def _random_adj_swap(base: list[int]) -> list[int]:
        s = list(base)
        st = 1 if (len(s) > 0 and s[0] in nterm_set) else 0
        cands_i = [i for i in range(st, len(s) - 1) if canon_id[s[i]] != canon_id[s[i + 1]]]
        if cands_i:
            i = rng.choice(cands_i)
            s[i], s[i + 1] = s[i + 1], s[i]
        return s

    def _terminal_swap(base: list[int]) -> list[int]:
        s = list(base)
        # Check N-terminal (+42.01)S <-> E style split/merge with 35% prob if applicable
        if len(s) >= 2 and (canon_id[s[0]], canon_id[s[1]]) in tables["nterm_merge_2to1"] and rng.random() < 0.5:
            rep = rng.choice(tables["nterm_merge_2to1"][(canon_id[s[0]], canon_id[s[1]])])
            return [rep] + s[2:]
        if len(s) >= 1 and len(s) < max_len and canon_id[s[0]] in tables["nterm_split_1to2"] and rng.random() < 0.5:
            va, vb = rng.choice(tables["nterm_split_1to2"][canon_id[s[0]]])
            return [va, vb] + s[1:]
        st = 1 if (len(s) > 0 and s[0] in nterm_set) else 0
        term_loci = []
        for i in [st, st + 1, len(s) - 3, len(s) - 2]:
            if st <= i < len(s) - 1 and canon_id[s[i]] != canon_id[s[i + 1]]:
                term_loci.append(i)
        if term_loci:
            i = rng.choice(term_loci)
            s[i], s[i + 1] = s[i + 1], s[i]
        return s

    def _split_or_merge(base: list[int]) -> list[int]:
        s = list(base)
        st = 1 if (len(s) > 0 and s[0] in nterm_set) else 0
        mrg_ops = []
        spl_ops = []
        if len(s) >= 2 and (canon_id[s[0]], canon_id[s[1]]) in tables["nterm_merge_2to1"]:
            mrg_ops.append(("nt_mrg", 0))
        if len(s) >= 1 and len(s) < max_len and canon_id[s[0]] in tables["nterm_split_1to2"]:
            spl_ops.append(("nt_spl", 0))
        for i in range(st, len(s) - 1):
            if (canon_id[s[i]], canon_id[s[i + 1]]) in tables["merge_2to1"] and len(s) > 2:
                mrg_ops.append(("mrg", i))
        if len(s) < max_len:
            for i in range(st, len(s)):
                if canon_id[s[i]] in tables["split_1to2"]:
                    spl_ops.append(("spl", i))
        if not mrg_ops and not spl_ops:
            return _random_adj_swap(s)
        if mrg_ops and (not spl_ops or rng.random() < 0.50):
            kind, idx = rng.choice(mrg_ops)
        else:
            kind, idx = rng.choice(spl_ops)
        if kind == "nt_mrg":
            rep = rng.choice(tables["nterm_merge_2to1"][(canon_id[s[0]], canon_id[s[1]])])
            return [rep] + s[2:]
        if kind == "nt_spl":
            va, vb = rng.choice(tables["nterm_split_1to2"][canon_id[s[0]]])
            return [va, vb] + s[1:]
        if kind == "mrg":
            rep = rng.choice(tables["merge_2to1"][(canon_id[s[idx]], canon_id[s[idx + 1]])])
            return s[:idx] + [rep] + s[idx + 2 :]
        va, vb = rng.choice(tables["split_1to2"][canon_id[s[idx]]])
        return s[:idx] + [va, vb] + s[idx + 1 :]

    def _isobaric_sub(base: list[int]) -> list[int]:
        s = list(base)
        st = 1 if (len(s) > 0 and s[0] in nterm_set) else 0
        dipep_loci = [
            i for i in range(st, len(s) - 1)
            if (canon_id[s[i]], canon_id[s[i + 1]]) in tables["dipep_subs"]
        ]
        near_loci = [i for i in range(st, len(s)) if canon_id[s[i]] in tables["single_near"]]
        if dipep_loci and (not near_loci or rng.random() < 0.80):
            i = rng.choice(dipep_loci)
            ra, rb = rng.choice(tables["dipep_subs"][(canon_id[s[i]], canon_id[s[i + 1]])])
            s[i], s[i + 1] = ra, rb
            return s
        if near_loci:
            i = rng.choice(near_loci)
            s[i] = rng.choice(tables["single_near"][canon_id[s[i]]])
            return s
        return _random_adj_swap(s)

    def _dist23_swap(base: list[int]) -> list[int]:
        s = list(base)
        st = 1 if (len(s) > 0 and s[0] in nterm_set) else 0
        pairs = []
        for d in (2, 3):
            for i in range(st, len(s) - d):
                if canon_id[s[i]] != canon_id[s[i + d]]:
                    pairs.append((i, i + d))
        if pairs:
            i, j = rng.choice(pairs)
            s[i], s[j] = s[j], s[i]
            return s
        return _random_adj_swap(s)

    def _fallback_mutate(base: list[int]) -> list[int]:
        s = list(base)
        st = 1 if (len(s) > 0 and s[0] in nterm_set) else 0
        if st < len(s):
            i = rng.randrange(st, len(s))
            alts = [r for r in tables["rep_internal"] if r != canon_id[s[i]]]
            if alts:
                s[i] = rng.choice(alts)
        return s

    neg1 = _random_adj_swap(true_toks)
    neg2 = _terminal_swap(true_toks)
    neg3 = _split_or_merge(true_toks)
    neg4 = _isobaric_sub(true_toks)

    # Neg 5: Exact symmetric uniform single-locus {D <-> N(deam), E <-> Q(deam)} bijection!
    deam_loci = [i for i in range(start, L) if true_toks[i] in tables["deam_flip"]]
    has_exact_deam_pair = len(deam_loci) > 0
    if has_exact_deam_pair:
        neg5 = list(true_toks)
        idx_d = rng.choice(deam_loci)
        neg5[idx_d] = tables["deam_flip"][neg5[idx_d]]
    else:
        neg5 = _isobaric_sub(true_toks)

    neg6 = _dist23_swap(true_toks)
    neg7 = _random_adj_swap(_isobaric_sub(true_toks))

    raw_negs = [neg1, neg2, neg3, neg4, neg5, neg6, neg7]
    final_negs: list[list[int]] = []
    valid_neg_7: list[bool] = []

    for m_idx, cand in enumerate(raw_negs):
        if len(cand) > max_len:
            cand = cand[:max_len]
        if _canon_tuple(cand, canon_id) == true_canon:
            # Do NOT corrupt neg5 if it had no deamidation site; mutate non-deam slots via fallback
            if m_idx != 4 or not has_exact_deam_pair:
                cand = _fallback_mutate(true_toks)
        is_distinct = _canon_tuple(cand, canon_id) != true_canon
        final_negs.append(cand)
        valid_neg_7.append(is_distinct)

    return [list(true_toks)] + final_negs, valid_neg_7, (has_exact_deam_pair and valid_neg_7[4])


class VerifierBatchCollator:
    def __init__(self, vocab: dict[str, int], tables: dict, ms1_jitter_ppm: float = 3.5, seed: int = 2027):
        self.vocab = vocab
        self.tables = tables
        self.pad_id = tables["pad_id"]
        self.ms1_jitter_ppm = ms1_jitter_ppm
        self.base_seed = seed
        self._call_count = 0

    def __call__(self, precollated_or_list):
        self._call_count += 1
        worker_info = torch.utils.data.get_worker_info()
        wid = worker_info.id if worker_info is not None else 0
        rng = random.Random(self.base_seed + wid * 100_003 + self._call_count)

        if isinstance(precollated_or_list, tuple) and len(precollated_or_list) == 9:
            (
                mz_arr,
                int_arr,
                p_mass,
                p_chg,
                seq_pad,
                mz_comp,
                lengths,
                _pad_m,
                spec_mask,
            ) = precollated_or_list
        else:
            (
                mz_arr,
                int_arr,
                p_mass,
                p_chg,
                seq_pad,
                mz_comp,
                lengths,
                _pad_m,
                spec_mask,
            ) = spectrum_collate(precollated_or_list, vocab=self.vocab)

        B = mz_arr.shape[0]
        if self.ms1_jitter_ppm > 0.0:
            noise = torch.empty_like(p_mass, dtype=torch.float32).normal_(0.0, float(self.ms1_jitter_ppm))
            p_mass = p_mass.float() * (1.0 + noise * 1e-6)
            mz_comp = p_mass.unsqueeze(1) + 2.0 * M_H - mz_arr.float()

        M = 8
        all_seqs: list[list[int]] = []
        valid_mask = torch.ones((B, M), dtype=torch.bool)
        deam_mask = torch.zeros(B, dtype=torch.bool)

        seq_np = seq_pad.numpy()
        len_np = lengths.numpy()
        for b in range(B):
            Lb = int(len_np[b])
            true_toks = seq_np[b, :Lb].tolist()
            cands_8, valid_7, has_deam = synthesize_7_hard_negatives(true_toks, self.tables, rng, max_len=51)
            all_seqs.extend(cands_8)
            for j, v in enumerate(valid_7):
                valid_mask[b, j + 1] = v
            deam_mask[b] = has_deam

        L_max = max(max(len(s) for s in all_seqs), 2)
        cand_seqs = torch.full((B * M, L_max), self.pad_id, dtype=torch.long)
        cand_active = torch.zeros((B * M, L_max), dtype=torch.bool)
        for idx, s in enumerate(all_seqs):
            ls = len(s)
            if ls > 0:
                cand_seqs[idx, :ls] = torch.tensor(s, dtype=torch.long)
                cand_active[idx, :ls] = True

        return (
            mz_arr,
            int_arr,
            p_mass,
            p_chg,
            mz_comp,
            spec_mask,
            cand_seqs,
            cand_active,
            valid_mask,
            deam_mask,
        )


@torch.no_grad()
def prepare_mkb_val_cache(
    checkpoint_encoder,
    vocab: dict[str, int],
    val_records: list[dict],
    device: torch.device,
    top_k_peaks: int = 800,
    ms1_jitter_ppm: float = 3.5,
) -> dict:
    """
    Precompute frozen `SpectrumEncoder` peak embeddings for `MassIVE-KB test_007` (`N=3,905`)
    and tokenize all `3,905 x 16` cached PMC candidates so online validation runs in < 0.8s!
    """
    val_shard = ["/dev/shm/massive_kb/test/test_007.parquet"]
    if not Path(val_shard[0]).exists():
        all_t = ensure_shards_available("test", 8, "/dev/shm/massive_kb")
        val_shard = [all_t[7]]

    val_ds = load_and_preprocess_shards(
        val_shard,
        vocab,
        is_train=False,
        min_length=1,
        max_length=50,
        top_k=top_k_peaks,
        peak_dropout_prob=0.0,
    )
    assert len(val_ds) == len(val_records), f"Val mismatch: {len(val_ds)} vs {len(val_records)}"

    from functools import partial
    loader = DataLoader(
        val_ds,
        batch_size=256,
        shuffle=False,
        num_workers=2,
        collate_fn=partial(spectrum_collate, vocab=vocab),
    )

    jitter_gen = torch.Generator(device="cpu").manual_seed(2027)
    pad_id = vocab["<pad>"]
    M = len(val_records[0]["candidates"])

    batches = []
    offset = 0
    for batch in loader:
        mz_array, intensity_array, precursor_mass, precursor_charge, true_seq, mz_complementary, true_len, _, spectrum_mask = batch
        B = mz_array.shape[0]
        if ms1_jitter_ppm > 0.0:
            ppm_noise = torch.randn(precursor_mass.shape, generator=jitter_gen, dtype=torch.float32) * float(ms1_jitter_ppm)
            precursor_mass = precursor_mass.float() * (1.0 + ppm_noise * 1e-6)
            mz_complementary = precursor_mass.unsqueeze(1) + 2.0 * M_H - mz_array.float()

        mz_d = mz_array.to(device)
        int_d = intensity_array.to(device)
        mc_d = mz_complementary.to(device)
        sm_d = spectrum_mask.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, spec_peaks, peak_mask = checkpoint_encoder(mz_d, mc_d, int_d, sm_d)

        # Tokenize M=16 candidates for these B records
        sub_recs = val_records[offset : offset + B]
        tok_lists = []
        for r in sub_recs:
            for c_str in r["candidates"]:
                toks = [vocab[t] for t in parse_peptide(c_str) if t in vocab]
                tok_lists.append(toks)
        L_max = max(max((len(t) for t in tok_lists), default=1), 2)
        c_seq = torch.full((B * M, L_max), pad_id, dtype=torch.long)
        c_act = torch.zeros((B * M, L_max), dtype=torch.bool)
        for idx, t in enumerate(tok_lists):
            if t:
                c_seq[idx, : len(t)] = torch.tensor(t, dtype=torch.long)
                c_act[idx, : len(t)] = True

        # Also keep true sequence tokens for MS2PIP SA evaluation
        L_t = int(true_len.max().item())
        t_seq = true_seq[:, :L_t].clone()
        t_act = torch.arange(L_t).unsqueeze(0) < true_len.unsqueeze(1)

        batches.append(
            {
                "spec_peaks": spec_peaks.detach().cpu().to(torch.bfloat16),
                "peak_mask": peak_mask.detach().cpu(),
                "mz": mz_array.float(),
                "int": intensity_array.float(),
                "p_mass": precursor_mass.float(),
                "p_chg": precursor_charge.long(),
                "c_seq": c_seq,
                "c_act": c_act,
                "t_seq": t_seq,
                "t_act": t_act,
            }
        )
        offset += B

    X_val, y_val = extract_contrastive_features_from_records(val_records)
    mok_val = X_val[:, :, MASS_OK_COL] > 0.5
    base_reranker = CandidateReranker.load(PROJECT_ROOT / "models/reranker_k5_flow_pmc_4x4_dedup.pt", device=device)
    base_scores = base_reranker.score_numpy(X_val)

    return {
        "batches": batches,
        "M": M,
        "y_val": y_val,
        "mok_val": mok_val,
        "base_scores": base_scores,
    }


@torch.no_grad()
def evaluate_verifier_on_mkb_val(
    verifier: SpectralPeptideVerifier,
    val_cache: dict,
    full_mass_table: torch.Tensor,
    nterm_ids: list[int],
    device: torch.device,
) -> dict[str, float]:
    verifier.eval()
    M = val_cache["M"]
    N = len(val_cache["y_val"])
    v_logits = np.zeros((N, M), dtype=np.float32)
    sa_sims = np.zeros((N, M), dtype=np.float32)
    true_sa_list = []

    offset = 0
    for b in val_cache["batches"]:
        B = b["p_mass"].shape[0]
        spec_peaks = b["spec_peaks"].to(device, non_blocking=True)
        peak_mask = b["peak_mask"].to(device, non_blocking=True)
        mz = b["mz"].to(device, non_blocking=True)
        inten = b["int"].to(device, non_blocking=True)
        pmass = b["p_mass"].to(device, non_blocking=True)
        pchg = b["p_chg"].to(device, non_blocking=True)
        c_seq = b["c_seq"].to(device, non_blocking=True)
        c_act = b["c_act"].to(device, non_blocking=True)
        spec_idx = torch.arange(B, device=device).repeat_interleave(M)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = verifier.forward_candidates(
                seq_tokens=c_seq,
                active_mask=c_act,
                spec_idx=spec_idx,
                spec_peaks_emb=spec_peaks,
                spec_peak_mask=peak_mask,
                mz_arr=mz,
                int_arr=inten,
                p_mass=pmass,
                p_chg=pchg,
                full_mass_table=full_mass_table,
                nterm_ids=nterm_ids,
                grouped_m=M,
            )
            # True-peptide MS2PIP spectral similarity
            t_seq = b["t_seq"].to(device, non_blocking=True)
            t_act = b["t_act"].to(device, non_blocking=True)
            t_idx = torch.arange(B, device=device)
            t_out = verifier.forward_candidates(
                seq_tokens=t_seq,
                active_mask=t_act,
                spec_idx=t_idx,
                spec_peaks_emb=spec_peaks,
                spec_peak_mask=peak_mask,
                mz_arr=mz,
                int_arr=inten,
                p_mass=pmass,
                p_chg=pchg,
                full_mass_table=full_mass_table,
                nterm_ids=nterm_ids,
                grouped_m=1,
            )

        v_logits[offset : offset + B] = out["verif_logit"].float().view(B, M).cpu().numpy()
        sa_sims[offset : offset + B] = out["sa_sim"].float().view(B, M).cpu().numpy()
        true_sa_list.append(t_out["sa_sim"].float().cpu().numpy())
        offset += B

    y_val = val_cache["y_val"]
    mok = val_cache["mok_val"]
    hok = mok.any(axis=-1, keepdims=True)

    def _acc(sc: np.ndarray) -> float:
        g = np.where(hok & (~mok), sc - 1e6, sc)
        return float(np.mean(y_val[np.arange(N), g.argmax(axis=-1)]))

    # Row-wise z-scored quick fusion with frozen 39-feat reranker (fixed alpha=0.45, zero tuning!)
    def _row_z(a: np.ndarray) -> np.ndarray:
        m = a.mean(axis=-1, keepdims=True)
        s = np.maximum(a.std(axis=-1, keepdims=True), 1e-4)
        return (a - m) / s

    base_z = _row_z(val_cache["base_scores"])
    ver_z = _row_z(v_logits)
    sa_z = _row_z(sa_sims)

    verif_only_acc = _acc(v_logits)
    blend_045_acc = _acc(base_z + 0.45 * ver_z + 0.10 * sa_z)
    blend_070_acc = _acc(base_z + 0.70 * ver_z + 0.15 * sa_z)
    mean_true_sa = float(np.concatenate(true_sa_list).mean())

    return {
        "verif_only_acc": verif_only_acc,
        "blend_045_acc": blend_045_acc,
        "blend_070_acc": blend_070_acc,
        "true_ms2pip_sa": mean_true_sa,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=resolve_default_checkpoint(PROJECT_ROOT))
    p.add_argument("--mkb-records", default="/dev/shm/mkb_k5_pmc_4x4_p800_dedup_records.pt")
    p.add_argument("--save-path", default="models/spectral_verifier.pt")
    p.add_argument("--train-shards", type=int, default=36)
    p.add_argument("--batch-size", type=int, default=384)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=12000)
    p.add_argument("--eval-every", type=int, default=1500)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--top-k-peaks", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    ckpt = load_checkpoint(ensure_checkpoint(args.checkpoint, repo_root=PROJECT_ROOT), map_location=device)
    vocab = ckpt.get("vocabulary") or build_vocabulary(include_ptms=True)
    m_cfg = infer_model_config_from_checkpoint(ckpt)
    enc, len_pred, dec, guid = build_models(vocab, device, model_cfg=m_cfg)
    load_models_from_checkpoint(ckpt, enc, len_pred, dec, guid, use_ema=True)

    spectrum_encoder = enc.eval()
    for param in spectrum_encoder.parameters():
        param.requires_grad_(False)
    del dec, len_pred, guid, ckpt
    torch.cuda.empty_cache()

    full_mass_table = torch.zeros(max(vocab.values()) + 1, device=device, dtype=torch.float32)
    for tok, idx in vocab.items():
        if tok in AA_MASSES_DICT:
            full_mass_table[idx] = float(AA_MASSES_DICT[tok])
    nterm_ids = [vocab[t] for t in N_TERM_MODIFICATIONS if t in vocab]

    print(f"[1/4] Preparing MassIVE-KB test_007 cached validation tensors...", flush=True)
    mkb_rec_bundle = torch.load(args.mkb_records, weights_only=False)
    val_cache = prepare_mkb_val_cache(
        checkpoint_encoder=spectrum_encoder,
        vocab=vocab,
        val_records=mkb_rec_bundle["val"],
        device=device,
        top_k_peaks=800,
        ms1_jitter_ppm=3.5,
    )
    del mkb_rec_bundle

    print(f"[2/4] Staging {args.train_shards} MassIVE-KB train shards in /dev/shm/massive_kb...", flush=True)
    train_files = ensure_shards_available("train", args.train_shards, "/dev/shm/massive_kb", download_workers=8)
    tables = build_hard_isomer_tables(vocab)
    collator = VerifierBatchCollator(vocab=vocab, tables=tables, ms1_jitter_ppm=3.5, seed=args.seed)

    stream_ds = MassIVEKBStreamingDataset(
        shard_files=train_files,
        vocab=vocab,
        is_train=True,
        min_length=2,
        max_length=50,
        top_k=args.top_k_peaks,
        remove_precursor_peak=True,
        peak_dropout_prob=0.05,
        shuffle_buffer_size=12288,
        bucket_batch_size=args.batch_size,
        bucket_pool_multiplier=16,
        seed=args.seed,
    )
    train_loader = DataLoader(
        stream_ds,
        batch_size=None,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
        collate_fn=collator,
    )

    verifier = SpectralPeptideVerifier(vocab_size=len(vocab)).to(device)
    n_params = sum(p_t.numel() for p_t in verifier.parameters() if p_t.requires_grad)
    print(f"[3/4] Initialized SpectralPeptideVerifier ({n_params:,} trainable params).", flush=True)

    optimizer = torch.optim.AdamW(verifier.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.98))

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_metric = -1.0
    history = []
    step = 0
    epoch = 0
    t_start = time.perf_counter()
    running_listnet = 0.0
    running_pair = 0.0
    running_ms2pip = 0.0
    running_top1 = 0.0
    running_deam = 0.0
    running_deam_n = 0
    log_interval = 200

    print(f"[4/4] Training for {args.max_steps:,} steps (B={args.batch_size}, M=8 => {args.batch_size*8:,} cands/step)...", flush=True)
    while step < args.max_steps:
        stream_ds.set_epoch(epoch)
        for batch in train_loader:
            if step >= args.max_steps:
                break
            (
                mz_arr,
                int_arr,
                p_mass,
                p_chg,
                mz_comp,
                spec_mask,
                cand_seqs,
                cand_active,
                valid_mask,
                deam_mask,
            ) = batch

            B = mz_arr.shape[0]
            M = 8
            mz_d = mz_arr.to(device, non_blocking=True)
            int_d = int_arr.to(device, non_blocking=True)
            pm_d = p_mass.to(device, non_blocking=True)
            pc_d = p_chg.to(device, non_blocking=True)
            mc_d = mz_comp.to(device, non_blocking=True)
            sm_d = spec_mask.to(device, non_blocking=True)
            cs_d = cand_seqs.to(device, non_blocking=True)
            ca_d = cand_active.to(device, non_blocking=True)
            vm_d = valid_mask.to(device, non_blocking=True)
            dm_d = deam_mask.to(device, non_blocking=True)
            spec_idx = torch.arange(B, device=device).repeat_interleave(M)

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                _, spec_peaks, peak_mask = spectrum_encoder(mz_d, mc_d, int_d, sm_d)

            verifier.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = verifier.forward_candidates(
                    seq_tokens=cs_d,
                    active_mask=ca_d,
                    spec_idx=spec_idx,
                    spec_peaks_emb=spec_peaks,
                    spec_peak_mask=peak_mask,
                    mz_arr=mz_d,
                    int_arr=int_d,
                    p_mass=pm_d,
                    p_chg=pc_d,
                    full_mass_table=full_mass_table,
                    nterm_ids=nterm_ids,
                    grouped_m=M,
                )

                logits_bm = out["verif_logit"].float().view(B, M)
                logits_masked = logits_bm.masked_fill(~vm_d, -1e4)
                # 1. Strictly proper ListNet cross-entropy over valid pool
                loss_listnet = -F.log_softmax(logits_masked, dim=-1)[:, 0].mean()

                # 2. Strictly proper pairwise logistic loss (margin=0 -> exact Bayes log-odds!)
                pos_s = logits_bm[:, :1]
                neg_s = logits_bm[:, 1:]
                neg_v = vm_d[:, 1:]
                pair_bce = F.softplus(-(pos_s - neg_s)) * neg_v.float()
                loss_pair = pair_bce.sum() / neg_v.float().sum().clamp(min=1.0)

                # 3. MS2PIP Fragment-Intensity Spectral Angle + L1 Loss on ground-truth peptide (cand 0)
                sa_true = out["sa_sim"].float().view(B, M)[:, 0]
                obs_true = out["obs_6"].float().view(B, M, -1)[:, 0]
                pred_true = out["pred_6"].float().view(B, M, -1)[:, 0]
                has_ions = obs_true.sum(dim=-1) > 0.10
                if has_ions.any():
                    sa_loss = (1.0 - sa_true[has_ions]).mean()
                    p_n = F.normalize(pred_true[has_ions], p=2, dim=-1, eps=1e-6)
                    o_n = F.normalize(obs_true[has_ions], p=2, dim=-1, eps=1e-6)
                    l1_loss = (p_n - o_n).abs().sum(dim=-1).mean() * 0.15
                    loss_ms2pip = sa_loss + l1_loss
                else:
                    loss_ms2pip = logits_bm.sum() * 0.0

                loss = loss_listnet + 0.50 * loss_pair + 1.50 * loss_ms2pip

            loss.backward()
            torch.nn.utils.clip_grad_norm_(verifier.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            step += 1
            running_listnet += float(loss_listnet.item())
            running_pair += float(loss_pair.item())
            running_ms2pip += float(loss_ms2pip.item())
            with torch.no_grad():
                running_top1 += float((logits_masked.argmax(dim=-1) == 0).float().mean().item())
                if dm_d.any():
                    deam_ok = (logits_bm[dm_d, 0] > logits_bm[dm_d, 5]).float().sum().item()
                    running_deam += deam_ok
                    running_deam_n += int(dm_d.sum().item())

            if step % log_interval == 0 or step == 1:
                denom = log_interval if step > 1 else 1
                dt = time.perf_counter() - t_start
                spec_per_s = (step * args.batch_size) / max(dt, 1e-6)
                deam_acc = (running_deam / max(1, running_deam_n)) * 100.0
                print(
                    f"  [Step {step:5d}/{args.max_steps}] "
                    f"LN={running_listnet/denom:.4f} | Pair={running_pair/denom:.4f} | MS2={running_ms2pip/denom:.4f} | "
                    f"Pool8_Acc={running_top1/denom*100:.2f}% | DeamPair={deam_acc:.1f}% | "
                    f"lr={scheduler.get_last_lr()[0]:.2e} | {spec_per_s:.0f} spec/s ({dt/60:.1f}m)",
                    flush=True,
                )
                running_listnet = running_pair = running_ms2pip = running_top1 = running_deam = 0.0
                running_deam_n = 0

            if step % args.eval_every == 0 or step == args.max_steps:
                t_ev = time.perf_counter()
                val_m = evaluate_verifier_on_mkb_val(
                    verifier=verifier,
                    val_cache=val_cache,
                    full_mass_table=full_mass_table,
                    nterm_ids=nterm_ids,
                    device=device,
                )
                ev_sec = time.perf_counter() - t_ev
                crit = max(val_m["blend_045_acc"], val_m["blend_070_acc"]) + 0.25 * val_m["verif_only_acc"]
                is_best = crit > best_metric
                if is_best:
                    best_metric = crit
                    torch.save(
                        {
                            "step": step,
                            "vocab_size": len(vocab),
                            "val_metrics": val_m,
                            "state_dict": {k: v.detach().cpu() for k, v in verifier.state_dict().items()},
                        },
                        args.save_path,
                    )
                val_m["step"] = step
                history.append(val_m)
                print(
                    f"  >>> [VAL MassIVE-KB test_007 @ step {step}] "
                    f"VerifOnly={val_m['verif_only_acc']*100:.2f}% | "
                    f"QuickBlend(0.45)={val_m['blend_045_acc']*100:.2f}% | "
                    f"QuickBlend(0.70)={val_m['blend_070_acc']*100:.2f}% (39feat=82.05%) | "
                    f"MS2PIP_SA={val_m['true_ms2pip_sa']:.4f} ({ev_sec:.2f}s)"
                    + (" [SAVED BEST]" if is_best else ""),
                    flush=True,
                )

        epoch += 1

    hist_path = Path(args.save_path).with_suffix(".json")
    hist_path.write_text(json.dumps(history, indent=2))
    print(f"Done! Best checkpoint saved to {args.save_path}", flush=True)


if __name__ == "__main__":
    main()
