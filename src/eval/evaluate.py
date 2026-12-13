"""Run generative de novo evaluation on a dataloader."""

from __future__ import annotations

import torch

from data.data import canonicalize_peptide, decoder_output_token_ids, invert_vocabulary
from eval.metrics import DenovoMetrics, compute_denovo_metrics, format_metrics
from inference.predict import decode_tokens, predict_peptide


def sequences_from_batch(sequence: torch.Tensor, vocab: dict[str, int]) -> list[str]:
    return decode_tokens(sequence, vocab)


@torch.no_grad()
def evaluate_generative(
    loader,
    vocabulary: dict[str, int],
    spectrum_encoder,
    length_predictor,
    decoder,
    guidance,
    scheduler,
    device: torch.device,
    *,
    max_batches: int | None = None,
    max_samples: int | None = None,
    num_steps: int = 25,
    noising_scheme: str = "mask",
    guidance_scale: float = 1.8,
    top_k_lengths: int = 5,
    alpha: float = 0.5,
    beta: float = 0.5,
    decoding_strategy: str = "confidence",
    temperature: float = 0.0,
    trypsin_prior: bool = True,
    mask_self_attention: bool = True,
    aa_mass_tolerance: float = 0.1,
    prefix_mass_tolerance: float = 0.5,
    amp: bool = True,
    score_threshold: float | None = None,
    return_details: bool = False,
    use_knapsack_filter: bool = True,
    use_exact_dp_knapsack: bool = True,
    knapsack_tol_da: float = 1.0,
    reachability_dp = None,
    num_samples_per_length: int = 1,
    eta: float = 0.0,
    enzyme: str | None = "trypsin",
    use_composite_ladders: bool = True,
    use_sequential_knapsack: bool = True,
    use_post_mass_snap: bool = True,
    use_peak_evidence: bool = True,
    knapsack_guidance_penalty: float | None = None,
    implicit_length: bool = False,
    esm_guidance_helper: object | None = None,
    esm_mode: str = "none",
    esm_guidance_scale: float = 0.2,
    esm_late_stage_t: float = 0.75,
    length_weight: float = 0.10,
    terminal_weight: float = 8.0,
    hybrid_beam: bool = True,
    enforce_ptm_grammar: bool = True,
    reranker: object | None = None,
) -> DenovoMetrics | tuple[DenovoMetrics, dict]:
    """Decode peptides with the full DFM inference loop and score against labels."""
    predictions: list[str] = []
    targets: list[str] = []
    predicted_lengths: list[int] = []
    target_lengths: list[int] = []
    scores: list[float] = []
    precursor_masses_list: list[float] = []

    amp_dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )

    import time
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start_time = time.perf_counter()
    # NOTE: throughput timer measures end-to-end wall-clock time including peak encoding,
    # KnapsackDP lookups, reverse flow ODE integration, and string decoding.
    # TODO: bucket spectra by precursor mass before batching to minimize padding overhead.

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        (
            mz_array,
            intensity_array,
            precursor_mass,
            precursor_charge,
            sequence,
            mz_complementary,
            length,
            _padded_mask,
            spectrum_mask,
        ) = tuple(
            tensor.to(device) if torch.is_tensor(tensor) else tensor for tensor in batch
        )

        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=(amp and device.type == "cuda"),
        ):
            token_ids, pred_lengths, pred_sequences, pred_scores = predict_peptide(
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
                scheduler=scheduler,
                num_steps=num_steps,
                noising_scheme=noising_scheme,
                guidance_scale=guidance_scale,
                top_k_lengths=top_k_lengths,
                alpha=alpha,
                beta=beta,
                decoding_strategy=decoding_strategy,
                temperature=temperature,
                trypsin_prior=trypsin_prior,
                mask_self_attention=mask_self_attention,
                return_scores=True,
                use_knapsack_filter=use_knapsack_filter,
                use_exact_dp_knapsack=use_exact_dp_knapsack,
                knapsack_tol_da=knapsack_tol_da,
                reachability_dp=reachability_dp,
                num_samples_per_length=num_samples_per_length,
                eta=eta,
                enzyme=enzyme,
                use_composite_ladders=use_composite_ladders,
                use_sequential_knapsack=use_sequential_knapsack,
                use_post_mass_snap=use_post_mass_snap,
                use_peak_evidence=use_peak_evidence,
                knapsack_guidance_penalty=knapsack_guidance_penalty,
                implicit_length=implicit_length,
                esm_guidance_helper=esm_guidance_helper,
                esm_mode=esm_mode,
                esm_guidance_scale=esm_guidance_scale,
                esm_late_stage_t=esm_late_stage_t,
                length_weight=length_weight,
                terminal_weight=terminal_weight,
                hybrid_beam=hybrid_beam,
                enforce_ptm_grammar=enforce_ptm_grammar,
                reranker=reranker,
            )

        predictions.extend(pred_sequences)
        targets.extend(sequences_from_batch(sequence, vocabulary))
        predicted_lengths.extend(int(value) for value in pred_lengths.tolist())
        target_lengths.extend(int(value) for value in length.tolist())
        scores.extend(float(s) for s in pred_scores.tolist())
        precursor_masses_list.extend(float(m) for m in precursor_mass.tolist())

        if max_samples is not None and len(predictions) >= max_samples:
            predictions = predictions[:max_samples]
            targets = targets[:max_samples]
            predicted_lengths = predicted_lengths[:max_samples]
            target_lengths = target_lengths[:max_samples]
            scores = scores[:max_samples]
            precursor_masses_list = precursor_masses_list[:max_samples]
            print(f"[Done] Reached requested max_samples ({max_samples:,} spectra).", flush=True)
            break

        total_batches = len(loader) if hasattr(loader, "__len__") else None
        if (batch_idx + 1) % 10 == 0 or (total_batches is not None and (batch_idx + 1) == total_batches):
            total_str = f"/{total_batches}" if total_batches else ""
            print(f"[{batch_idx + 1}{total_str}] Processed {len(predictions)} peptides...", flush=True)

        del token_ids

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_time = time.perf_counter() - start_time
    throughput = len(predictions) / max(1e-6, elapsed_time)

    metrics = compute_denovo_metrics(
        predictions,
        targets,
        predicted_lengths=predicted_lengths,
        target_lengths=target_lengths,
        scores=scores,
        score_threshold=score_threshold,
        aa_mass_tolerance=aa_mass_tolerance,
        prefix_mass_tolerance=prefix_mass_tolerance,
        precursor_masses=precursor_masses_list,
        precursor_tol_da=knapsack_tol_da,
    )

    if return_details:
        from eval.metrics import peptide_matches_mass_based
        exact_matches = [
            canonicalize_peptide(p) == canonicalize_peptide(t) for p, t in zip(predictions, targets)
        ]
        exact_matches_il = [
            canonicalize_peptide(p).replace("I", "L") == canonicalize_peptide(t).replace("I", "L")
            for p, t in zip(predictions, targets)
        ]
        mass_matches = [
            peptide_matches_mass_based(p, t, aa_mass_tolerance, prefix_mass_tolerance)
            for p, t in zip(predictions, targets)
        ]
        from eval.metrics import stratified_performance_breakdown
        stratified = stratified_performance_breakdown(
            predictions=predictions,
            targets=targets,
            lengths=target_lengths,
        )
        details = {
            "predictions": predictions,
            "targets": targets,
            "predicted_lengths": predicted_lengths,
            "target_lengths": target_lengths,
            "scores": scores,
            "precursor_masses": precursor_masses_list,
            "exact_matches": exact_matches,
            "exact_matches_il": exact_matches_il,
            "mass_matches": mass_matches,
            "stratified_breakdown": stratified,
            "elapsed_time": elapsed_time,
            "throughput": throughput,
        }
        return metrics, details

    return metrics


@torch.no_grad()
def evaluate_teacher_forced(
    peptide_logits: torch.Tensor,
    sequence: torch.Tensor,
    length_logits: torch.Tensor,
    length: torch.Tensor,
    active_mask: torch.Tensor | None,
    vocabulary: dict[str, int],
    implicit_length: bool = False,
) -> dict[str, float]:
    """Fast proxy metrics from a single forward pass (not full generative decoding)."""
    pad_id = vocabulary["<pad>"]
    output_token_tensor = torch.tensor(
        decoder_output_token_ids(vocabulary, include_pad=implicit_length),
        device=sequence.device,
        dtype=sequence.dtype,
    )

    # ── Token accuracy (fully vectorised) ──────────────────────────────────
    pred_class = peptide_logits.argmax(dim=-1)            # (B, L)
    pred_tokens = output_token_tensor[pred_class]          # (B, L) vocab ids
    if active_mask is not None:
        token_correct = (pred_tokens == sequence) & active_mask
        token_accuracy = token_correct.sum().item() / active_mask.sum().clamp(min=1).item()
    else:
        token_correct = (pred_tokens == sequence)
        token_accuracy = token_correct.float().mean().item()

    # ── Length accuracy ────────────────────────────────────────────────────
    if implicit_length:
        pred_lengths = (pred_tokens != pad_id).sum(dim=-1)
    else:
        pred_lengths = length_logits.argmax(dim=-1) + 1
    length_accuracy = (pred_lengths == length).float().mean().item()

    # ── Exact peptide accuracy (vectorised string assembly) ────────────────
    index_to_token = invert_vocabulary(vocabulary)
    predictions: list[str] = []
    targets: list[str] = []

    # Move to CPU once; iterate over rows only (not over tokens).
    pred_tokens_cpu = pred_tokens.cpu()
    sequence_cpu = sequence.cpu()
    active_mask_cpu = active_mask.cpu() if active_mask is not None else None

    for row_idx in range(sequence_cpu.shape[0]):
        if active_mask_cpu is not None:
            mask_row = active_mask_cpu[row_idx]           # (L,) bool
            tgt_ids = sequence_cpu[row_idx][mask_row]     # active target ids
            prd_ids = pred_tokens_cpu[row_idx][mask_row]  # active pred ids
        else:
            tgt_ids = sequence_cpu[row_idx]
            prd_ids = pred_tokens_cpu[row_idx]

        targets.append("".join(
            index_to_token[t.item()] for t in tgt_ids if t.item() != pad_id
        ))
        predictions.append("".join(
            index_to_token.get(p.item(), "?") for p in prd_ids if p.item() != pad_id
        ))

    exact = sum(
        canonicalize_peptide(p) == canonicalize_peptide(t) for p, t in zip(predictions, targets)
    )
    exact_accuracy = exact / len(targets) if targets else 0.0

    return {
        "token_accuracy": float(token_accuracy),
        "length_accuracy": float(length_accuracy),
        "exact_peptide_accuracy": float(exact_accuracy),
    }

