"""PyTorch Lightning module for DFM Multi-GPU training."""

from __future__ import annotations

import torch
import pytorch_lightning as pl

from data.data import get_aa_masses, get_output_aa_masses
from data.lengths import length_to_active_mask
from eval.evaluate import evaluate_teacher_forced
from flow_matching.sampling import (
    sample_noising_step_mask,
    sample_noising_step_uniform,
    sample_rao_blackwell_mask_and_time,
    special_token_ids,
)
from flow_matching.scheduler import cosine_scheduler, inverse_cosine_scheduler
from train.factory import build_models
from train.loss import (
    GAMMA_FINAL,
    LAMBDA_FINAL,
    gamma_schedule,
    lambda_schedule,
    length_loss,
    length_weighted_peptide_loss,
    masked_elbo_peptide_loss,
    mass_loss_hubert,
    mass_loss_hubert_cum,
    peptide_loss,
    rao_blackwell_masked_elbo_loss,
)
from train.utils import length_noiser


class DFMLightningModule(pl.LightningModule):
    def __init__(
        self,
        vocabulary: dict[str, int],
        args: dict,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["vocabulary"])
        self.vocabulary = vocabulary
        self.args = args

        compile_models = self.args.get("compile", False)
        self.implicit_length = bool(self.args.get("implicit_length", False))
        model_cfg = self.args.get("model_cfg", None)
        if model_cfg is None:
            model_cfg = {
                k: v
                for k, v in self.args.items()
                if k
                in {
                    "model_dim",
                    "encoder_layers",
                    "encoder_heads",
                    "encoder_ff_dim",
                    "decoder_blocks",
                    "decoder_heads",
                    "mlp_hidden_dim",
                    "dropout",
                    "max_charge",
                    "max_length",
                    "min_length",
                }
            }
        elif isinstance(model_cfg, dict):
            model_cfg = dict(model_cfg)
        else:
            model_cfg = {}
        model_cfg["implicit_length"] = self.implicit_length
        self.model_cfg = model_cfg

        (
            self.spectrum_encoder,
            self.length_predictor,
            self.decoder,
            self.guidance,
        ) = build_models(
            vocabulary,
            device=torch.device("cpu"),
            compile_models=compile_models,
            model_cfg=self.model_cfg,
        )

        if self.implicit_length:
            self.length_predictor.requires_grad_(False)

        aa_masses = get_output_aa_masses(vocabulary, include_pad=self.implicit_length)
        self.register_buffer("aa_masses", aa_masses)
        full_aa_masses = get_aa_masses(vocabulary)
        self.register_buffer("full_aa_masses", full_aa_masses, persistent=False)

        self.scheduler = cosine_scheduler

    def _shared_step(self, batch, batch_idx, mode="train"):
        (
            mz_array,
            intensity_array,
            precursor_mass,
            precursor_charge,
            sequence,
            mz_complementary,
            length,
            padded_mask,
            spectrum_mask,
        ) = batch

        batch_size = mz_array.shape[0]
        if self.implicit_length:
            active_mask = None
            padded_mask = None
            length_for_decoder = torch.full_like(length, sequence.shape[1])
            is_length_noised = False
            seq_padding_mask = None
        else:
            active_mask = length_to_active_mask(length, sequence.shape[1])
            use_length_noising = self.args.get("length_noising", True)
            noising_prob = self.args.get("length_noising_prob", 0.1)
            if mode == "train" and use_length_noising:
                length_for_decoder, is_length_noised = length_noiser(
                    length, noising_prob=noising_prob
                )
            else:
                length_for_decoder = length
                is_length_noised = False

            mask_self_attention = self.args.get("mask_self_attention", True)
            seq_padding_mask = ~active_mask if mask_self_attention else None

        raw_scheme = str(self.args.get("noising_scheme", "mask")).lower()
        noising_scheme = "mask" if raw_scheme in ("mask", "absorbing") else raw_scheme
        pad_id, mask_id = special_token_ids(self.vocabulary)
        use_rb_elbo = bool(self.args.get("use_rao_blackwell_elbo", False)) and (noising_scheme == "mask")
        use_masked_elbo = bool(self.args.get("use_masked_elbo_loss", False)) and (noising_scheme == "mask")
        use_subs_mass = use_rb_elbo or use_masked_elbo

        comp_enc = getattr(self, "_compiled_encoder", None)
        enc_fn = comp_enc if comp_enc is not None else self.spectrum_encoder
        spectrum_emb_cls, spectrum_emb_peaks, peak_mask = enc_fn(
            mz_array,
            mz_complementary,
            intensity_array,
            spectrum_mask,
        )

        conditioner = self.guidance(
            spectrum_emb_peaks,
            guidance_prob=0.1 if mode == "train" else 0.0,
            need_guidance=(mode == "train"),
        )

        if use_rb_elbo and not self.implicit_length:
            x_t, time, _m_counts = sample_rao_blackwell_mask_and_time(
                sequence,
                length,
                self.vocabulary,
                padding_mask=padded_mask,
                inverse_scheduler_fn=inverse_cosine_scheduler,
                stratified=(mode == "train"),
            )
            _kt_derivative = None
        else:
            if mode == "train" and self.args.get("stratified_time_sampling", False) and batch_size > 1:
                u = (
                    torch.arange(batch_size, device=self.device, dtype=torch.float32)
                    + torch.rand(batch_size, device=self.device)
                ) / float(batch_size)
                time = u[torch.randperm(batch_size, device=self.device)].clamp(1e-5, 1.0 - 1e-5)
            else:
                time = torch.rand(batch_size, device=self.device).clamp(1e-7, 1 - 1e-7)
            kt, _kt_derivative = self.scheduler(time)

            if noising_scheme == "mask":
                x_t = sample_noising_step_mask(
                    kt,
                    sequence,
                    self.vocabulary,
                    padding_mask=padded_mask,
                    ensure_at_least_one_mask=(mode == "train" and use_masked_elbo),
                )
            else:
                x_t = sample_noising_step_uniform(kt, sequence, self.vocabulary, padding_mask=padded_mask)

        length_logits = self.length_predictor(
            spectrum_emb_cls,
            precursor_mass,
            precursor_charge,
        )

        true_length = length

        comp_dec = getattr(self, "_compiled_decoder", None)
        dec_fn = comp_dec if comp_dec is not None else self.decoder
        peptide_logits = dec_fn(
            time,
            precursor_mass,
            precursor_charge,
            conditioner,
            x_t,
            length_for_decoder,
            peak_mask,
            seq_padding_mask,
        )

        label_smoothing = self.args.get("label_smoothing", 0.0) if mode == "train" else 0.0
        if self.implicit_length:
            decoder_loss = peptide_loss(
                peptide_logits,
                sequence,
                pad_id=None,
                label_smoothing=label_smoothing,
            )
            len_loss = torch.tensor(0.0, device=self.device)
        elif use_rb_elbo:
            decoder_loss = rao_blackwell_masked_elbo_loss(
                peptide_logits,
                sequence,
                x_t=x_t,
                true_length=true_length,
                pad_id=pad_id,
                mask_id=mask_id,
                label_smoothing=label_smoothing,
                alpha=float(self.args.get("length_weight_alpha", 0.5)),
                anchor_weight=float(self.args.get("anchor_weight", 0.02)),
            )
            len_loss = length_loss(length_logits, true_length)
        elif use_masked_elbo:
            decoder_loss = masked_elbo_peptide_loss(
                peptide_logits,
                sequence,
                x_t=x_t,
                true_length=true_length,
                pad_id=pad_id,
                mask_id=mask_id,
                kt_derivative=_kt_derivative,
                label_smoothing=label_smoothing,
                alpha=float(self.args.get("length_weight_alpha", 0.5)),
                anchor_weight=float(self.args.get("anchor_weight", 0.05)),
            )
            len_loss = length_loss(length_logits, true_length)
        elif self.args.get("use_length_weighted_loss", False) and mode == "train":
            decoder_loss = length_weighted_peptide_loss(
                peptide_logits,
                sequence,
                true_length=true_length,
                pad_id=self.vocabulary["<pad>"],
                label_smoothing=label_smoothing,
                alpha=self.args.get("length_weight_alpha", 0.5),
            )
            len_loss = length_loss(length_logits, true_length)
        else:
            decoder_loss = peptide_loss(
                peptide_logits,
                sequence,
                pad_id=self.vocabulary["<pad>"],
                label_smoothing=label_smoothing,
            )
            len_loss = length_loss(length_logits, true_length)

        epoch = self.current_epoch
        trainer = getattr(self, "_trainer", None)
        total_epochs = (trainer.max_epochs if trainer is not None else None) or self.args.get("epochs", 30)
        if self.args.get("warmstart_aux_weights", False):
            lambd = float(self.args.get("lambda_final", LAMBDA_FINAL))
            gamma = float(self.args.get("gamma_final", GAMMA_FINAL))
        else:
            lambd = lambda_schedule(epoch, total_epochs)
            gamma = gamma_schedule(epoch, total_epochs)

        if not is_length_noised:
            subs_xt = x_t if use_subs_mass else None
            subs_mask = mask_id if use_subs_mass else None
            mass_loss = mass_loss_hubert(
                peptide_logits,
                self.aa_masses,
                precursor_mass,
                active_mask=active_mask,
                x_t=subs_xt,
                mask_id=subs_mask,
                vocab_aa_masses=self.full_aa_masses if use_subs_mass else None,
            )
            cum_mass_loss = mass_loss_hubert_cum(
                peptide_logits,
                self.aa_masses,
                sequence,
                active_mask=active_mask,
                vocab_aa_masses=self.full_aa_masses,
                x_t=subs_xt,
                mask_id=subs_mask,
            )

            loss = decoder_loss + (0.0 if self.implicit_length else lambd * len_loss) + .5*gamma * mass_loss + .5*gamma * cum_mass_loss
            mass_loss_log = mass_loss
            cum_mass_loss_log = cum_mass_loss
        else:
            loss = decoder_loss + (0.0 if self.implicit_length else lambd * len_loss)
            mass_loss_log = torch.tensor(0.0, device=loss.device)
            cum_mass_loss_log = torch.tensor(0.0, device=loss.device)

        self.log(f"{mode}/loss", loss, batch_size=batch_size, sync_dist=True)
        self.log(f"{mode}/decoder_loss", decoder_loss, batch_size=batch_size, sync_dist=True)
        self.log(f"{mode}/length_loss", len_loss, batch_size=batch_size, sync_dist=True)
        self.log(f"{mode}/mass_loss", mass_loss_log, batch_size=batch_size, sync_dist=True)
        self.log(f"{mode}/cum_mass_loss", cum_mass_loss_log, batch_size=batch_size, sync_dist=True)

        if mode == "valid":
            self.log("valid_loss", loss, batch_size=batch_size, sync_dist=True)
            proxy = evaluate_teacher_forced(
                peptide_logits,
                sequence,
                length_logits,
                true_length,
                active_mask,
                self.vocabulary,
                implicit_length=self.implicit_length,
            )
            for k, v in proxy.items():
                self.log(f"valid/{k}", v, batch_size=batch_size, sync_dist=True)

        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, batch_idx, mode="train")

    def on_validation_epoch_start(self):
        self._val_proxy_batches = []

    def validation_step(self, batch, batch_idx):
        loss = self._shared_step(batch, batch_idx, mode="valid")
        max_proxy_batches = int(self.args.get("gen_eval_proxy_batches", 5))
        if max_proxy_batches > 0 and len(self._val_proxy_batches) < max_proxy_batches:
            # Transfer proxy batch tensors to CPU immediately to keep GPU VRAM completely free
            cpu_batch = tuple(
                t.detach().cpu() if torch.is_tensor(t) else t for t in batch
            )
            self._val_proxy_batches.append(cpu_batch)
        return loss

    def on_validation_epoch_end(self):
        trainer = getattr(self, "_trainer", None)
        if trainer is not None and getattr(trainer, "sanity_checking", False):
            self._val_proxy_batches = []
            return

        if not getattr(self, "_val_proxy_batches", None):
            return

        from inference.knapsack_dp import ExactReachabilityDP
        from inference.predict import predict_peptide
        from eval.evaluate import sequences_from_batch
        from eval.metrics import calibrate_score_threshold, compute_denovo_metrics, peptide_matches_mass_based
        from eval.plots import plot_pauc_curve
        import json
        from pathlib import Path

        num_steps = int(self.args.get("inference_steps", 20))
        guidance_scale = float(self.args.get("guidance_scale", 1.5))
        top_k_lengths = int(self.args.get("top_k_lengths", 3))
        alpha = float(self.args.get("length_beam_alpha", 0.01))
        eval_chunk_size = int(self.args.get("eval_chunk_size", 256))
        knapsack_tol_da = float(self.args.get("knapsack_tol_da", 0.10))
        raw_scheme = str(self.args.get("noising_scheme", "mask")).lower()
        eval_scheme = "mask" if raw_scheme in ("mask", "absorbing") else raw_scheme

        predictions = []
        targets = []
        pred_lengths_all = []
        target_lengths_all = []
        scores_all = []

        device = self.device
        reach_dp = (
            ExactReachabilityDP.get_default(device=device, tol_da=knapsack_tol_da)
            if (not self.implicit_length and self.args.get("use_knapsack_filter", True))
            else None
        )
        amp_dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16
        )

        self.spectrum_encoder.eval()
        self.length_predictor.eval()
        self.decoder.eval()
        self.guidance.eval()

        with torch.no_grad():
            for batch in self._val_proxy_batches:
                (
                    mz_cpu,
                    intensity_cpu,
                    precursor_mass_cpu,
                    precursor_charge_cpu,
                    sequence_cpu,
                    mz_complementary_cpu,
                    length_cpu,
                    _padded_mask_cpu,
                    spectrum_mask_cpu,
                ) = batch

                batch_len = mz_cpu.size(0)
                for start in range(0, batch_len, eval_chunk_size):
                    end = min(start + eval_chunk_size, batch_len)

                    mz_array = mz_cpu[start:end].to(device, non_blocking=True)
                    intensity_array = intensity_cpu[start:end].to(device, non_blocking=True)
                    precursor_mass = precursor_mass_cpu[start:end].to(device, non_blocking=True)
                    precursor_charge = precursor_charge_cpu[start:end].to(device, non_blocking=True)
                    sequence_chunk = sequence_cpu[start:end]
                    mz_complementary = mz_complementary_cpu[start:end].to(device, non_blocking=True)
                    length_chunk = length_cpu[start:end]
                    spectrum_mask = spectrum_mask_cpu[start:end].to(device, non_blocking=True)

                    with torch.autocast(
                        device_type=device.type,
                        dtype=amp_dtype,
                        enabled=(device.type == "cuda"),
                    ):
                        token_ids, pred_lens, pred_seqs, pred_scores = predict_peptide(
                            mz_array=mz_array,
                            intensity_array=intensity_array,
                            precursor_mass=precursor_mass,
                            precursor_charge=precursor_charge,
                            mz_complementary=mz_complementary,
                            spectrum_mask=spectrum_mask,
                            vocabulary=self.vocabulary,
                            spectrum_encoder=self.spectrum_encoder,
                            length_predictor=self.length_predictor,
                            decoder=self.decoder,
                            guidance=self.guidance,
                            scheduler=self.scheduler,
                            num_steps=num_steps,
                            noising_scheme=eval_scheme,
                            eta=float(self.args.get("eta", 0.0)),
                            guidance_scale=guidance_scale,
                            top_k_lengths=top_k_lengths,
                            alpha=alpha,
                            beta=self.args.get("fragment_matching_weight", 0.5),
                            decoding_strategy=self.args.get("decoding_strategy", "confidence"),
                            temperature=self.args.get("decoding_temperature", 0.0),
                            trypsin_prior=self.args.get("trypsin_prior", True),
                            mask_self_attention=self.args.get("mask_self_attention", True),
                            return_scores=True,
                            implicit_length=self.implicit_length,
                            max_peptide_length=int(self.args.get("max_length", 30)),
                            use_knapsack_filter=not self.implicit_length and self.args.get("use_knapsack_filter", True),
                            knapsack_tol_da=knapsack_tol_da,
                            reachability_dp=reach_dp,
                        )

                    predictions.extend(pred_seqs)
                    targets.extend(sequences_from_batch(sequence_chunk, self.vocabulary))
                    pred_lengths_all.extend(int(v) for v in pred_lens.tolist())
                    target_lengths_all.extend(int(v) for v in length_chunk.tolist())
                    scores_all.extend(float(s) for s in pred_scores.tolist())

                    del mz_array, intensity_array, precursor_mass, precursor_charge, mz_complementary, spectrum_mask
                    del token_ids, pred_lens, pred_scores

        self._val_proxy_batches = []
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if len(predictions) > 0:
            exact_matches = [p == t for p, t in zip(predictions, targets)]
            mass_matches = [
                peptide_matches_mass_based(p, t, 0.1, 0.5)
                for p, t in zip(predictions, targets)
            ]

            # Calibrate threshold on validation proxy subset (Mass Match @ 80% precision)
            calib = calibrate_score_threshold(scores_all, mass_matches, target_precision=0.80)
            calibrated_threshold = calib["threshold"]

            metrics = compute_denovo_metrics(
                predictions,
                targets,
                predicted_lengths=pred_lengths_all,
                target_lengths=target_lengths_all,
                scores=scores_all,
                score_threshold=calibrated_threshold,
                aa_mass_tolerance=0.1,
                prefix_mass_tolerance=0.5,
            )

            # Flat names for checkpoint callbacks & tracking (unthresholded simple metrics + thresholded)
            self.log("valid_gen_exact_match", metrics.exact_peptide_accuracy, sync_dist=True)
            self.log("valid_gen_exact_match_il", metrics.exact_peptide_accuracy_il, sync_dist=True)
            self.log("valid_gen_mass_match", metrics.mass_peptide_accuracy, sync_dist=True)
            self.log("valid_gen_exact_prec", metrics.peptide_precision_exact, sync_dist=True)
            self.log("valid_gen_exact_rec", metrics.peptide_recall_exact, sync_dist=True)
            self.log("valid_gen_mass_prec", metrics.peptide_precision_mass, sync_dist=True)
            self.log("valid_gen_mass_rec", metrics.peptide_recall_mass, sync_dist=True)
            self.log("valid_gen_pauc80_mass", metrics.pauc80_mass, sync_dist=True)
            self.log("valid_gen_auc_mass", metrics.auc_mass, sync_dist=True)
            self.log("valid_gen_prauc_mass", metrics.pr_auc_mass, sync_dist=True)
            self.log("valid_gen_prauc80_mass", metrics.p_pr_auc80_mass, sync_dist=True)
            self.log("valid_gen_aa_f1", metrics.aa_f1, sync_dist=True)
            self.log("valid_gen_length_acc", metrics.length_accuracy, sync_dist=True)
            self.log("valid_calibrated_thresh", calibrated_threshold, sync_dist=True)

            # Nested names for TensorBoard grouping
            self.log("valid/unthresholded_exact_acc", metrics.exact_peptide_accuracy, sync_dist=True)
            self.log("valid/unthresholded_exact_acc_il", metrics.exact_peptide_accuracy_il, sync_dist=True)
            self.log("valid/unthresholded_mass_acc", metrics.mass_peptide_accuracy, sync_dist=True)
            self.log("valid/gen_exact_accuracy", metrics.exact_peptide_accuracy, sync_dist=True)
            self.log("valid/gen_exact_accuracy_il", metrics.exact_peptide_accuracy_il, sync_dist=True)
            self.log("valid/gen_mass_accuracy", metrics.mass_peptide_accuracy, sync_dist=True)
            self.log("valid/gen_exact_precision", metrics.peptide_precision_exact, sync_dist=True)
            self.log("valid/gen_exact_recall", metrics.peptide_recall_exact, sync_dist=True)
            self.log("valid/gen_mass_precision", metrics.peptide_precision_mass, sync_dist=True)
            self.log("valid/gen_mass_recall", metrics.peptide_recall_mass, sync_dist=True)
            self.log("valid/gen_pauc80_mass", metrics.pauc80_mass, sync_dist=True)
            self.log("valid/gen_auc_mass", metrics.auc_mass, sync_dist=True)
            self.log("valid/gen_prauc_mass", metrics.pr_auc_mass, sync_dist=True)
            self.log("valid/gen_aa_f1", metrics.aa_f1, sync_dist=True)
            self.log("valid/gen_length_acc", metrics.length_accuracy, sync_dist=True)
            self.log("valid/calibrated_threshold", calibrated_threshold, sync_dist=True)

            print(
                f"\n[Val Generative Proxy ({len(predictions)} spectra)] "
                f"Exact(Strict)={metrics.exact_peptide_accuracy * 100:.2f}%, "
                f"Exact(I/L)={metrics.exact_peptide_accuracy_il * 100:.2f}%, "
                f"MassAcc={metrics.mass_peptide_accuracy * 100:.2f}%, "
                f"Calibrated Thresh={calibrated_threshold:.2f} -> "
                f"MassPrec={metrics.peptide_precision_mass * 100:.2f}%, "
                f"MassRec={metrics.peptide_recall_mass * 100:.2f}%, "
                f"Cov={metrics.coverage * 100:.2f}%, "
                f"AAF1={metrics.aa_f1 * 100:.2f}%, "
                f"LenAcc={metrics.length_accuracy * 100:.2f}%",
                flush=True,
            )

            # Automatically save PAUC curve plot & detailed JSON on milestones
            trainer_obj = getattr(self, "_trainer", None)
            run_dir = getattr(trainer_obj, "default_root_dir", "artifacts") if trainer_obj is not None else "artifacts"
            try:
                metrics_dir = Path(run_dir) / "val_metrics"
                metrics_dir.mkdir(parents=True, exist_ok=True)
                plot_path = metrics_dir / f"pauc_val_epoch_{self.current_epoch:02d}.png"
                plot_pauc_curve(
                    scores=scores_all,
                    exact_matches=exact_matches,
                    mass_matches=mass_matches,
                    output_path=plot_path,
                    title=f"Validation PAUC & Score Calibration (Epoch {self.current_epoch})",
                    calibrated_threshold=calibrated_threshold,
                    calibrated_coverage=calib["coverage"],
                    calibrated_precision=calib["precision"],
                    calibrated_recall=calib["recall"],
                )
                json_path = metrics_dir / f"metrics_val_epoch_{self.current_epoch:02d}.json"
                json_path.write_text(json.dumps(metrics.to_dict(), indent=2) + "\n")
            except Exception as e:
                print(f"Warning: Failed to save PAUC plot/metrics during validation: {e}")

    def on_fit_start(self) -> None:
        if self.args.get("compile", False) and self.device.type == "cuda" and hasattr(torch, "compile"):
            if not getattr(self, "_compiled_on_gpu", False):
                try:
                    object.__setattr__(self, "_compiled_encoder", torch.compile(self.spectrum_encoder, dynamic=True))
                    object.__setattr__(self, "_compiled_decoder", torch.compile(self.decoder, dynamic=True))
                    self._compiled_on_gpu = True
                    print("[DFMLightningModule] Enabled torch.compile(dynamic=True) on CUDA encoder & decoder (preserving clean state_dict keys).", flush=True)
                except Exception as e:
                    print(f"[DFMLightningModule] Warning: torch.compile skipped ({e}).", flush=True)

    def optimizer_zero_grad(self, epoch: int, batch_idx: int, optimizer) -> None:
        optimizer.zero_grad(set_to_none=True)

    def configure_optimizers(self):
        import math
        from torch.optim.lr_scheduler import LambdaLR

        weight_decay = float(self.args.get("weight_decay", 0.01))
        lr = float(self.args.get("learning_rate", 3e-4))
        decay_params = []
        no_decay_params = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim < 2 or "norm" in name or "bias" in name or "cls_token" in name or "ada_" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        param_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        use_foreach = any(p.is_cuda for p in self.parameters() if p.requires_grad)
        opt_kwargs = {"lr": lr, "betas": (0.9, 0.999), "eps": 1e-8}
        if use_foreach:
            opt_kwargs["foreach"] = True
        try:
            optimizer = torch.optim.AdamW(param_groups, **opt_kwargs)
        except (TypeError, RuntimeError):
            opt_kwargs.pop("foreach", None)
            optimizer = torch.optim.AdamW(param_groups, **opt_kwargs)
        
        # Total optimization steps across all epochs, accounting for multi-GPU and gradient accumulation.
        total_steps = self.args.get("total_steps")
        if total_steps is None or total_steps <= 0:
            tr = getattr(self, "_trainer", None)
            total_steps = getattr(tr, "estimated_stepping_batches", -1) if tr is not None else -1
        if total_steps is None or total_steps <= 0:
            total_steps = 100000  # Safe fallback
        
        lr_schedule = str(self.args.get("lr_schedule", "wsd")).lower()
        warmup_ratio = float(self.args.get("warmup_ratio", 0.05))
        stable_ratio = float(self.args.get("stable_ratio", 0.70))
        min_lr_ratio = float(self.args.get("min_lr_ratio", 0.01))

        warmup_steps = int(total_steps * warmup_ratio)
        stable_steps = int(total_steps * (warmup_ratio + stable_ratio))

        def lr_lambda(current_step: int):
            if lr_schedule in ("constant", "flat", "none"):
                if warmup_steps > 0 and current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))
                return 1.0
            elif lr_schedule == "wsd":
                if current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))
                elif current_step < stable_steps:
                    return 1.0
                else:
                    decay_steps = max(1, total_steps - stable_steps)
                    progress = min(1.0, float(current_step - stable_steps) / float(decay_steps))
                    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
            else:
                # Cosine decay with minimum learning rate floor to prevent late training freeze
                if current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))
                progress = min(1.0, float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
                return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = LambdaLR(optimizer, lr_lambda)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",  # Crucial: update LR every step, not every epoch!
            },
        }

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """
        Allow resuming training from a checkpoint using the default/configured
        learning rate rather than the previously saved (and decayed) learning rate.
        """
        if self.args.get("reset_lr_on_resume", True):
            checkpoint["optimizer_states"] = []
            checkpoint["lr_schedulers"] = []

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        """Persist explicit model architectural configuration and vocabulary in checkpoint."""
        if hasattr(self, "model_cfg") and self.model_cfg is not None:
            checkpoint["model_cfg"] = self.model_cfg
        elif "model_cfg" in self.args:
            checkpoint["model_cfg"] = self.args["model_cfg"]
        if hasattr(self, "vocabulary") and self.vocabulary is not None:
            checkpoint["vocabulary"] = self.vocabulary
