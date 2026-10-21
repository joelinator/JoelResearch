#!/usr/bin/env python3
"""
DFlowNovo v3 — Full From-Scratch MassIVE-KB Foundation Training Pipeline (H100 VRAM-Optimized).

Combines all four algorithmic upgrades and full H100 SXM5 VRAM/throughput optimizations:
  1. Exact Beta-Time Coupled Rao-Blackwellized Continuous-Time Absorbing-CTMC ELBO
     (`use_rao_blackwell_elbo=True`) + SUBS carry-over precursor & prefix Huber mass losses:
       - Zero wasted m=0 samples, zero (1 - k(t))^{-1} variance blow-up, zero Jensen bias,
         and exact uniform 1/L_b coverage of m in {1, 2} terminal dipeptide steps.
  2. Unfiltered peptide length support (`1 <= L <= 50`, removing the legacy `L >= 7` filter).
  3. Expanded spectral peak budget (`top_k_peaks = 400`, configurable up to 800).
  4. Full 24-epoch Warmup-Stable-Decay (WSD) schedule from scratch with EMA (`decay=0.9996`).
  5. H100 GPU VRAM & Throughput Engineering:
       - Native fused Flash/cuDNN SDPA attention (zero O(B*H*P^2) mask materialization, zero stream syncs).
       - Sparse masked-only Cross-Entropy gathering (~3.5x lower CE backward memory).
       - Zero-copy Arrow C-buffer slicing + O(N) `np.argpartition` top-K peak selection.
       - Worker-side Length-Bucketed Pool Collation (~2.6x-3.3x less padding VRAM waste) with `persistent_workers=True`.
       - Fused CUDA `AdamW(fused=True)`, `zero_grad(set_to_none=True)`, fused `_foreach` EMA,
         `torch.compile(dynamic=True)` (preserving clean state_dict keys), and automatic VRAM batch-size tuning.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger

ROOT = Path(__file__).resolve().parent.parent
sys.path = [p for p in sys.path if p != str(Path(__file__).resolve().parent)]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from config.defaults import DEFAULTS
from data.data import build_vocabulary
from data.massive_kb import build_massive_kb_dataloaders
from train.callbacks import EMACallback
from train.lightning import DFMLightningModule


class StreamingEpochCallback(pl.Callback):
    """Advances shared cross-worker shard shuffle epoch on MassIVEKBStreamingDataset."""

    def __init__(self, dataset, epoch_offset: int = 0) -> None:
        super().__init__()
        self.dataset = dataset
        self.epoch_offset = int(epoch_offset)

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(int(trainer.current_epoch) + self.epoch_offset)


class AtomicBestExportCallback(pl.Callback):
    """
    Atomically exports lean EMA weights-only checkpoints to persistent storage (`models/`)
    whenever validation generative I/L peptide accuracy (`valid_gen_exact_match_il`) improves.
    """

    def __init__(
        self,
        best_export_path: Path,
        ema_callback: EMACallback | None = None,
        monitor_key: str = "valid_gen_exact_match_il",
        initial_best_score: float = -1.0,
    ) -> None:
        super().__init__()
        self.best_export_path = Path(best_export_path)
        self.ema_callback = ema_callback
        self.monitor_key = monitor_key
        self.best_score = float(initial_best_score)

    def _build_lean_payload(self, trainer: pl.Trainer, pl_module: pl.LightningModule, score: float) -> dict:
        state_dict = {k: v.detach().cpu().clone() for k, v in pl_module.state_dict().items()}
        if self.ema_callback is not None and self.ema_callback.shadow_params:
            for k, v in self.ema_callback.shadow_params.items():
                if k in state_dict:
                    state_dict[k] = v.detach().cpu().clone()
        return {
            "epoch": int(trainer.current_epoch),
            "global_step": int(trainer.global_step),
            "val_exact_il": float(score),
            "state_dict": state_dict,
            "model_cfg": getattr(pl_module, "model_cfg", None),
            "vocabulary": dict(pl_module.vocabulary) if getattr(pl_module, "vocabulary", None) is not None else None,
            "hyper_parameters": {"args": dict(pl_module.args)},
        }

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if getattr(trainer, "sanity_checking", False):
            return
        metrics = trainer.callback_metrics
        if self.monitor_key not in metrics:
            return
        val = metrics[self.monitor_key]
        score = float(val.item() if torch.is_tensor(val) else val)

        shm_latest = Path(trainer.default_root_dir) / "checkpoints" / "ema_latest_weights.ckpt"
        shm_latest.parent.mkdir(parents=True, exist_ok=True)
        payload = self._build_lean_payload(trainer, pl_module, score)
        tmp_shm = shm_latest.with_suffix(".ckpt.tmp")
        torch.save(payload, tmp_shm)
        os.replace(tmp_shm, shm_latest)

        if score > self.best_score:
            prev = self.best_score
            self.best_score = score
            self.best_export_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = self.best_export_path.parent / f".{self.best_export_path.name}.tmp"
            torch.save(payload, tmp_dst)
            os.replace(tmp_dst, self.best_export_path)
            print(
                f"[AtomicBestExport] New best {self.monitor_key}={score*100:.2f}% "
                f"(prev={max(0.0, prev)*100:.2f}%) at step {trainer.global_step} -> {self.best_export_path}",
                flush=True,
            )


class StepThroughputAndVRAMLogger(pl.Callback):
    """Logs step throughput (spectra/sec), padded shape efficiency, and GPU VRAM telemetry."""

    def __init__(self, batch_size: int, log_every_n_steps: int = 100) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.log_every_n_steps = log_every_n_steps
        self._t0: float | None = None
        self._step0: int = 0
        self._seq_len_acc: float = 0.0
        self._peak_len_acc: float = 0.0
        self._acc_n: int = 0

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._t0 = time.perf_counter()
        self._step0 = trainer.global_step

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx: int) -> None:
        if isinstance(batch, (tuple, list)) and len(batch) >= 5:
            self._peak_len_acc += float(batch[0].shape[1])
            self._seq_len_acc += float(batch[4].shape[1])
            self._acc_n += 1

        step = trainer.global_step
        if step > 0 and step % self.log_every_n_steps == 0 and self._t0 is not None:
            dt = max(1e-6, time.perf_counter() - self._t0)
            dsteps = max(1, step - self._step0)
            steps_per_s = dsteps / dt
            actual_bs = int(batch[0].shape[0]) if isinstance(batch, (tuple, list)) else self.batch_size
            spec_per_s = steps_per_s * actual_bs
            avg_l = self._seq_len_acc / max(1, self._acc_n)
            avg_p = self._peak_len_acc / max(1, self._acc_n)

            pl_module.log("perf/steps_per_sec", steps_per_s, on_step=True, on_epoch=False, logger=True)
            pl_module.log("perf/spectra_per_sec", spec_per_s, on_step=True, on_epoch=False, logger=True)
            pl_module.log("perf/avg_padded_seq_len", avg_l, on_step=True, on_epoch=False, logger=True)
            pl_module.log("perf/avg_padded_peaks", avg_p, on_step=True, on_epoch=False, logger=True)

            vram_str = ""
            if torch.cuda.is_available():
                alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
                res_gb = torch.cuda.max_memory_reserved() / (1024**3)
                pl_module.log("perf/vram_max_alloc_gb", alloc_gb, on_step=True, on_epoch=False, logger=True)
                pl_module.log("perf/vram_max_reserved_gb", res_gb, on_step=True, on_epoch=False, logger=True)
                vram_str = f" | VRAM={alloc_gb:.1f}/{res_gb:.1f} GiB"

            lr = trainer.optimizers[0].param_groups[0]["lr"] if trainer.optimizers else 0.0
            loss_val = outputs["loss"].item() if isinstance(outputs, dict) and "loss" in outputs else (
                outputs.item() if torch.is_tensor(outputs) else float("nan")
            )
            print(
                f"[Step {step:6d}] loss={loss_val:.4f} | lr={lr:.3e} | "
                f"{steps_per_s:.2f} step/s ({spec_per_s:,.0f} spec/s) | "
                f"pad(L={avg_l:.1f}, P={avg_p:.0f}){vram_str}",
                flush=True,
            )
            self._t0 = time.perf_counter()
            self._step0 = step
            self._seq_len_acc = 0.0
            self._peak_len_acc = 0.0
            self._acc_n = 0


def auto_tune_h100_batch_size(
    vocabulary: dict[str, int],
    model_cfg: dict,
    top_k_peaks: int,
    max_length: int,
    target_vram_fraction: float = 0.72,
    candidates: tuple[int, ...] = (1024, 1536, 2048, 2560, 3072, 4096),
) -> int:
    """
    Probes real bf16 forward + backward + fused-AdamW peak VRAM on CUDA in ascending order
    for worst-case `(L = max_length, P = top_k_peaks)` buckets and selects the largest
    batch size staying safely below `target_vram_fraction` of total GPU memory.
    """
    import traceback

    if not torch.cuda.is_available():
        return 1024

    total_vram = torch.cuda.get_device_properties(0).total_memory
    budget_bytes = int(total_vram * target_vram_fraction)
    probe_L = max_length
    probe_P = top_k_peaks
    asc_cands = tuple(sorted(candidates))
    print(
        f"[VRAM Auto-Tuner] Probing batch sizes {asc_cands} at worst-case (L={probe_L}, P={probe_P}) "
        f"against {budget_bytes / (1024**3):.1f} GiB budget ({target_vram_fraction*100:.0f}% of {total_vram / (1024**3):.1f} GiB)...",
        flush=True,
    )

    chosen = asc_cands[0]
    for bs in asc_cands:
        probe_model = None
        opt = None
        batch = None
        loss = None
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            probe_args = {
                "model_cfg": model_cfg,
                "learning_rate": 3e-4,
                "weight_decay": 1e-4,
                "noising_scheme": "mask",
                "use_rao_blackwell_elbo": True,
                "label_smoothing": 0.005,
                "anchor_weight": 0.02,
                "length_weight_alpha": 0.5,
                "warmstart_aux_weights": False,
                "epochs": 24,
            }
            probe_model = DFMLightningModule(vocabulary, probe_args).cuda().train()
            opt = probe_model.configure_optimizers()["optimizer"]

            mz = torch.rand((bs, probe_P), device="cuda", dtype=torch.float32) * 1500.0 + 100.0
            inten = torch.rand((bs, probe_P), device="cuda", dtype=torch.float32)
            prec_m = torch.full((bs,), 1800.0, device="cuda", dtype=torch.float32)
            prec_c = torch.full((bs,), 2, device="cuda", dtype=torch.long)
            seq = torch.randint(0, 20, (bs, probe_L), device="cuda", dtype=torch.long)
            mz_comp = prec_m.unsqueeze(1) - mz
            lengths = torch.full((bs,), probe_L, device="cuda", dtype=torch.long)
            pad_mask = torch.zeros((bs, probe_L), device="cuda", dtype=torch.bool)
            spec_mask = torch.zeros((bs, probe_P), device="cuda", dtype=torch.bool)
            batch = (mz, inten, prec_m, prec_c, seq, mz_comp, lengths, pad_mask, spec_mask)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = probe_model._shared_step(batch, 0, mode="train")
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()

            peak_bytes = torch.cuda.max_memory_allocated()
            ok = peak_bytes <= budget_bytes
            print(
                f"  -> batch_size={bs:4d}: worst-case peak_alloc={peak_bytes / (1024**3):5.2f} GiB "
                f"({'OK' if ok else 'STOP - EXCEEDS BUDGET'})",
                flush=True,
            )
            if ok:
                chosen = bs
            else:
                break
        except RuntimeError as e:
            traceback.clear_frames(e.__traceback__)
            if "out of memory" in str(e).lower():
                print(f"  -> batch_size={bs:4d}: reached VRAM ceiling, keeping batch_size={chosen}", flush=True)
                break
            raise
        finally:
            del loss, batch, opt, probe_model
            gc.collect()
            torch.cuda.empty_cache()

    print(f"[VRAM Auto-Tuner] Selected optimal H100 batch_size = {chosen}", flush=True)
    return chosen


def parse_args():
    parser = argparse.ArgumentParser(
        description="DFlowNovo v3 — From-Scratch Rao-Blackwellized CTMC ELBO Training on Full MassIVE-KB."
    )
    parser.add_argument("--data-dir", type=str, default="/dev/shm/massive_kb")
    parser.add_argument("--train-shards", type=int, default=256)
    parser.add_argument("--valid-shards", type=int, default=1)
    parser.add_argument("--resume-from", type=str, default="", help="Empty = clean from-scratch initialization.")
    parser.add_argument("--export-best-to", type=str, default="models/dfm_massive_kb_v3.ckpt")
    parser.add_argument("--output-dir", type=str, default="/dev/shm/massive_kb_v3_run")
    parser.add_argument("--log-dir", type=str, default="", help="Optional persistent directory for tb_logs and csv_logs.")
    parser.add_argument("--epoch-offset", type=int, default=-1, help="-1 = auto from resumed checkpoint epoch + 1.")
    parser.add_argument("--run-name", type=str, default="dfm_massive_kb_v3_rb_elbo_p400_24ep")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--auto-batch-size", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--min-length", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--lr-schedule", type=str, default="wsd", choices=["wsd", "cosine", "constant"])
    parser.add_argument("--warmup-ratio", type=float, default=0.04)
    parser.add_argument("--stable-ratio", type=float, default=0.66)
    parser.add_argument("--min-lr-ratio", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.005)
    parser.add_argument("--anchor-weight", type=float, default=0.02)
    parser.add_argument("--peak-dropout", type=float, default=0.10)
    parser.add_argument("--top-k-peaks", type=int, default=400)
    parser.add_argument("--length-bucketed", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bucket-pool-mult", type=int, default=16)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--encoder-grad-checkpoint", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--shuffle-buffer-size", type=int, default=8192)
    parser.add_argument("--val-check-steps", type=int, default=10000)
    parser.add_argument("--gen-eval-proxy-batches", type=int, default=8)
    parser.add_argument("--eval-chunk-size", type=int, default=512)
    parser.add_argument("--inference-steps", type=int, default=20)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.9996)
    parser.add_argument("--limit-train-batches", type=int, default=0, help="0 = full dataset.")
    parser.add_argument("--limit-val-batches", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2027)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pl.seed_everything(args.seed, workers=True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    vocabulary = build_vocabulary(include_ptms=True)
    ckpt_meta = None
    if args.resume_from and Path(args.resume_from).is_file():
        ckpt_meta = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        if isinstance(ckpt_meta, dict) and "vocabulary" in ckpt_meta and ckpt_meta["vocabulary"]:
            vocabulary = ckpt_meta["vocabulary"]

    with open(output_dir / "vocabulary.json", "w") as f:
        json.dump(vocabulary, f, indent=2)

    model_cfg = {
        "model_dim": DEFAULTS.model.model_dim,
        "encoder_layers": DEFAULTS.model.encoder_layers,
        "encoder_heads": DEFAULTS.model.encoder_heads,
        "encoder_ff_dim": DEFAULTS.model.encoder_ff_dim,
        "decoder_blocks": DEFAULTS.model.decoder_blocks,
        "decoder_heads": DEFAULTS.model.decoder_heads,
        "mlp_hidden_dim": DEFAULTS.model.mlp_hidden_dim,
        "max_charge": DEFAULTS.model.max_charge,
        "max_length": args.max_length,
        "min_length": args.min_length,
        "dropout": DEFAULTS.model.dropout,
        "implicit_length": False,
        "gradient_checkpointing": args.grad_checkpoint,
        "encoder_gradient_checkpointing": (args.encoder_grad_checkpoint or args.grad_checkpoint),
        "decoder_gradient_checkpointing": args.grad_checkpoint,
    }
    if ckpt_meta is not None and isinstance(ckpt_meta.get("model_cfg"), dict):
        model_cfg.update(ckpt_meta["model_cfg"])
        model_cfg["gradient_checkpointing"] = args.grad_checkpoint
        model_cfg["encoder_gradient_checkpointing"] = (args.encoder_grad_checkpoint or args.grad_checkpoint)
        model_cfg["decoder_gradient_checkpointing"] = args.grad_checkpoint

    if args.auto_batch_size and torch.cuda.is_available():
        args.batch_size = auto_tune_h100_batch_size(
            vocabulary=vocabulary,
            model_cfg=model_cfg,
            top_k_peaks=args.top_k_peaks,
            max_length=args.max_length,
        )

    train_loader, valid_loader, est_batches_per_epoch = build_massive_kb_dataloaders(
        vocab=vocabulary,
        train_shards=args.train_shards,
        valid_shards=args.valid_shards,
        target_dir=args.data_dir,
        batch_size=args.batch_size,
        min_length=args.min_length,
        max_length=args.max_length,
        num_workers=args.num_workers,
        top_k=args.top_k_peaks,
        peak_dropout=args.peak_dropout,
        streaming=(args.train_shards > 5),
        shuffle_buffer_size=args.shuffle_buffer_size,
        length_bucketed_batches=args.length_bucketed,
        bucket_pool_multiplier=args.bucket_pool_mult,
    )

    if args.limit_train_batches and args.limit_train_batches > 0:
        steps_per_epoch = min(est_batches_per_epoch, args.limit_train_batches)
    else:
        steps_per_epoch = est_batches_per_epoch
    opt_steps_per_epoch = max(1, steps_per_epoch // max(1, args.grad_accum))
    total_steps = opt_steps_per_epoch * args.epochs

    is_warmstart = ckpt_meta is not None
    args_dict = vars(args).copy()
    args_dict.update(
        {
            "model_cfg": model_cfg,
            "learning_rate": args.lr,
            "total_steps": total_steps,
            "noising_scheme": "mask",
            "use_rao_blackwell_elbo": True,
            "use_masked_elbo_loss": False,
            "stratified_time_sampling": True,
            "warmstart_aux_weights": is_warmstart,
            "use_length_weighted_loss": True,
            "length_weight_alpha": 0.5,
            "top_k_lengths": 3,
            "length_beam_alpha": 0.01,
            "decoding_strategy": "confidence",
            "decoding_temperature": 0.0,
            "fragment_matching_weight": 0.5,
            "trypsin_prior": False,
            "mask_self_attention": True,
            "use_knapsack_filter": True,
            "knapsack_tol_da": 0.10,
            "implicit_length": False,
        }
    )

    print("=========================================================================", flush=True)
    print("  DFlowNovo v3 — From-Scratch Rao-Blackwellized MassIVE-KB Pipeline", flush=True)
    print(f"  Init Mode:       {'Warm-Start (' + args.resume_from + ')' if is_warmstart else 'CLEAN FROM SCRATCH'}", flush=True)
    print(f"  Shards & Support:{args.train_shards} train / {args.valid_shards} val | {args.min_length} <= L <= {args.max_length} | P <= {args.top_k_peaks} peaks", flush=True)
    print(f"  Batch & Bucket:  batch_size={args.batch_size} (accum={args.grad_accum}) | length_bucketed={args.length_bucketed} | compile={args.compile}", flush=True)
    print(f"  Steps & WSD:     ~{opt_steps_per_epoch:,} opt steps/ep x {args.epochs} ep = ~{total_steps:,} steps (lr={args.lr:.2e})", flush=True)
    print(f"  Objective:       Exact Beta-Time Rao-Blackwellized CTMC ELBO + SUBS Mass (ls={args.label_smoothing}, anchor={args.anchor_weight})", flush=True)
    print(f"  Output Dir:      {output_dir} (Export Best -> {args.export_best_to})", flush=True)
    print("=========================================================================", flush=True)

    model = DFMLightningModule(vocabulary, args_dict)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model initialized: {total_params / 1e6:.2f}M parameters", flush=True)

    resumed_best_score = -1.0
    auto_epoch_offset = 0
    if ckpt_meta is not None:
        if isinstance(ckpt_meta, dict):
            if ckpt_meta.get("val_exact_il") is not None:
                resumed_best_score = float(ckpt_meta["val_exact_il"])
            if ckpt_meta.get("epoch") is not None:
                auto_epoch_offset = int(ckpt_meta["epoch"]) + 1
        state_dict = ckpt_meta.get("state_dict", ckpt_meta) if isinstance(ckpt_meta, dict) else ckpt_meta
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(
            f"  Warm-started from {args.resume_from}: missing={len(missing)}, unexpected={len(unexpected)}, "
            f"prev_best_val_il={max(0.0, resumed_best_score)*100:.2f}%, epoch_offset={auto_epoch_offset}",
            flush=True,
        )
        del ckpt_meta

    effective_epoch_offset = args.epoch_offset if args.epoch_offset >= 0 else auto_epoch_offset
    log_root = Path(args.log_dir) if args.log_dir else output_dir
    log_root.mkdir(parents=True, exist_ok=True)

    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ema_cb = EMACallback(decay=args.ema_decay, update_interval=1)
    best_cb = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="best-gen-exact-{step:06d}-{valid_gen_exact_match_il:.4f}",
        monitor="valid_gen_exact_match_il",
        mode="max",
        save_top_k=2,
        save_weights_only=True,
    )
    export_cb = AtomicBestExportCallback(
        best_export_path=ROOT / args.export_best_to,
        ema_callback=ema_cb,
        monitor_key="valid_gen_exact_match_il",
        initial_best_score=resumed_best_score,
    )

    tb_logger = TensorBoardLogger(
        save_dir=str(log_root / "tb_logs"),
        name=args.run_name,
        default_hp_metric=False,
    )
    csv_logger = CSVLogger(
        save_dir=str(log_root / "csv_logs"),
        name=args.run_name,
    )

    callbacks = [
        StreamingEpochCallback(train_loader.dataset, epoch_offset=effective_epoch_offset),
        StepThroughputAndVRAMLogger(batch_size=args.batch_size, log_every_n_steps=100),
        LearningRateMonitor(logging_interval="step"),
        best_cb,
        export_cb,
        ema_cb,
    ]

    val_interval = min(args.val_check_steps, steps_per_epoch) if args.val_check_steps > 0 else 1.0

    trainer = pl.Trainer(
        default_root_dir=str(output_dir),
        max_epochs=args.epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="bf16-mixed" if torch.cuda.is_available() else 32,
        accumulate_grad_batches=args.grad_accum,
        gradient_clip_val=1.0,
        log_every_n_steps=25,
        val_check_interval=val_interval,
        num_sanity_val_steps=0,
        limit_train_batches=(args.limit_train_batches if args.limit_train_batches > 0 else None),
        limit_val_batches=args.limit_val_batches,
        callbacks=callbacks,
        logger=[tb_logger, csv_logger],
    )

    t0 = time.perf_counter()
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=valid_loader)
    elapsed_h = (time.perf_counter() - t0) / 3600.0

    final_ema_path = (ROOT / args.export_best_to).with_name("dfm_massive_kb_v3_final_ema.ckpt")
    final_payload = export_cb._build_lean_payload(trainer, model, export_cb.best_score)
    tmp_final = final_ema_path.parent / f".{final_ema_path.name}.tmp"
    torch.save(final_payload, tmp_final)
    os.replace(tmp_final, final_ema_path)
    print(
        f"[Done] MassIVE-KB v3 training completed in {elapsed_h:.2f} hours. "
        f"Saved final WSD-annealed EMA weights -> {final_ema_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
