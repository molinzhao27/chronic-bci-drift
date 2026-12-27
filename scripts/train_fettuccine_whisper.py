#!/usr/bin/env python
"""Train FETTUCCINE on historical T15 or T12 sessions. BEST uses historical greedy validation WER."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch
import torch.distributed as dist
from transformers import WhisperForConditionalGeneration, WhisperTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from bit_experiments import fettuccine_data as fd
from bit_experiments.fettuccine_whisper import WIDTHS, AdamWTwoStage, dataset_preset, word_augmentation_module
from bit_experiments.fettuccine_sync import AsyncDriveSyncer, DriveCheckpoints, run_id


AUG_FIELDS = ("channel_gain_sd", "max_channel_masks", "max_masked_channels", "max_time_masks",
              "jitter_steps", "white_noise_sd")
WORD_FIELDS = ("word_warp_prob", "word_gain_sd", "word_crop_prob", "word_splice_prob")
FRONTIER_FIELDS = ("dataset_preset", "adapter_widths", "lora_rank", "lora_dropout", "label_smoothing",
                   "ema_decay", "lr_adapter", "lr_lora", "lr_min", "warmup_epochs", "weight_decay",
                   "aux_ctc_weight", "aux_ctc_type", "day_input_mode", "day_identity_dropout", *AUG_FIELDS, *WORD_FIELDS)


class TeacherParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        opts = super().parse_args(args, namespace)
        if opts.cache is None:
            name = "t12_b2t24_cache.h5" if opts.dataset_preset == "t12" else "t15_b2t25_cache.h5"
            opts.cache = ROOT / "data/processed" / name
        for key, value in dataset_preset(opts.dataset_preset).items():
            if getattr(opts, key) is None:
                setattr(opts, key, value)
        return opts


def widths_arg(value):
    widths = [int(v) for v in value.split(",")]
    if len(widths) != 4 or min(widths) < 1:
        raise argparse.ArgumentTypeError("Expected four positive comma-separated adapter widths")
    return widths


def parser():
    p = TeacherParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--cache", type=Path, help="HDF5 cache (defaults to the preset's participant)")
    p.add_argument("--out", type=Path, required=True)
    fd.split_arguments(p, select_days=True)
    p.add_argument("--hf-model", default="openai/whisper-base.en")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lora-start-epoch", type=int, default=35)
    p.add_argument("--dataset-preset", choices=("t15", "t12"), default="t15",
                   help="Tables 8/11 defaults; explicit options override the preset")
    p.add_argument("--adapter-widths", type=widths_arg, default=list(WIDTHS))
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-dropout", type=float)
    p.add_argument("--label-smoothing", type=float, default=0.)
    p.add_argument("--ema-decay", type=float, default=0., help="EMA per optimizer update (zero disables)")
    p.add_argument("--lr-adapter", type=float, help="Adapter-group peak LR; enables separate warmup/cosine curves")
    p.add_argument("--lr-lora", type=float, help="LoRA-group peak LR from its activation epoch")
    p.add_argument("--lr-min", type=float)
    p.add_argument("--warmup-epochs", type=int, default=0, help="Linear warmup from each group's first active epoch")
    p.add_argument("--weight-decay", type=float)
    p.add_argument("--gain-sd", "--channel-gain-sd", dest="channel_gain_sd", type=float)
    p.add_argument("--channel-mask-count", "--max-channel-masks", dest="max_channel_masks", type=int)
    p.add_argument("--channel-mask-max", "--max-masked-channels", dest="max_masked_channels", type=int)
    p.add_argument("--time-mask-count", "--max-time-masks", dest="max_time_masks", type=int)
    p.add_argument("--jitter-max", "--jitter-steps", dest="jitter_steps", type=int)
    p.add_argument("--white-noise-sd", type=float)
    p.add_argument("--aux-ctc-weight", type=float, default=0.)
    p.add_argument("--aux-ctc-type", choices=("char28", "phoneme41"), default="char28")
    p.add_argument("--alignments", type=Path, help="Verified historical word alignment .json or .npz")
    for key in WORD_FIELDS:
        p.add_argument("--" + key.replace("_", "-"), type=float, default=0.)
    p.add_argument("--day-input-mode", choices=("none", "ortho", "shift_scale_ortho"), default="none")
    p.add_argument("--day-identity-dropout", type=float, default=0.)
    p.add_argument("--extend-encoder-positions", type=int, default=0,
                   help="Extend Whisper encoder sinusoidal positions to N bins (0 keeps backbone default 1500)")
    p.add_argument("--single-gelu", action="store_true", default=False,
                   help="Apply a single GELU across the identity stem instead of legacy double-GELU")
    p.add_argument("--batch-size", type=int, default=16, help="Effective batch per AdamW update")
    p.add_argument("--length-bucket-mult", type=int, default=0,
                   help="Length-bucketing multiplier (0=legacy order, 1=runtime intra-batch sort, >=2=locked mega-bucket)")
    p.add_argument("--prefetch-batches", type=int, default=2, help="CPU batches to queue (0 runs synchronously)")
    p.add_argument("--micro-batch-size", type=int, default=2, help="Physical batch; gradients accumulate to --batch-size")
    p.add_argument("--eval-batch-size", type=int, default=0,
                   help="Validation physical batch size (0 defaults to --micro-batch-size)")
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--sync-every", type=int, default=0,
                   help="Save LAST.pt and sync to Drive every N epochs (0 defaults to --eval-every)")
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=("cuda", "cpu"))
    p.add_argument("--no-fused-adamw", dest="fused_adamw", action="store_false", default=True,
                   help="Disable CUDA fused AdamW kernel (default: auto-enabled on CUDA)")
    p.add_argument("--compile", action="store_true", help="Compile Whisper encoder with torch.compile(dynamic=True)")
    p.add_argument("--resume", action="store_true", help="Resume the latest committed local or remote epoch")
    p.add_argument("--rclone-bin", default="rclone")
    p.add_argument("--rclone-dest", help="Dedicated remote run directory, e.g. remote:bci-storage/checkpoints/t15-small")
    p.add_argument("--no-async-rclone-sync", dest="async_rclone_sync", action="store_false", default=True,
                   help="Run Drive rclone uploads synchronously instead of via hardlink background snapshots")
    return p


def export_best(out, best, split_manifest, metadata):
    fd.save_checkpoint(out / "BEST.pt", dict(model=best["model"], epoch=best["epoch"], manifest=split_manifest,
                                            **metadata))
    fd.write_rows(out / "decodes/val_greedy_real.csv", best["rows"])


def export_final_ema(out, ema, epoch, split_manifest, metadata, rows=None):
    state = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}
    fd.save_checkpoint(out / "FINAL_EMA.pt",
                       dict(model=state, epoch=int(epoch), is_ema=True, manifest=split_manifest, **metadata))
    if rows is not None:
        fd.write_rows(out / "decodes/val_greedy_final_ema.csv", rows)


def write_log(out, history):
    tmp = out / "log.jsonl.tmp"
    tmp.write_text("".join(json.dumps(record, allow_nan=False) + "\n" for record in history))
    tmp.replace(out / "log.jsonl")


def architecture(args, past):
    keys = ("adapter_widths", "lora_rank", "lora_dropout", "label_smoothing", "ema_decay", "aux_ctc_type",
            "aux_ctc_weight", "day_input_mode", "day_identity_dropout", "dataset_preset")
    arch = {k: getattr(args, k) for k in keys} | dict(
        day_ids=past if args.day_input_mode != "none" else None,
        augment_options={k: getattr(args, k) for k in AUG_FIELDS})
    if getattr(args, "extend_encoder_positions", 0):
        arch["extend_encoder_positions"] = int(args.extend_encoder_positions)
    if getattr(args, "single_gelu", False):
        arch["single_gelu"] = True
    return arch


RUNTIME_ONLY_SETTINGS = ("resume", "out", "cache", "device", "rclone_dest", "rclone_bin", "alignments",
                         "sync_every", "prefetch_batches", "compile", "eval_batch_size", "fused_adamw",
                         "async_rclone_sync")
# Physical micro-batch size is persisted in fresh run.json to preserve exact legacy run_id hashes,
# and may be overridden on --resume across GPUs without mutating run.json or run_id.
RESUME_OVERRIDABLE_SETTINGS = ("micro_batch_size",)


def _strip_runtime_settings(settings: dict, *, for_resume: bool = False) -> dict:
    ignored = (*RUNTIME_ONLY_SETTINGS, *RESUME_OVERRIDABLE_SETTINGS) if for_resume else RUNTIME_ONLY_SETTINGS
    cleaned = {k: v for k, v in settings.items() if k not in ignored}
    # Intra-batch sorting (mult in {0, 1}) preserves exact batch membership and objective;
    # mega-batch bucketing (mult >= 2) changes per-token batch normalization and is locked.
    if cleaned.get("length_bucket_mult") in (0, 1):
        cleaned.pop("length_bucket_mult", None)
    if not cleaned.get("extend_encoder_positions"):
        cleaned.pop("extend_encoder_positions", None)
    if not cleaned.get("single_gelu"):
        cleaned.pop("single_gelu", None)
    return cleaned


def check_resume_info(saved, current):
    saved = {k: v for k, v in saved.items() if k != "versions"}
    curr = {k: v for k, v in current.items() if k != "versions"}
    saved.setdefault("dataset", "brandman_2024_text")
    saved.setdefault("in_channels", 512)
    if "architecture" not in saved:
        legacy = parser().parse_args(["--out", "."])
        saved["architecture"] = architecture(legacy, saved["manifest"]["past"])
        saved["settings"] = {k: getattr(legacy, k) for k in FRONTIER_FIELDS} | saved["settings"]
    saved["settings"] = _strip_runtime_settings(saved["settings"], for_resume=True)
    curr["settings"] = _strip_runtime_settings(curr["settings"], for_resume=True)
    if saved != curr:
        raise ValueError("Resume settings or cache split differ from the original run")


class TrainingWords:
    def __init__(self, args, split, train, val, train_ids):
        self.module = word_augmentation_module()
        if args.alignments is None:
            raise ValueError("Word augmentation requires --alignments")
        try:
            from build_historical_t15_alignments import load_and_verify_alignments
        except ImportError as exc:
            raise RuntimeError("Word augmentation requires the historical alignment loader") from exc
        aligned, meta = load_and_verify_alignments(args.alignments, split, split_objs={"train": train, "val": val})
        self.intervals = aligned["train"]
        self.digest = meta["npz_sha256"]
        self.pool = (self.module.SameDaySplicePool(train, train_ids, self.intervals)
                     if args.word_splice_prob else None)
        self.options = {k: getattr(args, k) for k in WORD_FIELDS}

    def apply(self, trial, text, index, day, rng):
        bins = self.module.ms_to_bins(self.intervals.get(index))
        x, text, _ = self.module.augment_words(trial, text, bins, rng=rng, trial_id=index, day_idx=day,
                                               split="train", splice_pool=self.pool, **self.options)
        return x, text


def ctc_encoder(kind, *, fixed_sentences=None):
    from bit_experiments.subword_ctc import CharTokenizer, PhonemeTokenizer
    if kind == "char28":
        return CharTokenizer().encode
    if fixed_sentences is not None:
        from bit_experiments.ctc_recal import enable_bit_imports
        enable_bit_imports()
        tokenizer = PhonemeTokenizer()
        tokenizer.prepare(fixed_sentences)
        return tokenizer.encode
    return fd.phoneme_ctc_encoder()


def _init_ddp(requested_device: str):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False, 0, 0, 1, torch.device(requested_device), False
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if requested_device == "cuda":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    created_pg = False
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
        created_pg = True
    return True, rank, local_rank, world_size, device, created_pg


def _train_batch_ddp(model, optimizer, trials, targets, prompt, micro_batch, device, *,
                     global_total_tokens: int | None, global_total_trials: int,
                     day_ids=None, ctc_targets=None, decoder_batches=None, ctc_batches=None,
                     async_metrics: bool = True):
    """Exact token/trial-weighted multi-GPU batch using coalesced gradient all-reduce."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    if global_total_tokens is None:
        tok_t = torch.tensor(sum(map(len, targets)), device=device, dtype=torch.int64)
        dist.all_reduce(tok_t, op=dist.ReduceOp.SUM)
        global_total_tokens = int(tok_t.item())
    raw_model = getattr(model, "_orig_mod", model)
    has_dict = hasattr(raw_model, "__dict__")
    loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    ce_sum = torch.zeros((), device=device, dtype=torch.float32)
    ctc_sum = torch.zeros((), device=device, dtype=torch.float32)
    for lo in range(0, len(trials), micro_batch):
        ys = targets[lo:lo + micro_batch]
        xs = [x.to(device, non_blocking=True) for x in trials[lo:lo + micro_batch]]
        mb_idx = lo // micro_batch
        staged = None if decoder_batches is None else decoder_batches[mb_idx]
        staged_ctc = None if ctc_batches is None else ctc_batches[mb_idx]
        fraction = sum(map(len, ys)) / max(1, global_total_tokens)
        ctc_fraction = len(ys) / max(1, global_total_trials)
        if has_dict:
            raw_model.__dict__.pop("_last_loss_parts", None)
        with fd.autocast(device):
            if day_ids is None and ctc_targets is None and staged is None and staged_ctc is None:
                loss = model.loss(xs, ys, prompt) * fraction
                loss_d = loss.detach().float()
                ce_part, ctc_part = loss_d, loss_d.new_zeros(())
            else:
                extra_kw = {}
                if staged is not None:
                    extra_kw["staged_decoder"] = staged
                if staged_ctc is not None:
                    extra_kw["staged_ctc"] = staged_ctc
                loss = model.loss(
                    xs, ys, prompt, ce_fraction=fraction, ctc_fraction=ctc_fraction,
                    ctc_targets=None if ctc_targets is None else ctc_targets[lo:lo + len(ys)],
                    day_ids=None if day_ids is None else day_ids[lo:lo + len(ys)],
                    **extra_kw,
                )
                loss_d = loss.detach().float()
                parts = raw_model.__dict__.get("_last_loss_parts") if has_dict else None
                if parts is not None:
                    ce_part, ctc_part = parts[0].detach().float(), parts[1].detach().float()
                else:
                    ce_part, ctc_part = loss_d, loss_d.new_zeros(())
        loss.backward()
        loss_sum = loss_sum + loss_d
        ce_sum = ce_sum + ce_part
        ctc_sum = ctc_sum + ctc_part
    trainable = [p for p in model.parameters() if p.requires_grad]
    by_dtype: dict[torch.dtype, list[torch.nn.Parameter]] = {}
    for p in trainable:
        by_dtype.setdefault(p.dtype, []).append(p)
    for params in by_dtype.values():
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
        flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        for p, synced in zip(params, torch._utils._unflatten_dense_tensors(flat, grads), strict=True):
            p.grad = synced
    metrics_vec = torch.stack((loss_sum, ce_sum, ctc_sum))
    grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 5., error_if_nonfinite=not async_metrics)
    optimizer.step()
    if async_metrics:
        return metrics_vec.unsqueeze(0), grad_norm.detach()
    dist.all_reduce(metrics_vec, op=dist.ReduceOp.SUM)
    return float(metrics_vec[0].item())


def _distributed_predictions(model, tokenizer, split, indices, micro_batch, device, max_tokens, rank, world_size):
    local_positions = list(range(rank, len(indices), world_size))
    local_indices = [indices[p] for p in local_positions]
    local_rows = fd.predictions(model, tokenizer, split, local_indices, micro_batch, device, max_tokens)
    gathered = [None] * world_size
    dist.all_gather_object(gathered, list(zip(local_positions, local_rows, strict=True)))
    rows = [None] * len(indices)
    for chunk in gathered:
        for pos, row in chunk:
            rows[pos] = row
    return rows


def run(args):
    if args.all_days and (args.split != "val" or args.allow_test):
        raise ValueError("All-days training requires --val-only")
    if args.split == "test" and not args.allow_test:
        raise ValueError("--split test requires --allow-test")
    if min(args.epochs, args.batch_size, args.micro_batch_size, args.eval_every, args.max_tokens) < 1:
        raise ValueError("Epochs, batch sizes and evaluation intervals/lengths must be positive")
    if args.lora_start_epoch < 0 or args.seed < 0 or args.length_bucket_mult < 0 or args.eval_batch_size < 0:
        raise ValueError("Expected nonnegative seed, LoRA start epoch, length_bucket_mult and eval_batch_size")
    if args.extend_encoder_positions < 0:
        raise ValueError("Expected nonnegative --extend-encoder-positions")
    if not 0 <= args.ema_decay < 1:
        raise ValueError("EMA decay must be in [0, 1)")
    if not 0 <= args.aux_ctc_weight < math.inf:
        raise ValueError("Auxiliary CTC weight must be finite and nonnegative")
    if any(not 0 <= getattr(args, k) <= 1 for k in WORD_FIELDS if k.endswith("_prob")):
        raise ValueError("Word augmentation probabilities must be in [0, 1]")
    if (any(not 0 <= getattr(args, k) < math.inf for k in (*AUG_FIELDS, "word_gain_sd"))
            or (args.max_channel_masks and not args.max_masked_channels)):
        raise ValueError("Invalid Table 11 gain, mask, jitter or noise setting")
    is_ddp, rank, local_rank, world_size, device, created_pg = _init_ddp(args.device)
    is_main = (rank == 0)
    out = args.out
    drive = DriveCheckpoints(args.rclone_dest, args.rclone_bin) if (args.rclone_dest and is_main) else None
    try:
        return _run_impl(args, out, device, drive, is_ddp=is_ddp, rank=rank, world_size=world_size, is_main=is_main)
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def _run_impl(args, out, device, drive, *, is_ddp: bool, rank: int, world_size: int, is_main: bool):
    with h5py.File(args.cache, "r") as cache:
        train, val = fd.CacheSplit(cache, "train"), fd.CacheSplit(cache, "val")
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.benchmark = True
            train.preload()
            val.preload()
        split = fd.manifest(train, val, args.pretrain_max_day,
                            args.heldout_dates.split(",") if args.heldout_dates is not None else None,
                            all_days=args.all_days)
        train_ids, val_ids = train.indices(split["past"]), val.indices(split["past"])
        words = None
        if any(getattr(args, k) for k in WORD_FIELDS):
            words = TrainingWords(args, split, train, val, train_ids)
        ctc_encode = None
        if args.aux_ctc_weight:
            fixed = None if args.word_crop_prob or args.word_splice_prob else (train.reference(i) for i in train_ids)
            ctc_encode = ctc_encoder(args.aux_ctc_type, fixed_sentences=fixed)
        settings = _strip_runtime_settings(
            {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        )
        if not args.all_days:
            settings.pop("all_days")  # Existing Frontier checkpoints hash the exact settings dictionary.
        import transformers
        arch = architecture(args, split["past"])
        run_info = dict(dataset=train.dataset, in_channels=train.in_channels, settings=settings,
                        manifest=split, n_train=len(train_ids), n_val=len(val_ids), architecture=arch,
                        augmentations="fettuccine_table11_aligned" if words else "fettuccine_table11_no_word",
                        versions=dict(torch=torch.__version__, transformers=transformers.__version__))
        if words:
            run_info["alignments_sha256"] = words.digest
        metadata = dict(architecture=arch, in_channels=train.in_channels, hf_model=args.hf_model,
                        run_id=run_id(run_info))
        if is_main:
            out.mkdir(parents=True, exist_ok=True)
            if not args.resume and any(out.iterdir()):
                raise ValueError("Use a new output directory or --resume")
            if args.resume and drive is None and not (out / "run.json").exists():
                raise ValueError("Local --resume requires an existing run.json")
            if (out / "run.json").exists():
                saved_info = fd.read_run_info(out)
                check_resume_info(saved_info, run_info)
                metadata["run_id"] = run_id(saved_info)
            if drive:
                drive.restore(out, resume=args.resume, check_info=lambda saved: check_resume_info(saved, run_info))
                if (out / "run.json").exists():
                    metadata["run_id"] = run_id(fd.read_run_info(out))
            if (args.resume and not (out / "LAST.pt").exists()
                    and any((out / name).exists() for name in ("BEST.pt", "log.jsonl", "summary.json"))):
                raise ValueError("Cannot resume completed epochs without LAST.pt")
            if not (out / "run.json").exists():
                if (out / "LAST.pt").exists():
                    raise ValueError("Local LAST.pt has no matching run.json")
                if (out / "backbone").exists():
                    raise ValueError("Existing local backbone has no matching run.json")
                fd.write_json(out / "run.json", run_info)
            # A partially downloaded backbone never becomes visible. The run descriptor
            # pins the settings even if the process stops before the directory rename.
            if not (out / "backbone").is_dir():
                with TemporaryDirectory(prefix=".setup-", dir=out) as scratch:
                    source = Path(scratch) / "backbone"
                    backbone = WhisperForConditionalGeneration.from_pretrained(args.hf_model)
                    tokenizer = WhisperTokenizerFast.from_pretrained(args.hf_model)
                    backbone.save_pretrained(source)
                    tokenizer.save_pretrained(source)
                    del backbone
                    source.replace(out / "backbone")
            if drive:
                drive.publish_setup(out)
        if is_ddp:
            dist.barrier()
            if not is_main and (out / "run.json").exists():
                metadata["run_id"] = run_id(fd.read_run_info(out))
        torch.manual_seed(args.seed)
        model, tokenizer = fd.load_model(out)
        if (getattr(model.whisper.config, "is_multilingual", False)
                or getattr(getattr(model.whisper, "generation_config", None), "is_multilingual", False)
                or model.whisper.config.eos_token_id == 50257):
            tokenizer.set_prefix_tokens(language="en", task="transcribe", predict_timestamps=False)
        model.to(device)
        optimizer = AdamWTwoStage(model, args.epochs, args.lora_start_epoch, lr_adapter=args.lr_adapter,
                                  lr_lora=args.lr_lora, lr_min=args.lr_min, warmup_epochs=args.warmup_epochs,
                                  weight_decay=args.weight_decay, fused=None if args.fused_adamw else False)
        ema = fd.TeacherEMA(model, args.ema_decay) if args.ema_decay else None
        history, best = [], None
        if args.resume and (out / "LAST.pt").exists():
            state = torch.load(out / "LAST.pt", map_location="cpu", weights_only=True)
            if state.get("run_id", metadata["run_id"]) != metadata["run_id"]:
                raise ValueError("Local LAST.pt belongs to a different teacher run")
            fd.restore(model, state["model"])
            optimizer.load_state_dict(state["optimizer"])
            history, best = state["history"], state["best"]
            if ema:
                ema.load_state_dict(state["ema"])
            del state
            if is_main:
                write_log(out, history)
                if best:
                    export_best(out, best, split, metadata)
                if drive:
                    drive.publish(out, history, best, publish_best=True)
        if is_ddp:
            dist.barrier()
        prompt = tokenizer.prefix_tokens
        pad_id = model.whisper.config.pad_token_id
        max_positions = model.whisper.config.max_target_positions
        use_days = model.day_input is not None
        eval_bs = args.eval_batch_size or args.micro_batch_size
        if args.compile:
            fd.compile_for_training(model)
        compile_targets = []
        if args.compile:
            if "_compiled_adapter_fn" in model.__dict__:
                compile_targets.append("teacher.adapter")
            compile_targets.append("teacher.encoder")
            if "_compiled_fast_decoder" in model.__dict__:
                compile_targets.append("teacher.decoder")
        if is_main:
            for stale_snap in out.glob(".rclone_snap_*"):
                shutil.rmtree(stale_snap, ignore_errors=True)
        syncer = AsyncDriveSyncer(drive) if (drive and args.async_rclone_sync and is_main) else None
        if is_main:
            runtime_summary = dict(
                device=str(device),
                world_size=int(world_size),
                encoder_positions=int(model.whisper.model.encoder.embed_positions.num_embeddings),
                single_gelu=bool(getattr(model, "single_gelu", False)),
                micro_batch_size=int(args.micro_batch_size),
                length_bucket_mult=int(args.length_bucket_mult),
                length_bucket_locked=bool(args.length_bucket_mult >= 2),
                prefetch_batches=int(args.prefetch_batches),
                eval_batch_size=int(eval_bs),
                fused_adamw=bool(optimizer.defaults.get("fused")),
                async_rclone_sync=bool(syncer is not None),
                compile=bool(args.compile),
                compile_targets=compile_targets,
                finite_check_every_steps=int(fd.FINITE_CHECK_EVERY),
                prefix_tokens=[int(t) for t in prompt],
            )
            print(f"[runtime] {json.dumps(runtime_summary, sort_keys=True)}", file=sys.stderr, flush=True)

        def _shard_batch(b_trials, b_ys, b_ctcs, b_days):
            g_trials = len(b_trials)
            g_tokens = sum(map(len, b_ys))
            if not is_ddp:
                dec_batches = fd.prepare_teacher_decoder_batches(
                    b_ys, args.micro_batch_size, prompt, pad_id, max_positions, device
                )
                ctc_batches = fd.prepare_teacher_ctc_batches(b_ctcs, args.micro_batch_size, device)
                return ([fd.pin_for_training(x, device) for x in b_trials], b_ys, b_ctcs, b_days,
                        dec_batches, ctc_batches, g_tokens, g_trials)
            lo_r = (g_trials * rank) // world_size
            hi_r = (g_trials * (rank + 1)) // world_size
            r_trials = [fd.pin_for_training(x, device) for x in b_trials[lo_r:hi_r]]
            r_ys = b_ys[lo_r:hi_r]
            r_ctcs = None if b_ctcs is None else b_ctcs[lo_r:hi_r]
            r_days = b_days[lo_r:hi_r]
            dec_batches = (fd.prepare_teacher_decoder_batches(
                r_ys, args.micro_batch_size, prompt, pad_id, max_positions, device
            ) if r_ys else [])
            ctc_batches = (fd.prepare_teacher_ctc_batches(r_ctcs, args.micro_batch_size, device)
                           if r_ctcs is not None and r_ctcs else None)
            return r_trials, r_ys, r_ctcs, r_days, dec_batches, ctc_batches, g_tokens, g_trials

        def training_batches(epoch):
            order = np.random.default_rng([args.seed, epoch]).permutation(train_ids).tolist()
            if args.length_bucket_mult <= 0:
                word_rng = (np.random.default_rng([args.seed, epoch, 1, rank]) if (words and is_ddp)
                            else (np.random.default_rng([args.seed, epoch, 1]) if words else None))
                for lo in range(0, len(order), args.batch_size):
                    ids = order[lo:lo + args.batch_size]
                    g_trials = len(ids)
                    if is_ddp:
                        lo_r = (g_trials * rank) // world_size
                        hi_r = (g_trials * (rank + 1)) // world_size
                        r_ids = ids[lo_r:hi_r]
                        texts = [train.reference(i) for i in r_ids]
                        trials = [train.spikes(i) for i in r_ids]
                        days = train.days[r_ids].tolist() if r_ids else []
                        if words:
                            for j, i in enumerate(r_ids):
                                trials[j], texts[j] = words.apply(trials[j], texts[j], i, days[j], word_rng)
                        r_ys = fd.tokenize(texts, tokenizer) if texts else []
                        r_ctcs = ([ctc_encode(s) for s in texts] if texts else []) if ctc_encode else None
                        dec_batches = (fd.prepare_teacher_decoder_batches(
                            r_ys, args.micro_batch_size, prompt, pad_id, max_positions, device
                        ) if r_ys else [])
                        ctc_batches = (fd.prepare_teacher_ctc_batches(r_ctcs, args.micro_batch_size, device)
                                       if r_ctcs is not None and r_ctcs else None)
                        yield ([fd.pin_for_training(x, device) for x in trials], r_ys, r_ctcs, days,
                               dec_batches, ctc_batches, None, g_trials)
                    else:
                        texts = [train.reference(i) for i in ids]
                        trials = [train.spikes(i) for i in ids]
                        days = train.days[ids].tolist()
                        if words:
                            for j, i in enumerate(ids):
                                trials[j], texts[j] = words.apply(trials[j], texts[j], i, days[j], word_rng)
                        ys = fd.tokenize(texts, tokenizer)
                        ctcs = [ctc_encode(s) for s in texts] if ctc_encode else None
                        yield _shard_batch(trials, ys, ctcs, days)
                return

            word_rng = np.random.default_rng([args.seed, epoch, 1]) if words else None
            bucket_rng = np.random.default_rng([args.seed, epoch, 2])
            mega_size = args.batch_size * args.length_bucket_mult
            for mega_lo in range(0, len(order), mega_size):
                mega_ids = order[mega_lo : mega_lo + mega_size]
                texts = [train.reference(i) for i in mega_ids]
                trials = [train.spikes(i) for i in mega_ids]
                days = train.days[mega_ids].tolist()
                if words:
                    for j, i in enumerate(mega_ids):
                        trials[j], texts[j] = words.apply(trials[j], texts[j], i, days[j], word_rng)
                ys_all = fd.tokenize(texts, tokenizer)
                ctcs_all = [ctc_encode(s) for s in texts] if ctc_encode else [None] * len(mega_ids)
                items = list(zip(trials, ys_all, ctcs_all, days, strict=True))
                for group in fd.iter_length_bucketed_batches(
                    items, args.batch_size, args.length_bucket_mult, bucket_rng,
                    key_fn=lambda row: (len(row[0]), len(row[1])),
                ):
                    b_trials = [r[0] for r in group]
                    b_ys = [r[1] for r in group]
                    b_ctcs = [r[2] for r in group] if ctc_encode else None
                    b_days = [r[3] for r in group]
                    yield _shard_batch(b_trials, b_ys, b_ctcs, b_days)

        preempt_flag = [False]
        prev_handlers = {}

        def _handle_preempt(signum, _frame):
            preempt_flag[0] = True
            if is_main:
                print(f"[signal] received signal {signum}; will checkpoint and stop at epoch boundary",
                      file=sys.stderr, flush=True)

        for sig_name in ("SIGTERM", "SIGUSR1"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                try:
                    prev_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, _handle_preempt)
                except ValueError:
                    pass

        final_ema_rows = None
        preempted_stop = False
        try:
            submitted_async_sync = False
            for epoch in range(len(history), args.epochs):
                t0 = time.monotonic()
                if syncer is not None:
                    syncer.raise_if_fatal()
                torch.manual_seed((args.seed + epoch * 1009 + rank) if is_ddp else (args.seed + epoch))
                lr = optimizer.set_epoch(epoch)
                raw_losses = []
                with fd.prefetch_iter(lambda: training_batches(epoch), args.prefetch_batches) as batches:
                    for trials, ys, ctcs, days, dec_batches, ctc_batches, g_tokens, g_trials in batches:
                        if is_ddp:
                            raw_losses.append(_train_batch_ddp(
                                model, optimizer, trials, ys, prompt, args.micro_batch_size,
                                device, global_total_tokens=g_tokens, global_total_trials=g_trials,
                                ctc_targets=ctcs, day_ids=days if use_days else None,
                                decoder_batches=dec_batches, ctc_batches=ctc_batches, async_metrics=True,
                            ))
                        else:
                            raw_losses.append(fd.train_batch(
                                model, optimizer, trials, ys, prompt, args.micro_batch_size,
                                device, ctc_targets=ctcs, day_ids=days if use_days else None,
                                decoder_batches=dec_batches, ctc_batches=ctc_batches, async_metrics=True,
                            ))
                        if ema:
                            ema.update()
                        if fd.FINITE_CHECK_EVERY > 0 and len(raw_losses) % fd.FINITE_CHECK_EVERY == 0:
                            fd.check_async_losses_finite(raw_losses[-fd.FINITE_CHECK_EVERY:])
                losses, ce_losses, ctc_losses = fd.resolve_async_loss_parts(raw_losses)
                if is_ddp:
                    ep_metrics = torch.tensor(
                        [float(np.mean(losses)), float(np.mean(ce_losses)), float(np.mean(ctc_losses))],
                        device=device, dtype=torch.float64,
                    )
                    dist.all_reduce(ep_metrics, op=dist.ReduceOp.SUM)
                    mean_loss, mean_ce, mean_ctc = ep_metrics.tolist()
                else:
                    mean_loss, mean_ce, mean_ctc = (
                        float(np.mean(losses)), float(np.mean(ce_losses)), float(np.mean(ctc_losses))
                    )
                record = dict(
                    epoch=epoch,
                    lr=lr,
                    loss=mean_loss,
                    ce_loss=mean_ce,
                    ctc_loss=mean_ctc,
                    steps=len(losses),
                    length_bucket_mult=int(args.length_bucket_mult),
                )
                if optimizer.group_rates:
                    record["lr_lora"] = optimizer.param_groups[1]["lr"]
                improved = False
                if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
                    with ema.evaluating() if ema else nullcontext():
                        if is_ddp:
                            rows = _distributed_predictions(
                                model, tokenizer, val, val_ids, eval_bs, device, args.max_tokens, rank, world_size
                            )
                        else:
                            rows = fd.predictions(model, tokenizer, val, val_ids, eval_bs, device, args.max_tokens)
                        record["val"] = fd.metrics(rows)
                        if ema and epoch + 1 == args.epochs:
                            final_ema_rows = rows
                        improved = best is None or record["val"]["wer"] < best["wer"]
                        if improved:
                            best = dict(epoch=epoch, wer=record["val"]["wer"], model=fd.learned_state(model), rows=rows)
                stop_now = preempt_flag[0]
                if is_ddp:
                    flag_t = torch.tensor(1 if stop_now else 0, device=device, dtype=torch.int32)
                    dist.all_reduce(flag_t, op=dist.ReduceOp.MAX)
                    stop_now = bool(flag_t.item())
                if syncer is not None:
                    if submitted_async_sync and not syncer.verified_once:
                        syncer.flush()
                    else:
                        syncer.raise_if_fatal()
                history.append(record)
                sync_every = max(1, int(args.sync_every or args.eval_every))
                should_sync = (epoch + 1) % sync_every == 0 or epoch + 1 == args.epochs or improved or stop_now
                if is_main:
                    if should_sync:
                        checkpoint = dict(model=fd.learned_state(model), optimizer=optimizer.state_dict(),
                                          best=best, history=history, manifest=split, **metadata)
                        if ema:
                            checkpoint["ema"] = ema.shadow
                        fd.save_checkpoint(out / "LAST.pt", checkpoint)
                        del checkpoint
                    if improved:
                        export_best(out, best, split, metadata)
                    write_log(out, history)
                    if drive and should_sync:
                        if syncer is not None and not stop_now:
                            syncer.submit(out, history, best, publish_best=improved)
                            submitted_async_sync = True
                        else:
                            if syncer is not None:
                                syncer.flush()
                            is_final = (epoch + 1 == args.epochs) or stop_now
                            delays = (10, 30) if is_final else (10,)
                            for attempt in range(len(delays) + 1):
                                try:
                                    drive.publish(out, history, best, publish_best=improved)
                                    break
                                except (RuntimeError, subprocess.TimeoutExpired) as exc:
                                    if isinstance(exc, RuntimeError) and not str(exc).startswith("rclone "):
                                        raise
                                    if attempt < len(delays):
                                        print(f"WARNING: Drive publish failed at epoch {epoch} ({exc}); retrying in {delays[attempt]}s", flush=True)
                                        time.sleep(delays[attempt])
                                        continue
                                    if is_final:
                                        raise
                                    print(f"WARNING: transient Drive publish failed at epoch {epoch} ({exc}); continuing training", flush=True)
                    print(json.dumps(record), flush=True)
                    print(f"[timing] epoch={epoch} wall_s={time.monotonic() - t0:.2f}", file=sys.stderr, flush=True)
                if is_ddp:
                    dist.barrier()
                if stop_now:
                    preempted_stop = True
                    break
            if syncer is not None:
                ok = syncer.close()
                if submitted_async_sync and not ok:
                    drive.publish(out, history, best, publish_best=bool(best))
            if preempted_stop and len(history) < args.epochs:
                if is_main:
                    print(f"[preempt] checkpointed cleanly at epoch {history[-1]['epoch']}; exiting for requeue",
                          file=sys.stderr, flush=True)
                return None
            if is_main and ema is not None and history:
                export_final_ema(out, ema, history[-1]["epoch"], split, metadata, rows=final_ema_rows)
                if drive:
                    drive.command("copyto", str(out / "FINAL_EMA.pt"), drive.remote("FINAL_EMA.pt"), "--checksum")
                    if (out / "decodes/val_greedy_final_ema.csv").is_file():
                        drive.command("copyto", str(out / "decodes/val_greedy_final_ema.csv"),
                                      drive.remote("decodes/val_greedy_final_ema.csv"), "--checksum")
            capacity = model.whisper.model.encoder.embed_positions.num_embeddings
            summary = dict(dataset=train.dataset, in_channels=train.in_channels,
                           encoder_positions=capacity, nominal_frame_hz=50,
                           time_compressed_train=int((np.diff(train.offsets)[train_ids] > capacity).sum()),
                           time_compressed_val=int((np.diff(val.offsets)[val_ids] > capacity).sum()),
                           parameters=dict(backbone=sum(p.numel() for n, p in model.whisper.named_parameters()
                                                        if not n.endswith((".a.weight", ".b.weight"))),
                                           lora=sum(p.numel() for n, p in model.whisper.named_parameters()
                                                    if n.endswith((".a.weight", ".b.weight"))),
                                           adapter=sum(p.numel() for p in model.adapter.parameters())),
                           best_epoch=best["epoch"], val=fd.metrics(best["rows"]), epochs=len(history),
                           n_train=len(train_ids), future_days=split["future"])
            if ema is not None and history:
                if final_ema_rows is not None:
                    summary["final_ema_val"] = fd.metrics(final_ema_rows)
                elif "val" in history[-1]:
                    summary["final_ema_val"] = history[-1]["val"]
            if args.split == "test":
                fd.restore(model, best["model"])
                test = fd.CacheSplit(cache, "test", allow_test=args.allow_test)
                if is_ddp:
                    rows = _distributed_predictions(
                        model, tokenizer, test, test.indices(split["past"]), eval_bs, device, args.max_tokens,
                        rank, world_size,
                    )
                else:
                    rows = fd.predictions(model, tokenizer, test, test.indices(split["past"]), eval_bs,
                                          device, args.max_tokens)
                if is_main:
                    fd.write_rows(out / "decodes/test_greedy_real.csv", rows)
                summary["test"] = fd.metrics(rows)
            if is_main:
                fd.write_json(out / "summary.json", summary)
                if drive:
                    drive.command("copyto", str(out / "summary.json"), drive.remote("summary.json"), "--checksum")
            if is_ddp:
                dist.barrier()
            return summary
        finally:
            for sig, handler in prev_handlers.items():
                try:
                    signal.signal(sig, handler)
                except ValueError:
                    pass
            if syncer is not None:
                syncer.shutdown_no_throw()


if __name__ == "__main__":
    run(parser().parse_args())
