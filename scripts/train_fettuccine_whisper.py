#!/usr/bin/env python
"""Train FETTUCCINE on historical T15 or T12 sessions. BEST uses historical greedy validation WER."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bit_experiments import fettuccine_data as fd
from bit_experiments.fettuccine_whisper import AdamWTwoStage


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--cache", type=Path, default=ROOT / "data/processed/t15_b2t25_cache.h5")
    p.add_argument("--out", type=Path, required=True)
    split = p.add_mutually_exclusive_group()
    split.add_argument("--pretrain-max-day", type=int, help="Inclusive last historical day, e.g. 29 for Paper 2")
    split.add_argument("--heldout-dates", help="Comma-separated future YYYY.MM.DD dates (T15 default: five paper dates)")
    fd.split_arguments(p)
    p.add_argument("--hf-model", default="openai/whisper-base.en")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lora-start-epoch", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=16, help="Effective batch per AdamW update")
    p.add_argument("--micro-batch-size", type=int, default=2, help="Physical batch; gradients accumulate to --batch-size")
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=("cuda", "cpu"))
    p.add_argument("--resume", action="store_true", help="Resume LAST.pt in the specified run directory")
    return p


def export_best(out, best, split_manifest):
    fd.save_checkpoint(out / "BEST.pt", dict(model=best["model"], epoch=best["epoch"], manifest=split_manifest))
    fd.write_rows(out / "decodes/val_greedy_real.csv", best["rows"])


def write_log(out, history):
    tmp = out / "log.jsonl.tmp"
    tmp.write_text("".join(json.dumps(record, allow_nan=False) + "\n" for record in history))
    tmp.replace(out / "log.jsonl")


def run(args):
    if args.split == "test" and not args.allow_test:
        raise ValueError("--split test requires --allow-test")
    if min(args.epochs, args.batch_size, args.micro_batch_size, args.eval_every, args.max_tokens) < 1:
        raise ValueError("Epochs, batch sizes and evaluation intervals/lengths must be positive")
    if args.lora_start_epoch < 0 or args.seed < 0:
        raise ValueError("Expected nonnegative seed and LoRA start epoch")
    out, device = args.out, torch.device(args.device)
    with h5py.File(args.cache, "r") as cache:
        train, val = fd.CacheSplit(cache, "train"), fd.CacheSplit(cache, "val")
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.benchmark = True
            train.preload()
            val.preload()
        split = fd.manifest(train, val, args.pretrain_max_day,
                            args.heldout_dates.split(",") if args.heldout_dates is not None else None)
        train_ids, val_ids = train.indices(split["past"]), val.indices(split["past"])
        settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                    if k not in ("resume", "out", "cache", "device")}
        import transformers
        run_info = dict(dataset=train.dataset, in_channels=train.in_channels, settings=settings,
                        manifest=split, n_train=len(train_ids), n_val=len(val_ids),
                        augmentations="fettuccine_table11_no_word",
                        versions=dict(torch=torch.__version__, transformers=transformers.__version__))
        out.mkdir(parents=True, exist_ok=True)
        if args.resume:
            saved_info = {k: v for k, v in fd.read_run_info(out).items() if k != "versions"}
            curr_info = {k: v for k, v in run_info.items() if k != "versions"}
            if saved_info != curr_info:
                raise ValueError("Resume settings or cache split differ from the original run")
        else:
            if any(out.iterdir()):
                raise ValueError("Use a new output directory or --resume")
            # Store the exact original HF weights, generation config and tokenizer for offline reload.
            backbone = WhisperForConditionalGeneration.from_pretrained(args.hf_model)
            tokenizer = WhisperTokenizerFast.from_pretrained(args.hf_model)
            backbone.save_pretrained(out / "backbone")
            tokenizer.save_pretrained(out / "backbone")
            del backbone
            fd.write_json(out / "run.json", run_info)
        torch.manual_seed(args.seed)
        model, tokenizer = fd.load_model(out)
        model.to(device)
        optimizer = AdamWTwoStage(model, args.epochs, args.lora_start_epoch)
        history, best = [], None
        if args.resume and (out / "LAST.pt").exists():
            state = torch.load(out / "LAST.pt", map_location="cpu", weights_only=True)
            fd.restore(model, state["model"])
            optimizer.load_state_dict(state["optimizer"])
            history, best = state["history"], state["best"]
            write_log(out, history)
            if best:
                export_best(out, best, split)
        for epoch in range(len(history), args.epochs):
            torch.manual_seed(args.seed + epoch)
            order = np.random.default_rng([args.seed, epoch]).permutation(train_ids).tolist()
            lr = optimizer.set_epoch(epoch)
            losses = []
            for lo in range(0, len(order), args.batch_size):
                ids = order[lo:lo + args.batch_size]
                ys = fd.tokenize([train.reference(i) for i in ids], tokenizer)
                losses.append(fd.train_batch(model, optimizer, [train.spikes(i) for i in ids], ys,
                                             tokenizer.prefix_tokens, args.micro_batch_size, device))
            record = dict(epoch=epoch, lr=lr, loss=float(np.mean(losses)), steps=len(losses))
            improved = False
            if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
                rows = fd.predictions(model, tokenizer, val, val_ids, args.micro_batch_size, device, args.max_tokens)
                record["val"] = fd.metrics(rows)
                improved = best is None or record["val"]["wer"] < best["wer"]
                if improved:
                    best = dict(epoch=epoch, wer=record["val"]["wer"], model=fd.learned_state(model), rows=rows)
            history.append(record)
            fd.save_checkpoint(out / "LAST.pt", dict(model=fd.learned_state(model), optimizer=optimizer.state_dict(),
                                                      best=best, history=history))
            if improved:
                export_best(out, best, split)
            write_log(out, history)
            print(json.dumps(record), flush=True)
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
        if args.split == "test":
            fd.restore(model, best["model"])
            test = fd.CacheSplit(cache, "test", allow_test=args.allow_test)
            rows = fd.predictions(model, tokenizer, test, test.indices(split["past"]), args.micro_batch_size,
                                  device, args.max_tokens)
            fd.write_rows(out / "decodes/test_greedy_real.csv", rows)
            summary["test"] = fd.metrics(rows)
        fd.write_json(out / "summary.json", summary)
        return summary


if __name__ == "__main__":
    run(parser().parse_args())
