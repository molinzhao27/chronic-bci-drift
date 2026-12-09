#!/usr/bin/env python
"""Fit a session-independent phoneme CTC decoder and select BEST on historical val PER."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bit_experiments import ctc_recal as ctc
from bit_experiments import fettuccine_data as fd

DEFAULT_INIT = ROOT / "checkpoints/ssl_human/BEST_core"
LEGACY_CORE_SHA = "c24160eb5383cc7809fd7d63051ea0e45bee37072ad8028a6b657a130058db7b"


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--backbone", choices=ctc.BACKBONES, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--init", help="BIT encoder directory (default ssl_human/BEST_core transfer control), or 'none' for scratch")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    fd.split_arguments(p, select_days=True)
    p.add_argument("--resume", action="store_true")
    return p


def init_provenance(init):
    if init is None:
        return dict(scope="past_only_from_scratch", init=None)
    digest = hashlib.sha256((init / "encoder.bin").read_bytes()).hexdigest()
    scope = "external_core_chronology_unverified"
    if digest == LEGACY_CORE_SHA:
        scope = "transfer_control_ssl_used_future_sessions"
    return dict(scope=scope, init=str(init), encoder_sha256=digest)


def write_history(out, history):
    tmp = out / "log.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in history))
    tmp.replace(out / "log.jsonl")


def run(args):
    if args.all_days and (args.split != "val" or args.allow_test):
        raise ValueError("All-days training requires --val-only")
    if args.split == "test" and not args.allow_test:
        raise ValueError("--split test requires --allow-test")
    if min(args.epochs, args.eval_every, args.batch_size) < 1 or args.seed < 0 or not 0 < args.lr < math.inf:
        raise ValueError("Invalid training settings")
    init = None if args.init in ("none", None) else Path(args.init)
    if args.backbone == "bit_phoneme_ctc" and args.init is None:
        init = DEFAULT_INIT
    if args.all_days and init is not None:
        raise ValueError("All-days CTC training requires scratch initialization (--init none)")
    if args.backbone == "gru_phoneme_ctc" and init is not None:
        raise ValueError("GRU trains from scratch")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(out.iterdir()):
        raise ValueError("Use a new output directory or --resume")
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    with h5py.File(args.cache, "r") as cache:
        train, val = fd.CacheSplit(cache, "train"), fd.CacheSplit(cache, "val")
        channels, default_cutoff = ctc.DATASETS[train.dataset]
        if train.in_channels != channels:
            raise ValueError("Cache channel count differs from participant layout")
        cutoff = args.pretrain_max_day
        if cutoff is None and args.heldout_dates is None and not args.all_days:
            cutoff = default_cutoff
        split = fd.manifest(train, val, cutoff, args.heldout_dates.split(",") if args.heldout_dates is not None else None,
                            all_days=args.all_days)
        train_ids, val_ids = train.indices(split["past"]), val.indices(split["past"])
        if args.device == "cuda":
            train.preload()
            val.preload()
        targets = ctc.PhonemeTargets()
        info = dict(backbone=args.backbone, dataset=train.dataset, in_channels=channels,
                    manifest=split, n_train=len(train_ids), n_val=len(val_ids),
                    seed=args.seed, lr=args.lr, batch_size=args.batch_size, eval_every=args.eval_every,
                    vocab=targets.tokenizer.to_dict(), provenance=init_provenance(init),
                    versions=dict(torch=str(torch.__version__)))
        model = ctc.CTCRecal(args.backbone, train.dataset, None if args.resume else init).to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
        history, best = [], None
        if args.resume:
            state = torch.load(out / "LAST.pt", map_location="cpu", weights_only=True)
            saved_run = json.loads((out / "run.json").read_text())
            for previous in (state["run"], saved_run):
                if any(previous.get(k) != v for k, v in info.items() if k != "versions"):
                    raise ValueError("Resume settings, vocabulary, initialization or split changed")
            info = state["run"]
            history, best = state["history"], state["best"]
            if args.epochs < len(history):
                raise ValueError("Requested epoch limit precedes LAST")
            model.decoder.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            del state
            if best:
                fd.save_checkpoint(out / "BEST.pt", best)
            write_history(out, history)
        else:
            info["init_report"] = getattr(model.decoder, "init_report", None)
        fd.write_json(out / "run.json", {**info, "requested_epochs": args.epochs, "device": args.device})
        print(f"[train] backbone={args.backbone} init_scope={info['provenance']['scope']} "
              f"past_days={len(split['past'])} train_trials={len(train_ids)}", flush=True)
        targets.get(train, train_ids)
        for epoch in range(len(history) + 1, args.epochs + 1):
            torch.manual_seed(args.seed + epoch)
            order = np.random.default_rng([args.seed, epoch]).permutation(train_ids).tolist()
            loss_sum = tokens = steps = 0
            for lo in range(0, len(order), args.batch_size):
                batch = order[lo:lo + args.batch_size]
                loss, n = ctc.train_batch(model, optimizer, [train.spikes(i) for i in batch], targets.get(train, batch))
                loss_sum += loss * n
                tokens += n
                steps += int(n > 0)
            if not steps:
                raise ValueError("No alignable phoneme sequences in historical training data")
            record = dict(epoch=epoch, loss=loss_sum / tokens, steps=steps, tokens=tokens)
            improved = False
            if epoch % args.eval_every == 0 or epoch == args.epochs:
                rows = ctc.hypotheses(model, val, val_ids, args.batch_size, targets.tokenizer)
                record["val"] = ctc.metrics(targets.score(val, rows))
                improved = best is None or record["val"]["per"] < best["val"]["per"]
            if improved:
                best = dict(epoch=epoch, run=info, val=record["val"], manifest=split,
                            model={k: w.detach().to("cpu", copy=True) for k, w in model.decoder.state_dict().items()})
            history.append(record)
            fd.save_checkpoint(out / "LAST.pt", dict(epoch=epoch, run=info, model=model.decoder.state_dict(),
                                                      optimizer=optimizer.state_dict(), best=best, history=history))
            if improved:
                fd.save_checkpoint(out / "BEST.pt", best)
            write_history(out, history)
            print(f"[train] {json.dumps(record)}", flush=True)
        summary = dict(backbone=args.backbone, dataset=train.dataset, in_channels=channels,
                       epochs=len(history), n_train=len(train_ids), n_val=len(val_ids), val=best["val"],
                       best_epoch=best["epoch"], provenance=info["provenance"], future_days=split["future"],
                       trainable_parameters=model.trainable_count())
        if args.split == "test":
            test = fd.CacheSplit(cache, "test", allow_test=args.allow_test)
            model.decoder.load_state_dict(best["model"])
            rows = ctc.hypotheses(model, test, test.indices(split["past"]), args.batch_size, targets.tokenizer)
            summary["test"] = ctc.metrics(targets.score(test, rows))
        fd.write_json(out / "summary.json", summary)
        return summary


if __name__ == "__main__":
    run(parser().parse_args())
