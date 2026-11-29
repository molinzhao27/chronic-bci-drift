#!/usr/bin/env python
"""E3 Stage 1: Phoneme-free Character or Compact-BPE CTC encoder pre-finetuning (docs/E2E_ROADMAP.md).

    <bit env>/python scripts/train_stage1_ctc.py \
        --out checkpoints/stage1_ctc/E3a_t15_char_s42 \
        --dataset brandman_2024_text \
        --init checkpoints/ssl_human/BEST_core \
        --tokenizer char \
        [--encoder-augment b2t_default] [--day-adapter ortho_post] \
        [--epochs 300] [--batch-size 32] [--lr 5e-4] [--eval-every 5] [--seed 42]

Also supports T12 (`--dataset willett_2023_text --dataset-cache data/processed/t12_b2t24_cache.h5`).

Saves `BEST/` in BIT's exact `NDT.save_checkpoint` format (`encoder.bin`, `encoder_config.pth`, `decoder.bin`)
with clean unwrapped BIT key names so `scripts/train_stage2.py --init <out>/BEST` loads it directly, plus
`subword_vocab.json`, `day_adapter.bin` and `temporal_frontend.bin` (when enabled), `summary.json`, and greedy val/test decodes.
Selection is strictly by BIT-val CER (never BIT-test); BIT-test is scored once at the end for reporting.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
BIT = ROOT / "external" / "bit"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(BIT))

from bit_experiments import day_adapter, encoder_augment, stage1, stage2, subword_ctc, temporal_frontend  # noqa: E402

SUPPORTED_DATASETS = ("brandman_2024_text", "willett_2023_text")


def load_splits(dataset_name: str, data_dir: Path, dataset_cache: Path | None, limit: int | None) -> dict[str, list[dict]]:
    if dataset_cache is not None:
        from bit_experiments.t12_data import load_cache

        ds = load_cache(dataset_cache)
    elif dataset_name == "brandman_2024_text":
        from data.brandman_2024_text.prepare_data import load_data

        ds = load_data(data_dir=str(data_dir / dataset_name), features=["tx1", "spikePow"])
    elif dataset_name == "willett_2023_text":
        from bit_experiments.t12_data import load_raw_t12

        ds = load_raw_t12(data_dir / dataset_name)
    else:
        raise ValueError(f"unsupported dataset {dataset_name!r}")
    ds.pop("holdout", None)
    all_days = [int(r.get("day_idx", -1)) for s in ("train", "val", "test") if s in ds for r in ds[s]]
    num_days_full = max(all_days) + 1 if max(all_days, default=-1) >= 0 else 1
    if limit:
        ds = {k: v[:limit] for k, v in ds.items()}
    return ds, num_days_full


def collate_ctc(rows: list[dict], tok, dataset_idx: int, device: torch.device) -> dict:
    """Right-pad spikes with -100, build masks/timestamps/day_idx and flat CTC targets."""
    b = len(rows)
    c = rows[0]["spikes"].shape[1]
    t_max = max(r["spikes"].shape[0] for r in rows)
    spikes = torch.full((b, t_max, c), -100.0, dtype=torch.float32)
    mask = torch.zeros((b, t_max), dtype=torch.long)
    ts = torch.zeros((b, t_max), dtype=torch.long)
    days = torch.zeros((b,), dtype=torch.long)
    encoded = [tok.encode(r["sentence"]) for r in rows]
    tgt_lens = torch.tensor([len(s) for s in encoded], dtype=torch.long)
    max_tgt = max((len(s) for s in encoded), default=1)
    targets = torch.zeros((b, max(1, max_tgt)), dtype=torch.long)

    for i, r in enumerate(rows):
        sp = torch.as_tensor(r["spikes"], dtype=torch.float32)
        n = sp.shape[0]
        spikes[i, :n] = sp
        mask[i, :n] = 1
        ts[i, :n] = torch.arange(n, dtype=torch.long)
        days[i] = int(r.get("day_idx", -1))
        if encoded[i]:
            targets[i, : len(encoded[i])] = torch.tensor(encoded[i], dtype=torch.long)

    return {
        "spikes": spikes.to(device),
        "spikes_mask": mask.to(device),
        "spikes_timestamp": ts.to(device),
        "dataset_name": torch.full((b,), dataset_idx, dtype=torch.long, device=device),
        "day_idx": days.to(device),
        "targets": targets.to(device),
        "target_lengths": tgt_lens.to(device),
        "sentences": [r["sentence"] for r in rows],
    }


def clean_encoder_state_dict(enc: nn.Module) -> dict[str, torch.Tensor]:
    """Export `NeuralEncoder.state_dict()` with standard unwrapped BIT key names.

    Strips wrapper prefixes (`smooth_and_noise.inner.*`, `embedder.read_in.inner.*`) and excludes day-adapter
    and temporal frontend weights (saved separately), so `stage2.load_init` loads `encoder.bin` identically to Arm A.
    """
    raw = enc.state_dict()
    clean = {}
    for k, v in raw.items():
        if ".adapter." in k or temporal_frontend.is_frontend_key(k):
            continue
        nk = k
        while ".inner." in nk:
            nk = nk.replace(".inner.", ".")
        clean[nk] = v.detach().cpu()
    return clean


def save_stage1_ctc_checkpoint(
    save_dir: Path,
    ndt: nn.Module,
    ctc_head: nn.Module,
    tok,
    config,
    meta: dict,
) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(clean_encoder_state_dict(ndt.encoder), save_dir / "encoder.bin")
    torch.save(dict(ndt.config.encoder), save_dir / "encoder_config.pth")
    torch.save(ctc_head.state_dict(), save_dir / "ctc_head.bin")
    torch.save(ndt.decoder.state_dict(), save_dir / "decoder.bin")
    subword_ctc.save_tokenizer(tok, save_dir / "subword_vocab.json")
    temporal_frontend.save_frontend(ndt, save_dir)
    adapter = day_adapter.find_day_adapter(ndt)
    if adapter is not None:
        torch.save(adapter.state_dict(), save_dir / "day_adapter.bin")
    (save_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=str))


def write_decodes_csv(path: Path, refs: list[str], hyps: list[str], seen: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial", "reference", "decoded", "seen_in_train"])
        for i, (r, h, s) in enumerate(zip(refs, hyps, seen)):
            w.writerow([i, r, h, bool(s)])


@torch.no_grad()
def evaluate_split(
    rows: list[dict],
    train_sentences: list[str],
    ndt: nn.Module,
    ctc_head: nn.Module,
    tok,
    dataset_idx: int,
    device: torch.device,
    batch_size: int,
    use_bf16: bool,
) -> tuple[dict, list[str], float]:
    ndt.eval()
    ctc_head.eval()
    adapter = day_adapter.find_day_adapter(ndt)
    loss_fn = nn.CTCLoss(blank=subword_ctc.BLANK_ID, reduction="sum", zero_infinity=True)
    hyps: list[str] = []
    refs: list[str] = []
    total_loss, total_toks = 0.0, 0
    for i in range(0, len(rows), batch_size):
        b = collate_ctc(rows[i : i + batch_size], tok, dataset_idx, device)
        ctx = adapter.using(b["day_idx"]) if adapter is not None else torch.no_grad()
        with ctx, torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            h, m, *_ = ndt.encoder(b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"],
                                   force_mask=False)
            log_probs = F.log_softmax(ctc_head(h).float(), dim=-1)
        in_lens = m.sum(dim=1).to(torch.long)
        tgt_lens = b["target_lengths"]
        valid = (tgt_lens > 0) & (tgt_lens <= in_lens)
        if bool(valid.any()):
            idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            lp = log_probs.index_select(0, idx).transpose(0, 1)
            flat_t = torch.cat([b["targets"][int(j), : int(tgt_lens[int(j)].item())] for j in idx])
            total_loss += float(loss_fn(lp, flat_t, in_lens.index_select(0, idx), tgt_lens.index_select(0, idx)).item())
            total_toks += int(tgt_lens.index_select(0, idx).sum().item())
        hyps.extend(subword_ctc.greedy_ctc_decode(log_probs, in_lens, tok))
        refs.extend(b["sentences"])
    seen = stage2.seen_mask(refs, train_sentences)
    metrics = subword_ctc.score_ctc_predictions(refs, hyps, seen)
    avg_loss = total_loss / max(1, total_toks)
    metrics["ctc_loss"] = float(avg_loss)
    ndt.train()
    ctc_head.train()
    return metrics, hyps, avg_loss


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dataset", choices=SUPPORTED_DATASETS, default="brandman_2024_text")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--dataset-cache", type=Path, default=None)
    ap.add_argument("--init", default="checkpoints/ssl_human/BEST_core", help="SSL checkpoint dir or 'none'")
    ap.add_argument("--tokenizer", choices=("char", "bpe"), default="char")
    ap.add_argument("--vocab-size", type=int, default=28, help="28 for char; 129 or 257 for compact BPE")
    ap.add_argument("--encoder-augment", default=None, help="preset from configs/encoder_upgrades.yaml (e.g. b2t_default)")
    ap.add_argument("--day-adapter", default=None, help="preset from configs/encoder_upgrades.yaml (e.g. ortho_post)")
    ap.add_argument("--temporal-frontend", help="temporal_frontend preset from configs/encoder_upgrades.yaml")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--patience", type=int, default=20, help="early-stop evals without val CER improvement (0=off)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=None, help="smoke-test limit per split")
    ap.add_argument("--val-only", action="store_true", default=False,
                    help="skip BIT-test evaluation at end of training (keep BIT-test locked during screening)")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_bf16 = device.type == "cuda"

    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Load dataset
    data_dir = args.data_dir if args.data_dir.is_absolute() else ROOT / args.data_dir
    cache = None if args.dataset_cache is None else (
        args.dataset_cache if args.dataset_cache.is_absolute() else ROOT / args.dataset_cache
    )
    ds, num_days = load_splits(args.dataset, data_dir, cache, args.limit)
    train_sentences = [r["sentence"] for r in ds["train"]]

    # Build phoneme-free subword tokenizer on training sentences only
    tok = subword_ctc.build_tokenizer(args.tokenizer, vocab_size=args.vocab_size, train_sentences=train_sentences)

    # Determine dataset index (num_days was computed before --limit)
    from utils.datasets import DATASET_TO_IDX

    dataset_idx = int(DATASET_TO_IDX[args.dataset])

    # Build NDT encoder from SSL BEST_core
    config = stage1.bit_sentence_config(args.dataset)
    init = None if args.init == "none" else (Path(args.init) if Path(args.init).is_absolute() else ROOT / args.init)
    ndt, init_report = stage1.build_encoder(config, init)

    # Pad-masked smoothing (fixes BIT's -100 padding leak)
    enc = ndt.encoder
    enc.smooth_and_noise = stage2.PadMaskedSmoothing(enc.smooth_and_noise)

    aug_report = encoder_augment.install_augment(ndt, args.encoder_augment) if args.encoder_augment else None
    day_report = (day_adapter.install_day_adapter(ndt, args.day_adapter, num_days=num_days, dataset_idx=dataset_idx)
                  if args.day_adapter else None)

    frontend_report = None
    if args.temporal_frontend:
        frontend_report = temporal_frontend.install_from_init(ndt, args.temporal_frontend, dataset_idx, init)

    ctc_head = nn.Sequential(
        nn.LayerNorm(enc.hidden_size),
        nn.Linear(enc.hidden_size, tok.vocab_size),
    )
    ndt.to(device).train()
    ctc_head.to(device).train()

    params = list(ndt.encoder.parameters()) + list(ctc_head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(ds["train"]) / args.batch_size))
    total_steps = max(1, args.epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total_steps, pct_start=min(0.05, 5.0 / max(1, args.epochs)), div_factor=25.0
    )
    loss_fn = nn.CTCLoss(blank=subword_ctc.BLANK_ID, reduction="sum", zero_infinity=True)
    adapter = day_adapter.find_day_adapter(ndt)

    run_meta = {
        "dataset": args.dataset,
        "dataset_idx": dataset_idx,
        "num_days": num_days,
        "n": {s: len(v) for s, v in ds.items()},
        "init": str(init) if init else None,
        "init_report": init_report,
        "tokenizer": {"kind": tok.kind, "vocab_size": tok.vocab_size},
        "encoder_augment": aug_report,
        "day_adapter": day_report,
        **({"temporal_frontend": frontend_report} if frontend_report else {}),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "device": str(device),
        "bf16": use_bf16,
    }
    (out / "run.json").write_text(json.dumps(run_meta, indent=1, default=str))
    print(json.dumps({k: run_meta[k] for k in ("dataset", "n", "tokenizer", "encoder_augment", "day_adapter", "device")}),
          flush=True)

    log_f = open(out / "log.jsonl", "a")
    best_cer = float("inf")
    best_epoch = 0
    best_val = None
    since_best = 0
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        perm = np.random.permutation(len(ds["train"]))
        ep_loss, ep_toks, ep_skipped = 0.0, 0, 0
        for i in range(0, len(perm), args.batch_size):
            batch_rows = [ds["train"][int(j)] for j in perm[i : i + args.batch_size]]
            b = collate_ctc(batch_rows, tok, dataset_idx, device)
            opt.zero_grad(set_to_none=True)
            ctx = adapter.using(b["day_idx"]) if adapter is not None else torch.enable_grad()
            with ctx, torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                h, m, *_ = ndt.encoder(b["spikes"], b["spikes_mask"], b["spikes_timestamp"], b["dataset_name"],
                                       force_mask=False)
                log_probs = F.log_softmax(ctc_head(h).float(), dim=-1)
            in_lens = m.sum(dim=1).to(torch.long)
            tgt_lens = b["target_lengths"]
            valid = (tgt_lens > 0) & (tgt_lens <= in_lens)
            ep_skipped += int((~valid).sum().item())
            if not bool(valid.any()):
                continue
            idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            lp = log_probs.index_select(0, idx).transpose(0, 1)
            flat_t = torch.cat([b["targets"][int(j), : int(tgt_lens[int(j)].item())] for j in idx])
            tok_sum = int(tgt_lens.index_select(0, idx).sum().item())
            ctc_loss = loss_fn(lp, flat_t, in_lens.index_select(0, idx), tgt_lens.index_select(0, idx)) / max(1, tok_sum)
            loss = ctc_loss + (adapter.reg_loss() if adapter is not None else 0.0)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()
            sched.step()
            global_step += 1
            ep_loss += float(ctc_loss.item()) * tok_sum
            ep_toks += tok_sum

        train_loss = ep_loss / max(1, ep_toks)
        if epoch % args.eval_every != 0 and epoch != args.epochs:
            continue

        val_metrics, val_hyps, _ = evaluate_split(
            ds["val"], train_sentences, ndt, ctc_head, tok, dataset_idx, device, args.batch_size, use_bf16
        )
        rec = {
            "epoch": epoch,
            "step": global_step,
            "train_ctc_loss": round(train_loss, 4),
            "skipped_train": ep_skipped,
            "lr": float(opt.param_groups[0]["lr"]),
            "val": val_metrics,
            "minutes": round((time.time() - t0) / 60, 2),
        }
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        print(
            f"ep {epoch:3d}/{args.epochs} | tr_loss {train_loss:.3f} | "
            f"val CER {val_metrics['cer']*100:5.2f}% (unseen {val_metrics['cer_unseen']*100:5.2f}%) "
            f"WER {val_metrics['wer']*100:5.2f}% (unseen {val_metrics['wer_unseen']*100:5.2f}%) | "
            f"{rec['minutes']:.1f}m",
            flush=True,
        )

        if val_metrics["cer"] < best_cer:
            best_cer = val_metrics["cer"]
            best_epoch = epoch
            best_val = val_metrics
            since_best = 0
            save_stage1_ctc_checkpoint(out / "BEST", ndt, ctc_head, tok, config,
                                       {"epoch": epoch, "step": global_step, "val": val_metrics, "run": run_meta})
            val_refs = [r["sentence"] for r in ds["val"]]
            write_decodes_csv(out / "val_decodes.csv", val_refs, val_hyps, stage2.seen_mask(val_refs, train_sentences))
        else:
            since_best += 1
            if args.patience > 0 and since_best >= args.patience:
                print(f"Early stop at epoch {epoch} (best epoch {best_epoch}, val CER {best_cer*100:.2f}%)", flush=True)
                break

    log_f.close()

    # Load BEST and report BIT-test once (never used for selection)
    best_dir = out / "BEST"
    ndt.encoder.load_state_dict(torch.load(best_dir / "encoder.bin", map_location=device, weights_only=True), strict=False)
    # Re-load wrapped keys if wrappers exist
    raw_best = torch.load(best_dir / "encoder.bin", map_location=device, weights_only=True)
    enc_own = ndt.encoder.state_dict()
    mapped = {}
    for k in enc_own:
        if ".adapter." in k or temporal_frontend.is_frontend_key(k):
            continue
        nk = k
        while ".inner." in nk:
            nk = nk.replace(".inner.", ".")
        if nk in raw_best and enc_own[k].shape == raw_best[nk].shape:
            mapped[k] = raw_best[nk]
    ndt.encoder.load_state_dict(mapped, strict=False)
    if frontend_report:
        temporal_frontend.load_frontend(ndt, best_dir / temporal_frontend.CHECKPOINT)
    if adapter is not None and (best_dir / "day_adapter.bin").exists():
        adapter.load_state_dict(torch.load(best_dir / "day_adapter.bin", map_location=device, weights_only=True))
    ctc_head.load_state_dict(torch.load(best_dir / "ctc_head.bin", map_location=device, weights_only=True))

    test_metrics = None
    if not args.val_only:
        test_metrics, test_hyps, _ = evaluate_split(
            ds["test"], train_sentences, ndt, ctc_head, tok, dataset_idx, device, args.batch_size, use_bf16
        )
        test_refs = [r["sentence"] for r in ds["test"]]
        write_decodes_csv(out / "test_decodes.csv", test_refs, test_hyps, stage2.seen_mask(test_refs, train_sentences))

    summary = {
        "best_epoch": best_epoch,
        "val_only": bool(args.val_only),
        "val": best_val,
        "test": test_metrics,
        "steps": global_step,
        "minutes": round((time.time() - t0) / 60, 2),
        "dataset": args.dataset,
        "tokenizer": {"kind": tok.kind, "vocab_size": tok.vocab_size},
        "encoder_augment": aug_report,
        "day_adapter": day_report,
        **({"temporal_frontend": frontend_report} if frontend_report else {}),
        "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
