#!/usr/bin/env python
"""E3 Stage 1: Character, Compact-BPE or BIT phoneme CTC encoder pre-finetuning (docs/E2E_ROADMAP.md).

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
Validation selects BEST by CER for text or PER for phonemes. --val-only skips the final test evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import string
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
BIT = ROOT / "external" / "bit"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(BIT))

from bit_experiments import day_adapter, encoder_augment, joint_data, stage1, stage2, subword_ctc, temporal_frontend  # noqa: E402

SUPPORTED_DATASETS = joint_data.DATASET_CHOICES


def load_locked_t15(raw_dir):
    """Read train and BIT's seeded first half of raw val without loading held-out trial payloads."""
    sessions = sorted(p for p in (raw_dir / "hdf5_data_final").iterdir()
                      if p.is_dir() and any(p.glob("data_*.hdf5")))
    days = sorted({tuple(session.name.split(".")[1:4]) for session in sessions})
    day_indices = {date: i for i, date in enumerate(days)}
    punctuation = str.maketrans("", "", string.punctuation.replace("'", ""))
    splits = {}
    for split in ("train", "val"):
        trials = []
        for session in sessions:
            day = day_indices[tuple(session.name.split(".")[1:4])]
            path = session / f"data_{split}.hdf5"
            if path.exists():
                with h5py.File(path, "r") as file:
                    trials.extend((day, path, key) for key in file)
        if split == "val":
            order = np.random.RandomState(42).permutation(len(trials))[:len(trials) // 2]
            trials = [trials[i] for i in order]
        rows = [None] * len(trials)
        # Group reads by file and restore BIT split order afterwards.
        by_file = {}
        for index, (day, path, key) in enumerate(trials):
            by_file.setdefault(path, []).append((index, day, key))
        for path, selected in by_file.items():
            with h5py.File(path, "r") as file:
                for index, day, key in selected:
                    group = file[key]
                    sentence = group.attrs["sentence_label"]
                    if isinstance(sentence, bytes):
                        sentence = sentence.decode()
                    rows[index] = dict(spikes=group["input_features"][:, :512].astype(np.float32),
                                       sentence=sentence.translate(punctuation).lower().strip(), day_idx=day)
        splits[split] = rows
    return splits


def load_splits(dataset_name: str, data_dir: Path, dataset_cache: Path | None, limit: int | None,
                val_only: bool = False) -> tuple[dict[str, list[dict]], int]:
    if dataset_cache is not None:
        from bit_experiments.t12_data import load_cache

        ds = load_cache(dataset_cache, splits=("train", "val") if val_only else ("train", "val", "test"))
    elif dataset_name == "brandman_2024_text" and val_only:
        ds = load_locked_t15(data_dir / dataset_name)
    elif dataset_name == "brandman_2024_text":
        from data.brandman_2024_text.prepare_data import load_data

        ds = load_data(data_dir=str(data_dir / dataset_name), features=["tx1", "spikePow"])
    elif dataset_name == "willett_2023_text":
        from bit_experiments.t12_data import load_raw_t12

        ds = load_raw_t12(data_dir / dataset_name)
    else:
        raise ValueError(f"unsupported dataset {dataset_name!r}")
    ds.pop("holdout", None)
    if val_only:
        ds.pop("test", None)
    all_days = [int(r.get("day_idx", -1)) for s in ("train", "val", "test") if s in ds for r in ds[s]]
    num_days_full = max(all_days) + 1 if max(all_days, default=-1) >= 0 else 1
    if limit:
        ds = {k: v[:limit] for k, v in ds.items()}
    return ds, num_days_full


def collate_ctc(rows: list[dict], tok, dataset_idx: int, device: torch.device) -> dict:
    """Right-pad spikes with -100, build masks/timestamps/day_idx and flat CTC targets."""
    b = len(rows)
    ids = {int(row.get("dataset_name", dataset_idx)) for row in rows}
    if len(ids) != 1:
        raise ValueError("CTC batches require a single participant")
    dataset_idx = ids.pop()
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
    else:
        (save_dir / "day_adapter.bin").unlink(missing_ok=True)
    (save_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=str))


def load_stage1_ctc_checkpoint(directory, ndt, ctc_head):
    """Restore all native BIT tensors through wrappers and strictly restore the trained sidecars."""
    encoder = ndt.encoder
    saved = torch.load(directory / "encoder.bin", weights_only=True, map_location="cpu")
    state = encoder.state_dict()
    expected = {}
    for name in state:
        if ".adapter." in name or temporal_frontend.is_frontend_key(name):
            continue
        key = name.replace(".inner", "")
        expected[key] = name
    if set(expected) != set(saved):
        raise ValueError(f"{directory}: Stage-1 encoder keys differ: {set(expected) ^ set(saved)}")
    state.update({name: saved[key] for key, name in expected.items()})
    encoder.load_state_dict(state, strict=True)
    if hasattr(encoder, "temporal_preset"):
        temporal_frontend.load_frontend(ndt, directory / temporal_frontend.CHECKPOINT)
    adapter = day_adapter.find_day_adapter(ndt)
    if adapter is not None:
        adapter.load_state_dict(torch.load(directory / "day_adapter.bin", weights_only=True, map_location="cpu"))
    ctc_head.load_state_dict(torch.load(directory / "ctc_head.bin", weights_only=True, map_location="cpu"))


def write_decodes_csv(path: Path, refs: list[str], hyps: list[str], seen: np.ndarray, trial_ids=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial", "reference", "decoded", "seen_in_train"])
        for i, (r, h, s) in enumerate(zip(refs, hyps, seen)):
            w.writerow([i if trial_ids is None else trial_ids[i], r, h, bool(s)])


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
        ctx = day_adapter.using_batch(adapter, b["day_idx"], b["dataset_name"])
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
    if tok.kind == "phoneme":
        metrics = subword_ctc.score_phonemes([tok.decode(tok.encode(r)) for r in refs], hyps, seen)
    else:
        metrics = subword_ctc.score_ctc_predictions(refs, hyps, seen)
    avg_loss = total_loss / max(1, total_toks)
    metrics["ctc_loss"] = float(avg_loss)
    ndt.train()
    ctc_head.train()
    return metrics, hyps, avg_loss


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dataset", choices=SUPPORTED_DATASETS)
    joint_data.add_e4_arguments(ap)
    ap.add_argument("--eval-only", type=Path, help="evaluate a saved Stage-1 CTC checkpoint")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--dataset-cache", type=Path, default=None)
    ap.add_argument("--init", default="checkpoints/ssl_human/BEST_core", help="SSL checkpoint dir or 'none'")
    ap.add_argument("--tokenizer", choices=("char", "bpe", "phoneme"), default="char")
    ap.add_argument("--vocab-size", type=int, default=28, help="compact BPE vocabulary size (char and phoneme vocabularies are fixed)")
    ap.add_argument("--encoder-augment", default=None, help="preset from configs/encoder_upgrades.yaml (e.g. b2t_default)")
    ap.add_argument("--day-adapter", default=None, help="preset from configs/encoder_upgrades.yaml (e.g. ortho_post)")
    ap.add_argument("--temporal-frontend", help="temporal_frontend preset from configs/encoder_upgrades.yaml")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--patience", type=int, default=20, help="early-stop evals without validation CER/PER improvement (0=off)")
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
    saved = None
    best_dir = ROOT / args.eval_only if args.eval_only else out / "BEST"
    if args.eval_only:
        saved = json.loads((best_dir / "meta.json").read_text())
        for option in ("encoder_augment", "day_adapter", "temporal_frontend"):
            report = saved["run"].get(option)
            setattr(args, option, report["preset"] if report else None)
    if args.dataset is None:
        args.dataset = saved["run"]["dataset"] if saved else "brandman_2024_text"
    joint = args.dataset == joint_data.JOINT
    model_dataset = saved["run"]["dataset"] if saved else args.dataset
    joint_model = model_dataset == joint_data.JOINT
    e4 = joint or joint_model or getattr(args, "e4_decontaminated", False) or (saved and saved["run"].get("e4_decontaminated"))
    data_name = joint_data.bit_dataset_name(args.dataset)
    from utils.datasets import DATASET_TO_IDX, GroupBatchSampler

    dataset_idx = int(DATASET_TO_IDX[data_name])
    digest = joint_data.manifest_digest(joint_data.manifest_path(args)) if e4 else None
    if saved and e4 and saved["run"].get("manifest_sha256") != digest:
        raise ValueError("evaluation manifest differs from the Stage-1 checkpoint")
    init = None if saved or args.init == "none" else ROOT / args.init
    if e4:
        joint_data.check_ctc_init(init, digest)
        saved_days = saved["run"]["num_days"] if saved and joint_model else None
        ds, counts = joint_data.load_training_splits(args, args.dataset, saved_days)
        num_days = counts if joint_model else counts[tuple(joint_data.DATASETS)[dataset_idx]]
    else:
        ds, num_days = load_splits(data_name, data_dir, cache, args.limit, args.val_only)
    if saved:
        num_days = saved["run"]["num_days"]
    train_sentences = [r["sentence"] for r in ds["train"]]
    tok = (subword_ctc.load_tokenizer(best_dir / "subword_vocab.json") if saved else
           subword_ctc.build_tokenizer(args.tokenizer, vocab_size=args.vocab_size, train_sentences=train_sentences))

    if tok.kind == "phoneme":
        tok.prepare(row["sentence"] for rows in ds.values() for row in rows)
    error_metric = "per" if tok.kind == "phoneme" else "cer"

    config = stage1.bit_sentence_config(joint_data.bit_dataset_name(model_dataset))
    ndt, init_report = stage1.build_encoder(config, init)

    # Pad-masked smoothing (fixes BIT's -100 padding leak)
    enc = ndt.encoder
    enc.smooth_and_noise = stage2.PadMaskedSmoothing(enc.smooth_and_noise)

    aug_report = encoder_augment.install_augment(ndt, args.encoder_augment) if args.encoder_augment else None
    day_report = (day_adapter.install_day_adapter(ndt, args.day_adapter, num_days=num_days, dataset_idx=dataset_idx)
                  if args.day_adapter else None)

    frontend_report = None
    if args.temporal_frontend:
        frontend_report = temporal_frontend.install_from_init(
            ndt, args.temporal_frontend, None if joint_model else dataset_idx, init)

    ctc_head = nn.Sequential(
        nn.LayerNorm(enc.hidden_size),
        nn.Linear(enc.hidden_size, tok.vocab_size),
    )
    ndt.to(device).train()
    ctc_head.to(device).train()

    run_meta = {
        "dataset": args.dataset,
        **({"e4_decontaminated": True, "joint_manifest": str(joint_data.manifest_path(args)), "manifest_sha256": digest} if e4 else {}),
        "dataset_idx": list(range(len(joint_data.DATASETS))) if joint else dataset_idx,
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
    best_error = float("inf")
    best_epoch = 0
    best_val = None
    since_best = 0
    global_step = 0

    def score_splits(prefix):
        results, decodes = {}, {}
        for split, rows in ds.items():
            if split == prefix or split.startswith(prefix + "_"):
                metrics, hyps, _ = evaluate_split(rows, train_sentences, ndt, ctc_head, tok,
                                                  dataset_idx, device, args.batch_size, use_bf16)
                results[split] = metrics
                decodes[split] = hyps
        return results, decodes

    def write_decodes(decodes):
        for split, hyps in decodes.items():
            rows = ds[split]
            refs = [row["sentence"] for row in rows]
            seen = stage2.seen_mask(refs, train_sentences)
            if tok.kind == "phoneme":
                refs = [tok.decode(tok.encode(ref)) for ref in refs]
            ids = [row.get("trial_id", i) for i, row in enumerate(rows)]
            write_decodes_csv(out / f"{split}_decodes.csv", refs, hyps, seen, ids)

    def validation():
        results, decodes = score_splits("val")
        if joint:
            stats = {f"{split}_{k}": v for split, metrics in results.items() for k, v in metrics.items()}
            stats[f"val_macro_{error_metric}"] = float(np.mean([metrics[error_metric] for metrics in results.values()]))
            return stats[f"val_macro_{error_metric}"], stats, decodes
        return results["val"][error_metric], {"val": results["val"]}, decodes

    epochs = 0 if saved else args.epochs
    if epochs:
        params = list(ndt.encoder.parameters()) + list(ctc_head.parameters())
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
        sampler = GroupBatchSampler(ds["train"], args.batch_size, seed=args.seed) if joint else None
        steps_per_epoch = len(sampler) if joint else max(1, math.ceil(len(ds["train"]) / args.batch_size))
        total_steps = max(1, args.epochs * steps_per_epoch)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=args.lr, total_steps=total_steps, pct_start=min(0.05, 5.0 / max(1, args.epochs)), div_factor=25.0
        )
        loss_fn = nn.CTCLoss(blank=subword_ctc.BLANK_ID, reduction="sum", zero_infinity=True)
        adapter = day_adapter.find_day_adapter(ndt)

    for epoch in range(1, epochs + 1):
        batches = sampler
        if not joint:
            perm = np.random.permutation(len(ds["train"]))
            batches = (perm[i:i + args.batch_size] for i in range(0, len(perm), args.batch_size))
        ep_loss, ep_toks, ep_skipped = 0.0, 0, 0
        for indices in batches:
            batch_rows = [ds["train"][int(j)] for j in indices]
            b = collate_ctc(batch_rows, tok, dataset_idx, device)
            opt.zero_grad(set_to_none=True)
            ctx = day_adapter.using_batch(adapter, b["day_idx"], b["dataset_name"])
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
            loss = ctc_loss + (day_adapter.batch_reg_loss(adapter, b["dataset_name"]) if adapter is not None else 0.)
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

        error, val_stats, val_decodes = validation()
        rec = {
            "epoch": epoch,
            "step": global_step,
            "train_ctc_loss": round(train_loss, 4),
            "skipped_train": ep_skipped,
            "lr": float(opt.param_groups[0]["lr"]),
            **val_stats,
            "minutes": round((time.time() - t0) / 60, 2),
        }
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        val_message = f"val {error_metric.upper()} {error*100:5.2f}%"
        if not joint:
            val = val_stats["val"]
            val_message += f" (unseen {val[error_metric + '_unseen']*100:5.2f}%)"
            if tok.kind != "phoneme":
                val_message += f" WER {val['wer']*100:5.2f}% (unseen {val['wer_unseen']*100:5.2f}%)"
        print(
            f"ep {epoch:3d}/{args.epochs} | tr_loss {train_loss:.3f} | "
            f"{val_message} | "
            f"{rec['minutes']:.1f}m",
            flush=True,
        )

        if error < best_error:
            best_error = error
            best_epoch = epoch
            best_val = val_stats
            since_best = 0
            save_stage1_ctc_checkpoint(out / "BEST", ndt, ctc_head, tok, config,
                                       {"epoch": epoch, "step": global_step, **val_stats, "run": run_meta})
            write_decodes(val_decodes)
        else:
            since_best += 1
            if args.patience > 0 and since_best >= args.patience:
                print(f"Early stop at epoch {epoch} (best epoch {best_epoch}, val {error_metric.upper()} {best_error*100:.2f}%)", flush=True)
                break

    load_stage1_ctc_checkpoint(best_dir, ndt, ctc_head)
    if saved:
        best_epoch, global_step = saved["epoch"], saved["step"]
        _, best_val, val_decodes = validation()
        write_decodes(val_decodes)
        log_f.write(json.dumps({"epoch": best_epoch, "step": global_step, **best_val}) + "\n")
    log_f.close()
    test = {"test": None}
    if not args.val_only:
        test, decodes = score_splits("test")
        write_decodes(decodes)

    summary = {
        "best_epoch": best_epoch,
        "val_only": bool(args.val_only),
        **best_val,
        **test,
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
