#!/usr/bin/env python
"""Validation-only encoder recalibration with matched update budgets and paired daily WER."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for cand in (ROOT / "src", ROOT / "scripts", ROOT):
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from bit_experiments import fettuccine_data as fd
from bit_experiments import fettuccine_whisper as fw
from bit_experiments import textmetrics as tm


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_prev_states_cache(path: Path, payload: dict, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / "prev.pt"
        torch.save(payload, tmp)
        if overwrite:
            tmp.replace(path)
        else:
            # Another run may have published its cache while we built the daily starts.
            try:
                os.link(tmp, path)
            except FileExistsError:
                print(f"[prev] keeping existing prev_states cache at {path}", flush=True)
                return
    print(f"[prev] saved prev_states cache to {path}", flush=True)


def seed_everything(seed: int) -> None:
    s = int(seed) % (2**31 - 1)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def stable_seed(*parts) -> int:
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), "little") & 0x7FFFFFFF


def has_repetition_loop(tokens: list[int]) -> bool:
    if len(tokens) < 2:
        return True
    run = 1
    for i in range(1, len(tokens)):
        if tokens[i] == tokens[i - 1]:
            run += 1
            if run >= 4:
                return True
        else:
            run = 1
    if len(tokens) >= 9:
        counts: dict[tuple[int, int, int], int] = {}
        for i in range(len(tokens) - 2):
            ng = (tokens[i], tokens[i + 1], tokens[i + 2])
            c = counts.get(ng, 0) + 1
            if c >= 3:
                return True
            counts[ng] = c
    return False


def eval_rows_metrics(rows: list[dict]) -> dict:
    """Pooled raw and trial-capped WER, with a length-based runaway-decode count."""
    edits = capped_edits = words = loops = 0
    for r in rows:
        rw = tm.normalize(r["ref"]).split()
        hw = tm.normalize(r["hyp"]).split()
        ed, n_rw = tm.word_errors(r["ref"], r["hyp"])
        if len(hw) > max(3 * len(rw), len(rw) + 15):
            loops += 1
        edits += ed
        capped_edits += min(ed, n_rw)
        words += n_rw
    return {
        "wer": edits / max(words, 1),
        "wer_capped": capped_edits / max(words, 1),
        "word_edits": int(edits),
        "word_edits_capped": int(capped_edits),
        "words": int(words),
        "trials": len(rows),
        "n_loops": int(loops),
    }


def word_weighted_signflip_p(day_stats_a: dict[int, dict], day_stats_b: dict[int, dict], days: list[int], capped: bool = False) -> float:
    """Exact two-sided word-weighted sign-flip p-value matching the pooled WER contrast."""
    key = "word_edits_capped" if capped else "word_edits"
    if any(day_stats_a[d]["words"] != day_stats_b[d]["words"] for d in days):
        raise ValueError("Paired days must have identical reference word counts")
    # The pooled denominator is constant for every flip. Compare integer edit
    # totals directly, including ties and every sign pattern.
    diffs = [day_stats_a[d][key] - day_stats_b[d][key] for d in days]
    obs = abs(sum(diffs))
    if not obs:
        return 1.0
    ge = sum(abs(sum(s * d for s, d in zip(signs, diffs))) >= obs
             for signs in itertools.product((-1, 1), repeat=len(diffs)))
    return ge / 2**len(diffs)


def fit_steps(
    model: fw.FettuccineWhisper,
    tokenizer,
    xs: list[torch.Tensor],
    ys: list[list[int]],
    lr: float,
    steps: int,
    batch_size: int,
    micro_batch_size: int,
    seed: int,
    day: int,
    device: torch.device,
    weight_decay: float = 0.1,
    l2sp_lambda: float = 0.0,
    anchor_state: dict[str, torch.Tensor] | None = None,
) -> int:
    """Weight each token equally across microbatches. Stochastic draws depend on batch shape."""
    if not xs or steps <= 0:
        return 0
    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named_trainable]
    if not params:
        return 0
    anchor_gpu: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    if l2sp_lambda > 0.0 and anchor_state is not None:
        for n, p in named_trainable:
            if n in anchor_state:
                anchor_gpu.append((p, anchor_state[n].to(device=device, dtype=p.dtype)))

    min_lr = min(1e-5, lr)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    model.train()
    assert model.training, "fit_steps must run in train() mode"

    n_pool = len(xs)
    eff_bs = min(batch_size, n_pool)
    rng = np.random.default_rng([seed, day, steps])
    order = rng.permutation(n_pool).tolist()
    ptr = 0

    for step in range(steps):
        rate = fw.cosine_lr(step, steps, lr, min_lr)
        for g in opt.param_groups:
            g["lr"] = rate
        if ptr >= len(order):
            order = rng.permutation(n_pool).tolist()
            ptr = 0
        batch = order[ptr : ptr + eff_bs]
        ptr += eff_bs
        b_xs = [xs[i] for i in batch]
        b_ys = [ys[i] for i in batch]
        total_tokens = sum(len(y) for y in b_ys)
        if total_tokens <= 0:
            raise ValueError("Calibration batch has no target tokens")
        model.train()
        opt.zero_grad(set_to_none=True)
        for lo in range(0, len(b_xs), micro_batch_size):
            hi = min(lo + micro_batch_size, len(b_xs))
            mb_tokens = sum(len(y) for y in b_ys[lo:hi])
            with fd.autocast(device):
                loss = model.loss([t.to(device) for t in b_xs[lo:hi]], b_ys[lo:hi], tokenizer.prefix_tokens)
                loss = loss * (mb_tokens / total_tokens)
            loss.backward()
        if anchor_gpu:
            reg = sum(((p - a) ** 2).sum() for p, a in anchor_gpu) * (0.5 * l2sp_lambda)
            reg.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0, error_if_nonfinite=True)
        opt.step()
    return steps


def decode_unlabeled_morning(
    model: fw.FettuccineWhisper,
    tokenizer,
    train,
    rem_ids: list[int],
    micro_batch_size: int,
    device: torch.device,
    max_tokens: int,
    confidence: float,
    shuffle: bool,
    seed: int,
) -> tuple[list[torch.Tensor], list[list[int]], dict]:
    """Decode unlabeled earlier-block morning trials and filter by confidence + anti-loop."""
    diag = {"n_unlabeled_pool": len(rem_ids), "n_pseudo_accepted": 0, "n_loop_rejected": 0, "pseudo_wer_diag": None}
    if not rem_ids:
        return [], [], diag
    model.eval()
    acc_ids, acc_toks, diag_rows = [], [], []
    n_loop = 0
    with torch.no_grad():
        for lo in range(0, len(rem_ids), micro_batch_size):
            chunk = rem_ids[lo : lo + micro_batch_size]
            batch_x = [train.spikes(i).to(device) for i in chunk]
            with fd.autocast(device):
                res_list = model.greedy(batch_x, tokenizer.prefix_tokens, max_tokens)
            for idx_i, res in zip(chunk, res_list, strict=True):
                if not res.complete or not res.tokens:
                    continue
                if has_repetition_loop(res.tokens):
                    n_loop += 1
                    continue
                if res.mean_logprob >= confidence:
                    acc_ids.append(idx_i)
                    acc_toks.append(list(res.tokens) + [tokenizer.eos_token_id])
                    diag_rows.append({
                        "ref": train.reference(idx_i),
                        "hyp": tokenizer.decode(res.tokens, skip_special_tokens=True),
                    })
    diag["n_loop_rejected"] = n_loop
    if diag_rows:
        diag["pseudo_wer_diag"] = float(eval_rows_metrics(diag_rows)["wer"])
    if not acc_ids:
        return [], [], diag
    if shuffle:
        if len(acc_ids) < 2:
            return [], [], diag
        perm = np.random.default_rng(seed).permutation(len(acc_ids)).tolist()
        shifted = perm[1:] + perm[:1]
        diag["n_pseudo_accepted"] = len(acc_ids)
        labels = list(acc_toks)
        for i, j in zip(perm, shifted):
            labels[i] = acc_toks[j]
        return [train.spikes(i) for i in acc_ids], labels, diag
    diag["n_pseudo_accepted"] = len(acc_ids)
    return [train.spikes(i) for i in acc_ids], acc_toks, diag


def polar_decompose_affine(delta_w: torch.Tensor, in_channels: int) -> dict:
    """Exact Polar Decomposition A = I + delta_w = U P with block-diagonal energy share."""
    eye = torch.eye(in_channels, dtype=torch.float64)
    A = eye + delta_w.detach().cpu().double()
    W_u, S, Vh = torch.linalg.svd(A, full_matrices=False)
    U = W_u @ Vh
    P = Vh.T @ torch.diag(S) @ Vh
    det_u = float(torch.linalg.det(U).item())
    du = U - eye
    dp = P - eye
    da = A - eye
    # Physical array block-diagonal mask
    groups = fw.array_channel_groups(in_channels).numpy()
    block_mask = np.zeros((in_channels, in_channels), dtype=bool)
    for g in groups:
        block_mask[np.ix_(g, g)] = True
    du_sq = (du.numpy() ** 2)
    energy = du_sq.sum()
    in_array_frac = float(du_sq[block_mask].sum() / energy) if energy else 0.0
    chance_frac = float(block_mask.mean())
    return {
        "U": U.float(),
        "P": P.float(),
        "det_U": det_u,
        "norm_dA": float(torch.linalg.norm(da).item()),
        "norm_dU": float(torch.linalg.norm(du).item()),
        "norm_dP": float(torch.linalg.norm(dp).item()),
        "in_array_energy_dU": in_array_frac,
        "chance_energy": chance_frac,
    }


def stage0_teacher_steps(total_steps: int) -> int:
    return max(1, min(total_steps // 6, 50))


def block_condition(cond: str) -> str:
    return "ortho4x128_shuffled" if "shuffled" in cond else "ortho4x128"


def rotation_pool(labeled, pseudo):
    return labeled * 2 + pseudo if pseudo else list(labeled)


@dataclass
class RotationArms:
    """Daily rotation fits. run_arm restores the day's shared start before each arm."""
    model: fw.FettuccineWhisper
    tokenizer: object
    train: fd.CacheSplit
    pools: dict
    start_states: dict
    args: argparse.Namespace
    device: torch.device

    def _morning(self, day, obs):
        earlier, _ = self.pools[day]
        obs_set = set(obs)
        rem = [i for i in earlier if i not in obs_set]
        xs = [self.train.spikes(i) for i in obs]
        ys = fd.tokenize([self.train.reference(i) for i in obs], self.tokenizer) if obs else []
        return xs, ys, rem

    def _configure(self, cond):
        self.model.configure(cond, self.args.adapt_augment, shuffle_seed=self.args.seed)

    def _restart(self, day, cond):
        fd.restore(self.model, self.start_states[day])
        self._configure(cond)

    def _fit(self, xs, ys, lr, steps, seed, day):
        return fit_steps(self.model, self.tokenizer, xs, ys, lr, steps, self.args.batch_size,
                         self.args.micro_batch_size, seed, day, self.device, weight_decay=0.1)

    def _decode(self, rem, shuf, seed):
        return decode_unlabeled_morning(
            self.model, self.tokenizer, self.train, rem, self.args.micro_batch_size, self.device,
            self.args.max_tokens, self.args.semi_confidence, shuffle=shuf, seed=seed,
        )

    def _fit_block_teacher(self, cond, lab_xs, lab_ys, teacher_lr, steps, day):
        self._configure(block_condition(cond))
        rate = 3e-4 if teacher_lr is None else teacher_lr
        return self._fit(lab_xs, lab_ys, rate, stage0_teacher_steps(steps), self.args.seed, day)

    def make_semi_rot_arm(self, cond: str, lr: float, shuf: bool, teacher_cond: str = "same",
                          teacher_lr: float | None = None, steps_override: int | None = None,
                          final_steps_override: int | None = None):
        if teacher_cond not in ("same", "start", "block"):
            raise ValueError(f"Unknown teacher condition {teacher_cond}")
        if teacher_cond == "same" and self.args.suite != "full":
            raise ValueError("The same-condition teacher is only supported with --suite full")

        def adapt(day, obs):
            args = self.args
            steps = args.steps if steps_override is None else steps_override
            if obs and teacher_cond != "start" and steps < 2:
                raise ValueError("A supervised teacher and a final fit require at least 2 steps")
            lab_xs, lab_ys, rem = self._morning(day, obs)
            seed_steps = 0
            if obs and teacher_cond == "block":
                seed_steps = self._fit_block_teacher(cond, lab_xs, lab_ys, teacher_lr, steps, day)
            elif obs and teacher_cond == "same":
                self._configure(cond)
                seed_steps = self._fit(lab_xs, lab_ys, lr, steps // 2, args.seed, day)
            else:
                self._configure("zero_shot")

            p_xs, p_ys, diag = self._decode(
                rem, shuf, stable_seed(args.seed, "semi_rot_shuf", cond, day, len(obs)),
            )
            self._restart(day, cond)
            n_p = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            if teacher_cond == "same":
                # Preserve the full suite's original sampling even if the teacher rejects every trial.
                xs, ys = lab_xs * 2 + p_xs, lab_ys * 2 + p_ys
            else:
                xs, ys = rotation_pool(lab_xs, p_xs), rotation_pool(lab_ys, p_ys)
            final_budget = (steps - seed_steps) if final_steps_override is None else final_steps_override
            if final_budget < 1 or seed_steps + final_budget > args.steps:
                raise ValueError(f"Invalid final_steps_override={final_steps_override} for steps={args.steps}, seed={seed_steps}")
            final_steps = self._fit(xs, ys, lr, final_budget, args.seed + 777, day)
            if args.suite == "iter_rot":
                diag.update(decode_passes=1, decode_passes_executed=int(bool(rem)))
            return n_p, dict(diag, teacher_steps=seed_steps, final_steps=final_steps,
                             optimizer_steps=seed_steps + final_steps)
        return adapt

    def make_iter_rot_arm(self, cond: str, lr: float, shuf: bool, teacher_cond: str = "start",
                          r1_cond: str | None = None, teacher_lr: float = 3e-4):
        blocks = ("ortho4x128", "ortho4x128_shuffled")
        if r1_cond is None:
            r1_cond = block_condition(cond)
        if cond not in (*blocks, "ortho4x128_plus_latent_so") or r1_cond not in blocks:
            raise ValueError("Iterative fits require encoder-side rotations")
        if cond == "ortho4x128_shuffled" and r1_cond != cond:
            raise ValueError("Wire-shuffled controls require shuffled blocks in both rounds")
        if teacher_cond not in ("start", "block"):
            raise ValueError(f"Unknown iterative teacher condition {teacher_cond}")

        def adapt(day, obs):
            args = self.args
            fit_teacher = bool(obs) and teacher_cond == "block"
            min_steps = 3 if fit_teacher else 2
            if args.steps < min_steps:
                raise ValueError(f"This iterative arm requires at least {min_steps} steps")
            lab_xs, lab_ys, rem = self._morning(day, obs)
            seed_steps = 0
            if fit_teacher:
                seed_steps = self._fit_block_teacher(cond, lab_xs, lab_ys, teacher_lr, args.steps, day)
            else:
                self._configure("zero_shot")
            remaining = args.steps - seed_steps
            r1_budget = remaining // 2
            r2_budget = remaining - r1_budget
            seed_parts = (cond, r1_cond, teacher_cond, day, len(obs))

            p1_xs, p1_ys, d1 = self._decode(rem, shuf, stable_seed(args.seed, "iter_r1", *seed_parts))
            self._restart(day, r1_cond)
            xs1 = rotation_pool(lab_xs, p1_xs)
            r1_steps = r2_steps = 0
            if xs1:
                r1_steps = self._fit(xs1, rotation_pool(lab_ys, p1_ys), lr, r1_budget, args.seed + 555, day)
                # Decode with the fitted R1 model before discarding its rotation.
                p2_xs, p2_ys, d2 = self._decode(rem, shuf, stable_seed(args.seed, "iter_r2", *seed_parts))
            else:
                p2_xs, p2_ys = [], []
                d2 = dict(n_pseudo_accepted=0, n_unlabeled_pool=0, n_loop_rejected=0, pseudo_wer_diag=None)

            self._restart(day, cond)
            n_p = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            xs2 = rotation_pool(lab_xs, p2_xs)
            if xs2:
                r2_steps = self._fit(xs2, rotation_pool(lab_ys, p2_ys), lr, r2_budget, args.seed + 777, day)
            else:
                self._configure("zero_shot")
            return n_p, dict(
                d2, n_unlabeled_used=d2["n_pseudo_accepted"], n_unlabeled_total=d2["n_unlabeled_pool"],
                r1_unlabeled_used=d1["n_pseudo_accepted"], r1_unlabeled_total=d1["n_unlabeled_pool"],
                r1_loop_rejected=d1["n_loop_rejected"], r1_pseudo_wer_diag=d1["pseudo_wer_diag"],
                r2_unlabeled_used=d2["n_pseudo_accepted"], r2_unlabeled_total=d2["n_unlabeled_pool"],
                r2_loop_rejected=d2["n_loop_rejected"], r2_pseudo_wer_diag=d2["pseudo_wer_diag"],
                reverted_r1_empty=not xs1, reverted_r2_empty=bool(xs1) and not xs2,
                decode_passes=2, decode_passes_executed=(1 + int(bool(xs1))) if rem else 0,
                teacher_steps=seed_steps, r1_steps=r1_steps, r2_steps=r2_steps,
                optimizer_steps=seed_steps + r1_steps + r2_steps,
            )
        return adapt


def paired_rotation_contrasts(results, budgets, common_days):
    arms = {(r["k"], r["arm"]): r for r in results}
    contrasts = []
    for k in budgets:
        raw = "ortho4x128"
        combined = "ortho4x128_plus_latent_so"
        if k == "0":
            a = f"iter2_{raw}_lr1e3"
            pairs = [
                (a, f"unsup_{raw}_lr1e3"), (a, f"unsup_{raw}_150step_lr1e3"),
                (a, f"iter2_{raw}_shuffled_lr1e3"), (a, f"iter2_{raw}_shuf_lbl_lr1e3"),
                (f"iter2_{combined}_lr1e3", f"unsup_{combined}_lr1e3"),
                (f"iter2_{combined}_lr1e3", f"unsup_{combined}_150step_lr1e3"),
            ]
        else:
            a = f"iter2_block_{raw}_lr1e3"
            pairs = [
                (a, f"semi_block_{raw}_lr1e3"), (a, f"semi_block_{raw}_125step_lr1e3"),
                (a, f"sup_{raw}_lr1e3"), (a, f"sup_{raw}_lr3e4"),
                (a, f"iter2_block_{raw}_shuffled_lr1e3"), (a, f"iter2_block_{raw}_shuf_lbl_lr1e3"),
                (f"iter2_block_{combined}_lr1e3", f"semi_block_{combined}_lr1e3"),
                (f"iter2_block_{combined}_lr1e3", f"semi_block_{combined}_125step_lr1e3"),
                (f"semi_block_{combined}_lr1e3", f"semi_start_{combined}_lr1e3"),
            ]
        for arm_a, arm_b in pairs:
            if (k, arm_a) not in arms or (k, arm_b) not in arms:
                continue
            a, b = arms[k, arm_a], arms[k, arm_b]
            stats_a = {d: a["per_day"][str(d)] for d in common_days}
            stats_b = {d: b["per_day"][str(d)] for d in common_days}
            contrasts.append(dict(
                k=k, arm_a=arm_a, arm_b=arm_b,
                delta_pp=100 * (a["wer_common"] - b["wer_common"]),
                delta_capped_pp=100 * (a["wer_common_capped"] - b["wer_common_capped"]),
                p_raw=word_weighted_signflip_p(stats_a, stats_b, common_days),
                p_capped=word_weighted_signflip_p(stats_a, stats_b, common_days, capped=True),
            ))
    return contrasts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--regime", choices=("warm_start", "cold_start"), required=True)
    ap.add_argument("--suite", choices=("full", "iter_rot"), default="full")
    ap.add_argument("--prev-states-cache", type=Path, default=None)
    ap.add_argument("--overwrite-prev-states-cache", action="store_true")
    ap.add_argument("--budgets", nargs="+", default=None)
    ap.add_argument("--steps", type=int, default=300, help="Fixed optimizer step budget across all k")
    ap.add_argument("--prev-lr", type=float, default=8e-4)
    ap.add_argument("--prev-epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--micro-batch-size", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--common-min-trials", type=int, default=50)
    ap.add_argument("--adapt-augment", choices=("on", "off"), default="on")
    ap.add_argument("--semi-confidence", type=float, default=-0.5)
    ap.add_argument("--run-polar", action="store_true")
    ap.add_argument("--val-only", action="store_true", help="Score validation only (always enforced)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.budgets is None:
        args.budgets = ["0", "5", "10"] if args.suite == "iter_rot" else ["0", "5", "10", "20", "50"]
    if args.suite == "iter_rot":
        if args.run_polar:
            raise ValueError("--run-polar is only supported with --suite full")
        min_steps = 3 if any(k != "0" for k in args.budgets) else 2
        if args.steps < min_steps:
            raise ValueError(f"These iterative arms require at least {min_steps} steps")
    if min(args.steps, args.batch_size, args.micro_batch_size, args.prev_epochs, args.max_tokens) < 1:
        ap.error("step, epoch, token and batch counts must be positive")
    if args.seed < 0 or not math.isfinite(args.prev_lr) or args.prev_lr <= 0:
        ap.error("seed must be nonnegative and --prev-lr must be positive and finite")
    if (args.common_min_trials < 1 or len(set(args.budgets)) != len(args.budgets)
            or any(not k.isdigit() or str(int(k)) != k or int(k) > args.common_min_trials for k in args.budgets)):
        ap.error("budgets must be distinct nonnegative counts no greater than --common-min-trials")

    seed_everything(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    pred_path = args.out / "predictions.jsonl"
    pred_path.write_text("")

    checkpoint, ckpt_sha = fd.load_checkpoint(args.checkpoint)
    manifest = checkpoint["manifest"]
    base_state = checkpoint["model"]
    model, tokenizer = fd.load_model(args.checkpoint.parent)
    model.to(device)
    fd.restore(model, base_state)
    fw_sha = sha256_file(Path(fw.__file__).resolve())
    script_sha = sha256_file(Path(__file__).resolve())

    with h5py.File(args.cache, "r") as handle:
        train = fd.CacheSplit(handle, "train")
        val = fd.CacheSplit(handle, "val")
        fd.verify_manifest(train, val, manifest)
        if (model.dataset, model.in_channels) != (train.dataset, train.in_channels):
            raise ValueError("Cache dataset or channel count differs from checkpoint")
        if device.type == "cuda":
            train.preload()
            val.preload()
        past_days = manifest["past"]
        days = sorted(int(d) for d in set(train.days.tolist()) | set(val.days.tolist()) if d > max(past_days))
        pools = {d: fd.calibration_pool(train, val, d) for d in days}
        common_days = [d for d in days if len(pools[d][1]) > 0 and len(pools[d][0]) >= args.common_min_trials]
        if not common_days:
            raise ValueError("No future validation day qualifies for --common-min-trials")
        dev_days = [d for d in common_days if d in days[:5]]
        conf_days = [d for d in common_days if d not in days[:5]]

        # Build or load start_states per day
        if args.regime == "cold_start":
            start_states = {d: base_state for d in days}
        else:
            cache_meta = {
                "checkpoint_sha256": ckpt_sha,
                "fw_sha256": fw_sha,
                "script_sha256": script_sha,
                "adapt_augment": args.adapt_augment,
                "seed": int(args.seed),
                "prev_lr": float(args.prev_lr),
                "prev_epochs": int(args.prev_epochs),
                "batch_size": int(args.batch_size),
                "micro_batch_size": int(args.micro_batch_size),
                "days": list(days),
            }
            blob = None
            save_cache = args.prev_states_cache is not None
            if args.prev_states_cache is not None and args.prev_states_cache.exists():
                cand = torch.load(args.prev_states_cache, map_location="cpu", weights_only=True)
                if cand.get("meta") == cache_meta:
                    blob = cand
                    print(f"[prev] loaded verified prev_states cache from {args.prev_states_cache}", flush=True)
                else:
                    del cand
                    save_cache = args.overwrite_prev_states_cache
                    print(f"[prev] prev_states cache metadata mismatch at {args.prev_states_cache}; "
                          "rebuilding in memory (pass --overwrite-prev-states-cache to replace)", flush=True)
            if blob is not None:
                start_states = blob["start_states"]
            else:
                start_states = {days[0]: base_state}
                for i, day in enumerate(days):
                    if i + 1 < len(days):
                        all_train_day = sorted(train.indices([day]), key=lambda idx: (train.blocks[idx], train.trials[idx]))
                        seed_everything(stable_seed(args.seed, "clean_prev", day))
                        fd.restore(model, start_states[day])
                        model.configure("fettuccine_finetune", args.adapt_augment, shuffle_seed=args.seed)
                        xs_d = [train.spikes(idx) for idx in all_train_day]
                        ys_d = fd.tokenize([train.reference(idx) for idx in all_train_day], tokenizer)
                        n_steps = max(1, math.ceil(len(xs_d) / args.batch_size)) * args.prev_epochs
                        fit_steps(
                            model, tokenizer, xs_d, ys_d, args.prev_lr, n_steps,
                            args.batch_size, args.micro_batch_size, args.seed, day, device, weight_decay=0.1,
                        )
                        start_states[days[i + 1]] = fd.learned_state(model)
                        print(f"[prev] built day {day} ({len(all_train_day)} trials, {n_steps} steps) -> day {days[i+1]}", flush=True)
                if save_cache:
                    save_prev_states_cache(args.prev_states_cache, {"meta": cache_meta, "start_states": start_states},
                                           args.overwrite_prev_states_cache)

        run_meta = {
            "regime": args.regime,
            "suite": args.suite,
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": ckpt_sha,
            "fw_sha256": fw_sha,
            "script_sha256": script_sha,
            "split": "val",
            "budgets": args.budgets,
            "batch_size": args.batch_size,
            "micro_batch_size": args.micro_batch_size,
            "prev_lr": args.prev_lr,
            "prev_epochs": args.prev_epochs,
            "max_tokens": args.max_tokens,
            "semi_confidence": args.semi_confidence,
            "loop_definition": "normalized hypothesis words > max(3 * reference words, reference words + 15)",
            "wer_cap": "edits capped per trial at reference word count before pooling",
            "dataset": train.dataset,
            "in_channels": int(model.in_channels),
            "adapt_augment": args.adapt_augment,
            "steps": int(args.steps),
            "common_min_trials": int(args.common_min_trials),
            "days": days,
            "common_days": common_days,
            "dev_days": dev_days,
            "conf_days": conf_days,
            "seed": int(args.seed),
        }
        (args.out / "run.json").write_text(json.dumps(run_meta, indent=2))

        results: list[dict] = []
        baseline_day_stats: dict[int, dict] | None = None

        def flush() -> None:
            (args.out / "results.json").write_text(json.dumps(results, indent=2))
            fields = [
                "arm", "k", "lr", "steps", "mean_cal_min_labeled", "mean_unlabeled_used",
                "wer_common", "wer_common_capped", "n_loops_common",
                "delta_vs_k0_pp", "p_vs_k0", "p_vs_k0_capped", "wins_vs_k0",
                "wer_dev", "wer_conf", "trainable_params",
            ]
            if args.suite == "iter_rot":
                fields.extend(["wer_next_day", "mean_adapt_sec", "decode_passes", "n_reverted_days"])
            with (args.out / "results.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for r in results:
                    w.writerow({fld: r.get(fld) for fld in fields})

        def run_arm(arm_name: str, k: str, lr: float, fn) -> dict:
            nonlocal baseline_day_stats
            day_rows: dict[int, list[dict]] = {}
            day_stats: dict[int, dict] = {}
            mins_lab, n_unlab_list = [], []
            n_params = None
            for day in days:
                earlier, scoring = pools[day]
                if not scoring:
                    continue
                obs = [] if k == "0" else fd.select_budget(earlier, k, args.seed, day, "prefix")
                if obs is None:
                    continue
                if day in common_days:
                    mins_lab.append(float(np.diff(train.offsets)[obs].sum() / 3000.0) if obs else 0.0)
                seed_everything(stable_seed(args.seed, "adapt", k, day))
                fd.restore(model, start_states[day])
                if args.suite == "iter_rot":
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    started = time.perf_counter()
                p_cnt, extra = fn(day, obs)
                if args.suite == "iter_rot":
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    extra["adapt_sec"] = time.perf_counter() - started
                    extra.setdefault("decode_passes", 0)
                    extra.setdefault("decode_passes_executed", 0)
                if n_params is None:
                    n_params = int(p_cnt)
                elif n_params != p_cnt:
                    raise ValueError(f"{arm_name} trainable parameter count changed on day {day}")
                if day in common_days:
                    n_unlab_list.append(int((extra or {}).get("n_pseudo_accepted", 0)))
                rows = fd.predictions(model, tokenizer, val, scoring, args.micro_batch_size, device, args.max_tokens)
                day_rows[day] = rows
                dm = eval_rows_metrics(rows)
                if extra:
                    dm.update(extra)
                day_stats[day] = dm
                with pred_path.open("a") as f:
                    for r in rows:
                        f.write(json.dumps({"arm": arm_name, "k": k, "day": int(day), **r}) + "\n")

            if baseline_day_stats is None:
                baseline_day_stats = day_stats

            def pool_subset(sub_days: list[int]) -> dict:
                all_r = [r for d in sub_days if d in day_rows for r in day_rows[d]]
                return eval_rows_metrics(all_r) if all_r else {"wer": None, "wer_capped": None, "n_loops": 0}

            mc = pool_subset(common_days)
            md = pool_subset(dev_days)
            mf = pool_subset(conf_days)
            base_wer = sum(baseline_day_stats[d]["word_edits"] for d in common_days) / max(
                sum(baseline_day_stats[d]["words"] for d in common_days), 1
            )
            delta_pp = (mc["wer"] - base_wer) * 100.0
            p_raw = word_weighted_signflip_p(day_stats, baseline_day_stats, common_days, capped=False)
            p_cap = word_weighted_signflip_p(day_stats, baseline_day_stats, common_days, capped=True)
            wins = sum(1 for d in common_days if day_stats[d]["word_edits"] < baseline_day_stats[d]["word_edits"])
            ties = sum(1 for d in common_days if day_stats[d]["word_edits"] == baseline_day_stats[d]["word_edits"])
            step_counts = {day_stats[d]["optimizer_steps"] for d in common_days}
            rec = {
                "arm": arm_name, "k": k, "lr": lr, "steps": step_counts.pop() if len(step_counts) == 1 else None,
                "mean_cal_min_labeled": float(np.mean(mins_lab)) if mins_lab else 0.0,
                "mean_unlabeled_used": float(np.mean(n_unlab_list)) if n_unlab_list else 0.0,
                "wer_common": mc["wer"], "wer_common_capped": mc["wer_capped"], "n_loops_common": mc["n_loops"],
                "delta_vs_k0_pp": delta_pp, "p_vs_k0": p_raw, "p_vs_k0_capped": p_cap,
                "wins_vs_k0": f"{wins}/{len(common_days)-ties}",
                "wer_dev": md["wer"], "wer_conf": mf["wer"], "trainable_params": n_params,
                "next_day": int(common_days[0]), "wer_next_day": day_stats[common_days[0]]["wer"],
                "per_day": {str(d): day_stats[d] for d in sorted(day_stats)},
            }
            if args.suite == "iter_rot":
                rec["mean_adapt_sec"] = float(np.mean([day_stats[d]["adapt_sec"] for d in common_days]))
                rec["decode_passes"] = day_stats[common_days[0]]["decode_passes"]
                rec["n_reverted_days"] = sum(
                    1 for d in common_days
                    if day_stats[d].get("reverted_r1_empty") or day_stats[d].get("reverted_r2_empty")
                )
            results.append(rec)
            flush()
            dev = "n/a" if md["wer"] is None else f"{md['wer'] * 100:.1f}%"
            conf = "n/a" if mf["wer"] is None else f"{mf['wer'] * 100:.1f}%"
            print(
                f"[{args.regime} k={k:>2s} ({rec['mean_cal_min_labeled']:4.1f}m, unlab={rec['mean_unlabeled_used']:4.0f})] "
                f"{arm_name:32s} WER={mc['wer']*100:5.1f}% (cap={mc['wer_capped']*100:5.1f}%, loops={mc['n_loops']}) "
                f"d={delta_pp:+5.1f}pp p={p_raw:.4f} w={rec['wins_vs_k0']:>5s} "
                f"(dev={dev} conf={conf})",
                flush=True,
            )
            return rec

        # 0) Baseline (k=0)
        def _base_fn(day, obs):
            model.configure("zero_shot", args.adapt_augment, shuffle_seed=args.seed)
            return 0, {"optimizer_steps": 0}
        run_arm("baseline_k0", "0", 0.0, _base_fn)

        def make_sup_arm(cond: str, lr: float, wd: float = 0.1, l2sp_lam: float = 0.0):
            def _fn(day, obs):
                model.configure(cond, args.adapt_augment, shuffle_seed=args.seed)
                n_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
                xs = [train.spikes(i) for i in obs]
                ys = fd.tokenize([train.reference(i) for i in obs], tokenizer) if obs else []
                anchor = start_states[day] if l2sp_lam > 0.0 else None
                steps = fit_steps(
                    model, tokenizer, xs, ys, lr, args.steps, args.batch_size,
                    args.micro_batch_size, args.seed, day, device,
                    weight_decay=wd, l2sp_lambda=l2sp_lam, anchor_state=anchor,
                )
                return n_p, {"optimizer_steps": steps}
            return _fn

        rotations = RotationArms(model, tokenizer, train, pools, start_states, args, device)
        make_semi_rot_arm = rotations.make_semi_rot_arm
        make_iter_rot_arm = rotations.make_iter_rot_arm
        for k in args.budgets:
            if args.suite == "iter_rot":
                lr = 1e-3
                raw, combined = "ortho4x128", "ortho4x128_plus_latent_so"
                if k == "0":
                    teacher, prefix = "start", "iter2"
                    r2_k0 = args.steps - args.steps // 2
                    for cond in (raw, combined):
                        run_arm(f"unsup_{cond}_lr1e3", k, lr, make_semi_rot_arm(cond, lr, False, teacher))
                        run_arm(f"unsup_{cond}_150step_lr1e3", k, lr, make_semi_rot_arm(
                            cond, lr, False, teacher, final_steps_override=r2_k0))
                else:
                    teacher, prefix = "block", "iter2_block"
                    rem_k = args.steps - stage0_teacher_steps(args.steps)
                    r2_k = rem_k - rem_k // 2
                    for rate, tag in ((3e-4, "3e4"), (lr, "1e3")):
                        run_arm(f"sup_{raw}_lr{tag}", k, rate, make_sup_arm(raw, rate))
                    run_arm(f"semi_start_{combined}_lr1e3", k, lr, make_semi_rot_arm(combined, lr, False, "start"))
                    for cond in (raw, combined):
                        run_arm(f"semi_block_{cond}_lr1e3", k, lr, make_semi_rot_arm(cond, lr, False, teacher))
                        run_arm(f"semi_block_{cond}_125step_lr1e3", k, lr, make_semi_rot_arm(
                            cond, lr, False, teacher, final_steps_override=r2_k))
                for cond in (raw, "ortho4x128_shuffled", combined):
                    run_arm(f"{prefix}_{cond}_lr1e3", k, lr, make_iter_rot_arm(cond, lr, False, teacher))
                run_arm(f"{prefix}_{raw}_shuf_lbl_lr1e3", k, lr, make_iter_rot_arm(raw, lr, True, teacher))
                continue

            if k == "0":
                # Pure label-free encoder-side rotation driven by unlabeled morning speech (Whisper frozen!)
                for cond in ("ortho4x128", "ortho4x128_shuffled", "latent_so", "ortho4x128_plus_latent_so"):
                    run_arm(f"unsup_{cond}_lr1e3", "0", 1e-3, make_semi_rot_arm(cond, 1e-3, shuf=False))
                run_arm("unsup_ortho4x128_shuf_lbl_lr1e3", "0", 1e-3, make_semi_rot_arm("ortho4x128", 1e-3, shuf=True))
                continue

            # 1) Raw-input physical-array rotation + matched wire-shuffled control across fair LR sweep
            for lr, tag in ((3e-4, "3e4"), (1e-3, "1e3"), (3e-3, "3e3")):
                run_arm(f"ortho4x128_lr{tag}", k, lr, make_sup_arm("ortho4x128", lr, wd=0.1))
                run_arm(f"ortho4x128_shuf_lr{tag}", k, lr, make_sup_arm("ortho4x128_shuffled", lr, wd=0.1))
            run_arm("shift_scale_ortho4x128_lr1e3", k, 1e-3, make_sup_arm("shift_scale_ortho4x128", 1e-3, wd=0.1))

            # 2) Latent-manifold rotation (frozen NeuralAdapter + frozen Whisper) across fair LR sweep
            for lr, tag in ((3e-4, "3e4"), (1e-3, "1e3"), (3e-3, "3e3")):
                run_arm(f"latent_so_lr{tag}", k, lr, make_sup_arm("latent_so", lr, wd=0.1))
            run_arm("ortho4x128_plus_latent_so_lr1e3", k, 1e-3, make_sup_arm("ortho4x128_plus_latent_so", 1e-3, wd=0.1))
            run_arm("latent_shift_scale_so_lr1e3", k, 1e-3, make_sup_arm("latent_shift_scale_so", 1e-3))

            # 3) Fairly tuned fine-tuning across clean LR sweep (+ L2-SP zero-storage anchor in warm_start)
            for lr, tag in ((1e-5, "1e5"), (3e-5, "3e5"), (1e-4, "1e4"), (3e-4, "3e4")):
                run_arm(f"ft_lr{tag}", k, lr, make_sup_arm("fettuccine_finetune", lr, wd=0.1))
            if args.regime == "warm_start":
                run_arm("ft_l2sp_lr1e4", k, 1e-4, make_sup_arm("fettuccine_finetune", 1e-4, wd=0.0, l2sp_lam=0.1))

            # 4) Semi-supervised encoder-side rotation (Whisper 100% FROZEN) at low-shot k=5, 10
            if k in ("5", "10"):
                for cond in ("ortho4x128", "latent_so", "ortho4x128_plus_latent_so"):
                    run_arm(f"semi_{cond}_lr1e3", k, 1e-3, make_semi_rot_arm(cond, 1e-3, shuf=False))
                run_arm("semi_ortho4x128_shuf_lbl_lr1e3", k, 1e-3, make_semi_rot_arm("ortho4x128", 1e-3, shuf=True))

        if args.suite == "iter_rot":
            contrasts = paired_rotation_contrasts(results, args.budgets, common_days)
            (args.out / "paired_contrasts.json").write_text(json.dumps(contrasts, indent=2))

        # Optional clean Polar Decomposition check on augmented affine (k=50)
        if args.suite == "full" and args.run_polar and "50" in args.budgets:
            polar_summary = []
            aff_rows, u_rows, p_rows = {}, {}, {}
            for day in common_days:
                earlier, scoring = pools[day]
                obs = fd.select_budget(earlier, "50", args.seed, day, "prefix")
                if obs is None:
                    continue
                seed_everything(stable_seed(args.seed, "polar_affine_k50", day))
                fd.restore(model, start_states[day])
                model.configure("affine", args.adapt_augment, shuffle_seed=args.seed)
                xs = [train.spikes(i) for i in obs]
                ys = fd.tokenize([train.reference(i) for i in obs], tokenizer)
                fit_steps(
                    model, tokenizer, xs, ys, 1e-3, args.steps, args.batch_size,
                    args.micro_batch_size, args.seed, day, device, weight_decay=0.1,
                )
                aff_rows[day] = fd.predictions(model, tokenizer, val, scoring, args.micro_batch_size, device, args.max_tokens)
                dw = model.pre_adapter.delta_weight.detach().clone()
                bias = model.pre_adapter.bias.detach().clone()
                pol = polar_decompose_affine(dw, model.in_channels)
                eye = torch.eye(model.in_channels, device=device, dtype=dw.dtype)
                # Score U only (with bias)
                model.pre_adapter.delta_weight.data.copy_(pol["U"].to(device) - eye)
                model.pre_adapter.bias.data.copy_(bias)
                u_rows[day] = fd.predictions(model, tokenizer, val, scoring, args.micro_batch_size, device, args.max_tokens)
                # Score P only (with bias)
                model.pre_adapter.delta_weight.data.copy_(pol["P"].to(device) - eye)
                model.pre_adapter.bias.data.copy_(bias)
                p_rows[day] = fd.predictions(model, tokenizer, val, scoring, args.micro_batch_size, device, args.max_tokens)
                polar_summary.append({
                    "day": int(day),
                    "wer_affine": eval_rows_metrics(aff_rows[day])["wer"],
                    "wer_U": eval_rows_metrics(u_rows[day])["wer"],
                    "wer_P": eval_rows_metrics(p_rows[day])["wer"],
                    "det_U": pol["det_U"],
                    "norm_dA": pol["norm_dA"],
                    "norm_dU": pol["norm_dU"],
                    "norm_dP": pol["norm_dP"],
                    "in_array_energy_dU": pol["in_array_energy_dU"],
                    "chance_energy": pol["chance_energy"],
                })
            pol_out = {
                "wer_affine": eval_rows_metrics([r for d in common_days for r in aff_rows[d]])["wer"],
                "wer_U": eval_rows_metrics([r for d in common_days for r in u_rows[d]])["wer"],
                "wer_P": eval_rows_metrics([r for d in common_days for r in p_rows[d]])["wer"],
                "mean_in_array_energy_dU": float(np.mean([x["in_array_energy_dU"] for x in polar_summary])),
                "chance_energy": polar_summary[0]["chance_energy"] if polar_summary else None,
                "mean_dU_over_dP": float(np.mean([x["norm_dU"] / max(x["norm_dP"], 1e-12) for x in polar_summary])),
                "per_day": polar_summary,
            }
            (args.out / "polar_clean_k50.json").write_text(json.dumps(pol_out, indent=2))
            print(
                f"[POLAR CLEAN aug={args.adapt_augment}] affine={pol_out['wer_affine']*100:.1f}% "
                f"U={pol_out['wer_U']*100:.1f}% P={pol_out['wer_P']*100:.1f}% "
                f"in_array_dU={pol_out['mean_in_array_energy_dU']*100:.1f}% (chance={pol_out['chance_energy']*100:.1f}%) "
                f"||dU||/||dP||={pol_out['mean_dU_over_dP']:.3f}",
                flush=True,
            )

        print("CLEAN_GEOMETRY_BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
