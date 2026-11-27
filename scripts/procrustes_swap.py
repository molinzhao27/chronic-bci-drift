#!/usr/bin/env python
"""Plato's Key (Procrustes rotation + global scale) cross-seed / cross-model swap test.

Tests whether a closed-form linear alignment — specifically centering + orthogonal Procrustes rotation +
one global scale (Plato's Key), compared against raw swap, mean+scale only, and ridge regression — repairs
zero-shot swaps between independently trained BIT Stage 2 decoders (e.g. B_ssl_s43 <-> B_ssl_s42/s44, or
later T15 <-> T12).

Supports both:
  - layer=0 (projector output entering decoder layer 0), and
  - layer=L>0 (residual stream entering decoder layer L, i.e. output of layers[L-1] on the neural token span).

All maps are fit ONLY on the fit slice of BIT-val (default first 356 trials) and evaluated causally via
greedy free generation + shuffled-input null on the disjoint eval slice of BIT-val (default last 357 trials).
BIT-test is never touched.

Usage:
    ~/envs/bit-mac/bin/python scripts/procrustes_swap.py \\
        --pairs B_ssl_s43:B_ssl_s42 B_ssl_s42:B_ssl_s43 B_ssl_s43:B_ssl_s44 B_ssl_s44:B_ssl_s43 B_ssl_s42:B_ssl_s44 \\
        --layers 0 9 14 --methods raw mean_scale procrustes ridge \\
        --out results/mechinterp/phase2/procrustes_swap
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "external" / "bit"))
sys.path.insert(0, str(ROOT / "scripts"))

from bit_experiments.textmetrics import word_errors  # noqa: E402

N_BOOT = 2000


def say(msg: str) -> None:
    print(f"[procrustes {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- closed-form maps

@dataclass
class AffineMap:
    """Row-vector affine transform: y_hat = (x - mu_x) @ A + mu_y."""

    method: str
    mu_x: np.ndarray  # (d,) float64
    mu_y: np.ndarray  # (d,) float64
    A: np.ndarray     # (d, d) float64
    meta: dict

    def apply_np(self, x: np.ndarray) -> np.ndarray:
        return (x.astype(np.float64) - self.mu_x) @ self.A + self.mu_y

    def to_torch(self, device: torch.device, dtype: torch.dtype = torch.float32):
        return (
            torch.from_numpy(self.mu_x.astype(np.float32)).to(device=device, dtype=dtype),
            torch.from_numpy(self.A.astype(np.float32)).to(device=device, dtype=dtype),
            torch.from_numpy(self.mu_y.astype(np.float32)).to(device=device, dtype=dtype),
        )


def fit_map(X: np.ndarray, Y: np.ndarray, method: str, ridge_val_frac: float = 0.2) -> AffineMap:
    """Fit a closed-form map from donor frames X (N, d) to recipient frames Y (N, d) in float64."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape != Y.shape:
        raise ValueError(f"Expected matching 2D arrays, got {X.shape} and {Y.shape}")
    n, d = X.shape
    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)
    Xc = X - mu_x
    Yc = Y - mu_y

    if method == "raw":
        return AffineMap(
            method="raw",
            mu_x=np.zeros(d, dtype=np.float64),
            mu_y=np.zeros(d, dtype=np.float64),
            A=np.eye(d, dtype=np.float64),
            meta={},
        )

    norm_x2 = float(np.sum(Xc * Xc))
    norm_y2 = float(np.sum(Yc * Yc))
    if norm_x2 <= 0.0:
        raise ValueError("Zero variance in donor frames X")

    if method == "mean_scale":
        scale = float(np.sqrt(norm_y2 / norm_x2))
        return AffineMap(
            method="mean_scale",
            mu_x=mu_x,
            mu_y=mu_y,
            A=scale * np.eye(d, dtype=np.float64),
            meta={"scale": scale, "mean_shift_l2": float(np.linalg.norm(mu_y - mu_x))},
        )

    if method == "procrustes":
        # Maximize tr(R^T Xc^T Yc) over orthogonal R, then optimal global scalar s.
        M = Xc.T @ Yc
        U, svals, Vt = np.linalg.svd(M, full_matrices=False)
        R = U @ Vt
        scale = float(np.sum(svals) / norm_x2)
        det_sign = float(np.linalg.slogdet(R)[0])
        # Effective rank (participation ratio) of cross-covariance singular values
        sv2 = svals ** 2
        pr = float((sv2.sum() ** 2) / max(1e-30, np.sum(sv2 ** 2)))
        return AffineMap(
            method="procrustes",
            mu_x=mu_x,
            mu_y=mu_y,
            A=scale * R,
            meta={
                "scale": scale,
                "det_sign": det_sign,
                "cross_cov_pr": pr,
                "top5_svals": [float(v) for v in svals[:5]],
                "mean_shift_l2": float(np.linalg.norm(mu_y - mu_x)),
            },
        )

    if method == "ridge":
        # Pick lambda on a contiguous tail of the fit frames (trial-ordered, no leakage from eval)
        n_val = max(1, int(round(n * ridge_val_frac)))
        n_tr = n - n_val
        Xtr, Ytr = X[:n_tr], Y[:n_tr]
        Xva, Yva = X[n_tr:], Y[n_tr:]
        mtr_x, mtr_y = Xtr.mean(axis=0), Ytr.mean(axis=0)
        Xtr_c, Ytr_c = Xtr - mtr_x, Ytr - mtr_y
        Xva_c, Yva_c = Xva - mtr_x, Yva - mtr_y

        G_tr = Xtr_c.T @ Xtr_c
        C_tr = Xtr_c.T @ Ytr_c
        diag_mean = float(np.trace(G_tr) / d)
        grid = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
        best_alpha, best_mse = grid[0], float("inf")
        eye_d = np.eye(d, dtype=np.float64)
        for alpha in grid:
            W_try = np.linalg.solve(G_tr + (alpha * diag_mean) * eye_d, C_tr)
            mse = float(np.mean((Xva_c @ W_try - Yva_c) ** 2))
            if mse < best_mse:
                best_mse, best_alpha = mse, alpha

        G_all = Xc.T @ Xc
        C_all = Xc.T @ Yc
        lam = best_alpha * float(np.trace(G_all) / d)
        W = np.linalg.solve(G_all + lam * eye_d, C_all)
        return AffineMap(
            method="ridge",
            mu_x=mu_x,
            mu_y=mu_y,
            A=W,
            meta={"best_alpha": best_alpha, "lambda": lam, "internal_val_mse": best_mse},
        )

    raise ValueError(f"Unknown method: {method}")


def eval_frame_fit(amap: AffineMap, X_eval: np.ndarray, Y_eval: np.ndarray) -> dict:
    """Held-out frame-level R^2, cosine similarity, and centered norm ratio."""
    Y_hat = amap.apply_np(X_eval)
    Y = np.asarray(Y_eval, dtype=np.float64)
    yc = Y - Y.mean(axis=0)
    yhc = Y_hat - Y_hat.mean(axis=0)
    ss_res = float(np.sum((Y - Y_hat) ** 2))
    ss_tot = float(np.sum(yc ** 2))
    r2 = 1.0 - ss_res / max(1e-30, ss_tot)
    # Cosine on raw vectors and centered vectors
    cos_raw = float(np.mean(
        np.sum(Y * Y_hat, axis=1) / np.maximum(1e-12, np.linalg.norm(Y, axis=1) * np.linalg.norm(Y_hat, axis=1))
    ))
    cos_cen = float(np.mean(
        np.sum(yc * yhc, axis=1) / np.maximum(1e-12, np.linalg.norm(yc, axis=1) * np.linalg.norm(yhc, axis=1))
    ))
    norm_ratio = float(np.linalg.norm(yhc) / max(1e-12, np.linalg.norm(yc)))
    return {
        "r2": r2,
        "cos_raw": cos_raw,
        "cos_centered": cos_cen,
        "norm_ratio": norm_ratio,
    }


# ---------------------------------------------------------------- scoring (matches mechinterp_lora.py)

def trial_errors(refs: list[str], hyps: list[str]) -> np.ndarray:
    e = np.array([word_errors(r, "" if not isinstance(h, str) else h) for r, h in zip(refs, hyps, strict=True)])
    return np.column_stack([e, np.minimum(e[:, 0], e[:, 1])])


def rates(err: np.ndarray) -> dict:
    n = max(1, int(err[:, 1].sum()))
    return {
        "wer": float(err[:, 0].sum() / n),
        "cwer": float(err[:, 2].sum() / n),
        "exact": float((err[:, 0] == 0).mean()),
        "derailed": float((err[:, 0] >= err[:, 1]).mean()),
    }


def boot_retained(real: np.ndarray, null: np.ndarray, own_real: np.ndarray, own_null: np.ndarray,
                  seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(real)
    idx = rng.integers(0, n, (N_BOOT, n))
    w = np.maximum(1, real[:, 1][idx].sum(1))
    g = (null[:, 2][idx].sum(1) - real[:, 2][idx].sum(1)) / w
    g_own = (own_null[:, 2][idx].sum(1) - own_real[:, 2][idx].sum(1)) / w
    w0 = max(1, int(real[:, 1].sum()))
    g0 = float((null[:, 2].sum() - real[:, 2].sum()) / w0)
    g0_own = float((own_null[:, 2].sum() - own_real[:, 2].sum()) / w0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_draws = g / g_own
    r0 = g0 / g0_own if g0_own else float("nan")
    lo, hi = np.nanpercentile(r_draws, [2.5, 97.5])
    return {
        "gain": g0,
        "retained": [float(r0), float(lo), float(hi)],
    }


# ---------------------------------------------------------------- model helpers

def load_nb():
    spec = importlib.util.spec_from_file_location("nbest_decode", ROOT / "scripts" / "nbest_decode.py")
    nb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nb)
    return nb


def build_on_device(nb, rjson: dict, ckpt: Path, rcfg, device: torch.device):
    """Build model via nb.build, downcasting any float64 buffers to float32 when targeting MPS."""
    if device.type != "mps":
        return nb.build(rjson, ckpt, rcfg, device, keep_tower=False)
    model, info = nb.build(rjson, ckpt, rcfg, torch.device("cpu"), keep_tower=False)
    for mod in model.modules():
        for name, buf in list(mod._buffers.items()):
            if buf is not None and buf.dtype == torch.float64:
                mod._buffers[name] = buf.float()
        for name, p in list(mod._parameters.items()):
            if p is not None and p.dtype == torch.float64:
                p.data = p.data.float()
    model.to(device).eval()
    return model, info


def decoder_layers(model) -> torch.nn.ModuleList:
    """Locate the LLM's 28-layer ModuleList (excluding audio_tower)."""
    hits = []
    for name, mod in model.llm.named_modules():
        if "audio_tower" in name:
            continue
        if isinstance(mod, torch.nn.ModuleList) and name.endswith(".layers"):
            hits.append((name, mod))
    if len(hits) != 1:
        raise RuntimeError(f"Expected 1 LLM decoder ModuleList, found {[n for n, _ in hits]}")
    return hits[0][1]


def extract_neural_states(model, dec, ds, indices: list[int], layers: list[int],
                          shuffled: bool = False, seed: int = 0) -> dict[int, list[np.ndarray]]:
    """Extract valid neural-span states at each requested layer for `indices`.

    layer=0: projector output entering decoder layer 0.
    layer=L>0: hidden state output of decoder layer L-1 (= residual entering layer L) on the neural token span.
    Returns {layer: [np.ndarray(n_valid, d) float32, ...]}.
    """
    from bit_experiments import stage2

    out = {L: [] for L in layers}
    need_llm = [L for L in layers if L > 0]
    llm_layers = decoder_layers(model) if need_llm else None

    rng = np.random.default_rng(seed) if shuffled else None
    all_n = len(ds)
    # Deterministic per-trial shuffle permutation matching stage2.generate null_shuffled semantics
    perm = rng.permutation(all_n) if shuffled else None

    for i in indices:
        idx_spikes = int(perm[i]) if shuffled else i
        inp = dec.inputs(ds, idx_spikes)
        # Keep prompt from trial i (prompt is identical across all trials anyway, but stay exact)
        if shuffled:
            inp_ref = dec.inputs(ds, i)
            inp["input_ids"] = inp_ref["input_ids"]
            inp["attention_mask"] = inp_ref["attention_mask"]
            inp["input_split"] = inp_ref["input_split"]

        captured = {}
        handles = []
        try:
            if need_llm:
                for L in need_llm:
                    def _make_hook(layer_id):
                        def _hook(_mod, _args, output):
                            h = output[0] if isinstance(output, tuple) else output
                            captured[layer_id] = h
                        return _hook
                    handles.append(llm_layers[L - 1].register_forward_hook(_make_hook(L)))

            with torch.no_grad(), dec.autocast():
                spikes_embeds, text_embeds, spikes_mask, _ = model.prepare_embeds(
                    inp["input_ids"], inp["spikes"], inp["spikes_mask"], inp["spikes_timestamp"],
                    inp.get("dataset_name"), inp.get("day_idx"),
                )
                valid = spikes_mask[0].bool()
                if 0 in layers:
                    out[0].append(spikes_embeds[0][valid].detach().float().cpu().numpy())

                if need_llm:
                    inputs_embeds, attn_mask, _ = model.merge_embeds(
                        text_embeds, spikes_embeds, spikes_mask, inp["attention_mask"], inp["input_split"], None,
                    )
                    split = int(inp["input_split"][0].item())
                    n_span = int(spikes_embeds.shape[1])
                    inputs_embeds = inputs_embeds.to(model.llm.dtype)
                    model.llm(inputs_embeds=inputs_embeds, attention_mask=attn_mask, use_cache=False, return_dict=True)
                    valid_cpu = valid.cpu()
                    for L in need_llm:
                        span = captured[L][0, split:split + n_span].detach().float().cpu()
                        out[L].append(span[valid_cpu].numpy())
        finally:
            for h in handles:
                h.remove()
    return out


def decode_with_injected_span(model, dec, ds, indices: list[int], layer: int,
                              donor_spans: list[np.ndarray], amap: AffineMap | None,
                              device: torch.device) -> list[str]:
    """Greedy decode on recipient `model`, injecting mapped donor neural-span states at `layer`.

    - layer == 0: replaces `spikes_embeds` right after `model.projector` (on valid positions; pad positions zeroed/kept).
    - layer > 0: replaces the neural span in `layers[layer-1]`'s output during the prefill step (`seq_len > 1`).
    """
    mu_x, A, mu_y = amap.to_torch(device, torch.float32) if amap is not None else (None, None, None)
    llm_layers = decoder_layers(model) if layer > 0 else None
    hyps = []

    for pos, trial_i in enumerate(indices):
        inp = dec.inputs(ds, trial_i)
        donor_valid = torch.from_numpy(donor_spans[pos]).to(device=device, dtype=torch.float32)
        if amap is not None:
            mapped_valid = (donor_valid - mu_x) @ A + mu_y
        else:
            mapped_valid = donor_valid

        # Need recipient's spike length & mask to know where the neural span sits.
        # Note: donor_spans[pos] came from the EXACT same trial (or shuffled trial), so its valid count may differ
        # when shuffled! For layer == 0 we can replace the whole spikes_embeds directly with donor's length!
        split = int(inp["input_split"][0].item())
        handle = None

        if layer == 0:
            # Replace projector output with mapped donor valid frames, and make spikes_mask match its exact length.
            # Wait: prepare_embeds computes spikes_embeds and spikes_mask before merge_embeds.
            # If we override spikes_embeds to have donor's valid length, spikes_mask must match!
            # Cleanest: monkey-patch prepare_embeds for this single call!
            orig_prepare = model.prepare_embeds

            def _patched_prepare(input_ids, spikes, spikes_mask, spikes_timestamp, dataset_name=None, day_idx=None):
                text_embeds = model.llm.get_input_embeddings()(input_ids)
                se = mapped_valid.unsqueeze(0).to(dtype=text_embeds.dtype, device=text_embeds.device)
                sm = torch.ones((1, se.shape[1]), dtype=spikes_mask.dtype, device=text_embeds.device)
                return se, text_embeds, sm, None

            model.prepare_embeds = _patched_prepare
            try:
                hyps.append(dec.greedy(inp)["candidate"])
            finally:
                model.prepare_embeds = orig_prepare
        else:
            # For layer > 0: if donor_valid came from a different-length trial (shuffled), pad/crop recipient's
            # spikes_embeds length so recipient's prefill has the exact same neural span length as donor_valid!
            orig_prepare = model.prepare_embeds
            n_donor = mapped_valid.shape[0]

            def _patched_prepare_len(input_ids, spikes, spikes_mask, spikes_timestamp, dataset_name=None, day_idx=None):
                se, te, sm, cl = orig_prepare(input_ids, spikes, spikes_mask, spikes_timestamp, dataset_name, day_idx)
                valid_idx = sm[0].bool()
                se_v = se[:, valid_idx, :]
                cur = se_v.shape[1]
                if cur == n_donor:
                    se_out = se_v
                elif cur > n_donor:
                    se_out = se_v[:, :n_donor, :]
                else:
                    pad = torch.zeros((1, n_donor - cur, se_v.shape[2]), dtype=se_v.dtype, device=se_v.device)
                    se_out = torch.cat([se_v, pad], dim=1)
                sm_out = torch.ones((1, n_donor), dtype=sm.dtype, device=sm.device)
                return se_out, te, sm_out, cl

            fired = {"done": False}

            def _layer_hook(_mod, _args, output):
                if fired["done"]:
                    return output
                h = output[0] if isinstance(output, tuple) else output
                if h.shape[1] > 1:
                    fired["done"] = True
                    h_new = h.clone()
                    h_new[:, split:split + n_donor, :] = mapped_valid.unsqueeze(0).to(dtype=h.dtype, device=h.device)
                    return (h_new,) + output[1:] if isinstance(output, tuple) else h_new
                return output

            model.prepare_embeds = _patched_prepare_len
            handle = llm_layers[layer - 1].register_forward_hook(_layer_hook)
            try:
                hyps.append(dec.greedy(inp)["candidate"])
            finally:
                handle.remove()
                model.prepare_embeds = orig_prepare

    return hyps


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="+", required=True, help="donor:recipient pairs, e.g. B_ssl_s43:B_ssl_s42")
    ap.add_argument("--decode-specs", nargs="+", default=None,
                    help="explicit donor:recipient:layer:m1,m2,... specs to causally decode (overrides --decode-*)")
    ap.add_argument("--decode-pairs", nargs="+", default=None, help="subset of pairs to causally decode (default: all --pairs)")
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 4, 9, 14, 20])
    ap.add_argument("--decode-layers", type=int, nargs="+", default=None, help="subset of layers to causally decode (default: --layers)")
    ap.add_argument("--methods", nargs="+", default=["raw", "mean_scale", "procrustes", "ridge"],
                    choices=["raw", "mean_scale", "procrustes", "ridge"])
    ap.add_argument("--decode-methods", nargs="+", default=None, help="subset of methods to causally decode (default: --methods)")
    ap.add_argument("--fit-n", type=int, default=513, help="first N BIT-val trials used to fit maps")
    ap.add_argument("--eval-n", type=int, default=100, help="next M BIT-val trials used for causal eval")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--hf-root", type=Path, default=ROOT / "checkpoints" / "hf")
    ap.add_argument("--ckpt-root", type=Path, default=ROOT / "checkpoints" / "stage2")
    ap.add_argument("--results-root", type=Path, default=ROOT / "results" / "stage2")
    ap.add_argument("--lora-refs", type=Path, default=ROOT / "results" / "mechinterp" / "phase2" / "lora")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "mechinterp" / "phase2" / "procrustes_swap")
    args = ap.parse_args()

    pairs = [tuple(p.split(":", 1)) for p in args.pairs]
    if args.decode_specs:
        decode_jobs: list[tuple[str, str, int, str]] = []
        for sp in args.decode_specs:
            d, r, lay, ms = sp.split(":")
            for m in ms.split(","):
                decode_jobs.append((d, r, int(lay), m))
        decode_layers = sorted({lay for _, _, lay, _ in decode_jobs})
    else:
        decode_pairs = [tuple(p.split(":", 1)) for p in args.decode_pairs] if args.decode_pairs else pairs
        decode_layers = args.decode_layers if args.decode_layers is not None else args.layers
        decode_methods = args.decode_methods if args.decode_methods is not None else args.methods
        decode_jobs = [(d, r, lay, m) for d, r in decode_pairs for lay in decode_layers for m in decode_methods]
    runs = sorted({r for p in pairs for r in p})
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = {k: Path(getattr(args, k)).resolve() for k in ("data_root", "hf_root", "ckpt_root", "results_root")}

    nb = load_nb()
    import yaml
    cfg = yaml.safe_load(nb.CONFIG.read_text())["candidates"]
    device = nb.resolve_device(args.device)
    # PyTorch 2.7.1 MPS bf16/fp16 autocast corrupts Aero/Qwen2Audio decoding; fp32 on MPS matches CUDA T1 exactly.
    dtype_name = "fp32" if device.type == "mps" else cfg["dtype"]
    say(f"Device: {device} (dtype={dtype_name}) | runs: {runs} | pairs: {pairs} | layers: {args.layers} | "
        f"decode_jobs: {len(decode_jobs)}")

    os.chdir(nb.BIT)
    # Load dataset once using the first run's config
    run0_json = json.loads((paths["results_root"] / runs[0] / "run.json").read_text())
    config0 = nb.rebuilt_config(run0_json, paths["data_root"], paths["hf_root"])
    dataset, tokenizer = nb.load_splits(config0, ["val"])
    from utils.datasets import SpikingDatasetForDecoding, pad_collate_fn
    from utils.eval_phoneme import get_model_inputs

    ds = SpikingDatasetForDecoding(dataset, "val", **config0.method.dataset_kwargs)
    n_total = len(ds)
    assert args.fit_n + args.eval_n <= n_total, f"fit_n+eval_n ({args.fit_n + args.eval_n}) > val ({n_total})"
    fit_idx = list(range(0, args.fit_n))
    eval_idx = list(range(args.fit_n, args.fit_n + args.eval_n))
    eval_refs = [dataset["val"][i]["sentence"] for i in eval_idx]
    say(f"BIT-val split: {len(fit_idx)} fit trials (0..{fit_idx[-1]}), {len(eval_idx)} eval trials ({eval_idx[0]}..{eval_idx[-1]})")

    # Step 1: Extract states (fit + eval real + eval shuffled) and own baseline decodes for each run
    fit_states: dict[str, dict[int, np.ndarray]] = {}
    eval_states: dict[str, dict[int, list[np.ndarray]]] = {}
    shuf_states: dict[str, dict[int, list[np.ndarray]]] = {}
    own_eval: dict[str, dict] = {}
    summary: dict = {
        "device": str(device),
        "fit_n": args.fit_n,
        "eval_n": args.eval_n,
        "layers": args.layers,
        "methods": args.methods,
        "runs": {},
        "swaps": {},
    }

    for r in runs:
        t0 = time.time()
        rjson = json.loads((paths["results_root"] / r / "run.json").read_text())
        rcfg = nb.rebuilt_config(rjson, paths["data_root"], paths["hf_root"])
        ckpt = paths["ckpt_root"] / r / "BEST"
        model, info = build_on_device(nb, rjson, ckpt, rcfg, device)
        dec = nb.Decoder(model, tokenizer, device, dtype_name, cfg)
        dec.collate = partial(pad_collate_fn, model_inputs=get_model_inputs(model), **rcfg.method.dataloader_kwargs)
        say(f"{r}: loaded in {time.time() - t0:.1f}s ({info['load']})")

        # Own baseline greedy decode + shuffled null on eval slice, plus reproduction check vs T1 lora/full.csv
        t1 = time.time()
        own_csv = out / f"own__{r}.csv"
        if own_csv.exists() and len(pd.read_csv(own_csv)) == len(eval_idx):
            df_own = pd.read_csv(own_csv, keep_default_na=False)
            own_real = df_own["real"].astype(str).tolist()
            own_shuf = df_own["shuffled"].astype(str).tolist()
            say(f"{r}: reusing {own_csv.name}")
        else:
            own_real = [dec.greedy(dec.inputs(ds, i))["candidate"] for i in eval_idx]
            rng = np.random.default_rng(0)
            perm = rng.permutation(n_total)
            own_shuf = []
            for i in eval_idx:
                inp = dec.inputs(ds, int(perm[i]))
                inp_ref = dec.inputs(ds, i)
                inp["input_ids"] = inp_ref["input_ids"]
                inp["attention_mask"] = inp_ref["attention_mask"]
                inp["input_split"] = inp_ref["input_split"]
                own_shuf.append(dec.greedy(inp)["candidate"])
            pd.DataFrame({"trial": eval_idx, "reference": eval_refs, "real": own_real, "shuffled": own_shuf}).to_csv(own_csv, index=False)

        err_r = trial_errors(eval_refs, own_real)
        err_n = trial_errors(eval_refs, own_shuf)
        own_eval[r] = {"real": err_r, "null": err_n, "hyps": own_real}

        repro = None
        ref_csv = args.lora_refs / r / "full.csv"
        if ref_csv.exists():
            stored = pd.read_csv(ref_csv, keep_default_na=False).iloc[eval_idx]
            exact_match = float(np.mean(stored["real"].astype(str).str.strip().values == np.array([h.strip() for h in own_real])))
            w_stored = rates(trial_errors(eval_refs, stored["real"].astype(str).tolist()))["wer"]
            w_mine = rates(err_r)["wer"]
            repro = {
                "exact_vs_t1": exact_match,
                "wer_here": w_mine,
                "wer_t1": w_stored,
                "delta_pp": 100.0 * (w_mine - w_stored),
            }

        # Extract states
        st_fit = extract_neural_states(model, dec, ds, fit_idx, args.layers, shuffled=False)
        st_eval = extract_neural_states(model, dec, ds, eval_idx, args.layers, shuffled=False)
        st_shuf = extract_neural_states(model, dec, ds, eval_idx, args.layers, shuffled=True, seed=0)

        fit_states[r] = {L: np.concatenate(st_fit[L], axis=0) for L in args.layers}
        eval_states[r] = st_eval
        shuf_states[r] = st_shuf

        # Self-swap sanity check on first 10 eval trials at every decode layer
        self_check = {}
        k_chk = min(10, len(eval_idx))
        for L in decode_layers:
            self_hyps = decode_with_injected_span(model, dec, ds, eval_idx[:k_chk], L, st_eval[L][:k_chk], None, device)
            eq = float(np.mean([a.strip() == b.strip() for a, b in zip(self_hyps, own_real[:k_chk])]))
            self_check[str(L)] = eq
            if eq < 0.90:
                raise RuntimeError(f"{r} self-swap sanity check failed at layer {L}: exact={eq:.3f}")

        summary["runs"][r] = {
            "own": rates(err_r) | {"shuffled_cwer": rates(err_n)["cwer"]},
            "reproduction": repro,
            "self_swap_check_20": self_check,
            "fit_frames": int(fit_states[r][args.layers[0]].shape[0]),
            "seconds": round(time.time() - t1, 1),
        }
        say(f"{r}: own WER={rates(err_r)['wer']:.3f} cWER={rates(err_r)['cwer']:.3f} | "
            f"repro={repro} | self_check={self_check} ({time.time() - t1:.0f}s)")

        del model
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

    # Step 2: Fit closed-form maps on fit_states (CPU, seconds) and evaluate frame R^2 on eval_states
    maps: dict[tuple[str, str, int, str], AffineMap] = {}
    for donor, recip in pairs:
        for L in args.layers:
            X_fit = fit_states[donor][L]
            Y_fit = fit_states[recip][L]
            X_ev = np.concatenate(eval_states[donor][L], axis=0)
            Y_ev = np.concatenate(eval_states[recip][L], axis=0)
            for m in args.methods:
                t0 = time.time()
                amap = fit_map(X_fit, Y_fit, m)
                ff = eval_frame_fit(amap, X_ev, Y_ev)
                maps[(donor, recip, L, m)] = amap
                key = f"{donor}->{recip}|L{L}|{m}"
                summary["swaps"][key] = {
                    "donor": donor,
                    "recipient": recip,
                    "layer": L,
                    "method": m,
                    "fit_meta": amap.meta,
                    "frame_eval": ff,
                }
                say(f"FIT {key}: R2={ff['r2']:.4f} cos_c={ff['cos_centered']:.4f} norm_r={ff['norm_ratio']:.3f} ({time.time() - t0:.1f}s)")

    # Save intermediate fit summary before causal decoding
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # Step 3: Causal decoding grouped by recipient so each recipient model is loaded once
    by_recip: dict[str, list[tuple[str, int, str]]] = {}
    for donor, recip, L, m in decode_jobs:
        by_recip.setdefault(recip, []).append((donor, L, m))

    for recip, jobs in by_recip.items():
        rjson = json.loads((paths["results_root"] / recip / "run.json").read_text())
        rcfg = nb.rebuilt_config(rjson, paths["data_root"], paths["hf_root"])
        ckpt = paths["ckpt_root"] / recip / "BEST"
        model, _ = build_on_device(nb, rjson, ckpt, rcfg, device)
        dec = nb.Decoder(model, tokenizer, device, dtype_name, cfg)
        dec.collate = partial(pad_collate_fn, model_inputs=get_model_inputs(model), **rcfg.method.dataloader_kwargs)

        for donor, L, m in jobs:
            key = f"{donor}->{recip}|L{L}|{m}"
            csv_path = out / f"{donor}__to__{recip}__L{L}__{m}.csv"
            t0 = time.time()
            if csv_path.exists() and len(pd.read_csv(csv_path)) == len(eval_idx):
                df_dec = pd.read_csv(csv_path, keep_default_na=False)
                hyps_real = df_dec["real"].astype(str).tolist()
                hyps_shuf = df_dec["shuffled"].astype(str).tolist()
                say(f"DEC {key}: reusing {csv_path.name}")
            else:
                amap = maps[(donor, recip, L, m)]
                hyps_real = decode_with_injected_span(model, dec, ds, eval_idx, L, eval_states[donor][L], amap, device)
                hyps_shuf = decode_with_injected_span(model, dec, ds, eval_idx, L, shuf_states[donor][L], amap, device)
                pd.DataFrame({
                    "trial": eval_idx,
                    "reference": eval_refs,
                    "real": hyps_real,
                    "shuffled": hyps_shuf,
                }).to_csv(csv_path, index=False)

            err_r = trial_errors(eval_refs, hyps_real)
            err_n = trial_errors(eval_refs, hyps_shuf)
            # Retained share relative to donor's own grounded gain (same convention as mechinterp_lora.py!)
            ret_donor = boot_retained(err_r, err_n, own_eval[donor]["real"], own_eval[donor]["null"])
            ret_recip = boot_retained(err_r, err_n, own_eval[recip]["real"], own_eval[recip]["null"])
            summary["swaps"][key]["decode"] = (
                rates(err_r)
                | {"shuffled_cwer": rates(err_n)["cwer"],
                   "retained_vs_donor": ret_donor["retained"],
                   "retained_vs_recip": ret_recip["retained"],
                   "seconds": round(time.time() - t0, 1)}
            )
            d = summary["swaps"][key]["decode"]
            say(f"DEC {key}: WER={d['wer']:.3f} cWER={d['cwer']:.3f} "
                f"ret_donor={d['retained_vs_donor'][0]:.3f} [{d['retained_vs_donor'][1]:.3f},{d['retained_vs_donor'][2]:.3f}] "
                f"({d['seconds']:.0f}s)")
            (out / "summary.json").write_text(json.dumps(summary, indent=2))

        del model
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

    # Write clean markdown table
    lines = [
        "# Plato's Key (Procrustes) Cross-Seed Swap Test",
        "",
        f"Disjoint BIT-val split: {args.fit_n} fit trials, {args.eval_n} eval trials. Greedy decoding, `{dtype_name}` on `{device}`.",
        "",
        "## Own baselines (eval slice)",
        "",
        "| run | WER | cWER | exact | derailed | shuffled cWER | exact vs T1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r, info in summary["runs"].items():
        o = info["own"]
        rep = info["reproduction"]["exact_vs_t1"] if info["reproduction"] else float("nan")
        lines.append(
            f"| {r} | {o['wer']:.3f} | {o['cwer']:.3f} | {o['exact']:.3f} | {o['derailed']:.3f} | {o['shuffled_cwer']:.3f} | {rep:.3f} |"
        )
    lines += [
        "",
        "## Frame-level alignment across layers (held-out eval frames)",
        "",
        "| pair | layer | method | frame R² | cos_c | norm_ratio |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for donor, recip in pairs:
        for L in args.layers:
            for m in args.methods:
                entry = summary["swaps"][f"{donor}->{recip}|L{L}|{m}"]
                ff = entry["frame_eval"]
                lines.append(
                    f"| {donor} → {recip} | L{L} | {m} | {ff['r2']:.3f} | {ff['cos_centered']:.3f} | {ff['norm_ratio']:.3f} |"
                )
    lines += [
        "",
        "## Causal cross-seed swaps (donor -> recipient)",
        "",
        "| pair | layer | method | frame R² | cos_c | WER | cWER | exact | retained (vs donor) | retained (vs recip) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for donor, recip, L, m in decode_jobs:
        entry = summary["swaps"][f"{donor}->{recip}|L{L}|{m}"]
        ff = entry["frame_eval"]
        d = entry["decode"]
        rd = d["retained_vs_donor"]
        rr = d["retained_vs_recip"]
        lines.append(
            f"| {donor} → {recip} | L{L} | {m} | {ff['r2']:.3f} | {ff['cos_centered']:.3f} | "
            f"{d['wer']:.3f} | {d['cwer']:.3f} | {d['exact']:.3f} | "
            f"{rd[0]:.2f} [{rd[1]:.2f}, {rd[2]:.2f}] | {rr[0]:.2f} [{rr[1]:.2f}, {rr[2]:.2f}] |"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n")
    say(f"Done! Report written to {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
