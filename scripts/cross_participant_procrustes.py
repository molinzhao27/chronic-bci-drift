#!/usr/bin/env python
"""Cross-participant Plato's Key (Procrustes rotation + global scale) swap test: T15 <-> T12.

Tests whether a closed-form rigid linear map — centering + orthogonal Procrustes rotation + 1 global scale
(Plato's Key), compared against raw swap, mean+scale, and ridge — enables zero-shot cross-participant neural
decoding between independently trained T15 (`brandman_2024_text`, 256 electrodes across v6v/55b/a4/d6v) and
T12 (`willett_2023_text`, 128 electrodes in v6v only) Stage-2 Aero-1-Audio decoders.

Anchor alignment (strictly disjoint from eval and locked BIT-test):
  - Fit set: exact matching sentences shared between T15[val] and T12[train] (~227 unique sentences, ~230 pairs).
  - Eval set (T12 -> T15): disjoint T12[val] trials whose normalized sentence is NOT in the fit set.
  - Eval set (T15 -> T12): disjoint T15[val] trials whose normalized sentence is NOT in the fit set.
  - Neither T15[test] nor T12[test] is ever loaded or touched.

Because two speakers speak at different tempos (~2.5-3x length ratio between T15 and T12), we compare:
  1. `unif`: uniform normalized-time resampling (K bins per shared sentence) -> Procrustes / ridge.
  2. `dtw`: iterative Procrustes + monotonic Sakoe-Chiba DTW alignment on the shared sentences (still strictly
     1 orthogonal rotation + 1 global scale, zero extra map parameters!).
  3. At causal inference: both `native` donor span length and `matched` (global scalar tempo resampling).

Usage:
    ~/envs/bit-mac/bin/python scripts/cross_participant_procrustes.py \\
        --t12-run T12_B_ssl_aero-ar_s42 --t15-runs B_ssl_s42 B_ssl_s43 \\
        --layers 0 9 14 --eval-n 100 --device cpu \\
        --out results/mechinterp/phase2/cross_participant_procrustes
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "external" / "bit"))
sys.path.insert(0, str(ROOT / "scripts"))

import procrustes_swap as ps  # noqa: E402
from bit_experiments.textmetrics import normalize  # noqa: E402


def say(msg: str) -> None:
    print(f"[xsubj-proc {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- temporal resampling & DTW

def resample_span(seq: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample a (T, d) sequence along time to (target_len, d) in float32."""
    seq = np.asarray(seq, dtype=np.float32)
    t_in, d = seq.shape
    target_len = max(1, int(target_len))
    if t_in == target_len:
        return seq.copy()
    if t_in == 1:
        return np.repeat(seq, target_len, axis=0)
    src_x = np.linspace(0.0, 1.0, t_in, dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, target_len, dtype=np.float64)
    idx_hi = np.searchsorted(src_x, dst_x, side="right").clip(1, t_in - 1)
    idx_lo = idx_hi - 1
    w = ((dst_x - src_x[idx_lo]) / np.maximum(1e-12, src_x[idx_hi] - src_x[idx_lo])).astype(np.float32)[:, None]
    return (1.0 - w) * seq[idx_lo] + w * seq[idx_hi]


def dtw_path_banded(X: np.ndarray, Y: np.ndarray, band_frac: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Monotonic Sakoe-Chiba banded DTW between X (Tx, d) and Y (Ty, d) using L2 cost.

    Returns aligned index arrays (ix, iy) of equal length.
    """
    Tx, Ty = X.shape[0], Y.shape[0]
    # Squared Euclidean distance matrix (Tx, Ty)
    x2 = np.sum(X * X, axis=1, keepdims=True)
    y2 = np.sum(Y * Y, axis=1, keepdims=True).T
    C = np.maximum(0.0, x2 + y2 - 2.0 * (X @ Y.T))

    dp = np.full((Tx, Ty), np.inf, dtype=np.float64)
    ptr = np.zeros((Tx, Ty), dtype=np.int8)  # 0: diag, 1: up (i-1,j), 2: left (i,j-1)
    dp[0, 0] = C[0, 0]

    slope = Ty / max(1.0, float(Tx))
    band = max(4, int(round(band_frac * max(Tx, Ty))))

    for i in range(Tx):
        center = int(round(i * slope))
        j_lo = max(0, center - band)
        j_hi = min(Ty - 1, center + band)
        if i == 0:
            j_lo = 0
        if i == Tx - 1:
            j_hi = Ty - 1
        for j in range(j_lo, j_hi + 1):
            if i == 0 and j == 0:
                continue
            best = np.inf
            best_p = 0
            if i > 0 and j > 0 and dp[i - 1, j - 1] < best:
                best = dp[i - 1, j - 1]
                best_p = 0
            if i > 0 and dp[i - 1, j] < best:
                best = dp[i - 1, j]
                best_p = 1
            if j > 0 and dp[i, j - 1] < best:
                best = dp[i, j - 1]
                best_p = 2
            if np.isfinite(best):
                dp[i, j] = C[i, j] + best
                ptr[i, j] = best_p

    # Fallback without band if path didn't reach corner
    if not np.isfinite(dp[Tx - 1, Ty - 1]):
        return dtw_path_banded(X, Y, band_frac=1.0)

    ix, iy = [], []
    i, j = Tx - 1, Ty - 1
    while True:
        ix.append(i)
        iy.append(j)
        if i == 0 and j == 0:
            break
        p = ptr[i, j]
        if p == 0:
            i, j = i - 1, j - 1
        elif p == 1:
            i -= 1
        else:
            j -= 1
    ix.reverse()
    iy.reverse()
    return np.asarray(ix, dtype=np.int32), np.asarray(iy, dtype=np.int32)


def build_uniform_pairs(
    donor_spans: list[np.ndarray],
    recip_spans: list[np.ndarray],
    n_bins: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample every paired sentence to `n_bins` normalized-time anchors and concatenate."""
    xs = [resample_span(x, n_bins) for x in donor_spans]
    ys = [resample_span(y, n_bins) for y in recip_spans]
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def fit_procrustes_vnorm(X: np.ndarray, Y: np.ndarray) -> ps.AffineMap:
    """Variance-preserving Plato's Key: centering + orthogonal Procrustes R + variance-matched scale sqrt(||Yc||^2/||Xc||^2).

    Prevents the OLS scalar `sum(svals)/||Xc||^2` from shrinking mapped norms to ~0.3x when cross-subject anchor
    cosine similarity is imperfect, keeping mapped states on the recipient LLM's expected norm shell.
    """
    amap = ps.fit_map(X, Y, "procrustes")
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    Xc = X - amap.mu_x
    Yc = Y - amap.mu_y
    vscale = float(np.sqrt(np.sum(Yc * Yc) / max(1e-30, np.sum(Xc * Xc))))
    mse_scale = float(amap.meta["scale"])
    R = amap.A / max(1e-30, mse_scale)
    meta = dict(amap.meta, mse_scale=mse_scale, scale=vscale, norm_matched=True)
    return ps.AffineMap(method="procrustes_vnorm", mu_x=amap.mu_x, mu_y=amap.mu_y, A=vscale * R, meta=meta)


def fit_iterative_procrustes_dtw(
    donor_spans: list[np.ndarray],
    recip_spans: list[np.ndarray],
    n_bins: int = 32,
    n_iters: int = 4,
    band_frac: float = 0.25,
) -> tuple[ps.AffineMap, ps.AffineMap, np.ndarray, np.ndarray]:
    """Iterative Procrustes + banded DTW on paired sentences.

    Returns (amap_mse, amap_vnorm, X_aligned, Y_aligned).
    """
    # Subsample long spans to <= n_bins for fast, balanced per-sentence DTW weighting.
    xs_sub = [resample_span(x, min(x.shape[0], n_bins)) for x in donor_spans]
    ys_sub = [resample_span(y, min(y.shape[0], n_bins)) for y in recip_spans]

    X_u, Y_u = build_uniform_pairs(donor_spans, recip_spans, n_bins=n_bins)
    amap = fit_procrustes_vnorm(X_u, Y_u)

    X_aligned, Y_aligned = X_u, Y_u
    for it in range(n_iters):
        ax, ay = [], []
        for x, y in zip(xs_sub, ys_sub, strict=True):
            xh = amap.apply_np(x)
            ix, iy = dtw_path_banded(xh, y.astype(np.float64), band_frac=band_frac)
            ax.append(x[ix])
            ay.append(y[iy])
        X_aligned = np.concatenate(ax, axis=0)
        Y_aligned = np.concatenate(ay, axis=0)
        amap = fit_procrustes_vnorm(X_aligned, Y_aligned)
        amap.meta["dtw_iters"] = it + 1
        amap.meta["dtw_pairs"] = int(X_aligned.shape[0])

    amap_mse = ps.fit_map(X_aligned, Y_aligned, "procrustes")
    amap_mse.meta["dtw_iters"] = n_iters
    amap_mse.meta["dtw_pairs"] = int(X_aligned.shape[0])
    return amap_mse, amap, X_aligned, Y_aligned


def eval_cross_sentence_fit(
    amap: ps.AffineMap,
    donor_spans: list[np.ndarray],
    recip_spans: list[np.ndarray],
    n_bins: int = 32,
) -> dict:
    """Evaluate anchor alignment R^2 and centered cosine on held-out shared sentences (uniform bins)."""
    X_ev, Y_ev = build_uniform_pairs(donor_spans, recip_spans, n_bins=n_bins)
    return ps.eval_frame_fit(amap, X_ev, Y_ev)


# ---------------------------------------------------------------- multi-dataset loader

def rebuilt_config_any(run_json: dict, data_root: Path, hf_root: Path, t12_cache: Path):
    """Multi-dataset equivalent of nbest_decode.rebuilt_config (supports both T15 and T12)."""
    from bit_experiments import stage1, text_llm

    rargs = run_json["args"]
    saved = run_json["config"]
    dataset_name = rargs.get("dataset", "brandman_2024_text")
    config = stage1.bit_sentence_config(dataset_name)
    config["seed"] = rargs["seed"]
    config["log_to_wandb"] = False
    config["dirs"]["data_dir"] = str(data_root)
    if dataset_name == "willett_2023_text":
        config["data"]["dataset_cache"] = str(t12_cache)
    if rargs.get("llm"):
        text_llm.use_llm(config, rargs["llm"])
    if rargs.get("prompt") is not None:
        config["data"]["prompt"] = rargs["prompt"]
    for k, v in saved["model"]["projector"].items():
        config["model"]["projector"][k] = v
    kw, saved_kw = config["method"]["model_kwargs"], saved["method"]["model_kwargs"]
    if saved_kw.get("diffusion_sampler") is not None:
        kw["diffusion_sampler"] = dict(saved_kw["diffusion_sampler"])
    snapshot = hf_root / Path(saved_kw["llm_path"]).name
    if not (snapshot / "config.json").exists():
        raise SystemExit(f"LLM snapshot missing: {snapshot}")
    kw["llm_path"] = config["data"]["tokenizer_path"] = str(snapshot)
    return config


def load_dataset_splits(config, splits: list[str], t12_cache: Path):
    """Load requested splits for either T15 (raw hdf5) or T12 (bit-exact HDF5 cache)."""
    from transformers import AutoTokenizer
    from bit_experiments import t12_data, text_llm
    from registry import dataset_registry

    dataset_name = config.method.dataset_kwargs.dataset_name
    data_config = config.data
    if dataset_name == "willett_2023_text" and t12_cache.exists():
        ds = t12_data.load_cache(t12_cache)
    else:
        data_config["dataset"]["data_dir"] = f"{config.dirs.data_dir}/{dataset_name}"
        module = __import__(dataset_registry[dataset_name], fromlist=["load_data"])
        ds = module.load_data(**data_config.dataset)
    ds.pop("holdout", None)
    tokenizer = AutoTokenizer.from_pretrained(data_config.tokenizer_path, add_bos_token=False, add_eos_token=False)
    ds = text_llm.create_llm_labels({s: ds[s] for s in splits}, tokenizer, data_config.prompt)
    return ds, tokenizer


def match_shared_sentences(
    t15_val_sentences: list[str],
    t12_train_sentences: list[str],
) -> tuple[list[tuple[int, int, str]], set[str]]:
    """Pair every T15[val] trial whose normalized sentence appears in T12[train].

    Returns ([(t15_val_idx, t12_train_idx, norm_sent), ...], fit_sentence_set).
    Deterministic: picks the first occurrence in T12[train] per sentence.
    """
    t12_first: dict[str, int] = {}
    for j, s in enumerate(t12_train_sentences):
        ns = normalize(s)
        if ns and ns not in t12_first:
            t12_first[ns] = j

    pairs: list[tuple[int, int, str]] = []
    fit_set: set[str] = set()
    for i, s in enumerate(t15_val_sentences):
        ns = normalize(s)
        if ns in t12_first:
            pairs.append((i, t12_first[ns], ns))
            fit_set.add(ns)
    return pairs, fit_set


def decode_cross_participant(
    recip_model,
    recip_dec,
    recip_ds,
    layer: int,
    donor_spans: list[np.ndarray],
    amap: ps.AffineMap | None,
    device: torch.device,
    *,
    tempo_ratio: float = 1.0,
) -> list[str]:
    """Decode `donor_spans` through `recip_model` at layer 0, optionally resampling span length by `tempo_ratio`."""
    if layer != 0:
        raise ValueError(
            f"Cross-participant causal injection only supports layer=0 (got layer={layer}); "
            "layer>0 would run dummy recipient spikes through layers 0..L-1 and leak into the KV cache."
        )
    spans_in = donor_spans
    if abs(tempo_ratio - 1.0) > 1e-3:
        spans_in = [
            resample_span(sp, max(4, int(round(sp.shape[0] * tempo_ratio))))
            for sp in donor_spans
        ]
    # Recipient prompt is identical across all trials; use trial 0's prompt template for every donor trial.
    dummy_indices = [0] * len(spans_in)
    return ps.decode_with_injected_span(
        recip_model, recip_dec, recip_ds, dummy_indices, layer, spans_in, amap, device
    )


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--t12-run", default="T12_B_ssl_aero-ar_s42")
    ap.add_argument("--t15-runs", nargs="+", default=["B_ssl_s42", "B_ssl_s43"])
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 9, 14])
    ap.add_argument("--decode-layers", type=int, nargs="+", default=[0])
    ap.add_argument("--eval-n", type=int, default=100, help="disjoint eval trials per direction (from val splits)")
    ap.add_argument("--n-bins", type=int, default=32, help="uniform time bins / max DTW frames per anchor sentence")
    ap.add_argument("--dtw-iters", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--t12-cache", type=Path, default=ROOT / "data" / "processed" / "t12_b2t24_cache.h5")
    ap.add_argument("--hf-root", type=Path, default=ROOT / "checkpoints" / "hf")
    ap.add_argument("--ckpt-root", type=Path, default=ROOT / "checkpoints" / "stage2")
    ap.add_argument("--results-root", type=Path, default=ROOT / "results" / "stage2")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "mechinterp" / "phase2" / "cross_participant_procrustes")
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = {k: Path(getattr(args, k)).resolve() for k in ("data_root", "t12_cache", "hf_root", "ckpt_root", "results_root")}

    nb = ps.load_nb()
    import yaml
    cfg = yaml.safe_load(nb.CONFIG.read_text())["candidates"]
    device = nb.resolve_device(args.device)
    dtype_name = "fp32" if device.type in ("mps", "cpu") else cfg["dtype"]

    os.chdir(nb.BIT)
    from utils.datasets import SpikingDatasetForDecoding, pad_collate_fn
    from utils.eval_phoneme import get_model_inputs

    # Load T15[val] and T12[train, val] (locked BIT-test is NEVER loaded)
    t15_rjson0 = json.loads((paths["results_root"] / args.t15_runs[0] / "run.json").read_text())
    t12_rjson = json.loads((paths["results_root"] / args.t12_run / "run.json").read_text())
    cfg15 = rebuilt_config_any(t15_rjson0, paths["data_root"], paths["hf_root"], paths["t12_cache"])
    cfg12 = rebuilt_config_any(t12_rjson, paths["data_root"], paths["hf_root"], paths["t12_cache"])

    ds15_raw, tok15 = load_dataset_splits(cfg15, ["val"], paths["t12_cache"])
    ds12_raw, tok12 = load_dataset_splits(cfg12, ["train", "val"], paths["t12_cache"])

    ds15_val = SpikingDatasetForDecoding(ds15_raw, "val", **cfg15.method.dataset_kwargs)
    ds12_train = SpikingDatasetForDecoding(ds12_raw, "train", **cfg12.method.dataset_kwargs)
    ds12_val = SpikingDatasetForDecoding(ds12_raw, "val", **cfg12.method.dataset_kwargs)

    # Match exact shared sentences between T15[val] and T12[train]
    t15_val_sents = [r["sentence"] for r in ds15_raw["val"]]
    t12_tr_sents = [r["sentence"] for r in ds12_raw["train"]]
    t12_val_sents = [r["sentence"] for r in ds12_raw["val"]]

    shared_pairs, fit_sent_set = match_shared_sentences(t15_val_sents, t12_tr_sents)
    # Reserve last 20% of shared pairs for held-out cross-sentence R^2 evaluation; fit on first 80% (or fit on all
    # shared pairs for causal eval on completely disjoint val sentences!).
    # Better: use 100% of shared pairs for causal maps (0% overlap with disjoint eval sentences!), and compute
    # cross-sentence R^2 via 80/20 split of the shared pairs.
    n_sh = len(shared_pairs)
    n_sh_fit = int(round(0.8 * n_sh))
    fit_t15_idx = [p[0] for p in shared_pairs]
    fit_t12_idx = [p[1] for p in shared_pairs]

    # Disjoint eval indices (strictly zero sentence overlap with fit_sent_set!)
    eval_t15_idx = [i for i, s in enumerate(t15_val_sents) if normalize(s) not in fit_sent_set][: args.eval_n]
    eval_t12_idx = [i for i, s in enumerate(t12_val_sents) if normalize(s) not in fit_sent_set][: args.eval_n]
    eval_t15_refs = [t15_val_sents[i] for i in eval_t15_idx]
    eval_t12_refs = [t12_val_sents[i] for i in eval_t12_idx]

    assert not ({normalize(s) for s in eval_t15_refs} & fit_sent_set)
    assert not ({normalize(s) for s in eval_t12_refs} & fit_sent_set)

    say(f"Device={device} ({dtype_name}) | shared anchor pairs={n_sh} ({len(fit_sent_set)} unique sents) | "
        f"eval T15={len(eval_t15_idx)} | eval T12={len(eval_t12_idx)} | layers={args.layers}")

    # Step 1: Extract states & own baselines for T12 and each T15 run
    all_runs = [args.t12_run] + list(args.t15_runs)
    fit_spans: dict[str, dict[int, list[np.ndarray]]] = {}
    eval_spans: dict[str, dict[int, list[np.ndarray]]] = {}
    shuf_spans: dict[str, dict[int, list[np.ndarray]]] = {}
    own_eval: dict[str, dict] = {}
    run_meta: dict[str, dict] = {}

    summary: dict = {
        "device": str(device),
        "dtype": dtype_name,
        "t12_run": args.t12_run,
        "t15_runs": list(args.t15_runs),
        "n_shared_pairs": n_sh,
        "n_shared_unique_sentences": len(fit_sent_set),
        "eval_n_t15": len(eval_t15_idx),
        "eval_n_t12": len(eval_t12_idx),
        "layers": args.layers,
        "decode_layers": args.decode_layers,
        "n_bins": args.n_bins,
        "dtw_iters": args.dtw_iters,
        "runs": {},
        "frame_fits": {},
        "swaps": {},
    }

    for r in all_runs:
        t0 = time.time()
        is_t12 = (r == args.t12_run)
        rjson = json.loads((paths["results_root"] / r / "run.json").read_text())
        rcfg = rebuilt_config_any(rjson, paths["data_root"], paths["hf_root"], paths["t12_cache"])
        tok = tok12 if is_t12 else tok15
        ckpt = paths["ckpt_root"] / r / "BEST"
        model, info = ps.build_on_device(nb, rjson, ckpt, rcfg, device)
        dec = nb.Decoder(model, tok, device, dtype_name, cfg)
        dec.collate = partial(pad_collate_fn, model_inputs=get_model_inputs(model), **rcfg.method.dataloader_kwargs)

        fit_ds = ds12_train if is_t12 else ds15_val
        ev_ds = ds12_val if is_t12 else ds15_val
        f_idx = fit_t12_idx if is_t12 else fit_t15_idx
        e_idx = eval_t12_idx if is_t12 else eval_t15_idx
        e_refs = eval_t12_refs if is_t12 else eval_t15_refs

        say(f"{r}: loaded in {time.time() - t0:.1f}s ({info['load']})")
        t1 = time.time()

        # Own baseline greedy decode + shuffled null on eval slice
        own_csv = out / f"own__{r}.csv"
        if own_csv.exists() and len(pd.read_csv(own_csv)) == len(e_idx):
            df_own = pd.read_csv(own_csv, keep_default_na=False)
            own_real = df_own["real"].astype(str).tolist()
            own_shuf = df_own["shuffled"].astype(str).tolist()
            say(f"{r}: reusing {own_csv.name}")
        else:
            own_real = [dec.greedy(dec.inputs(ev_ds, i))["candidate"] for i in e_idx]
            rng = np.random.default_rng(0)
            perm = rng.permutation(len(ev_ds))
            own_shuf = []
            for i in e_idx:
                inp = dec.inputs(ev_ds, int(perm[i]))
                inp_ref = dec.inputs(ev_ds, i)
                inp["input_ids"] = inp_ref["input_ids"]
                inp["attention_mask"] = inp_ref["attention_mask"]
                inp["input_split"] = inp_ref["input_split"]
                own_shuf.append(dec.greedy(inp)["candidate"])
            pd.DataFrame({"trial": e_idx, "reference": e_refs, "real": own_real, "shuffled": own_shuf}).to_csv(own_csv, index=False)

        err_r = ps.trial_errors(e_refs, own_real)
        err_n = ps.trial_errors(e_refs, own_shuf)
        own_eval[r] = {"real": err_r, "null": err_n, "hyps": own_real, "refs": e_refs}

        st_fit = ps.extract_neural_states(model, dec, fit_ds, f_idx, args.layers, shuffled=False)
        st_ev = ps.extract_neural_states(model, dec, ev_ds, e_idx, args.layers, shuffled=False)
        st_sh = ps.extract_neural_states(model, dec, ev_ds, e_idx, args.layers, shuffled=True, seed=0)

        fit_spans[r] = st_fit
        eval_spans[r] = st_ev
        shuf_spans[r] = st_sh

        # Self-swap sanity check on first 5 eval trials
        self_chk = {}
        k_chk = min(5, len(e_idx))
        for L in args.decode_layers:
            hyps_self = decode_cross_participant(model, dec, ev_ds, L, st_ev[L][:k_chk], None, device, tempo_ratio=1.0)
            eq = float(np.mean([a.strip() == b.strip() for a, b in zip(hyps_self, own_real[:k_chk])]))
            self_chk[str(L)] = eq
            if eq < 0.80:
                raise RuntimeError(f"{r} self-swap sanity check failed at L{L}: exact={eq:.3f}")

        med_len = float(np.median([x.shape[0] for x in st_fit[args.layers[0]]]))
        summary["runs"][r] = {
            "dataset": "willett_2023_text" if is_t12 else "brandman_2024_text",
            "own": ps.rates(err_r) | {"shuffled_cwer": ps.rates(err_n)["cwer"]},
            "self_swap_check": self_chk,
            "median_fit_patches": med_len,
            "seconds": round(time.time() - t1, 1),
        }
        run_meta[r] = {"is_t12": is_t12, "median_fit_patches": med_len}
        say(f"{r}: own WER={ps.rates(err_r)['wer']:.3f} exact={ps.rates(err_r)['exact']:.3f} | "
            f"median_patches={med_len:.1f} | self_chk={self_chk} ({time.time() - t1:.0f}s)")

        del model
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

    # Compute empirical speaking-rate ratio (T15 / T12) on the exact shared sentences
    t15_0 = args.t15_runs[0]
    ratios = [
        fit_spans[t15_0][args.layers[0]][k].shape[0] / max(1, fit_spans[args.t12_run][args.layers[0]][k].shape[0])
        for k in range(n_sh)
    ]
    t15_over_t12_ratio = float(np.median(ratios))
    summary["tempo_ratio_t15_over_t12"] = t15_over_t12_ratio
    say(f"Shared-sentence speaking-rate ratio (T15 / T12 patches): median={t15_over_t12_ratio:.3f} "
        f"(p25={np.percentile(ratios, 25):.2f}, p75={np.percentile(ratios, 75):.2f})")

    # Step 2: Fit cross-participant maps across layers (and evaluate 80/20 held-out anchor R^2)
    # Pairs: T12 <-> T15[0] (full matrix) + T12 -> T15[1..] (L0 Procrustes check)
    pairs = [(args.t12_run, t15_0), (t15_0, args.t12_run)]
    for extra_t15 in args.t15_runs[1:]:
        pairs.append((args.t12_run, extra_t15))

    maps: dict[tuple[str, str, int, str], ps.AffineMap] = {}
    for donor, recip in pairs:
        for L in args.layers:
            d_all = fit_spans[donor][L]
            r_all = fit_spans[recip][L]
            d_tr, d_va = d_all[:n_sh_fit], d_all[n_sh_fit:]
            r_tr, r_va = r_all[:n_sh_fit], r_all[n_sh_fit:]

            # Uniform anchors (80/20 for held-out R^2, and 100% for causal eval on disjoint val)
            X_tr_u, Y_tr_u = build_uniform_pairs(d_tr, r_tr, n_bins=args.n_bins)
            X_all_u, Y_all_u = build_uniform_pairs(d_all, r_all, n_bins=args.n_bins)

            for m in ("raw", "mean_scale", "procrustes_unif", "procrustes_unif_vnorm", "ridge_unif"):
                if m == "procrustes_unif_vnorm":
                    amap_cv = fit_procrustes_vnorm(X_tr_u, Y_tr_u)
                    amap_full = fit_procrustes_vnorm(X_all_u, Y_all_u)
                else:
                    base_m = m.replace("_unif", "")
                    amap_cv = ps.fit_map(X_tr_u, Y_tr_u, base_m)
                    amap_full = ps.fit_map(X_all_u, Y_all_u, base_m)
                ff = eval_cross_sentence_fit(amap_cv, d_va, r_va, n_bins=args.n_bins)
                maps[(donor, recip, L, m)] = amap_full
                key = f"{donor}->{recip}|L{L}|{m}"
                summary["frame_fits"][key] = {"fit_meta": amap_full.meta, "heldout_anchor_eval": ff}
                say(f"FIT {key}: R2={ff['r2']:.4f} cos_c={ff['cos_centered']:.4f} norm_r={ff['norm_ratio']:.3f}")

            # Iterative Procrustes + DTW anchors (both MSE-scaled and variance-matched vnorm, plus Ridge on DTW pairs)
            t0 = time.time()
            amap_dtw_cv, amap_dtw_vn_cv, X_tr_dtw, Y_tr_dtw = fit_iterative_procrustes_dtw(
                d_tr, r_tr, n_bins=args.n_bins, n_iters=args.dtw_iters
            )
            amap_dtw_full, amap_dtw_vn_full, X_all_dtw, Y_all_dtw = fit_iterative_procrustes_dtw(
                d_all, r_all, n_bins=args.n_bins, n_iters=args.dtw_iters
            )
            for m_dtw, cv_m, full_m in (
                ("procrustes_dtw", amap_dtw_cv, amap_dtw_full),
                ("procrustes_dtw_vnorm", amap_dtw_vn_cv, amap_dtw_vn_full),
            ):
                ff_dtw = eval_cross_sentence_fit(cv_m, d_va, r_va, n_bins=args.n_bins)
                maps[(donor, recip, L, m_dtw)] = full_m
                key = f"{donor}->{recip}|L{L}|{m_dtw}"
                summary["frame_fits"][key] = {"fit_meta": full_m.meta, "heldout_anchor_eval": ff_dtw}
                say(f"FIT {key}: R2={ff_dtw['r2']:.4f} cos_c={ff_dtw['cos_centered']:.4f} "
                    f"norm_r={ff_dtw['norm_ratio']:.3f} ({time.time() - t0:.1f}s)")

            amap_rdtw_cv = ps.fit_map(X_tr_dtw, Y_tr_dtw, "ridge")
            ff_rdtw = eval_cross_sentence_fit(amap_rdtw_cv, d_va, r_va, n_bins=args.n_bins)
            amap_rdtw_full = ps.fit_map(X_all_dtw, Y_all_dtw, "ridge")
            maps[(donor, recip, L, "ridge_dtw")] = amap_rdtw_full
            key_r = f"{donor}->{recip}|L{L}|ridge_dtw"
            summary["frame_fits"][key_r] = {"fit_meta": amap_rdtw_full.meta, "heldout_anchor_eval": ff_rdtw}
            say(f"FIT {key_r}: R2={ff_rdtw['r2']:.4f} cos_c={ff_rdtw['cos_centered']:.4f} norm_r={ff_rdtw['norm_ratio']:.3f}")

    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # Step 3: Build causal decoding schedule (clean 2x2: tempo [native, matched] x spatial alignment)
    decode_jobs: list[tuple[str, str, int, str, str]] = []  # (donor, recip, L, method, pace)
    for donor, recip in [(args.t12_run, t15_0), (t15_0, args.t12_run)]:
        if 0 in args.decode_layers:
            for m in ("raw", "mean_scale", "procrustes_dtw_vnorm"):
                decode_jobs.append((donor, recip, 0, m, "native"))
            for m in ("raw", "mean_scale", "procrustes_unif_vnorm", "procrustes_dtw_vnorm", "procrustes_dtw", "ridge_dtw"):
                decode_jobs.append((donor, recip, 0, m, "matched"))
        for L in args.decode_layers:
            if L > 0:
                decode_jobs.append((donor, recip, L, "raw", "matched"))
                decode_jobs.append((donor, recip, L, "mean_scale", "matched"))
                decode_jobs.append((donor, recip, L, "procrustes_dtw_vnorm", "matched"))
    for extra_t15 in args.t15_runs[1:]:
        if 0 in args.decode_layers:
            for m in ("raw", "mean_scale", "procrustes_dtw_vnorm", "ridge_dtw"):
                decode_jobs.append((args.t12_run, extra_t15, 0, m, "matched"))

    by_recip: dict[str, list[tuple[str, int, str, str]]] = {}
    for donor, recip, L, m, pace in decode_jobs:
        by_recip.setdefault(recip, []).append((donor, L, m, pace))

    for recip, jobs in by_recip.items():
        is_t12_recip = (recip == args.t12_run)
        rjson = json.loads((paths["results_root"] / recip / "run.json").read_text())
        rcfg = rebuilt_config_any(rjson, paths["data_root"], paths["hf_root"], paths["t12_cache"])
        tok = tok12 if is_t12_recip else tok15
        ev_ds = ds12_val if is_t12_recip else ds15_val
        ckpt = paths["ckpt_root"] / recip / "BEST"
        model, _ = ps.build_on_device(nb, rjson, ckpt, rcfg, device)
        dec = nb.Decoder(model, tok, device, dtype_name, cfg)
        dec.collate = partial(pad_collate_fn, model_inputs=get_model_inputs(model), **rcfg.method.dataloader_kwargs)

        for donor, L, m, pace in jobs:
            key = f"{donor}->{recip}|L{L}|{m}|{pace}"
            csv_path = out / f"{donor}__to__{recip}__L{L}__{m}__{pace}.csv"
            refs = own_eval[donor]["refs"]
            if pace == "matched":
                # Scale donor span length toward recipient's speaking tempo
                tempo_ratio = (1.0 / t15_over_t12_ratio) if is_t12_recip else t15_over_t12_ratio
            else:
                tempo_ratio = 1.0

            t0 = time.time()
            if csv_path.exists() and len(pd.read_csv(csv_path)) == len(refs):
                df_dec = pd.read_csv(csv_path, keep_default_na=False)
                hyps_real = df_dec["real"].astype(str).tolist()
                hyps_shuf = df_dec["shuffled"].astype(str).tolist()
                say(f"DEC {key}: reusing {csv_path.name}")
            else:
                amap = maps[(donor, recip, L, m)]
                hyps_real = decode_cross_participant(
                    model, dec, ev_ds, L, eval_spans[donor][L], amap, device, tempo_ratio=tempo_ratio
                )
                hyps_shuf = decode_cross_participant(
                    model, dec, ev_ds, L, shuf_spans[donor][L], amap, device, tempo_ratio=tempo_ratio
                )
                pd.DataFrame({"reference": refs, "real": hyps_real, "shuffled": hyps_shuf}).to_csv(csv_path, index=False)

            err_r = ps.trial_errors(refs, hyps_real)
            err_n = ps.trial_errors(refs, hyps_shuf)
            ret_donor = ps.boot_retained(err_r, err_n, own_eval[donor]["real"], own_eval[donor]["null"])
            entry = {
                "donor": donor,
                "recipient": recip,
                "layer": L,
                "method": m,
                "pace": pace,
                "tempo_ratio": round(tempo_ratio, 4),
                "frame_eval": summary["frame_fits"][f"{donor}->{recip}|L{L}|{m}"]["heldout_anchor_eval"],
                "decode": ps.rates(err_r)
                | {
                    "shuffled_cwer": ps.rates(err_n)["cwer"],
                    "gain_over_null": ret_donor["gain"],
                    "retained_vs_donor": ret_donor["retained"],
                    "seconds": round(time.time() - t0, 1),
                },
            }
            summary["swaps"][key] = entry
            d = entry["decode"]
            say(f"DEC {key}: WER={d['wer']:.3f} cWER={d['cwer']:.3f} exact={d['exact']:.3f} "
                f"shuf_cWER={d['shuffled_cwer']:.3f} ret_donor={d['retained_vs_donor'][0]:.3f} "
                f"[{d['retained_vs_donor'][1]:.3f},{d['retained_vs_donor'][2]:.3f}] ({d['seconds']:.0f}s)")
            (out / "summary.json").write_text(json.dumps(summary, indent=2))

        del model
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

    # Write clean markdown report
    lines = [
        "# Cross-Participant Plato's Key (Procrustes) Swap: T15 <-> T12",
        "",
        f"Shared anchor pairs (`T15[val]` <-> `T12[train]`): **{n_sh}** ({len(fit_sent_set)} unique sentences). "
        f"Disjoint causal eval: **{len(eval_t12_idx)}** `T12[val]` trials (`T12 -> T15`) and **{len(eval_t15_idx)}** `T15[val]` trials (`T15 -> T12`). "
        f"Speaking-rate ratio (`T15/T12` patches): **{t15_over_t12_ratio:.2f}x**. Greedy decoding, `{dtype_name}` on `{device}`.",
        "",
        "## Own baselines (disjoint eval slices)",
        "",
        "| run | dataset | WER | cWER | exact | derailed | shuffled cWER | median patches |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r, info in summary["runs"].items():
        o = info["own"]
        lines.append(
            f"| {r} | {info['dataset']} | {o['wer']:.3f} | {o['cwer']:.3f} | {o['exact']:.3f} | "
            f"{o['derailed']:.3f} | {o['shuffled_cwer']:.3f} | {info['median_fit_patches']:.1f} |"
        )
    lines += [
        "",
        "## Held-out anchor alignment across layers (80/20 split of shared sentences)",
        "",
        "| pair | layer | method | anchor R² | cos_c | norm_ratio |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for key, v in summary["frame_fits"].items():
        pair_s, lay_s, m = key.split("|")
        ff = v["heldout_anchor_eval"]
        lines.append(
            f"| {pair_s.replace('->', ' -> ')} | {lay_s} | {m} | {ff['r2']:.3f} | {ff['cos_centered']:.3f} | {ff['norm_ratio']:.3f} |"
        )
    lines += [
        "",
        "## Causal zero-shot cross-participant decoding (donor brain -> recipient decoder)",
        "",
        "| pair | layer | method | pace | anchor R² | WER | cWER | exact | shuf cWER | retained (vs donor) |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for donor, recip, L, m, pace in decode_jobs:
        e = summary["swaps"][f"{donor}->{recip}|L{L}|{m}|{pace}"]
        ff, d = e["frame_eval"], e["decode"]
        rd = d["retained_vs_donor"]
        lines.append(
            f"| {donor} -> {recip} | L{L} | {m} | {pace} | {ff['r2']:.3f} | {d['wer']:.3f} | {d['cwer']:.3f} | "
            f"{d['exact']:.3f} | {d['shuffled_cwer']:.3f} | {rd[0]:.2f} [{rd[1]:.2f}, {rd[2]:.2f}] |"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n")
    say(f"Done! Report written to {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
