#!/usr/bin/env python
"""Drift nulls (rules: docs/DRIFT_NULLS.md). Stages: real, calibrate, gate1, sweep, envelope, rotation, report.

Run all with `--stage all`. Outputs go to results/mechinterp/phase2/drift_nulls/."""
from __future__ import annotations

import os

for _v in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bit_experiments import drift_nulls as dn  # noqa: E402
from bit_experiments.drift_statistics import pair_statistics  # noqa: E402

OUT = ROOT / "results/mechinterp/phase2/drift_nulls"
CEILING = 5.70
GRIDS = {
    "M0": [dict(sigma=s) for s in np.geomspace(1e-3, 1e-1, 21)],
    "M1": [dict(sigma=s, m=m) for m in (24, 48, 96, 192) for s in np.geomspace(1e-3, 3e-1, 21)],
    "M2": [dict(s=s, theta=t) for t in (1.0, 1 / 3, 1 / 10, 1 / 30, 1 / 100, 1 / 300)
           for s in np.geomspace(3e-4, 3e-1, 22)],
    "M3": [dict(sigma=s, tau=t) for s in np.geomspace(5e-4, 5e-2, 15) for t in np.geomspace(1e-3, 1e-1, 15)],
}


def dump(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / (name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float) + "\n")
    tmp.replace(OUT / name)


def load(name):
    return json.loads((OUT / name).read_text())


# ----------------------------------------------------------------------------- stages
def stage_real(args):
    days = dn.load_val_days(str(ROOT))
    covs = dn.real_day_covs(days)
    ordinals = np.array([c["ordinal"] for c in covs])
    edges = dn.lag_edges(ordinals)
    pcs = [dn.top_pcs(c["full"]) for c in covs]
    dist = dn.pair_distances(pcs)
    stats = pair_statistics(ordinals, dist, edges, n_boot=2000, n_perm=1000, seed=42)
    within = [dn.angle_dist(dn.top_pcs(c["odd"]), dn.top_pcs(c["even"])) for c in covs]
    lam = np.mean([np.sort(np.linalg.eigvalsh(c["full"]))[::-1] for c in covs], axis=0)
    dump("real.json", dict(
        note="T15 validation-split proxy (local hdf5), full-session covariances; paper figure uses the train cache",
        dates=[str(np.datetime64("0001-01-01") + np.timedelta64(int(o) - 1, "D")) for o in ordinals],
        ordinals=ordinals.tolist(), edges=edges, n=[c["n"] for c in covs],
        n_odd=[c["n_odd"] for c in covs], n_even=[c["n_even"] for c in covs],
        beta=stats["beta_geo"], beta_ci95=stats["beta_geo_ci95"], p_greater=stats["p_greater"],
        bins=[dict(lo=b["lo"], hi=b["hi"], n_pairs=b["n_pairs"], mean_days=b["mean_days"],
                   mean=b["mean_geo_msd"]) for b in stats["bins"]],
        within=within, within_median=float(np.median(within)), lam=lam.tolist(), ceiling=CEILING))
    print(f"real: beta {stats['beta_geo']:.3f} {stats['beta_geo_ci95']} p {stats['p_greater']:.4f}; "
          f"within median {np.median(within):.3f}; bins {[round(b['mean_geo_msd'], 2) for b in stats['bins']]}")


def ctx_from(real, c):
    return dict(ordinals=np.array(real["ordinals"]), n_odd=real["n_odd"], n_even=real["n_even"],
                lam=np.array(real["lam"]), c=c, edges=real["edges"])


def _within_no_drift(args):
    real, c, seed = args
    ctx = ctx_from(real, c)
    rng = np.random.default_rng(seed)
    lam = ctx["lam"]
    q = dn.haar(rng, len(lam))
    w = []
    for no, ne in zip(ctx["n_odd"], ctx["n_even"]):
        co, ce, _ = dn.sample_day(q, lam, no, ne, c, rng)
        w.append(dn.angle_dist(dn.top_pcs(co), dn.top_pcs(ce)))
    return float(np.median(w))


def stage_calibrate(args, pool):
    real = load("real.json")
    target = real["within_median"]
    lo, hi = 1e-3, 1.0
    for _ in range(14):
        mid = np.sqrt(lo * hi)
        m = np.mean(list(pool.map(_within_no_drift, [(real, mid, s) for s in range(8)])))
        lo, hi = (lo, mid) if m < target else (mid, hi)  # more samples -> smaller within distance
    c = float(np.sqrt(lo * hi))
    m = float(np.mean(list(pool.map(_within_no_drift, [(real, c, s) for s in range(16)]))))
    ok = abs(m - target) / target < 0.02
    dump("calibrate.json", dict(c=c, sim_within_median=m, real_within_median=target, gate_G3=ok))
    print(f"calibrate: c {c:.4g} sim within {m:.3f} vs real {target:.3f} G3 {'PASS' if ok else 'FAIL'}")


def _sim(args):
    model, params, real, c, seed, h, noiseless = args
    r = dn.simulate(model, params, ctx_from(real, c), seed, h=h, noiseless=noiseless)
    return r["bins"], r["beta"], r["within_median"]


def stage_gate1(args, pool):
    real = load("real.json")
    c = load("calibrate.json")["c"]
    rows = []
    for sig in (2e-4, 4e-4):
        res = list(pool.map(_sim, [("M0", dict(sigma=sig), real, c, s, 1.0, True) for s in range(8)]))
        rows.append(dict(sigma=sig, beta=float(np.mean([r[1] for r in res])),
                         max_bin=float(np.max([r[0] for r in res]))))
    usable = [r for r in rows if r["max_bin"] < 2]
    ok = bool(usable) and all(0.4 <= r["beta"] <= 0.6 for r in usable)
    dump("gate1.json", dict(rows=rows, gate_G1=ok))
    print(f"gate1: {rows} G1 {'PASS' if ok else 'FAIL'}")


def stage_sweep(args, pool):
    real = load("real.json")
    c = load("calibrate.json")["c"]
    rb = np.array([b["mean"] for b in real["bins"]])
    for model in args.models:
        t0 = time.time()
        grid = GRIDS[model]
        jobs = [(model, p, real, c, 1000 + s, 1.0, False) for p in grid for s in range(8)]
        res = list(pool.map(_sim, jobs, chunksize=1))
        rows = []
        for k, p in enumerate(grid):
            chunk = res[8 * k: 8 * k + 8]
            mb = np.mean([r[0] for r in chunk], axis=0)
            rows.append(dict(params=p, bins=mb.tolist(), beta=float(np.mean([r[1] for r in chunk])),
                             sse=dn.log_sse(mb, rb) if len(mb) == len(rb) else float("inf")))
        best = min(rows, key=lambda r: r["sse"])
        dump(f"sweep_{model}.json", dict(model=model, rows=rows, best=best, seconds=time.time() - t0))
        print(f"sweep {model}: best {best['params']} sse {best['sse']:.4f} beta {best['beta']:.3f} "
              f"({time.time() - t0:.0f}s)")


def stage_envelope(args, pool):
    real = load("real.json")
    c = load("calibrate.json")["c"]
    rb = np.array([b["mean"] for b in real["bins"]])
    for model in args.models:
        best = load(f"sweep_{model}.json")["best"]["params"]
        res = list(pool.map(_sim, [(model, best, real, c, 50000 + s, 1.0, False) for s in range(args.n_env)],
                            chunksize=1))
        bins = np.array([r[0] for r in res])
        betas = np.array([r[1] for r in res])
        lo, hi = np.percentile(bins, [2.5, 97.5], axis=0)
        inside = ((rb >= lo) & (rb <= hi)).tolist()
        rec = dict(model=model, params=best, n=len(res), env_lo=lo.tolist(), env_hi=hi.tolist(),
                   env_median=np.median(bins, 0).tolist(), real=rb.tolist(), inside=inside, fits=all(inside),
                   beta_median=float(np.median(betas)), beta_p2_5_97_5=np.percentile(betas, [2.5, 97.5]).tolist(),
                   p_beta_le_real=float(np.mean(betas <= real["beta"])))
        if model == "M0":  # gate G2: halving the substep
            half = list(pool.map(_sim, [(model, best, real, c, 50000 + s, 0.5, False) for s in range(40)],
                                 chunksize=1))
            full = bins[:40].mean(0)
            hm = np.mean([r[0] for r in half], 0)
            rec["G2_rel_change"] = (np.abs(hm - full) / full).tolist()
            rec["gate_G2"] = bool(np.all(np.abs(hm - full) / full < 0.02))
        dump(f"envelope_{model}.json", rec)
        print(f"envelope {model}: fits {rec['fits']} inside {inside} beta median {rec['beta_median']:.3f} "
              f"p(beta<=real) {rec['p_beta_le_real']:.3f}" + (f" G2 {rec.get('gate_G2')}" if model == "M0" else ""))


def _rotation_summary(halves, ordinals, edges, seed, n_boot):
    """Spectral fraction per bin with planted calibration and block bootstrap; log-cov primary, cov secondary."""
    ordinals = np.asarray(ordinals)
    i, j = np.triu_indices(len(ordinals), 1)
    lags = ordinals[j] - ordinals[i]
    out = {}
    for name, tf in (("logcov", dn.log_cov), ("cov", dn.identity_cov)):
        pr = dn.rotation_pairs(halves, tf)
        bins = dn.binned_fraction(lags, pr["t_ex"], pr["s_ex"], edges)
        cal = {}
        for label, b in (("lo", bins[0]), ("hi", bins[-1])):
            cal[label] = {k: dn.calibrate_planted(halves, b["t_ex"], k, seed, tf) for k in ("rot", "gen")}
        pooled_t, pooled_s = float(np.mean(pr["t_ex"])), float(np.mean(pr["s_ex"]))
        for b in bins:
            b["rho"], b["f_rot"], b["f_gen"] = dn.rho(b["f"], b["t_ex"], cal["lo"], cal["hi"])
        pooled_rho = dn.rho(pooled_s / pooled_t, pooled_t, cal["lo"], cal["hi"])[0]
        rng = np.random.default_rng(seed)
        n = len(ordinals)
        block = max(1, round(n ** (1 / 3)))
        boot_bins, boot_pooled = [], []
        for _ in range(n_boot):
            starts = rng.integers(n, size=int(np.ceil(n / block)))
            sample = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
            freq = np.bincount(sample, minlength=n)
            w = (freq[i] * freq[j]).astype(float)
            bb = dn.binned_fraction(lags, pr["t_ex"], pr["s_ex"], edges, w)
            if len(bb) != len(bins):
                continue
            boot_bins.append([dn.rho(x["f"], x["t_ex"], cal["lo"], cal["hi"])[0] for x in bb])
            tw, sw = np.average(pr["t_ex"], weights=w), np.average(pr["s_ex"], weights=w)
            boot_pooled.append(dn.rho(sw / tw, tw, cal["lo"], cal["hi"])[0])
        ci = np.percentile(np.array(boot_bins), [2.5, 97.5], axis=0)
        for k, b in enumerate(bins):
            b["rho_ci95"] = ci[:, k].tolist()
        gap_ok = all(cal[s]["gen"]["f"] - cal[s]["rot"]["f"] >= 0.05 for s in ("lo", "hi"))
        pooled_ci = np.percentile(boot_pooled, [2.5, 97.5]).tolist()
        if not gap_ok:
            verdict = "uninformative (planted rotation and generic map not separated)"
        elif all(b["rho_ci95"][1] < 0.5 for b in bins) and pooled_rho <= 0.25:
            verdict = "consistent with rotation"
        elif pooled_rho >= 0.75:
            verdict = "not rotation-like"
        else:
            verdict = "mixed"
        out[name] = dict(bins=bins, calibration=cal, pooled_rho=pooled_rho, pooled_rho_ci95=pooled_ci,
                         pooled_t_ex=pooled_t, pooled_s_ex=pooled_s, gate_separation=gap_ok, verdict=verdict,
                         within_mean=pr["within"].mean(0).tolist(), n_boot_valid=len(boot_bins))
    return out


def stage_rotation(args, pool):
    real = load("real.json")
    days = dn.load_val_days(str(ROOT))
    covs = dn.real_day_covs(days)
    halves = [(c["odd"], c["even"]) for c in covs]
    res = _rotation_summary(halves, real["ordinals"], real["edges"], 7, args.n_boot)
    # positive control: M0 best-fit simulation (pure rotation drift) must give rho ~ 0
    c = load("calibrate.json")["c"]
    best = load("sweep_M0.json")["best"]["params"]
    sim = dn.simulate("M0", best, ctx_from(real, c), seed=777, keep_halves=True)
    ctrl = _rotation_summary(sim["halves"], real["ordinals"], real["edges"], 7, args.n_boot)
    ctrl_ok = ctrl["logcov"]["pooled_rho_ci95"][1] < 0.25
    dump("rotation.json", dict(real=res, control_M0=ctrl, control_ok=bool(ctrl_ok)))
    for name in ("logcov", "cov"):
        r = res[name]
        print(f"rotation [{name}]: pooled rho {r['pooled_rho']:.3f} {np.round(r['pooled_rho_ci95'], 3)} -> "
              f"{r['verdict']}; per-bin {[round(b['rho'], 2) for b in r['bins']]}; "
              f"control pooled rho {ctrl[name]['pooled_rho']:.3f} {np.round(ctrl[name]['pooled_rho_ci95'], 3)}")
    print(f"control gate (M0 logcov upper < 0.25): {'PASS' if ctrl_ok else 'FAIL'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all",
                   choices=("all", "real", "calibrate", "gate1", "sweep", "envelope", "rotation"))
    p.add_argument("--models", nargs="+", default=["M0", "M1", "M2", "M3"])
    p.add_argument("--n-env", type=int, default=200)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    p.add_argument("--smoke", action="store_true", help="tiny grids/envelopes for a plumbing check")
    args = p.parse_args()
    if args.smoke:
        global OUT
        OUT = OUT / "_smoke"
        for m in GRIDS:
            GRIDS[m] = GRIDS[m][:: max(1, len(GRIDS[m]) // 3)]
        args.n_env, args.n_boot = 12, 50
    stages = ["real", "calibrate", "gate1", "sweep", "envelope", "rotation"] if args.stage == "all" else [args.stage]
    with ProcessPoolExecutor(args.workers) as pool:
        for s in stages:
            t0 = time.time()
            fn = globals()["stage_" + s]
            fn(args) if s == "real" else fn(args, pool)
            print(f"[{s}] {time.time() - t0:.0f}s", flush=True)
            if s == "calibrate" and not load("calibrate.json")["gate_G3"]:
                sys.exit("G3 failed: stop")
            if s == "gate1" and not load("gate1.json")["gate_G1"]:
                sys.exit("G1 failed: stop")


if __name__ == "__main__":
    main()
