"""Drift nulls (docs/DRIFT_NULLS.md): simulated rotational drift through the real distance pipeline,
and a decoder-free test of whether covariance change is rotation-like."""
from __future__ import annotations

import datetime as dt
import glob
import os

import numpy as np
from scipy import linalg

from bit_experiments.drift_statistics import beta_geo, binned_msd

K = 16
T15_CUTS = (1, 15, 45, 100, 200, 360)
RIDGE = 1e-6


# ----------------------------------------------------------------------------- data
def lag_edges(ordinals, cuts=T15_CUTS):
    span = int(np.ptp(ordinals))
    return [c for c in cuts if c <= span] + [span + 1]


def load_val_days(root):
    import h5py
    files = sorted(glob.glob(os.path.join(root, "data/raw/brandman_2024_text/hdf5_data_final/*/data_val.hdf5")))
    days = []
    for f in files:
        date = dt.date.fromisoformat(os.path.basename(os.path.dirname(f)).split(".", 1)[1].replace(".", "-"))
        with h5py.File(f) as h:
            trials = [h[k]["input_features"][()].astype(np.float64) for k in sorted(h.keys())]
        days.append((date.toordinal(), trials))
    return days


def cov_of(trials):
    x = np.concatenate(trials)
    x = x - x.mean(0)
    return x.T @ x / (len(x) - 1), len(x)


def real_day_covs(days):
    """Full-day covariance plus odd/even-trial halves, with frame counts."""
    out = []
    for ordinal, trials in days:
        full, n = cov_of(trials)
        odd, n_odd = cov_of(trials[0::2])
        even, n_even = cov_of(trials[1::2])
        out.append(dict(ordinal=ordinal, full=full, odd=odd, even=even, n=n, n_odd=n_odd, n_even=n_even))
    return out


# ----------------------------------------------------------------------------- distance pipeline
def top_pcs(c, k=K):
    return np.linalg.eigh(c)[1][:, -k:]


def angle_dist(u, v):
    return float(np.linalg.norm(linalg.subspace_angles(u, v)))


def pair_distances(pcs):
    i, j = np.triu_indices(len(pcs), 1)
    return np.array([angle_dist(pcs[a], pcs[b]) for a, b in zip(i, j)])


def curve(ordinals, distances, edges):
    ordinals = np.asarray(ordinals)
    i, j = np.triu_indices(len(ordinals), 1)
    bins = binned_msd(ordinals[j] - ordinals[i], distances, edges)
    return bins, beta_geo(bins)


# ----------------------------------------------------------------------------- simulation primitives
def skew(rng, d):
    a = np.triu(rng.standard_normal((d, d)), 1)
    return a - a.T


def cayley(x):
    eye = np.eye(len(x))
    return np.linalg.solve(eye - x / 2, eye + x / 2)


def haar(rng, d):
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    q = q * np.sign(np.diag(r))
    if np.linalg.slogdet(q)[0] < 0:
        q[:, 0] = -q[:, 0]
    return q


def unit_wishart(rng, d, n):
    """Sample W/n with W ~ Wishart(I_d, n), so E = I."""
    if n >= d:  # Bartlett decomposition
        a = np.tril(rng.standard_normal((d, d)), -1)
        a[np.diag_indices(d)] = np.sqrt(rng.chisquare(n - np.arange(d)))
        return a @ a.T / n
    g = rng.standard_normal((d, n))
    return g @ g.T / n


def standardize(c, var):
    s = np.sqrt(var)
    return c / np.outer(s, s)


def sample_day(q, lam, n_odd, n_even, c, rng, noiseless=False):
    """Standardised (odd, even, full) covariances for one simulated day with Sigma = Q diag(lam) Q^T."""
    r = q * np.sqrt(lam)
    if noiseless:
        sig = r @ r.T
        z = standardize(sig, np.diag(sig))
        return z, z, z
    d = len(lam)
    no, ne = max(2, int(round(c * n_odd))), max(2, int(round(c * n_even)))
    co = r @ unit_wishart(rng, d, no) @ r.T
    ce = r @ unit_wishart(rng, d, ne) @ r.T
    full = (no * co + ne * ce) / (no + ne)
    var = np.diag(full)
    return standardize(co, var), standardize(ce, var), standardize(full, var)


# ----------------------------------------------------------------------------- drift models
def drift_path(model, params, ordinals, rng, d, h=1.0):
    """Rotations Q_d (relative to a Haar start) at each session date."""
    q0 = haar(rng, d)
    ordinals = np.asarray(ordinals)
    gaps = np.diff(ordinals, prepend=ordinals[0])
    qs = []
    if model == "M0":  # isotropic Brownian on SO(d)
        sig = params["sigma"]
        q = q0.copy()
        for g in gaps:
            for _ in range(int(round(g / h))):
                q = q @ cayley(sig * np.sqrt(h) * skew(rng, d))
            qs.append(q.copy())
    elif model == "M1":  # Brownian on SO(m) inside a random m-dim subspace
        sig, m = params["sigma"], int(params["m"])
        p = np.linalg.qr(rng.standard_normal((d, m)))[0]
        q = q0.copy()
        for g in gaps:
            for _ in range(int(round(g / h))):
                step = cayley(sig * np.sqrt(h) * skew(rng, m)) - np.eye(m)
                q = q @ (np.eye(d) + p @ step @ p.T)
            qs.append(q.copy())
    elif model == "M2":  # OU on the skew generator, stationary start, exact across gaps
        s, theta = params["s"], params["theta"]
        om = s * skew(rng, d)
        for g in gaps:
            if g > 0:
                a = np.exp(-theta * g)
                om = a * om + s * np.sqrt(1 - a * a) * skew(rng, d)
            qs.append(q0 @ linalg.expm(om))
    elif model == "M3":  # independent per-day jitter composed with Brownian creep
        sig, tau = params["sigma"], params["tau"]
        q = q0.copy()
        for g in gaps:
            for _ in range(int(round(g / h))):
                q = q @ cayley(sig * np.sqrt(h) * skew(rng, d))
            qs.append(q @ cayley(tau * skew(rng, d)))
    else:
        raise ValueError(model)
    return qs


def simulate(model, params, ctx, seed, h=1.0, noiseless=False, keep_halves=False):
    """Run one simulated dataset through the real pipeline. ctx: ordinals, n_odd, n_even, lam, c, edges."""
    rng = np.random.default_rng(seed)
    lam = np.asarray(ctx["lam"])
    qs = drift_path(model, params, ctx["ordinals"], rng, len(lam), h=h)
    pcs, within, halves = [], [], []
    for q, no, ne in zip(qs, ctx["n_odd"], ctx["n_even"]):
        co, ce, cf = sample_day(q, lam, no, ne, ctx["c"], rng, noiseless=noiseless)
        pcs.append(top_pcs(cf))
        within.append(angle_dist(top_pcs(co), top_pcs(ce)))
        if keep_halves:
            halves.append((co, ce))
    bins, beta = curve(ctx["ordinals"], pair_distances(pcs), ctx["edges"])
    out = dict(bins=[b["mean_geo_msd"] for b in bins], beta=beta, within_median=float(np.median(within)))
    if keep_halves:
        out["halves"] = halves
    return out


def log_sse(sim_bins, real_bins):
    return float(np.sum((np.log(sim_bins) - np.log(real_bins)) ** 2))


# ----------------------------------------------------------------------------- test 2: rotation-like change
def log_cov(c, ridge=RIDGE):
    w, v = np.linalg.eigh(c)
    lw = np.log(np.clip(w, 0, None) + ridge)
    return (v * lw) @ v.T, lw  # eigenvalues ascending


def identity_cov(c, ridge=RIDGE):
    return c, np.linalg.eigvalsh(c)


def change(x, y):
    """(T^2, S^2): total change and the part no rotation can remove (sorted-spectrum mismatch)."""
    (mx, lx), (my, ly) = x, y
    return float(np.sum((mx - my) ** 2)), float(np.sum((lx - ly) ** 2))


def rotation_pairs(halves, transform=log_cov):
    """Per-pair excess T^2 and S^2 over the within-day floor, plus within-day values."""
    tr = [(transform(o), transform(e)) for o, e in halves]
    within = np.array([change(o, e) for o, e in tr])  # (n_days, 2)
    n = len(tr)
    i, j = np.triu_indices(n, 1)
    across = np.array([np.mean([change(tr[a][0], tr[b][1]), change(tr[a][1], tr[b][0])], axis=0)
                       for a, b in zip(i, j)])
    floor = (within[i] + within[j]) / 2
    return dict(t_ex=across[:, 0] - floor[:, 0], s_ex=across[:, 1] - floor[:, 1],
                t=across[:, 0], s=across[:, 1], within=within)


def planted(halves, eps, kind, seed, transform=log_cov):
    """Mean excess (T^2, S^2) when a planted map transforms each day's even half."""
    rng = np.random.default_rng(seed)
    t_ex, s_ex = [], []
    for o, e in halves:
        z = rng.standard_normal(o.shape)
        gen = (z - z.T) / 2 if kind == "rot" else z
        m = linalg.expm(eps * gen)
        pe = m @ e @ m.T
        pe = standardize(pe, np.diag(pe))
        to, te, tp = transform(o), transform(e), transform(pe)
        t0, s0 = change(to, te)
        t1, s1 = change(to, tp)
        t_ex.append(t1 - t0)
        s_ex.append(s1 - s0)
    return float(np.mean(t_ex)), float(np.mean(s_ex))


def calibrate_planted(halves, target_t_ex, kind, seed, transform=log_cov, iters=22):
    """Bisection on eps (log scale) so the planted mean excess T^2 matches target; returns eps, t_ex, f."""
    lo, hi = 1e-6, 1.0
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        t, _ = planted(halves, mid, kind, seed, transform)
        lo, hi = (mid, hi) if t < target_t_ex else (lo, mid)
    eps = np.sqrt(lo * hi)
    t, s = planted(halves, eps, kind, seed, transform)
    return dict(eps=float(eps), t_ex=t, s_ex=s, f=s / t)


def binned_fraction(lags, t_ex, s_ex, edges, weights=None):
    w = np.ones_like(t_ex) if weights is None else weights
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (lags >= lo) & (lags < hi) & (w > 0)
        if k.sum() == 0:
            continue
        tm, sm = np.average(t_ex[k], weights=w[k]), np.average(s_ex[k], weights=w[k])
        out.append(dict(lo=lo, hi=hi, n_pairs=int(k.sum()), t_ex=float(tm), s_ex=float(sm), f=float(sm / tm)))
    return out


def rho(f, t_ex, cal_lo, cal_hi, key="f"):
    """Index 0 = like pure rotation, 1 = like generic linear map; calibration interpolated in log T_ex."""
    def interp(kind):
        a, b = cal_lo[kind], cal_hi[kind]
        x0, x1 = np.log(a["t_ex"]), np.log(b["t_ex"])
        u = np.clip((np.log(max(t_ex, 1e-12)) - x0) / (x1 - x0), 0, 1) if x1 != x0 else 0.0
        return a[key] + u * (b[key] - a[key])
    fr, fg = interp("rot"), interp("gen")
    return float((f - fr) / (fg - fr)), float(fr), float(fg)
