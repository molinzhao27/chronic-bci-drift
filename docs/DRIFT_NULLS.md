# Drift nulls: is the low exponent an artefact, and is drift rotation-like?

User request (2026-11-30): "start on 1 and 2 on the Mac". These are review-proofing checks for the drift paper:
(1) run simulated drift models through our exact distance pipeline;
(2) test whether day-to-day covariance change is rotation-like, using no decoder.

**Rules fixed 2026-11-30, before any code ran.** Disclosure: before writing these rules I had already seen the real
validation-split curve made for the explainer page (median 16-PC distance 1.9 within day, 3.6 at 1–15 days,
4.8 at 1–2 years). I had not computed β on it, and had not run any simulation or rotation-share number.

## 0. Data and scope

- **Data:** T15 validation trials stored locally (`data/raw/brandman_2024_text/hdf5_data_final/*/data_val.hdf5`):
  41 days, 2023-08-13 → 2025-04-13, about 34 sentences per day, 512 features.
- **Proxy status:** the paper's figure (β = 0.094, `raw_drift_check/raw_t15.json`) uses the 45-day *train* cache,
  which is not on the Mac. Everything here is a validation-split proxy, labelled as such.
- **Features are already standardised:** each channel has mean ≈ 0 and SD ≈ 1 within each recording block
  (checked on 3 days). Offset and gain drift are invisible in this data. Simulations apply the same per-day
  standardisation.
- **Constraints:** validation split only; BIT-test untouched; nothing committed.

## 1. Test 1: simulated drift through the real pipeline

**Pipeline (identical for real and simulated data):**
- per-day covariance from all frames (full session), top-16 eigenvectors;
- unsquared principal-angle distance (`scipy.linalg.subspace_angles`, L2 norm) for every pair of days;
- T15 lag edges (1, 15, 45, 100, 200, 360, span + 1);
- equal-weight bin-mean log–log slope, using `beta_geo` / `binned_msd` from `bit_experiments.drift_statistics`;
- on real data only, the full `pair_statistics`: 2,000 block bootstraps and 1,000 date permutations.

**Ceiling:** two random 16-dimensional subspaces of R^512 are 5.70 ± 0.03 apart (200 draws). No pair can sit
much above this.

**Generative model.** For day d, Σ_d = Q_d Λ Q_dᵀ.
- **Λ:** the mean of the real per-day sorted eigenvalue spectra.
- **Sampling:** each half-day covariance is a Wishart draw with n = c × (frames in that half), using Bartlett
  sampling. The full-day covariance is the frame-weighted mean of its two halves. Both halves and the full day are
  standardised to unit diagonal using the full-day variances.
- **Noise calibration:** c is set, with no drift, so that the simulated median odd/even within-day distance
  matches the real one within 2%.

**Drift models for Q_d.** Generators are random skew-symmetric matrices with i.i.d. N(0, 1) upper entries.
Steps use the Cayley map with 1-day substeps, composed across calendar gaps, so a 166-day gap is 166 steps.

| Model | Description | Parameters |
|---|---|---|
| M0, free random walk | Isotropic Brownian motion on SO(512) | σ |
| M1, confined walk | Brownian motion on SO(m), acting inside one random m-dimensional subspace | σ; m ∈ {24, 48, 96, 192} |
| M2, pulled-back walk | Ornstein–Uhlenbeck process on the skew generator Ω, exact update across each gap; Q = expm(Ω) | σ, θ |
| M3, jump then creep | Independent per-day jitter J_d = cayley(τ A_d), composed with an M0 walk | τ, σ |

**Fitting:**
- For each model and parameter point, average the bin means of 8 simulations.
- Choose parameters that minimise the squared error between the logs of the simulated and real bin means.
  This matches the log scale of the β estimator.
- At each model's best fit, run 200 simulations to get per-bin 95% envelopes (2.5–97.5%) and the β distribution.

**Gates (all must pass before any readout):**
- **G1:** M0 with no sampling noise and a small σ (all distances < 2) gives β in [0.40, 0.60].
- **G2:** at M0's best fit, halving the substep changes every bin mean by < 2%.
- **G3:** c calibration reaches the 2% target.

**Readouts and the wording each outcome allows:**

- **R1 (reviewer question: does the floor and ceiling make β small anyway?)** Compute p₀ = the share of M0
  best-fit simulations with β ≤ β_real.
  - p₀ < 0.025: "β is below what an unconstrained random walk gives through the same pipeline, noise floor and
    ceiling included."
  - p₀ ≥ 0.025: "the low exponent alone does not separate our drift from a random walk once floor and ceiling are
    modelled". β is then dropped as evidence for sub-diffusion.
- **R2 (which model fits).** A model *fits* if every real bin mean lies inside its 95% envelope.
  - M0 fits: "consistent with an unconstrained random walk of rotations; no evidence of sub-diffusion".
  - M0 fails, and M2 or M3 fits: "drift wanders: a fast early change, then slower growth that stays below the
    ceiling".
  - M1 also fits: add "we cannot distinguish being confined to a few directions from being pulled back".
  - Nothing fits: report the misfit and make no model claim.
  - The plateau height (the real top bin ≈ 4.7–4.8, against the 5.70 ceiling) is reported for every model.

## 2. Test 2: is the covariance change rotation-like?

A rotation Q changes a covariance's eigenvectors but not its eigenvalues. Covariances can therefore test only
this *necessary* condition: whether the spectrum is preserved. The wording is "consistent with rotation", never
"is a rotation".

**Quantities**, on log-covariances (ridge 1e-6, as in `raw_drift_check`) for each pair of half-days (X, Y):
- total change T² = ‖log C_X − log C_Y‖²_F;
- spectral change S² = ‖sort(eig log C_X) − sort(eig log C_Y)‖². This is the smallest change no rotation can
  remove.

**Comparisons:**
- **Across days:** average (A odd vs B even) and (A even vs B odd).
- **Within day:** A odd vs A even.
- **Excess over the floor:** T²_ex = T² − mean(T²_within(A), T²_within(B)), and S²_ex likewise.
- **Spectral fraction per lag bin:** f = (bin mean of S²_ex) / (bin mean of T²_ex).

**Calibration by planting changes in real data.** For every day, transform the even half's covariance by
M C Mᵀ, re-standardise it to unit diagonal, and compare it with the odd half.
- **Pure rotation:** M = expm(ε (Z − Zᵀ)/2).
- **Generic linear map:** M = expm(ε Z), with Z i.i.d. Gaussian, so it includes stretch and shear.
- **Strength:** ε is set by bisection so that the mean T²_ex matches the real bin-mean T²_ex in the first lag bin
  (1–15 days) and, separately, in the last occupied bin.
- This gives f_rot and f_gen at both strengths.

**Index:** ρ = (f_real − f_rot) / (f_gen − f_rot) per bin, interpolating f_rot and f_gen between the two calibrated
strengths by bin T²_ex. 0 means the spectrum changes as little as under a pure rotation; 1 means as much as under
a generic linear map. 95% intervals come from a moving-block bootstrap over days (block length n^(1/3)), with
calibration held fixed.

**Gate:** f_gen − f_rot ≥ 0.05 at both strengths. Otherwise the test can't separate the two cases, and I report
it as uninformative.

**Wording:**
- Every bin has ρ's upper 95% bound < 0.5, and pooled ρ ≤ 0.25: "the covariance change is consistent with
  rotation; the spectrum changes little beyond what a pure rotation of the same size would leave".
- Pooled ρ ≥ 0.75: "not rotation-like at the covariance level".
- Otherwise: "mixed".

Also reported: S²_ex against lag (does non-rotatable change grow with time?), and a secondary analysis on
covariances (not logs), where the largest-variance directions dominate. As a positive control, M0 simulations
from Test 1 must give ρ ≈ 0 (upper bound < 0.25). Otherwise the measure is broken and Test 2 is not read.

## 3. Outputs

- **Code:** `src/bit_experiments/drift_nulls.py` (tests in `tests/test_drift_nulls.py`), driven by
  `scripts/drift_nulls.py`.
- **Results:** `results/mechinterp/phase2/drift_nulls/`.
- **Execution:** smoke runs inline; full sweeps via `gq submit --on mac --cpu --project bit`.

## 4. Results

**Run:** gq mac:174, rc 0, 2 h 03 min (2026-11-30 22:35 → 2026-12-01 00:38 PST). Outputs are in
`results/mechinterp/phase2/drift_nulls/`; the smoke run is in its `_smoke/` subfolder.
- **Code changes after the rules, before the full run:** the M2 and M3 grids were widened, because the smoke
  showed their best fits sat at the grid edge. The rules never fixed those grids. Nothing else changed.
- **Tests:** `tests/test_drift_nulls.py`, 10 pass. They have not been checked against deliberately broken copies.

**Gates:** all pass.
- G1: a noiseless random walk gives β = 0.51.
- G2: halving the substep changes bin means by ≤ 0.26%.
- G3: c = 0.306, which gives a simulated within-day median of 1.881 against 1.871 real.
- Test 2 positive control: M0 log-covariance pooled ρ = 0.009 [0.004, 0.018], upper bound < 0.25.

### Test 1

The real validation-split proxy gives **β = 0.078 [0.066, 0.103]**, p = 0.001; the train-split figure is 0.094.

Bin means (6 bins, by days apart):

| | 1–15 | 15–45 | 45–100 | 100–200 | 200–360 | 360–610 | β (95% of sims) | log SSE |
|---|---|---|---|---|---|---|---|---|
| **Real** | **3.47** | **4.03** | **4.36** | **4.56** | **4.69** | **4.76** | **0.078** | — |
| M0, free walk (σ 0.010) | 2.74 | 4.39 | 5.40 | 5.68 | 5.70 | 5.69 | 0.176 [0.172, 0.179] | 0.227 |
| M1, confined (m 192, σ 0.072) | 3.57 | 3.79 | 3.79 | 3.78 | 3.77 | 3.79 | 0.012 | 0.164 |
| M2, pulled back (s 0.042, θ 0.1/day) | 3.60 | 4.62 | 4.74 | 4.74 | 4.74 | 4.75 | 0.060 | 0.029 |
| M3, jitter + creep (τ 0.037, σ 0.0019) | 4.14 | 4.19 | 4.25 | 4.38 | 4.57 | 4.87 | 0.038 | 0.036 |

Model rows are medians of 200 simulations at each model's best fit.

- **R1:** p₀ = 0.000 by the letter of the rule. None of the 200 free-walk simulations at the best-fit σ had
  β ≤ 0.078. **This doesn't survive a change of σ, so β does not carry the claim.**
  - Across the M0 grid (`sweep_M0.json`), a free walk's β runs from 0.00 to 0.29 depending on σ.
  - At σ ≈ 0.016, a free walk gives β = 0.094, *the same as the train-split value*, with a first bin of 3.70
    (real 3.47).
  - The SSE-best σ (0.010) matches no bin.
  - M1–M3 also give β at or below the real value.
- **What does separate the data from a free walk is the curve's shape:**
  - A free walk matched at 1–15 days (σ ≈ 0.014) reaches the 5.70 ceiling by ~100 days.
  - One matched to the real 4.76 plateau (σ ≈ 0.0026) starts at 1.56, far below the real 3.47.
  - No σ fits both ends.
- **R2:** no model fits. All bins lie outside every envelope, apart from M2's last bin. By the rule there is **no
  model claim**.
  - *Descriptive only:* the real curve rises steadily at every timescale. The increments are 0.56, 0.33, 0.20,
    0.13 and 0.07 from each bin to the next, roughly linear in log(lag).
  - The free walk reaches the 5.70 ceiling by ~100 days, and the real data do not.
  - The confined walk plateaus at once, too low, for m ≤ 192. Its best fit sits at the largest allowed m, and
    the plateau rises with m (1.89, 2.25, 2.83, 3.78 for m = 24, 48, 96, 192), so a larger m isn't ruled out.
  - The pulled-back walk has one timescale (~10 days) and plateaus by about a month.
  - Jitter + creep starts too high.
  - One possible reading is several timescales at once. That is post hoc and untested.
- **Real plateau:** 4.76 against the 5.70 ceiling.

### Test 2

**Verdict (primary, log-covariance): uninformative.**
- The separation gate failed at the low-strength calibration: f_gen − f_rot = 0.047 against the required 0.05.
  It passed at the high strength (0.133).
- A random Gaussian map in 512 dimensions is mostly rotation, so it barely changes the spectrum.
- The secondary analysis on covariances also fails the gate: 0.027 at the low strength.

*Descriptive only, not a claim:*
- **Log-covariance:** ρ = 0.42, 0.26, 0.23, 0.24, 0.32 and 0.56 by bin; pooled 0.40 [0.31, 0.51].
  - The spectrum changes more than a same-size pure rotation would leave, though less than a generic map.
  - The non-rotatable part S²_ex grows about 13× from 1–15 days to 1–2 years (4.4 → 55.9), while total change
    grows about 3.5× (218 → 757).
  - Its share rises from 2% to 7%.
- **Covariance (largest-variance directions dominate):** ρ = 1.4–2.6.
  - The sizes of the main variance directions change *more* than under a generic random map of the same total
    size.
  - The data were standardised per channel, so this is not per-channel gain drift.

**Wording for the paper:** Test 2 neither supports nor refutes "drift is rotation-like". The growth of the
non-rotatable part with lag, and ρ > 1 on covariances, are leads only.

**Follow-ups, not run:**
- M1 with m > 192, the same grid-edge issue as M2 and M3, but now post hoc;
- a pure-stretch calibration (planted symmetric map) in place of the generic map, which would make the gate
  informative;
- a two-timescale pulled-back model for Test 1.
All are post hoc and need new rules.
