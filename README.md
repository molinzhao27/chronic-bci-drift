# Chronic Drift Geometry & Low-Shot Recalibration in Speech BCIs

Longitudinal analysis of chronic intracortical neural drift across **45 recording days (~20 months, participant T15)** and **24 days (participant T12)**, together with a parameter-matched recalibration benchmark spanning three decoder families (**FETTUCCINE-Whisper**, **BIT ViT-CTC**, and **5-layer GRU-CTC**).

**Core finding.** Over months to years, chronic neural population subspaces shift quickly over days yet continue creeping slowly without scrambling to the random-subspace ceiling—a multi-timescale drift curve that no single-speed Brownian walk reproduces. Constraining daily recalibration to **physical-array block-orthogonal rotations** (`ortho4x128` on T15 / `ortho2x128` on T12; ~1% of decoder parameters, frozen backbone) recovers strong speech decoding from just 5–50 daily calibration sentences without overfitting.

---

## Key Results

All decoding evaluations strictly respect chronological history (`T15`: days 0–33 train → 11 future days 34–44; `T12`: days 0–15 train → 8 future days 16–23) and keep `BIT-test` locked (`--val-only`).

### 1. Multi-Timescale Drift Geometry & Polar Decomposition

![Chronic drift curve shape vs. Brownian null and Polar decomposition](figures/drift_and_polar.png)

- On T15 top-16 PCA subspace angles, drift jumps to **3.47 rad** at 1–15 days yet stays at **4.76 rad** at 1–2 years (well below the **5.70 rad** random-subspace ceiling)—a curve shape no single-speed Brownian walk (`M0`) reproduces ([`docs/DRIFT_NULLS.md`](docs/DRIFT_NULLS.md)).
- Decomposing learned affine recalibrations ($A_d = U_d P_d$) isolates the rotational factor $U_d$ (`det = +1` on 56/56 sessions), consistently outperforming the symmetric stretch factor $P_d$ across T15 and T12.

### 2. Low-Shot Chronic Recalibration (T15 Future Days 34–44)

![Low-shot chronic recalibration on T15 Whisper-Base and Whisper-Small](figures/lowshot_recalibration.png)

- At low daily budgets (`k = 5`–`10` sentences), full fine-tuning severely overfits (`96.0%` Base / `86.5%` Small), whereas physical-array rotations (`ortho4x128_seq`, ~1% of parameters) improve immediately over zero-shot and outperform shuffled-array controls across budgets.
- Even with **zero labels** (`k = 0`), unsupervised carry-forward rotation lowers WER from `70.6% → 66.9%` (Base) and `66.0% → 62.0%` (Small).

### 3. Physical Utah-Array Structure
- **T15 (`512` ch):** 4 contiguous 64-electrode arrays (`0..63`, `64..127`, `128..191`, `192..255` → `4×128`).
- **T12 (`256` ch):** 2 area-6v arrays — superior (`32..95`) and inferior (`0..31 + 96..127`) → `2×128`.
- Both datasets are normalized upstream per recording block/day ([`docs/NORMALIZATION_CONFOUND_AUDIT.md`](docs/NORMALIZATION_CONFOUND_AUDIT.md)); T12 explicitly isolates rotational/covariance drift after per-block standardization.

---

## Repository Layout

```text
src/bit_experiments/   Drift statistics & nulls, Lie-manifold / Polar / block-orthogonal recalibration
scripts/               FETTUCCINE/BIT/GRU training, 16-arm recalibration factorial, Polar & LieTrack evals
configs/               Model shape specifications
docs/                  Pre-registered drift nulls, normalization audit, and T12 replication notes
results/paper2/        Pooled CSVs, paired comparisons, and Polar decomposition summaries
results/mechinterp/    Decoder-free raw drift checks, drift nulls, and workshop control JSONs
tests/                 Unit and regression tests (CPU)
```

---

## Quickstart

```bash
git clone --recurse-submodules https://github.com/molinzhao27/chronic-bci-drift.git
cd chronic-bci-drift
uv sync --extra dev --extra fettuccine    # or: pip install -e ".[dev,fettuccine]"
pytest -q                                 # 271 CPU unit & provenance tests
```

All evaluation scripts require `--val-only` to keep `BIT-test` strictly locked:

```bash
# 1. Train historical Whisper decoder on past sessions
python scripts/train_fettuccine_whisper.py --val-only --participant t15 --pretrain-max-day 33

# 2. Run the 16-arm low-shot recalibration factorial on strictly future days
python scripts/eval_fettuccine_recal.py --val-only --checkpoint <run_dir>/BEST.pt

# 3. Polar decomposition & decoder-free drift null models
python scripts/eval_polar_and_raw_drift.py --val-only --recal-dir <recal_dir>
python scripts/drift_nulls.py --val-only
```

---

## Related Repositories

| Repository | Focus |
| :--- | :--- |
| **`chronic-bci-drift`** *(this repo)* | Multi-timescale chronic drift geometry and low-shot physical-array orthogonal recalibration |
| [`causal-speech-bci`](https://github.com/molinzhao27/causal-speech-bci) | Strictly causal streaming neural-to-text decoding + on-device iOS/Apple Silicon & Android Speech BCI Studio |
| [`bit-phoneme-free`](https://github.com/molinzhao27/bit-phoneme-free) | BIT audit, SSL pretraining, contrastive alignment, block-diffusion LLM decoding, and mechanistic interpretability |
| [`KunzInnerSpeechReproduction`](https://github.com/molinzhao27/KunzInnerSpeechReproduction) | Isolated-word inner-speech reproduction & extension of Kunz et al. 2025 (*Cell*) |
