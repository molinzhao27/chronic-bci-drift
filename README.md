# Chronic Drift Geometry & Low-Shot Recalibration in Speech BCIs

Longitudinal analysis of chronic intracortical neural drift across **45 recording days (~20 months, participant T15)** and **24 days (~4 months, participant T12)**, together with a parameter- and step-matched recalibration benchmark spanning three decoder families: **FETTUCCINE-Whisper** (Base & Small), **BIT ViT-CTC**, and **5-layer GRU-CTC**.

**Core finding.** Across months to years, intracortical neural population subspaces shift rapidly over days yet keep creeping slowly without scrambling to the random-subspace ceiling—a multi-timescale drift curve that no single-speed Brownian walk reproduces. Rather than forecasting tomorrow's shift direction, constraining daily recalibration to **physical-array block-orthogonal rotations** (`ortho4x128` on T15 / `ortho2x128` on T12; ~1% of decoder parameters, frozen backbone) recovers strong speech decoding from just 5–50 daily calibration sentences without overfitting.

---

## Key Results

All decoding evaluations strictly respect chronological history (`T15`: days 0–33 train → 11 future days 34–44; `T12`: days 0–15 train → 8 future days 16–23) and keep `BIT-test` strictly locked (`--val-only`).

### 1. Multi-Timescale Drift Geometry & Polar Decomposition

![Chronic drift curve shape vs. Brownian null and Polar decomposition](figures/drift_and_polar.png)

- **Curve shape rejects single-speed Brownian drift:** on T15 top-16 PCA subspace angles, drift jumps to **3.47 rad** at 1–15 days yet stays at **4.76 rad** at 1–2 years (well below the **5.70 rad** random-subspace ceiling). A Brownian walk (`M0`) matched to 1–15 d drift saturates at `5.70 rad` within ~100 days, whereas one matched to 1–2 yr drift starts at `1.56 rad`. Because bounded principal angles squash raw power-law slopes ($\beta$) even for Brownian walks, all multi-timescale claims rest on the full curve shape and pre-registered null envelopes ([`docs/DRIFT_NULLS.md`](docs/DRIFT_NULLS.md)).
- **Polar decomposition ($A_d = U_d P_d$):** factoring each session's learned affine recalibration into a pure orthogonal rotation $U_d$ (`det = +1` on 56/56 sessions) and symmetric stretch $P_d$ shows that the rotational component consistently outperforms symmetric stretch across both warm-start and cold-start regimes on T15 and T12.

### 2. Low-Shot Chronic Recalibration (T15 Future Days 34–44)

![Low-shot chronic recalibration on T15 Whisper-Base and Whisper-Small](figures/lowshot_recalibration.png)

- **Low-shot stability:** at `k = 5`–`10` daily calibration sentences (~1–2.5 min of speech), standard full fine-tuning severely overfits (`96.0%` Base / `86.5%` Small vs. `70.6%` / `66.0%` zero-shot), whereas physical-array rotations (`ortho4x128_seq`, ~1% of parameters, frozen decoder) drop WER immediately (`60.4%` Base / `55.6%` Small at `k = 5`; `35.9%` / `28.5%` at `k = 50`) and consistently outperform parameter-matched shuffled-array controls (`ortho4x128_shuffled`).
- **Zero-label recalibration (`k = 0`):** unsupervised carry-forward rotation lowers WER without any daily labels (`70.6% → 66.9%` Base; `66.0% → 62.0%` Small).
- **Cross-decoder generality:** the repository includes matched recalibration benchmarks on scratch 5-layer GRU-CTC (`train_ctc_recal.py`, `eval_ctc_recal.py`), scratch BIT ViT-CTC, and Lie-manifold / `LieTrack` longitudinal evaluations.

### 3. Physical Utah-Array Structure & Scope Guardrails
- **T15 (`512` ch = `256` electrodes × TX/SBP):** 4 contiguous 64-electrode arrays (`0..63`, `64..127`, `128..191`, `192..255` → `4×128`; within/across array correlation ratio `1.7–2.5` vs. shuffled `≤ 1.09`).
- **T12 (`256` ch = `128` electrodes × TX/SBP):** 2 area-6v arrays — superior (`32..95`) and inferior (`0..31 + 96..127`) → `2×128` (verified empirically against `tuningTasks_readme.txt`).
- **Upstream normalization disclosure:** both public caches are standardized upstream per recording block/day ([`docs/NORMALIZATION_CONFOUND_AUDIT.md`](docs/NORMALIZATION_CONFOUND_AUDIT.md)). Mean/variance shifts are therefore not claimed as raw drift; T12 specifically tests rotational/covariance recalibration after per-block standardization. All results are retrospective offline replays rather than closed-loop clinical trials.

---

## Repository Layout

```text
src/bit_experiments/   Drift statistics & nulls, Lie-manifold / Polar / block-orthogonal recalibration
scripts/               FETTUCCINE/BIT/GRU training, 16-arm recalibration factorial, Polar & LieTrack evals
configs/               Whisper model shape specifications
docs/                  Pre-registered drift nulls, normalization audit, and T12 replication notes
figures/               Drift geometry, Polar decomposition, and low-shot recalibration charts
results/paper2/        Pooled CSVs, paired comparisons, and Polar decomposition summaries
results/mechinterp/    Decoder-free raw drift checks, drift nulls, and workshop control JSONs
tests/                 Unit and regression tests (271 CPU cases)
```

---

## Quickstart

```bash
git clone --recurse-submodules https://github.com/molinzhao27/chronic-bci-drift.git
cd chronic-bci-drift
uv sync --extra dev --extra fettuccine    # or: pip install -e ".[dev,fettuccine]"
pytest -q                                 # CPU unit & provenance tests
```

All evaluation scripts require `--val-only` so `BIT-test` remains strictly locked:

```bash
# 1. Train historical FETTUCCINE-Whisper decoder on past sessions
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

---

## References

- **FETTUCCINE:** McCart et al., *FETTUCCINE: Fast and efficient brain-to-text decoding on mobile devices*, NeurIPS 2026 Spotlight ([arXiv:2611.18561](https://arxiv.org/abs/2611.18561)).
- **Whisper:** Radford et al., *Robust speech recognition via large-scale weak supervision*, ICML 2023.
- **BIT:** Zhang et al., *A cross-species neural foundation model for end-to-end speech decoding*, ICLR 2026 ([arXiv:2511.21740](https://arxiv.org/abs/2511.21740)).
- **Brain-to-Text '25 (T15):** Card et al., *An accurate and rapidly calibrating speech neuroprosthesis*, *NEJM* 391(7):609–618, 2024 ([doi:10.1056/NEJMoa2314132](https://doi.org/10.1056/NEJMoa2314132); Dryad [10.5061/dryad.dncjsxm85](https://doi.org/10.5061/dryad.dncjsxm85)).
- **Brain-to-Text '24 (T12):** Willett et al., *A high-performance speech neuroprosthesis*, *Nature* 620:1031–1036, 2023 ([doi:10.1038/s41586-023-06377-x](https://doi.org/10.1038/s41586-023-06377-x); Dryad [10.5061/dryad.x69p8czpq](https://doi.org/10.5061/dryad.x69p8czpq)).
- **Chronic Drift & Recalibration:** Gallego et al., *Long-term stability of cortical population dynamics underlying consistent behavior*, *Nature Neuroscience* 23:260–270, 2020; Degenhart et al., *Stabilization of a brain–computer interface via the alignment of low-dimensional spaces of neural activity*, *Nature Biomedical Engineering* 4:672–685, 2020; Farshchian et al., *Adversarial Domain Adaptation for Stable Brain–Machine Interfaces*, ICLR 2019; Fan et al., *CORP: Plug-and-Play Stability for Intracortical Brain–Computer Interfaces*, NeurIPS 2023; Cowan & Linderman, *B-CORP: Online Bayesian Recalibration of Brain–Computer Interfaces with Language Model Potentials*, NeurIPS 2026 ([OpenReview](https://openreview.net/forum?id=dg1ZRMGStk)).
- **Contemporary Speech BCI Decoders:** Boccato et al., *BrainWhisperer*, NeurIPS 2026 ([arXiv:2603.13321](https://arxiv.org/abs/2603.13321)); Feng et al., *BEST: Do Speech BCIs Need Larger Models?*, NeurIPS 2026 ([arXiv:2610.23175](https://arxiv.org/abs/2610.23175)); Zhang et al., *MAS-BIT*, 2026 ([arXiv:2611.29457](https://arxiv.org/abs/2611.29457)); Feghhi et al., *LightBeam*, 2026 ([arXiv:2603.14002](https://arxiv.org/abs/2603.14002)); Graves et al., *CTC*, ICML 2006.
