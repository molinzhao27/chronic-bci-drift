# What moves trial intensity in T12/T15, and how the continuous evaluator should normalize

4 December 2026. Read-only: no repo file was edited. Analyses used the train split (historical days) and BIT-val only. No decoder was run, so every result is at signal level.

Scope, stated exactly:

- T12 `test/*.mat` trials were filtered with the audit's `RandomState(42)` half, and only the BIT-val half was analysed.
- The T15 cache `test` group was not read.
- The `f4c4b15b8510` label cache was opened once during orientation and the array shapes of every key were listed, including its `test/*` keys. No values from it were viewed or used.

## Answer in brief

1. **Intensity is not random.** Three things move it, and they differ by participant.
   - **Slow drift** dominates T12: activity falls over a block (within-block r with trial index = −0.43; drift alone explains 29% of within-block variance of trial-mean TX).
   - **Speech fraction** dominates T15. Speech frames run hotter than silence, and each cued trial carries about 5.8 s of non-speech at its edges that barely scales with sentence length. The alignment-based speech fraction alone explains 23% of within-block variance of trial-mean TX; recorded duration plus word and phoneme counts explain 26% (40% on 55b).
   - **The sentence itself** predicts less. From the text alone (word count, phoneme count, phoneme classes, word length; no timing) the figure is 10% on both participants, and 22% on T15's 55b. It replicates on BIT-val (T15 7%, 55b 15%; T12 12%).
   - **Content inside speech frames** is real but smaller: sentence identity explains about 18% of the residual speech-frame intensity on T15 repeats (null 95th percentile 13%), word length raises 55b rate (r = +0.32), and activity decays across word positions, as Wairagkar et al. 2025 reported.
2. **The released scalers leak, but by very little.** The T15 window is this trial plus the previous nine (1,162,016 of 1,162,022 channel-trials match). The trial's own contribution shifts each channel by 0.009 z (TX) to 0.013 z (SBP) RMS. Of that shift, 7–9% is predictable from the trial's text alone and 31–34% once its recorded duration is added. The size agrees with the audit's 0.0113 z and its −0.32 pp WER change.
3. **The large risk is in continuous streams.** If a short-memory all-frame scaler settles on rest during a long silence, T15 v6v spike-band power in word frames goes from +0.22 z (as trained) to +1.05 z, and the scale shrinks to 0.78 of its trained value.
4. **Recommendation:** update statistics only when the system finalizes a turn, from the last 10 completed turns, frozen during the turn and during idle or listening, with a fixed mix of four frame states. Spec in the last section.

## Part 1. Literature

Verification status is marked on each item: **[read]** = I read the passage in the primary text this session; **[summary]** = from an abstract or a search/fetch summary; **[not opened]** = could not open, so unverified.

### What drives intensity

- **Population-wide increase at speech, largely condition-independent.** Stavisky et al. 2019 (eLife) found a large condition-invariant signal at speech initiation in dorsal motor cortex **[summary]**. Locally, T15 attempted speech raises every array above true rest, with the same sign on nearly all channels (below).
- **Activity decays over a sentence and tracks planned content.** Wairagkar et al. 2025 (Nature) **[read]**: "neural activity increased before and during the utterance of each word in a cued sentence, but ... the aggregate neural activity decreased over the course of the sentence"; output-null activity was greater "when there were more upcoming words planned and when the upcoming word needed to be modulated".
- **Prosody and emphasis.** Same paper **[read]**: "increased neural activity recorded on all four arrays towards the end of the questions" and "around the emphasized word ... on all four arrays ..., starting approximately 350 ms before the onset of the word". Speaking speed was instructed (0.97 vs 1.46 s per word).
- **Loudness and speech mode.** Srinivasan et al. 2026 (Nat Commun) **[summary; SI captions read]**: vPCG firing rates change strongly across mimed, whispered, normal and loud speech; loudness and phonemic content sit in distinct subspaces; all arrays have loudness-tuned electrodes.
- **Behaviour type.** Kunz et al. 2025 (Cell) **[read]**: inner speech is "a more weakly modulated version of attempted speech"; listening and reading are "scaled-down versions".
- **Area.** Willett et al. 2023 (Nature) **[read]**: ventral 6v carries more phoneme/word tuning, dorsal 6v more orofacial; area 44 little. Card et al. 2024 (NEJM) **[summary]**: ventral 6v and 55b contribute most.
- **Slow drift.** Willett 2023 SI §6.2 **[read]**: "Drifts in the baseline firing rates that accrue over time has been an important problem for intracortical BCIs". Kunz 2025 **[read]** uses "block-wise mean subtraction to remove firing rate drift across time". Wairagkar 2025 **[read]** recomputes thresholds and LRR weights after each block. Background not re-read this session: Perge et al. 2013 (intra-day instability), Jarosiewicz et al. 2015 (bias correction during pauses), Downey et al. 2018.

### How closed-loop systems normalize online

| System | Rule | Status |
|---|---|---|
| Willett 2023, T12, offline | z-score with block-specific mean and SD (whole block, so not causal) | [read] SI §5.1 |
| Willett 2023, T12, online | Per sentence *i* in a block. First ten: `u_i = ((11−i)/10)·u_prev + ((i−1)/10)·u_curr`, where `u_prev` is the prior block's estimate and `u_curr` the mean of sentences collected so far. After ten: mean over the most recent `min(20, N)` sentences. SD the same way. Updated at sentence boundaries. | [read] SI §5.2 |
| Willett 2023 training noise | white noise plus a per-feature constant offset per minibatch (table lists SD 1.0 and 0.2; check the table layout) | [read] SI §6.2 |
| Card 2024, T15, release | Dryad README: "z-scored based on the preceding 20 trials". The data show this trial + previous 9. | README [read]; data checked here |
| Card 2024, T15, online and Conversation Mode | Speech detected from neural activity alone; sentence ends after 6 s of speech inactivity or an eye-tracker button. The normalization equation is in Supplement S1.4. | main text [summary]; **S1.4 [not opened]** |
| Wairagkar 2025, T15, continuous voice | 10 ms bins, log-transform, "normalized using rolling means and s.d. from the past 10 s for that feature", then 1.5 s causal smoothing | [read] |
| Kunz 2025 | "rolling z-scoring" in closed loop, with warm-up blocks so it can settle | [read] |
| Metzger 2023 (ECoG) | "30-s sliding-window z score in real time"; freeform mode uses a 3-state detector (silence, preparation, attempted speech) | z-score [summary]; detector [read] SI |
| Littlejohn 2025, Moses 2021 | normalization details | **[not opened]** |

Three points follow.

- The "20 trials" in the brief and the README is not what the T15 release contains.
- The only published online equation I could read is Willett's, and it is sentence-gated: silence between sentences never enters it. That it is past-only is my inference: the weight on `u_curr` is zero at *i* = 1, but the text does not say whether the sentence being decoded is excluded later.
- Wairagkar's 10 s all-frame window is the opposite design. It worked inside trials with a regular 1.5–4 s delay and a decoder trained on it.

## Part 2. Measurements

### Data and limits

- **T12:** raw `tx1` and `spikePow`, area 6v (the cache's 256 features). 5,651 train trials, 173 blocks, 16 days; 296 BIT-val trials as replication.
- **T15:** released features are already z-scored. Integer TX counts were recovered from the z-score lattice on 97% of channel-trials. SBP is available only relative to the trial or the previous-9 pool. 6,717 train trials, 160 blocks, days ≤ 33; 535 BIT-val trials.
- **Speech frames** come from the past-only GRU alignments (`t15_past33`, `t12_past15`). They are forced with the reference sentence and derived from neural data, so alignment-based speech fraction is partly circular.
- **Two text-side predictor sets** are reported, because they answer different questions. "Pure text" uses word count, phoneme count, phoneme-class fractions and mean word length. "Text + recorded duration" adds the trial's duration and the words/s and phonemes/s it implies; duration is behaviour, known only when the trial ends.
- **True rest and listening:** Kunz T15 continuous blocks (2024.04.07 isolated, 2024.06.14 interleaved), 10 ms raw. Single words only. No recording locally has more than about 5 s of continuous idle.
- R² values are grouped cross-validated (leave days out) on block-demeaned data. The null is a within-block shuffle of the predictors.

### What explains trial-mean intensity within a block

| | T12 TX | T12 SBP | T15 TX (all arrays) | T15 TX 55b | T15 TX v6v |
|---|---|---|---|---|---|
| Share of total variance: day / block / within-block | 54 / 28 / 18% | 87 / 5 / 8% | 68 / 18 / 14% | 59 / 24 / 16% | 35 / 37 / 28% |
| Full model R² | 0.41 | 0.34 | 0.35 | 0.44 | 0.37 |
| Drift (trial index) alone | 0.29 | 0.22 | 0.08 | 0.01 | 0.05 |
| Speech fraction (alignment) alone | 0.05 | 0.05 | 0.23 | 0.35 | 0.24 |
| Recorded duration, words, phonemes alone | 0.02 | 0.02 | 0.26 | 0.34 | 0.29 |
| Phoneme classes + word length alone | 0.10 | 0.09 | 0.02 | 0.08 | 0.01 |
| Text + recorded duration (no drift, no alignment) | 0.11 | 0.11 | 0.26 | 0.40 | 0.30 |
| Same, BIT-val | 0.15 | 0.16 | 0.27 | 0.37 | 0.33 |
| **Pure text** | 0.10 | 0.10 | 0.10 | 0.22 | 0.06 |
| Same, BIT-val | 0.12 | 0.13 | 0.07 | 0.15 | 0.06 |
| Shuffle null, 95th percentile | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

- **T15 area 4 and d6v** carry little of this: text + recorded duration 0.08 and 0.01; pure text 0.02 and 0.00.
- **T15, pure text vs duration.** Most of the T15 effect comes from how long the participant took, which the text predicts only in part. The part the text does predict sits mainly on 55b.
- **T12 drift:** r(trial index) = −0.43 for TX and −0.36 for SBP; lag-1 autocorrelation 0.28. Speech frames exceed non-word frames by only 6% (TX) and 4% (SBP), so speech fraction matters little. Content: more labials and nasals go with higher activity (r = +0.26, +0.19).
- **T12 caveat:** non-word frames inside the go period are not rest. Their intensity also follows the text (R² 0.15) and rises with word count (r = +0.29), so the T12 content effect cannot be assigned to speech frames alone.
- **T15 trial shape:** 17.3 s. Before the first word 3.6 s (SD 2.4), after the last word 2.2 s (SD 2.1), first to last word 11.5 s (SD 4.7). The edge time correlates only +0.11 with word count. Frame shares before / word / gap / after: 21 / 37 / 29 / 13%.
- **T15 drift** is weaker: r = −0.22 in train blocks, about 0 in the shorter val blocks. In the Kunz continuous blocks, mean TX fell from the first to the last quarter in 9 of 12 blocks, typically 5–8%.

### T15 levels by state and array (TX, Hz)

| | before first word | word | gap between words | after last word | Kunz true rest → attempted word |
|---|---|---|---|---|---|
| v6v | 21.6 | 27.4 | 24.2 | 16.8 | 15.4 → 27.0 (+75%) |
| 55b | 26.8 | 30.9 | 29.9 | 21.4 | 15.6 → 21.2 (+36%) |
| area 4 | 27.2 | 28.4 | 28.1 | 24.0 | 20.9 → 26.8 (+28%) |
| d6v | 26.2 | 26.3 | 26.2 | 25.8 | 11.7 → 13.6 (+16%) |

- **"Silence" is not one state.** The stretch before the first word is elevated (cue reading and preparation); the stretch after the last word is close to true rest.
- **Per-channel effect size at 20 ms, attempted vs rest:** SBP v6v 0.75, 55b 0.65, area 4 0.47, d6v 0.28; TX 0.29, 0.15, 0.14, 0.05. The sentence trials give the same values (word vs after-last-word: SBP v6v 0.73, 55b 0.69).
- **Passive listening is indistinguishable from rest in these single-word blocks.**
  - Isolated listening file, delay period (where the audio plays, per `kunz_compat.md`): effect size vs do-nothing −0.10 to +0.08 (SBP) and −0.02 to +0.05 (TX) across arrays.
  - Interleaved file (its readme does not say which period holds the audio, so both are given): delay −0.08 to −0.02, go −0.10 to −0.03 (SBP).
  - Positive control in the same interleaved blocks, attempted speech over the 3 s go period: SBP v6v +0.45, 55b +0.35, area 4 +0.27, d6v +0.04.
  - Imagined listening is within −0.03 to +0.13.

### Content coupling in speech frames (T15)

- Speech-frame TX from pure text: R² 0.10 (val 0.06); on 55b 0.22 (val 0.16); v6v 0.04 (val 0.03). On 55b this is mostly word length (r = +0.32).
- **Word position** (8-word sentences, n = 771, within-trial z): SBP 0.045, 0.119, 0.103, 0.108, 0.089, 0.097, 0.076, 0.062. From word 2 to word 8 it falls by about half. The low first word may be an alignment-onset effect.
- **Repeated sentences** (362 sentences, 739 trials): identity explains 18% of residual speech-frame TX after block and drift (null mean 0%, 95th percentile 13%).

### Normalization confound

Own-trial effect of each scaler on real block streams (T15: 5,042 trials, TX only; T12: 3,437 trials, TX + SBP). "Shift" is the per-channel RMS change in the applied mean caused by the trial's own frames, in z. The R² columns give how much of that shift the trial's own predictors explain.

| Scaler | T15 shift | T15 R², text + duration | T15 R², pure text | T12 shift | T12 R², pure text |
|---|---|---|---|---|---|
| Released T15 (this trial + previous 9) | 0.009 (SBP 0.013) | 0.31–0.35 | 0.09 (SBP 0.07) | 0.012 (analog) | 0.15 |
| Released T12 (whole block) | 0.002 (analog) | 0.37 | 0.06 | 0.003 | 0.14 |
| Audit running scaler (past 10 + own prefix) | 0.005 | 0.35 | 0.06 | 0.007 | 0.15 |
| All-frame EMA, τ = 300 s | 0.003 | 0.41 | 0.05 | 0.002 | 0.15 |
| All-frame EMA, τ = 60 s | 0.014 | 0.35 | 0.07 | 0.007 | 0.15 |
| All-frame EMA, τ = 10 s | 0.067 | 0.19 | 0.07 | 0.040 | 0.16 |
| All-frame 10 s window (Wairagkar-style) | 0.106 | 0.09 | 0.06 | 0.059 | 0.07 |
| Past 10 or 20 trials, updated at trial end | 0 | 0 | 0 | 0 | 0 |
| State-balanced, past 10 trials | 0 | 0 | 0 | 0 | 0 |

- The zeros in the last two rows hold by construction: those scalers never see the current trial. They are not a measured result.
- On T15 the released shift correlates +0.50 with the trial's own speech fraction.
- The trial-to-trial SD of population z is the same under every scaler (T15 speech frames 0.022–0.026). In cued blocks the scaler choice changes first-order statistics very little, which matches the audit's WER changes (T15 −0.32 pp [−0.58, −0.06]; T12 +0.16 pp [−0.68, +1.03]).

**Pool composition** is a second, smaller effect: what the previous trials contained moves the scaler for this one. T15 TX, 5,130 trials, within-block correlation between this trial's word-frame population z and the word-frame share of the previous 10 trials:

| Past-10 scaler | Correlation with pool word share | With pool edge share |
|---|---|---|
| All frames pooled | −0.18 | +0.16 |
| Two classes (word, other), fixed mix | −0.11 | +0.09 |
| Four classes (before, word, gap, after), fixed mix | −0.03 | 0.00 |

- The two-class split leaves most of the effect because "other" mixes three levels (v6v 21.6, 24.2 and 16.8 Hz). Four classes remove it.
- On T12 only the two-class version could be run (−0.10 → −0.07).
- Labels here are the reference-forced alignments, standing in for a causal detector.

**Staleness of a frozen scaler.** Per-channel RMS difference between a scaler built from the 10 trials that ended *L* trials ago and the current past-10 scaler:

| Lag | T15 TX | T12 TX + SBP |
|---|---|---|
| 10 trials (T15 about 2.9 min of trial time; T12 about 1.2 min) | 0.055 z | 0.070 z |
| 20 trials | 0.071 z | 0.096 z |
| 30 trials (T15 about 8.7 min) | 0.085 z | n/a (blocks too short) |

- The lag-10 value includes the sampling difference between two disjoint 10-trial pools; the growth with lag is the drift part.
- A scaler a few minutes old is off by several times the released scaler's own-trial leak (0.009 z), and by about a tenth of the rest-settling shift below.
- Over longer spans freezing is costly: the audit's never-updated scaler cost +14.1 pp WER on the first 48 T12 trials.

**Continuous-stream arithmetic** (T15, 6,285 trials, per channel within trial, so valid for TX and SBP). Mean z of each frame type under three scaler states:

| Frame type, feature | Trained mix | Scaler settled on rest | Scaler settled on dense speech |
|---|---|---|---|
| Word frames, SBP v6v | +0.22 | **+1.05** | +0.08 |
| Word frames, SBP 55b | +0.16 | +0.88 | +0.02 |
| Word frames, TX v6v | +0.08 | +0.41 | +0.03 |
| Pre-speech frames, SBP v6v | −0.11 | +0.56 | n/a |
| Rest frames, SBP v6v | −0.42 | 0 | −0.55 |

- Rest SD is 0.78 (SBP v6v) to 0.96 (d6v) of the trained SD, so the scale shrinks as well.
- After 60 s of silence an all-frame EMA keeps exp(−60/τ) of the trained mix: 0.2% at τ = 10 s, 37% at 60 s, 82% at 300 s. After 5 minutes even τ = 300 s keeps 37%.
- A slow EMA delays the failure. A turn-gated scaler does not have it.

## Specification for the continuous evaluator

Treat the three drivers differently. Speech-fraction arithmetic is a scaler artifact: remove it. Slow drift is a nuisance: track it with past data. Content- and prosody-coupled intensity is signal: leave it in, and make sure the scaler cannot carry it across frames.

**Rule (per channel *c*).**

1. **Memory.** Keep sufficient statistics (count, sum, sum of squares) for the last K = 10 turns the system has finalized, in four classes:
   - `P`: frames from turn start to the first detected speech, at most `cap_pre` per turn;
   - `S`: speech-active frames;
   - `G`: gaps between detected speech;
   - `E`: frames after the last detected speech until the turn is finalized, at most `cap_post` per turn.

   Class labels come from the system's own causal detector, as emitted before finalization. Never use reference alignments. Frames beyond a cap are not admitted, so a 6 s endpoint timeout cannot load the pool with rest.
2. **Statistics.** With weights `w_k` fixed in advance to the training shares (T15: 0.21 / 0.37 / 0.29 / 0.13, with `cap_pre` 3.6 s and `cap_post` 2.2 s; refit once on training windows with the system's detector):
   - `μ* = Σ_k w_k·μ_k`
   - `σ*² = Σ_k w_k·[v_k + (μ_k − μ*)²]`
   - `z_t = clip((x_t − μ*) / max(σ*, σ_floor), ±10)`

   A class with under 5 s of frames in the pool keeps its previous statistics. T12 locally supports two classes (word 0.53, other 0.47); its before/after split is untested.
3. **Updates** happen only when a turn is finalized. The statistics are frozen during the current turn, during idle and during listening. No frame outside a system-delimited turn enters, so spliced silence and listening segments cannot move them.
4. **Cost of freezing.** A frozen scaler goes stale: about 0.06–0.09 z per channel over 3–9 minutes on T15, and +14.1 pp WER in the audit when never updated. Rule 3 is safe for gaps of a few minutes. For longer gaps use the drift term below or re-run the cold start.
5. **Cold start.** With *i* < 10 finalized turns in the session, blend as Willett 2023 did: `((10−i)/10)·previous + (i/10)·current`, where `previous` is the last pool of the preceding block or session.
6. **Cued replay** (turn boundaries are the cue boundaries, as in training): the class split is unnecessary. Use the plain past-10-turn all-frame pool. This is the past-only version of what the T15 release did.
7. **Do not use:** per-trial or within-trial z-scoring; the current-inclusive window; all-frame EMA or sliding windows with memory under about 5 minutes; a second z-score on released features.

**Drift term for long gaps (untested; needs recorded idle data).** Track a rest baseline `b_c` (EMA over detector-idle frames, τ = 120 s of rest time, excluding 2 s after each endpoint) and add `b_c(now) − b_c(at last finalized turn)` to `μ*`. This follows drift through silence without letting rest change the speech-to-rest offset or the scale.

**Acceptance tests before any conversational number is reported.**

1. Perturbing raw frames after time *t* leaves every z up to *t* bit-identical, including within the current turn.
2. The applied mean and log-scale regressed on the current turn's text features (within block, grouped CV) give R² ≤ 0.01.
3. Inserting 60 s and 300 s of idle or listening before a turn:
   - drift term off: that turn's z is bit-identical;
   - drift term on: `σ*` and every class offset `μ_k − μ*` are bit-identical, and the only change is the common per-channel shift `b_c(now) − b_c(last turn)`.
4. Five turns back to back versus spaced: population-mean z on rest and speech frames moves by ≤ 0.05.
5. Shifting the wake time by ±1 s moves population-mean z by ≤ 0.02.
6. Padding the endpoint by 2 s versus 6 s moves the next turn's population-mean z by ≤ 0.02.
7. Paired replay against released features on the T15 and T12 BIT-val trials, session bootstrap; then retrain or fine-tune with the same scaler applied chronologically to training trials.

## What is not established

- No decoder ran with the proposed scaler, so its WER effect is unknown. The audit's replay covers only the past-only running variant.
- The class-split scalers were simulated with reference-forced alignment labels standing in for a causal detector, on T15 TX only for four classes. The effect they remove is small in cued blocks; the caps and the drift term were not simulated.
- Staleness was measured within cued blocks up to about 9 minutes, in trial time. Its WER cost at those lags is unknown.
- T15 SBP has no absolute scale in sentence trials; slow drift on T15 is measured on TX only.
- Long idle, real conversation and sentence-level listening were not recorded locally. The silence and dense-speech columns are arithmetic on measured moments.
- One participant per dataset. Card 2024 S1.4, Littlejohn 2025 and Moses 2021 normalization text were not opened.

## Files

Scripts and outputs are in `/private/tmp/claude-501/-Users-molin-Documents-BIT-Experiments/847fa323-0c70-4b4a-b946-4659d5081e21/scratchpad/an/` (temporary; copy what should be kept): `t12_extract.py`, `t12_decomp.py`, `t15_extract.py`, `t15_decomp.py`, `kunz_levels.py`, `scenario.py`, `norm_sim.py`, `t15_release_leak.py`, `fixes.py`, `fixes2.py`, with JSON outputs beside them. Paper text is in the sibling `lit/` folder.
