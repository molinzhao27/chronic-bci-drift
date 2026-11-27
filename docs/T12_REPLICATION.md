# T12 Replication: Phoneme-Free Block Diffusion vs. Autoregressive Decoding

Pre-registered replication of the paper's core Arm B comparison (`aero-1-audio` AR vs. block diffusion, plus a
`qwen2.5-1.5b-instruct` LLM control) on a second intracortical participant (**T12**, Brain-to-Text '24,
Willett et al. 2023; `willett_2023_text`), before expanding to non-invasive paradigms (MindLLM / NSD visual fMRI,
then Tang et al. language fMRI).

## 1. Why T12 first

- Directly resolves the main $N=1$ limitation of the T15 paper (`writeup/paper/sections/05_discussion.tex`).
- Different participant and cortical coverage: ventral 6v only (`0:128`, 128 electrodes × 2 features `tx1` +
  `spikePow` = 256 channels; BIT's `willett_2023_text` default, no area 55b or area 4).
- Nearly pure unseen-sentence evaluation: **8,800 train / 440 BIT-val / 440 BIT-test** (only **3.4%** of test
  sentences appear in training, vs. 11.4% on T15; `competitionHoldOut` is never read).
- Sequences are ~2.5–3× shorter than T15 (median 297 bins ≈ 60 patches vs. ~180–210 on T15; max 919 bins), so
  training and evaluation use far less GPU memory and wall time on Colab.

## 2. Leakage audit of `checkpoints/ssl_human/BEST_core`

Verified in `src/bit_experiments/ssl_data.py` (`load_b2t24`) and `configs/ssl_human.yaml`:
- SSL pretraining read `willett_2023_text/train` and **only the first half** (`bit_val_half`, seed 42) of
  `willett_2023_text/test` (= BIT-val).
- BIT-test (the second half of `test/`) and `competitionHoldOut` were **never read** during SSL pretraining.
- `BEST_core` strips all `embedder.read_in` weights (`bit_ssl.export_core`), so T12's 256-channel TX+SBP read-in
  starts fresh and only the 7-layer NDT transformer core transfers—identical to T15 Arm B.
- If `BEST_core` is not staged yet on Colab, `init=none` (random init) can still run as a separate matched control,
  but headline T12 Arm B runs should initialize from `checkpoints/ssl_human/BEST_core` for exact parity with T15.

## 3. Run matrix (fixed before running)

All runs share the T15 Arm B recipe: 150 epochs, batch size 8, LoRA r=8 / α=32 / dropout=0.2 on all 7 projections,
MLP projector (`inter_size=1024`), BIT's prompt, `stage2.fix_padding`, selection by free-generation greedy WER on
T12 BIT-val every 5 epochs, final scoring on locked T12 BIT-test (greedy + nucleus + `null_shuffled`, `null_noise`,
`null_prompt_only`).

| Priority | Run name pattern | LLM / Objective | Seeds | Purpose |
|---|---|---|---|---|
| 1 (headline) | `T12_B_ssl_aero-ar_s{42,43,44}` | Aero-1-Audio, AR | 42, 43, 44 | Primary AR baseline |
| 1 (headline) | `T12_B_ssl_aero-diff_s{42,43,44}` | Aero-1-Audio, block diffusion | 42, 43, 44 | Primary diffusion arm |
| 2 (control) | `T12_B_ssl_qwen25-ar_s42` vs `T12_B_ssl_qwen25-diff_s42` | Qwen2.5-1.5B-Instruct, AR vs. block diffusion | 42 | Confirms gain is not Aero-specific |

## 4. Go / No-Go gate (before moving to MindLLM / NSD)

1. **Sanity:** Every real model beats all three null controls on T12 BIT-test (paired bootstrap 95% CI).
2. **Primary claim:** Averaged over seeds 42–44, T12 Arm B block diffusion lowers BIT-test greedy WER vs. AR with
   paired-trial bootstrap 95% CI strictly below 0, and every diffusion seed beats every AR seed (or clear mean +
   stability advantage matching T15's direction).
3. **Secondary checks:** Lower derailment rate (WER ≥ 100%), higher BERTScore F1, and lower seed SD under diffusion.

## 5. Optimizations for Colab (L4 / A100 / H100)

- **Compact HDF5 cache (`data/processed/t12_b2t24_cache.h5`):** Built by `scripts/prepare_t12_cache.py` (~1.2–2.0 GB
  vs. 6.5 GB raw `.mat`), verified bit-for-bit against BIT's loader, loads in ~1–2 s instead of scanning 63 MATLAB
  files over Drive FUSE.
- **Exact runtime reductions (`--runtime optimized`):** Reused attention masks, exact single-allocation collation,
  deferred scalar logging, and (for AR) `--selective-ar-head` once GPU-validated.
- **Activation checkpointing (`--gradient-checkpointing`):** `use_reentrant=False` on both AR and Fast-dLLM v2
  (plain and packed `fast_step`); zero objective change, lets plain diffusion fit on 24 GB L4 / 40 GB A100.
- **Packed diffusion (`aero-1-audio-diffusion-fast-syncfree`):** Drop-in 3× speedup once the Colab `fast_step`
  validation gate passes; fall back to plain `aero-1-audio-diffusion` + `--gradient-checkpointing` otherwise.
- **Disconnect-proof Colab resume (`--save-last-every-eval --resume`):** Overwrites `LAST` + `resume_meta.json`
  every eval boundary on Drive so session preemption never loses more than 5 epochs.
