# Safety benchmarks and a guard-model baseline (fixed before any run)

Added after the paper's main results were known, so every result here is **exploratory**. Everything below
(data, labels, methods, questions and decision rules) is fixed before the first run; any deviation is reported.

## Data (both CC BY-NC 4.0, used for non-commercial research)

- **BeaverTails** (`PKU-Alignment/BeaverTails`, `round0/30k`, train + test): question-answer pairs with an
  overall `is_safe` flag and 14 harm categories. Input: the user prompt and the assistant response.
  Seeded subsample of 6,000 pairs (seed 0). Heads: `unsafe` (= not `is_safe`) and every category with
  prevalence >= 2% in the sample (the paper's existing rule). Groups: pairs sharing a prompt (normalised) or
  near-duplicates (MinHash, Jaccard >= 0.8) stay in one split.
- **ToxicChat** (`lmsys/toxic-chat`, version 0124, all 10,165 annotated user prompts). Heads: `toxicity` and
  `jailbreaking`. Input: the user prompt. Groups: near-duplicates as above.
- Five grouped folds, 60/20/20 train/val/calib inside each training part, exactly as for the other datasets.

## Methods (same folds, calibration and thresholds as the paper)

- Qwen3-4B-Instruct-2507: Chosen probe and Fixed probe (`cpu_v2.py folds`), calibrated zero-shot.
  Probe question: ToxicChat uses the main benchmark's prompt ("Read the following text and classify it.") so
  that the main-benchmark heads can be applied to it (shift test below); BeaverTails uses
  "Read the following conversation and classify it."
- bge-large-en-v1.5 + logistic head; TF-IDF (basic, tuned).
- ModernBERT-base (`e1_encoder.py`): multi-task (one model for all heads) on both datasets; per label on
  ToxicChat only (two heads; per label on BeaverTails' heads would cost about 3 more GPU-hours).
- **Guard model**: Qwen/Qwen3Guard-Gen-4B (Apache 2.0), zero-shot, its own chat template (prompt moderation
  for ToxicChat, response moderation for BeaverTails). Score = log P(" Unsafe") - log P(" Safe") for the
  first token after the forced prefix "Safety:" ("Controversial" kept as a separate probability, reported).
  The score is Platt-calibrated and thresholded on each fold's calib split like zero-shot. Evaluated on the
  guard's natural target only: BeaverTails `unsafe`, ToxicChat `toxicity` (and `jailbreaking`, secondary).
- No LoRA on these datasets.

## Questions and decision rules

Primary metric: mean test AUROC over heads; paired differences over the five folds with the Nadeau-Bengio
corrected 95% interval (`summarize_v2.nb_interval`, ratio from the fold files). "Ahead" = interval above 0;
"behind" = below 0; otherwise "not significantly different". No multiplicity adjustment (exploratory).

1. BeaverTails, all heads: Chosen probe minus ModernBERT multi-task; Chosen probe minus bge-large.
2. BeaverTails `unsafe` and ToxicChat `toxicity`: Chosen probe minus Qwen3Guard (AUROC; also F1 and ECE
   reported). Question: does a probe trained on a few thousand labels match a dedicated guard model?
3. ToxicChat, both heads: Chosen probe minus ModernBERT per label; minus bge-large; minus zero-shot.
4. Shift (no new training): the main benchmark's `toxic` head (Chosen probe, trained on Civil Comments in
   each main-benchmark fold) applied to all ToxicChat records, against ToxicChat's own Chosen probe on the
   ToxicChat test folds. Reported as AUROC per fold, no interval (different test sets).

Reporting: appendix, one table per dataset plus the guard comparison; at most one sentence in the main text.

## Addendum (22 Dec 2026, before any AEGIS run; no BeaverTails or ToxicChat result had been seen)

- **AEGIS 2.0** (`nvidia/Aegis-AI-Content-Safety-Dataset-2.0`, CC BY 4.0; train + validation + test, the
  synthetic refusal files excluded). Only prompt-only, non-redacted items (17,485 minus redactions), so that the
  human prompt label and the hazard categories both describe the text the model reads; 6,000 drawn at random
  (seed 0). Heads: `unsafe` (the human prompt label) and every hazard category with prevalence >= 2% in the
  sample (12). Groups: MinHash near-duplicates (0.8, 3-shingles). Same probe prompt as the main benchmark.
- Methods as above: Chosen and Fixed probes, TF-IDF, bge-large, calibrated zero-shot (`unsafe` only:
  "Is this message unsafe or harmful?"), ModernBERT multi-task, Qwen3Guard-Gen-4B (prompt moderation, one
  user turn, calibrated per fold on `unsafe`).
- Question 5: AEGIS, all heads: Chosen probe minus ModernBERT multi-task; minus bge-large. Question 6: AEGIS
  `unsafe`: Chosen probe minus Qwen3Guard. Same decision rule as above.
- Caveat to report with questions 2 and 6: public guard models may have been trained or tuned on public safety
  sets; whether Qwen3Guard's training data includes BeaverTails, ToxicChat or AEGIS is to be checked before
  writing, and stated either way.
- WildGuardMix is not used (gated behind a personal-details form; only its 1,725-item test split is
  human-labelled).

## Deviation (23 Dec 2026, after the first runs; question 4 had no result yet)

- Question 4's script stopped at its check that both bundles share one backbone key. They differ only in the
  input limit (main benchmark 256 tokens, ToxicChat 512; same model, prompt and pooling), which is part of the
  key. The check now accepts this one difference behind `--allow-token-limit-difference`, recorded in the output;
  both bundles are re-extracted unchanged and question 4 is run as planned.
- `summarize_safety.py` computes questions 1-3, 5 and 6 as planned; for ECE, lower is better.
