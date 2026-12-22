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
