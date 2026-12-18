# LoRA follow-up: plan fixed before the runs (18 December 2026)

The main-benchmark LoRA run (`e4_lora.py`, commit 57cb2a0) was added after the probe results were known, so it
is exploratory. The runs below are fixed here before any of them starts. Nothing in the recipe is tuned.

## Recipe (all runs)

`e4_lora.py` defaults: Qwen3-4B-Instruct-2507, LoRA rank 8, alpha 16, dropout 0.05 on q/k/v/o/gate/up/down of
every layer, one linear output per label on the last-token state after the answer opener, the probe's prompt and
token limit, two epochs, batch 8, learning rates 1e-4 (adapters) and 1e-3 (head), four val checks per epoch with
the best mean val AUROC kept, Platt scaling and the F1 threshold fitted on calib, test scored once. Seed 0 unless
stated.

## Runs and the question each answers

1. **New datasets (GoEmotions, irony), five folds.** Question: is LoRA's mean test AUROC above the Chosen probe's?
   Reported as the paired difference with the Nadeau-Bengio corrected 95% interval, per dataset, unadjusted.
   The main-benchmark advantage counts as replicated on a dataset only if that interval excludes zero there.
   ECtHR is not run (2,048-token inputs do not fit the T4 budget).
2. **Small label budgets (48 and 192), main benchmark, nine labels, five folds.** One LoRA model per label on
   exactly the first valid draw of each label, budget and fold used for the per-label ModernBERT comparison
   (rebuilt from its seed). Question: is the Fixed probe still ahead of LoRA at 48 labels? Reported as the mean
   over labels and folds and the number of folds in which the Fixed probe leads; no intervals (as for the encoder).
3. **Serving time.** Adapters merged into the weights, timed exactly as the other backbones (three samples of 512
   main-benchmark texts, batch 16, fp16, one T4). Replaces the estimate in the quality-cost table.
4. **Second seed, main benchmark, five folds.** Seed 1, otherwise identical. Question: does the advantage over the
   Chosen probe keep its sign in every fold? Reported alongside seed 0, not pooled into the headline number.
5. **New labels on adapted states (main benchmark, exploratory).** For each of the five sources, train LoRA on the
   other four sources' labels, then fit the probe recipe (Fixed: last layer, last+mean, C on val, Platt on calib)
   on the adapted model's states for the held-out source's labels, against the Fixed probe on the frozen model.
   Question: does adapting to other labels help or hurt a probe for a new label?
