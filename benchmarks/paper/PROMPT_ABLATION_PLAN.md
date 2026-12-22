# Prompt ablation: plan fixed before the runs (19 December 2026)

Question: does the wording of the one shared prompt change the quality of many probes read from one pass? In
particular, does a describing prompt beat the current classifying one?

## Arms

Qwen/Qwen3-4B-Instruct-2507, fp16, batch 16, texts clipped to 256 tokens, pooling `last+mean`, chat template. Unless
stated, the user message is the question, a blank line, `Text:`, then the text, and the opener is `{"label": "`.
The exact strings are in `prompt_arms.py`.

| Arm | User message | Passes |
|---|---|---|
| `classify` (control) | Read the following text and classify it. | 1 |
| `describe` | Read the following text and describe its topic, tone, sentiment and intent. | 1 |
| `none` | the text alone | 1 |
| `oneword` | This text: "{text}" means in one word: (opener `"`) | 1 |
| `meta-avg` | mean of the pooled states of three prompts: Read the following text and identify its topic / sentiment / intent. | 3 |

`describe` differs from `classify` only in the verb phrase. The example wording in the brief also named "spam or
abusive"; that is left out because it names benchmark labels. `describe` still names topic and sentiment, which are
close to some labels, so a gain could come from naming them rather than from describing.

## Evaluation

The main text benchmark (11 labels) on the paper's five grouped folds; split digests must equal the stored ones. The
Fixed and Chosen probes are fitted by `cpu_v2.evaluate_split`, unchanged. Per arm: AUROC, PR-AUC, F1 and ECE (mean over
labels, mean and SD over folds), the paired difference from `classify` with the Nadeau-Bengio corrected 95% interval,
per-label differences, and extraction time per text.

## Decision rule

1. **Sanity check first.** `classify`, extracted again, must match the stored Fixed-probe AUROC: mean difference at most
   0.003 and no fold above 0.006 in absolute value. Otherwise stop and report.
2. **Primary comparison:** `describe` minus `classify`, Fixed probe, mean test AUROC over the 11 labels. "Helps" needs a
   mean of at least +0.005 and an interval above zero; "hurts" is the mirror image; anything else is "no clear
   difference", which is not evidence that the prompts are equal.
3. Secondary, reported with Holm-adjusted p-values: the other arms. Exploratory and unadjusted: the Chosen probe, other
   metrics and single labels.

## Order and cost

Stage 1: the four single-pass arms, about 1.2 T4-hours, stopped at 55 minutes of wall time on two GPUs. Stage 2, only
after the sanity check passes and the owner agrees to the extra time: the three meta prompts (about 0.9 T4-hours), then
GoEmotions and irony. Not in this round: letting the model generate a description, images, video, Hindi.

## Addendum (19 December 2026), written before any score of any arm was seen

Added after an outside review of this plan. The four running arms, `meta-avg`, the sanity check and the primary decision
rule above are unchanged. Everything here is secondary. The three passes run only if the owner agrees to the extra time
and the sanity check passes.

| Arm | User message (then the text, opener `{"label": "`) | Passes |
|---|---|---|
| `describe-generic` | Read the following text and describe it. | 1 |
| `classify-attr` | Read the following text and classify it by its topic, tone, sentiment and intent. | 1 |
| `meta-joint` | Read the following text and identify its topic, sentiment and intent. | 1 |

1. **Verb or attributes?** With `classify` and `describe` the first two arms form a 2 x 2 design. Fixed probe, mean AUROC
   over the 11 labels: the attribute effect is the mean of (`classify-attr` - `classify`) and (`describe` -
   `describe-generic`); the verb effect is the mean of (`describe-generic` - `classify`) and (`describe` -
   `classify-attr`). Both get the corrected interval, Holm-adjusted as a family of two.
2. **Is averaging worth three passes?** `meta-avg` against `meta-joint` (one pass) and against each of its three parts.
3. **Equal weight per source.** The comparisons are repeated with each of the five sources weighted equally, since eight of
   the 11 labels come from two sources.
4. **Practical equivalence.** A difference is called practically nil only if its 95% interval lies inside +/-0.005.
5. **Few labels.** The Fixed probe is refitted with 48, 192 and 768 training labels per head (val, calib and test unchanged,
   five draws per fold), for every arm. This varies training size only; it is not a total-label budget.

One wording per arm cannot support a claim about describing or classifying prompts in general.

### Deviation (22 December 2026), decided before any few-label score was seen

Item 5 uses the paper's own label-budget routine (`cpu_v2.cmd_budget`) instead of a training-size-only refit: every
label counts (a budget B is split about 60/20/20 into train/val/calib inside the draw), five draws per budget, budgets
48, 192 and 768, test fold 0 only (the fold of the paper's main label curve; all five folds would take about 14 CPU
hours). Re-running it on the re-extracted `classify` features reproduced the stored `budget_text_qwen3-4b-instruct-2507.json`
values exactly for `toxic`. Fixed probe, mean AUROC over the 11 labels, each arm minus classify per draw.
