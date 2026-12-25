# Small label budgets on two new datasets: plan fixed before the runs (25 December 2026)

Question: does the main benchmark's small-budget result (the Fixed probe ahead of the Chosen probe and of sentence
embeddings at 48 labelled records per head, with poorly calibrated probabilities) hold on text that this study has not
used before? The main result was known when this was written; no score on the new datasets was. Labels, prevalences and
the validity of the draws were computed first, because they need no model.

## Data

- **TREC** question types (`CogComp/trec`, coarse labels, train + test) and **TweetEval emotion**
  (`cardiffnlp/tweet_eval`, train + validation + test): seeded subsamples of 4,000 records each (seed 0).
- One binary head per class with prevalence >= 2% (the paper's rule): five TREC and four emotion labels.
- Near-duplicates (MinHash, Jaccard >= 0.8 over 3-shingles) stay in one split; five grouped folds as elsewhere.

## Runs

Qwen3-4B-Instruct-2507, 256 tokens; bge-large-en-v1.5; calibrated zero-shot with one question per label (in
`e3_data.py`). `cpu_v2.py budget`, unchanged apart from a `--budgets` option: budgets 48 and 192, five draws per label
and fold, the same split into train, val and calib, the same validity rule. No fine-tuning, no other backbone, no
prompt or recipe search.

## Analysis

The paper's rule keeps labels with a valid draw at every budget in every fold. That leaves eight: all but `optimism`
(prevalence 9%). Scores are averaged over draws, then labels (each label with equal weight), then folds.

1. **Primary:** Fixed minus Chosen, mean test AUROC at 48. *Replicates* if the mean is at least +0.01, positive in all
   five folds, and positive on each dataset separately. *Does not replicate* if the mean is zero or negative. Anything
   else is *mixed*.
2. **Secondary, same rule:** Fixed minus bge-large at 48.
3. **Described only:** Fixed minus zero-shot at 48; all three differences at 192; ECE and Brier score at both budgets.
   The calibration finding holds if the Fixed probe's ECE at 48 is above 0.10.
4. Report valid draws out of all attempted, `optimism` included.

No intervals: draws in different folds overlap, as in the main budget experiment. The result goes into the paper
whichever way it falls. If the run fails for a technical reason it is repeated unchanged, and that is reported.
