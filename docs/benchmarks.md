# probehead benchmarks

The short version is in the [README](../README.md). Tables between HTML comment markers are generated from
`benchmarks/results` by `benchmarks/make_tables.py`; do not edit them by hand.

## Highlights

<!-- HIGHLIGHTS -->
- **11 classifiers from one forward pass.** On text (`Qwen3-4B-Instruct-2507`), mean test AUROC 0.945 ± 0.006 over 5 disjoint test folds, vs 0.903 for tuned TF-IDF and 0.884 for asking the same model zero-shot. A fine-tuned ModernBERT-base (0.950) and `bge-large` embeddings with the same heads (0.936) show no significant difference from probehead. One ModernBERT-base fine-tuned on all five datasets at once scored highest (0.955): +0.010 [-0.001, +0.020] against probehead and +0.010 [+0.008, +0.013] against probehead at fixed full depth. Most of that lead comes from one rare label (without `obscene`: +0.001 [-0.007, +0.009] against probehead), and it is gone when each dataset counts equally (-0.002 [-0.009, +0.006]).
- **Largest gains over tuned TF-IDF:** `positive` 0.962 vs 0.725, `toxic` 0.886 vs 0.809, `insult` 0.862 vs 0.818 (mean test AUROC over the folds).
- **Calibrated probabilities:** on text, predicted probabilities differ from the observed frequencies by 0.031 on average (mean ECE). Calibration reflects the prevalence of the calibration sample, so use deployment-representative calibration data.
- **Images and video too** (`Qwen3-VL-2B-Instruct`, 5 folds): CIFAR-10 97.4% ± 0.4 top-1; UCF101 subset (10 actions) 94.8% ± 3.3 with the layer chosen on 42 to 55 validation clips, 98.8% ± 1.2 with the layer fixed at full depth.
<!-- /HIGHLIGHTS -->

![Text results, mean test AUROC over five folds: probehead 0.945, fine-tuned ModernBERT 0.950 (multi-task) and 0.948 (per label), bge-large embeddings 0.936, tuned TF-IDF 0.903, zero-shot 0.884](https://raw.githubusercontent.com/viveksinghUB/probehead/paper-run3/docs/figures/text_results.png)

Numbers are from the benchmarks below: public datasets, one NVIDIA T4. The test split is scored once per prespecified arm; the
fixed full-depth video comparison was chosen after seeing test results.

## Is probehead a good fit?

Numbers below are mean test AUROC over five folds with disjoint test sets, from
[`benchmarks/results/paper/paper_v2_numbers.json`](https://github.com/viveksinghUB/probehead/blob/paper-run3/benchmarks/results/paper/paper_v2_numbers.json).

**Good fit**
- Many labels on the same inputs, and labels that change: one forward pass serves every head, and a new head is a
  logistic regression fitted on a CPU from cached features, with no GPU training.
- Few labelled records. Counting every label a head uses (train, validation and calibration), a head fixed at full
  depth scored 0.934 mean AUROC with 96 labels per head against 0.914 for calibrated zero-shot prompting (five folds,
  nine labels). With 48 labels per head it scored 0.921, against 0.817 for a ModernBERT-base
  fine-tuned per label on the same draws (five folds; two other training schedules did worse). Eight or 32 in-context examples in the prompt stayed close to zero-shot.
- Labels that depend on meaning rather than keywords. Irony: 0.853, against 0.731 for tuned TF-IDF and 0.763 for
  `bge-large` embeddings with the same heads. GoEmotions (18 emotions): 0.888, against 0.827 and 0.867, and level
  with a fine-tuned multi-task ModernBERT-base (0.885).
- You need probabilities and operating points: heads are calibrated, and thresholds can target a precision or recall,
  both fitted on your calib split. Use labelled data that looks like your traffic, and check both again when it changes.
- Text, image and video classifiers behind one API (text and vision use different open-weight models).

**Consider something else**
- A stable label set with plenty of labelled data and high volume. On the 11-label text benchmark one
  ModernBERT-base fine-tuned on all five datasets scored 0.955 against 0.945 (not significant, and mostly due to one
  rare label: without `obscene` the difference is 0.001). It is about as accurate and costs $0.66 per million texts on a T4, against $10.92 for the probe's
  full-depth forward pass.
- The cheapest option that is nearly as good: `bge-large` embeddings with the same heads scored 0.936 on that
  benchmark (difference not significant) at $1.74 per million texts.
- Long, keyword-heavy documents: on ECtHR legal cases tuned TF-IDF scored 0.935, against 0.924 for the probe with
  its layer chosen on val and 0.931 with it fixed at full depth (2,048-token limit). On the same
  2,048 tokens TF-IDF scored 0.928, so part of its lead comes from reading the whole document.
- You can only call models through an API: probehead needs hidden states. LoRA training (`ph.adapt`) supports
  Hugging Face text models only.

**Two tips**
- With a small validation split, fix the layer (full depth) instead of choosing it: on video, where almost every
  head scores perfectly on about 45 validation clips, the chosen layer gave mean F1 0.854 against 0.958.
- Train with negatives from the traffic a head will see: heads trained on one dataset fired on 20–24% of texts
  from the other datasets on average, for every method tested.
- Fit calibration and the threshold on data from the source you will serve; a head's ranking can carry over to a new
  source when its threshold does not (see "A head on data from another source").

<!-- GLANCE -->
## Benchmarks

### Five disjoint test folds

Each dataset is split into five folds whose test sets are disjoint and cover the data; near-duplicate texts, comment threads and video groups never straddle two splits. Mean ± sd over the folds of the mean over heads. Δ is the paired difference against probehead (layer chosen on val) with a Nadeau–Bengio corrected 95% interval. Results: [benchmarks/results/paper](https://github.com/viveksinghUB/probehead/tree/paper-run3/benchmarks/results/paper).

| text, 11 heads, `Qwen3-4B-Instruct-2507` | AUROC | F1 | ECE↓ | Δ AUROC |
|---|---|---|---|---|
| probehead (layer and pooling chosen on val) | 0.945 ± 0.006 | 0.789 | 0.031 | – |
| probehead, fixed full depth (token + mean-pool) | 0.944 ± 0.006 | 0.794 | 0.031 | -0.001 [-0.012, +0.011] |
| ModernBERT-base, fine-tuned, one multi-task model per dataset | 0.950 ± 0.008 | 0.810 | 0.034 | +0.005 [-0.007, +0.018] |
| ModernBERT-base, fine-tuned per label | 0.948 ± 0.008 | 0.807 | 0.033 | +0.003 [-0.012, +0.019] |
| ModernBERT-base, fine-tuned, one model for all five datasets | 0.955 ± 0.007 | 0.805 | 0.033 | +0.010 [-0.001, +0.020] |
| bge-large-en-v1.5 embeddings + the same heads | 0.936 ± 0.006 | 0.771 | 0.034 | -0.009 [-0.024, +0.005] |
| TF-IDF, word + character n-grams (tuned) | 0.903 ± 0.011 | 0.739 | 0.038 | -0.042 [-0.065, -0.020] |
| TF-IDF + LR | 0.882 ± 0.011 | 0.716 | 0.040 | -0.063 [-0.085, -0.040] |
| zero-shot, same model (calibrated) | 0.884 ± 0.004 | 0.696 | 0.042 | -0.061 [-0.074, -0.047] |

| AUROC | GoEmotions (18 heads) | ECtHR (8 heads) | TweetEval irony (1 head) |
|---|---|---|---|
| probehead (layer and pooling chosen on val) | 0.888 ± 0.003 | 0.924 ± 0.006 | 0.853 ± 0.007 |
| probehead, fixed full depth (token + mean-pool) | 0.888 ± 0.004 | 0.931 ± 0.008 | 0.842 ± 0.010 |
| ModernBERT-base, fine-tuned, one multi-task model per dataset | 0.885 ± 0.007 | 0.927 ± 0.005 | – |
| ModernBERT-base, fine-tuned per label | – | – | 0.830 ± 0.017 |
| bge-large-en-v1.5 embeddings + the same heads | 0.867 ± 0.004 | 0.892 ± 0.008 | 0.763 ± 0.016 |
| TF-IDF, word + character n-grams (tuned) | 0.827 ± 0.010 | 0.935 ± 0.007 | 0.731 ± 0.016 |
| TF-IDF + LR | 0.798 ± 0.010 | 0.935 ± 0.007 | 0.706 ± 0.020 |
| zero-shot, same model (calibrated) | 0.807 (8 labels; probehead 0.902 on them) | – | 0.699 ± 0.013 |

| AUROC, larger backbone (exploratory) | probehead, `Qwen3-4B` | probehead, `Qwen4-35B-A3B` | Δ | best ModernBERT-base | zero-shot, `Qwen3-4B` / `Qwen4` |
|---|---|---|---|---|---|
| Text, 11 heads | 0.945 | 0.950 | +0.005 [-0.008, +0.017] | 0.955 | 0.884 / 0.906 |
| GoEmotions (18 heads) | 0.888 | 0.890 | +0.003 [-0.013, +0.018] | 0.885 | 0.807 / 0.806 (8 labels) |
| TweetEval irony (1 head) | 0.853 | 0.870 | +0.017 [+0.001, +0.033] | 0.830 | 0.699 / 0.820 |

On the 11-head text benchmark the Qwen4 probe did not beat the shared ModernBERT-base (-0.005 [-0.013, +0.003]). Qwen4 ran in bf16 on one 96 GB GPU; its speed, long documents and few-label performance were not measured.

| `Qwen3-VL-2B-Instruct` | method | AUROC | F1 | top-1 |
|---|---|---|---|---|
| CIFAR-10 | probehead (layer and pooling chosen on val) | 0.999 | 0.965 | 97.4% ± 0.4 |
| CIFAR-10 | probehead, fixed full depth (token + mean-pool) | 0.999 | 0.973 | 97.9% ± 0.3 |
| CIFAR-10 | zero-shot, same model (calibrated) | 0.997 | 0.943 | – |
| CIFAR-10 | CLIP ViT-L/14 probe | 0.998 | 0.961 | – |
| UCF101 subset (10 actions) | probehead (layer and pooling chosen on val) | 0.992 | 0.854 | 94.8% ± 3.3 |
| UCF101 subset (10 actions) | probehead, fixed full depth (token + mean-pool) | 0.998 | 0.958 | 98.8% ± 1.2 |
| UCF101 subset (10 actions) | zero-shot, same model (calibrated) | 0.986 | 0.911 | – |
| UCF101 subset (10 actions) | CLIP ViT-L/14 probe | 0.999 | 0.934 | – |

- **Another model family, two sizes:** IBM Granite 3.3 reaches 0.937 AUROC at 2B and 0.945 at 8B; the paired gain is +0.008 [+0.002, +0.014], and +0.004 [-0.004, +0.012] without the rarest label (`obscene`).
- **Serving cost on one T4** (GPU forward pass only, batched): probehead's `Qwen3-4B` pass 112.3 ms per text at full depth ($10.92 per 1M) and 57.1 ms at layer 18 ($5.55); ModernBERT-base 6.7 ms per model ($0.66); bge-large 17.9 ms ($1.74).
- **Few labels** (five folds, mean over the 9 labels with a valid draw at every budget; every label counted, split 60:20:20 into train, val and calib): fixed full-depth probehead / bge-large + head / calibrated zero-shot AUROC by labelled records per head: 48: 0.920 / 0.898 / 0.914, 96: 0.934 / 0.921 / 0.914, 192: 0.940 / 0.932 / 0.914, 384: 0.946 / 0.940 / 0.914, 768: 0.952 / 0.946 / 0.914.
- **Few labels, against a fine-tuned encoder** (the same labels, probehead's draws rebuilt from their seeds, one draw per label and fold): fixed full-depth probehead / ModernBERT-base fine-tuned per label: 48: 0.921 / 0.817, 192: 0.938 / 0.879, 768: 0.953 / 0.943. Checking the encoder after each of its first 10 epochs, or training it for 20 epochs instead, did not help it (0.792 and 0.785 at 48 labels).

### Earlier single-split run

One split per benchmark, one NVIDIA T4 GPU (16 GB), public datasets. Every choice is made on the train, val and calib splits, and the test split is scored once per prespecified arm; the fixed full-depth video comparison below was chosen after seeing test results. Cost per 1M items = 10⁶ × $0.35 / (3600 × measured items per second) per GPU, with $0.35/h the Google Cloud on-demand price of one T4 (GPU only; the VM is billed separately). Items per second is batched throughput, not request latency. The "serving cost" columns use the timing taken at the deepest layer any chosen head reads; the per-layer tables below use their own timing of each layer, so the same layer can differ by a few cents between the two.

These tables are the earlier v0.2.0 run on one fixed split (`benchmarks/results/*.json`), kept for reference; the five-fold results above supersede them.

| task | probehead | best baseline | zero-shot, same model (calibrated) | serving cost, all heads (at the deepest chosen layer) |
|---|---|---|---|---|
| **Text**: 11 heads from one `Qwen3-4B-Instruct-2507` pass (spam ×2, toxicity ×4, sentiment, 4 topics); AUROC · F1 · ECE↓ | **0.957** · **0.816** · **0.034** | TF-IDF + LR: 0.896 · 0.725 · 0.041 | 0.888 · 0.670 · 0.048 | layer 36/36: $7.76 per 1M |
| **Images**: CIFAR-10 (10 classes, 1782 training items, 429 test) with `Qwen3-VL-2B-Instruct` | 98.1% top-1 · F1 0.978 · ECE 0.013 | CLIP ViT-L/14 probe: 96.5% top-1 · F1 0.952 · ECE 0.011 | **98.6%** top-1 · F1 0.955 · ECE 0.012 | layer 28/28: $3.10 per 1M |
| **Video**: UCF101 subset (10 classes, 255 training items, 75 test) with `Qwen3-VL-2B-Instruct` | **100.0%** top-1 · F1 0.923 · ECE 0.078 | CLIP ViT-L/14 probe: **100.0%** top-1 · F1 0.963 · ECE 0.061 | 92.0% top-1 · F1 0.894 · ECE 0.065 | layer 14/28: $7.80 per 1M |

- **One read, many heads:** the 11 text heads share one forward pass ($7.76 per 1M texts for all of them). A deployment that only needs sms_spam, email_spam, news_sports reads layer 18/36: 2.0× the full-depth throughput, $3.89 per 1M.
- **Read-out matches generation** (`verify_readout`): on 16 test items, the model's own P(YES) and probehead's linear read-out differ by at most 0.0003 (text, Qwen3-4B-Instruct-2507), 0.0037 (images, Qwen3-VL-2B-Instruct), 0.0008 (video, Qwen3-VL-2B-Instruct).
- **Where probehead loses (text):** `sms_spam` AUROC: TF-IDF + LR 0.994 vs probehead 0.986; `obscene` AUROC: TF-IDF + LR 0.911 vs probehead 0.892.
- **Where probehead loses (images):** top-1: zero-shot, same model (calibrated) 98.6% vs probehead 98.1%.
- **Where probehead loses (video):** `is_BalanceBeam` AUROC: CLIP ViT-L/14 probe 1.000, zero-shot, same model (calibrated) 1.000 vs probehead 0.979; mean F1: CLIP ViT-L/14 probe 0.963 vs probehead 0.923; mean ECE (lower is better): CLIP ViT-L/14 probe 0.061, zero-shot, same model (calibrated) 0.065 vs probehead 0.078.

### Model size

Same data, splits and protocol; only the model changes. Models that don't fit one T4 run split across two (`device="auto"`), and their cost counts both GPUs.

| benchmark | model | GPUs | probehead AUROC · F1 · ECE↓ | top-1 | zero-shot (calibrated) AUROC · F1 · ECE↓ | serving cost, all heads (at the deepest chosen layer) |
|---|---|---|---|---|---|---|
| Text | `Qwen3-4B-Instruct-2507` | 1 | 0.957 · 0.816 · 0.034 | – | 0.888 · 0.670 · 0.048 | layer 36/36: $7.76 per 1M |
| Text | `Qwen3-8B` | 2 | 0.957 · 0.797 · 0.034 | – | 0.861 · 0.649 · 0.050 | layer 36/36: $27.29 per 1M |
| Images | `Qwen3-VL-2B-Instruct` | 1 | 1.000 · 0.978 · 0.013 | 98.1% | 0.997 · 0.955 · 0.012 | layer 28/28: $3.10 per 1M |
| Images | `Qwen3-VL-8B-Instruct` | 2 | 0.999 · 0.972 · 0.011 | 97.0% | 0.997 · 0.953 · 0.013 | layer 32/36: $16.79 per 1M |
| Video | `Qwen3-VL-2B-Instruct` | 1 | 0.998 · 0.923 · 0.078 | 100.0% | 0.988 · 0.894 · 0.065 | layer 14/28: $7.80 per 1M |
| Video | `Qwen3-VL-8B-Instruct` | 2 | 0.998 · 0.915 · 0.071 | 94.7% | 0.993 · 0.933 · 0.068 | layer 18/36: $35.55 per 1M |

- `Qwen3-8B`: a hybrid reasoning model, run with reasoning off (`enable_thinking=False`, probehead's default). The 4B text model is the non-reasoning `Instruct-2507` release; Qwen has no 8B release of that kind.
<!-- /GLANCE -->

### Safety datasets, against a guard model

Three public moderation datasets, the same five-fold protocol, `Qwen3-4B-Instruct-2507` features. The guard model is
Qwen3Guard-Gen-4B, used zero-shot with its own template and calibrated on the same calib splits. The probe was trained on
about 3,300 labelled records per fold; the guard needs none. Each row is the dataset's overall label; Δ is probehead
(layer chosen on val) minus the guard, with a Nadeau–Bengio corrected 95% interval. Results:
[`safety_summary.json`](https://github.com/viveksinghUB/probehead/blob/main/benchmarks/results/paper/safety_summary.json).

| Dataset, label | probehead AUROC · F1 | Qwen3Guard-Gen-4B AUROC · F1 | Δ AUROC |
|---|---|---|---|
| BeaverTails, unsafe | 0.906 · 0.850 | 0.915 · 0.864 | -0.009 [-0.018, -0.0004] |
| ToxicChat, toxicity | 0.986 · 0.817 | 0.980 · 0.822 | +0.005 [-0.007, +0.017] |
| AEGIS 2.0, unsafe prompt | 0.941 · 0.858 | 0.924 · 0.867 | +0.017 [+0.007, +0.027] |

The probe is behind on one dataset, ahead on one, and not significantly different on the third. All three datasets are
among the guard's published benchmarks. BeaverTails question–answer pairs were given to the probe as one text,
`"User: ...\n\nAssistant: ..."`; the guard saw them as chat turns.

### A head on data from another source

The `toxic` head trained on Civil Comments, applied unchanged to ToxicChat, kept most of its ranking but not its
threshold: mean AUROC 0.943 and F1 0.58, against 0.986 and 0.82 for a head trained on ToxicChat. A head fixed at full depth
scored 0.961 and 0.62. On one fold the layer chosen on Civil Comments scored 0.907 AUROC and full depth 0.966, so compare
against full depth when you expect a shift. The two runs used different input limits (256 and 512 tokens). Results:
[`e5_shift_toxic_to_toxicchat.json`](https://github.com/viveksinghUB/probehead/blob/main/benchmarks/results/paper/e5_shift_toxic_to_toxicchat.json).

<!-- RESULTS -->
## Detailed results

Public datasets, deterministic splits, every choice (pooling, layer, C, calibration, threshold) made on validation/calibration data; the test split is scored once per prespecified arm. Tables below give the throughput of each read-out layer from a per-layer sweep. Cost per 1M items = 10⁶ × $0.35 / (3600 × measured items per second) per GPU, with $0.35/h the Google Cloud on-demand price of one T4 (GPU only; the VM is billed separately). Items per second is batched throughput, not request latency. The "serving cost" columns use the timing taken at the deepest layer any chosen head reads; the per-layer tables below use their own timing of each layer, so the same layer can differ by a few cents between the two. Full per-head tables: [benchmarks/RESULTS.md](https://github.com/viveksinghUB/probehead/blob/main/benchmarks/RESULTS.md). Raw numbers: `benchmarks/results/*.json`.

### Text: 11 heads, one forward pass · `Qwen/Qwen3-4B-Instruct-2507`

8960 items · test 1208 · prompt *"Read the following text and classify it."*

| method | mean AUROC | mean F1 | mean ECE ↓ |
|---|---|---|---|
| probehead (val-selected) | 0.957 | 0.816 | 0.034 |
| decision token, full depth | 0.947 | 0.787 | 0.036 |
| mean-pool, full depth | 0.949 | 0.811 | 0.034 |
| token + mean-pool, full depth | 0.955 | 0.788 | 0.036 |
| TF-IDF + LR | 0.896 | 0.725 | 0.041 |
| zero-shot, same model (calibrated) | 0.888 | 0.670 | 0.048 |

| read at layer | heads whose val-chosen layer this is | items/s | ms/item | speed-up | $ per 1M items (T4) |
|---|---|---|---|---|---|
| 18 / 36 | sms_spam (mean), email_spam (mean), news_sports (last+mean) | 25.0 | 40.0 | 2.00× | $3.89 |
| 25 / 36 | toxic (mean), insult (mean) | 17.9 | 55.9 | 1.43× | $5.43 |
| 29 / 36 | obscene (last+mean), positive (last) | 15.5 | 64.7 | 1.24× | $6.29 |
| 32 / 36 | news_scitech (mean) | 14.1 | 71.2 | 1.12× | $6.92 |
| 36 / 36 | identity_attack (mean), news_world (last+mean), news_business (mean) | 12.5 | 79.9 | 1.00× | $7.77 |

### Text: 11 heads, one forward pass · `Qwen/Qwen3-8B` · 2 × T4

8960 items · test 1208 · prompt *"Read the following text and classify it."*

| method | mean AUROC | mean F1 | mean ECE ↓ |
|---|---|---|---|
| probehead (val-selected) | 0.957 | 0.797 | 0.034 |
| decision token, full depth | 0.946 | 0.785 | 0.044 |
| mean-pool, full depth | 0.949 | 0.777 | 0.038 |
| token + mean-pool, full depth | 0.953 | 0.796 | 0.036 |
| TF-IDF + LR | 0.896 | 0.725 | 0.041 |
| zero-shot, same model (calibrated) | 0.861 | 0.649 | 0.050 |

| read at layer | heads whose val-chosen layer this is | items/s | ms/item | speed-up | $ per 1M items (T4) |
|---|---|---|---|---|---|
| 18 / 36 | sms_spam (last+mean), email_spam (mean), obscene (last+mean) | 13.6 | 73.5 | 1.91× | $14.30 |
| 22 / 36 | positive (last+mean) | 11.7 | 85.6 | 1.64× | $16.64 |
| 25 / 36 | news_world (last+mean), news_sports (mean) | 10.1 | 98.6 | 1.42× | $19.18 |
| 29 / 36 | toxic (last+mean) | 8.8 | 113.2 | 1.24× | $22.00 |
| 32 / 36 | news_scitech (mean) | 8.0 | 124.8 | 1.12× | $24.27 |
| 36 / 36 | insult (last+mean), identity_attack (last+mean), news_business (mean) | 7.1 | 140.2 | 1.00× | $27.27 |

### Images: CIFAR-10, 11 heads · `Qwen/Qwen3-VL-2B-Instruct`

3000 items · test 429 · prompt *"Look at the image and classify it."*

| method | mean AUROC | mean F1 | mean ECE ↓ | top-1 acc |
|---|---|---|---|---|
| probehead (val-selected) | 1.000 | 0.978 | 0.013 | 0.981 |
| decision token, full depth | 1.000 | 0.981 | 0.010 | 0.984 |
| mean-pool, full depth | 1.000 | 0.981 | 0.011 | 0.988 |
| token + mean-pool, full depth | 1.000 | 0.982 | 0.010 | 0.988 |
| CLIP ViT-L/14 probe | 0.999 | 0.952 | 0.011 | 0.965 |
| zero-shot, same model (calibrated) | 0.997 | 0.955 | 0.012 | 0.986 |

| read at layer | heads whose val-chosen layer this is | items/s | ms/item | speed-up | $ per 1M items (T4) |
|---|---|---|---|---|---|
| 14 / 28 | is_airplane (last), is_automobile (last), is_cat (mean), is_deer (mean), is_dog (mean), is_frog (mean), is_horse (last), is_ship (mean), is_truck (mean), animal (last) | 42.1 | 23.8 | 1.35× | $2.31 |
| 28 / 28 | is_bird (last) | 31.3 | 32.0 | 1.00× | $3.11 |

### Images: CIFAR-10, 11 heads · `Qwen/Qwen3-VL-8B-Instruct` · 2 × T4

3000 items · test 429 · prompt *"Look at the image and classify it."*

| method | mean AUROC | mean F1 | mean ECE ↓ | top-1 acc |
|---|---|---|---|---|
| probehead (val-selected) | 0.999 | 0.972 | 0.011 | 0.970 |
| decision token, full depth | 1.000 | 0.973 | 0.009 | 0.979 |
| mean-pool, full depth | 1.000 | 0.972 | 0.009 | 0.970 |
| token + mean-pool, full depth | 1.000 | 0.975 | 0.009 | 0.972 |
| CLIP ViT-L/14 probe | 0.999 | 0.952 | 0.011 | 0.965 |
| zero-shot, same model (calibrated) | 0.997 | 0.953 | 0.013 | 0.979 |

| read at layer | heads whose val-chosen layer this is | items/s | ms/item | speed-up | $ per 1M items (T4) |
|---|---|---|---|---|---|
| 18 / 36 | is_airplane (mean), is_automobile (last), is_cat (mean), is_deer (mean), is_dog (mean), is_frog (mean), is_horse (last), is_ship (last), is_truck (last), animal (last) | 16.9 | 59.4 | 1.59× | $11.54 |
| 32 / 36 | is_bird (mean) | 11.7 | 85.8 | 1.10× | $16.68 |
| 36 / 36 | – | 10.6 | 94.4 | 1.00× | $18.36 |

### Video: UCF101 (10 actions) · `Qwen/Qwen3-VL-2B-Instruct`

405 items · test 75 · prompt *"Watch the video and classify the action."*

| method | mean AUROC | mean F1 | mean ECE ↓ | top-1 acc |
|---|---|---|---|---|
| probehead (val-selected) | 0.998 | 0.923 | 0.078 | 1.000 |
| decision token, full depth | 0.996 | 0.954 | 0.068 | 0.973 |
| mean-pool, full depth | 0.994 | 0.892 | 0.064 | 1.000 |
| token + mean-pool, full depth | 0.996 | 0.949 | 0.065 | 0.987 |
| CLIP ViT-L/14 probe | 0.999 | 0.963 | 0.061 | 1.000 |
| zero-shot, same model (calibrated) | 0.988 | 0.894 | 0.065 | 0.920 |

| read at layer | heads whose val-chosen layer this is | items/s | ms/item | speed-up | $ per 1M items (T4) |
|---|---|---|---|---|---|
| 14 / 28 | is_ApplyEyeMakeup (last), is_ApplyLipstick (last), is_Archery (last), is_BabyCrawling (last), is_BalanceBeam (last), is_BandMarching (last), is_BaseballPitch (mean), is_Basketball (mean), is_BasketballDunk (last), is_BenchPress (last) | 12.7 | 78.5 | 1.31× | $7.63 |
| 28 / 28 | – | 9.8 | 102.4 | 1.00× | $9.96 |

### Video: UCF101 (10 actions) · `Qwen/Qwen3-VL-8B-Instruct` · 2 × T4

405 items · test 75 · prompt *"Watch the video and classify the action."*

| method | mean AUROC | mean F1 | mean ECE ↓ | top-1 acc |
|---|---|---|---|---|
| probehead (val-selected) | 0.998 | 0.915 | 0.071 | 0.947 |
| decision token, full depth | 0.996 | 0.962 | 0.067 | 0.973 |
| mean-pool, full depth | 0.994 | 0.908 | 0.068 | 1.000 |
| token + mean-pool, full depth | 0.996 | 0.945 | 0.066 | 1.000 |
| CLIP ViT-L/14 probe | 0.999 | 0.963 | 0.061 | 1.000 |
| zero-shot, same model (calibrated) | 0.993 | 0.933 | 0.068 | 1.000 |

| read at layer | heads whose val-chosen layer this is | items/s | ms/item | speed-up | $ per 1M items (T4) |
|---|---|---|---|---|---|
| 18 / 36 | is_ApplyEyeMakeup (last), is_ApplyLipstick (last), is_Archery (last), is_BabyCrawling (last), is_BalanceBeam (last), is_BandMarching (last), is_BaseballPitch (last), is_Basketball (last), is_BasketballDunk (last), is_BenchPress (last) | 5.5 | 182.6 | 1.55× | $35.50 |
| 36 / 36 | – | 3.5 | 283.4 | 1.00× | $55.10 |

<!-- /RESULTS -->

### SST-2 sentiment pilot: local Qwen vs. hosted GPT

**Probehead selected layer 21 of 36 on validation.** It classified **813 of 872** held-out reviews correctly
(**93.23% accuracy**, **0.9323 macro F1**), one fewer than layer 36. Skipping the last 15 layers cut median
latency from **334.1 ms to 205.4 ms** per review (**38.5% lower**, **1.63× speedup**) on an Apple M3.

| Method | Accuracy | Macro F1 | AUROC | PR-AUC | ECE |
|---|---:|---:|---:|---:|---:|
| **Qwen3-4B probehead, layer 21 (validation choice)** | 93.23% | 0.9323 | 0.9837 | 0.9831 | 0.0209 |
| **Qwen3-4B probehead, layer 24 (highest observed accuracy)** | **94.15%** | 0.9415 | 0.9845 | 0.9828 | 0.0184 |
| Qwen3-4B probehead, layer 36 (full depth) | 93.35% | 0.9335 | 0.9789 | 0.9735 | 0.0145 |
| Qwen3-4B zero-shot | 89.56% | 0.8952 | 0.9646 | 0.9705 | 0.0918 |
| GPT-6 Luna zero-shot | 91.28% | 0.9126 | — | — | — |
| Qwen3-4B LoRA (historical, see caveat below) | 92.78% | 0.9277 | 0.9875 | 0.9883 | 0.0907 |

**How the layer was chosen.** Of ten tested depths, layer 21 was the earliest whose paired 95% lower bound
for validation AUROC relative to layer 36 was at least −0.005. The held-out accuracy difference was
−0.11 percentage points (95% paired interval −1.26 to +1.03). Layer 24 reached the highest observed
accuracy (94.15%) in the exploratory sweep. Test scores did not determine the selected depth.

**Data and scoring.** The [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2) pilot sampled 2,000 balanced
training examples (seed 42), excluding exact duplicates of the 872 labeled validation reviews used as test.
The frozen Qwen3-4B probes used 1,600 examples for fitting, 200 for validation and 200 for Platt calibration
and the F1 threshold. The prompt asked *“Is the sentiment of this sentence positive?”* Zero-shot Qwen used
a 0.5 cutoff on the relative YES/NO score. GPT received the additional instruction *“Answer YES or NO only”*
and returned hard labels. The supervised probes had access to labeled examples.

**LoRA caveat.** The original training script used class IDs as vocabulary targets and reversed the YES/NO
order in validation loss. The historical predictions are retained for transparency. A corrected run is needed
to assess fine-tuning quality.

**Timing.** Each depth processed the same 20 reviews individually after three warm-ups, with rotating order
and uncached inference through the calibrated decision. The [original batch profile](https://github.com/viveksinghUB/probehead/blob/main/benchmarks/results/sst2_pilot/inference_profile.json)
measured layer 36 at 1.40 examples/s and LoRA at 1.12 examples/s in batches of eight. The separate GPT API
run averaged 3.16 requests/s at concurrency four, including network and provider latency. These measurements
use different workloads.

[Full report](https://github.com/viveksinghUB/probehead/blob/main/benchmarks/results/sst2_pilot/sst2_benchmark.md) ·
[Reproduce the sweep](https://github.com/viveksinghUB/probehead/blob/main/benchmarks/sst2_pilot/README.md#compare-early-exits) ·
[Layer metrics and timings](https://github.com/viveksinghUB/probehead/blob/main/benchmarks/results/sst2_pilot/layer_sweep.json) ·
[Per-layer predictions](https://github.com/viveksinghUB/probehead/blob/main/benchmarks/results/sst2_pilot/layer_predictions.csv) ·
[Original pilot files](https://github.com/viveksinghUB/probehead/tree/main/benchmarks/results/sst2_pilot) ·
[Issue #5](https://github.com/viveksinghUB/probehead/issues/5)
