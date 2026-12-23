<div align="center">

# probehead

**Turn an open-weight LLM or VLM into many calibrated classifiers, from one forward pass.**<br>
Text · images · video · Apache-2.0

[![CI](https://github.com/viveksinghUB/probehead/actions/workflows/ci.yml/badge.svg)](https://github.com/viveksinghUB/probehead/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/viveksinghUB/probehead/blob/main/LICENSE)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![transformers](https://img.shields.io/badge/transformers-4.57%20%7C%20%E2%89%A55.26-orange)

</div>

You pick a Hugging Face model and bring labelled examples. probehead reads the model's hidden state at the point
where it would answer, and fits a small calibrated classifier ("head") per label on top. Spam, toxicity,
sentiment, topic, object or action: every head reads the same forward pass, and each head fits in under a second on a CPU in the text benchmark (measured on a 2-core CPU).

## Why probehead

<!-- HIGHLIGHTS -->
- **11 classifiers from one forward pass.** On text (`Qwen3-4B-Instruct-2507`), mean test AUROC 0.945 ± 0.006 over 5 disjoint test folds, vs 0.903 for tuned TF-IDF and 0.884 for asking the same model zero-shot. A fine-tuned ModernBERT-base (0.950) and `bge-large` embeddings with the same heads (0.936) show no significant difference from probehead. One ModernBERT-base fine-tuned on all five datasets at once scored highest (0.955): +0.010 [-0.001, +0.020] against probehead and +0.010 [+0.008, +0.013] against probehead at fixed full depth. Most of that lead comes from one rare label (without `obscene`: +0.001 [-0.007, +0.009] against probehead), and it is gone when each dataset counts equally (-0.002 [-0.009, +0.006]).
- **Largest gains over tuned TF-IDF:** `positive` 0.962 vs 0.725, `toxic` 0.886 vs 0.809, `insult` 0.862 vs 0.818 (mean test AUROC over the folds).
- **Calibrated probabilities:** on text, predicted probabilities differ from the observed frequencies by 0.031 on average (mean ECE). Calibration reflects the prevalence of the calibration sample, so use deployment-representative calibration data.
- **Images and video too** (`Qwen3-VL-2B-Instruct`, 5 folds): CIFAR-10 97.4% ± 0.4 top-1; UCF101 subset (10 actions) 94.8% ± 3.3 with the layer chosen on 42 to 55 validation clips, 98.8% ± 1.2 with the layer fixed at full depth.
<!-- /HIGHLIGHTS -->

![Text results, mean test AUROC over five folds: probehead 0.945, fine-tuned ModernBERT 0.950 (multi-task) and 0.948 (per label), bge-large embeddings 0.936, tuned TF-IDF 0.903, zero-shot 0.884](https://raw.githubusercontent.com/viveksinghUB/probehead/paper-run3/docs/figures/text_results.png)


Numbers are from the benchmarks below: public datasets, one NVIDIA T4. The test split is scored once per prespecified arm; the fixed full-depth video comparison was chosen after seeing test results.

## How it works, in three steps

```
text / image / video ──► your LLM or VLM ──► hidden state at the answer token (layer k) ──┬─► head: spam
                         (frozen, can be cut at k)                                        ├─► head: toxic
                                                                                          ├─► head: positive
                                                                                          └─► … add heads without re-running the model
```

1. **Prompt up to the answer.** The prompt ends with an answer opener such as `{"label": "`. The hidden state at
   that last token is what the model uses to predict the label's first token.
2. **Read that vector** at the layers you ask for: the raw residual stream after layer k, pooled over the answer
   token, the mean of all tokens, or both. The forward pass stops at the deepest layer.
3. **Fit a calibrated head per label** (logistic regression + Platt calibration + a threshold rule) on a CPU.

## Try it in a minute (no GPU, no model or dataset download)

```bash
pip install probehead
```

probehead includes a tiny built-in model and a synthetic dataset with two labels, so you can see the whole loop
on a laptop:

```python
import probehead as ph
from probehead.adapters.toy import make_toy_dataset

data = make_toy_dataset(600)                                   # synthetic inputs, labels "eligible" and "promo"
bb = ph.Backbone("toy/causal-tiny", ph.Prompt("Classify this."), dtype="fp32")
feats = bb.extract(data, layers="auto", progress=False)        # one pass, hidden states at several layers
bank = ph.HeadBank(feats, data, layer=feats.num_layers).add("eligible").add("promo").fit()
print(bank.evaluate("test"))                                   # AUROC with CI, ECE, precision/recall/F1 per head

out = bank.predict(feats)                                      # every record; or extract new data and pass that
print(out["eligible"]["p"][:3], out["eligible"]["decision"][:3])   # calibrated probability, thresholded decision
```

This runs in about 8 seconds on a 2-core CPU. `layer=feats.num_layers` reads the deepest layer, which every model has; the
toy model has 8 layers. With a real model, change the model name, the prompt and the data, and choose layers as in the
next sections (`layers="auto"` extracts several, and `layer="auto"` picks one per head on the validation split). Real
models need the `hf` extra and enough memory for the weights, in practice a GPU or Apple Silicon (see "What hardware do I need?").

## Install

```bash
pip install "probehead[hf]"
```

Requires Python ≥ 3.10 and PyTorch ≥ 2.6; PyTorch is a base dependency today (the built-in toy model uses it), so
it is installed even without an extra. CI runs Python 3.10–3.12 with `transformers` 4.57 and Python 3.12–3.13
with `transformers` ≥ 5.26. The `hf` extra allows any `transformers` ≥ 4.57, but versions between 4.57 and 5.26
are untested.

## Quickstart with your own data

A CSV with an `id`, an `input`, a `split` (`train`, `val`, `calib` or `test`) and one column per label (0/1; leave a
cell empty where the label is unknown):

```python
import probehead as ph
from huggingface_hub import model_info                # a dependency of transformers (hf extra)

data = ph.Dataset.from_csv("messages.csv")           # columns: id, input, split, spam, toxic, positive

rev = model_info("Qwen/Qwen3-4B-Instruct-2507").sha     # the current Hub commit; store it to pin the model

bb = ph.Backbone("Qwen/Qwen3-4B-Instruct-2507",
                 ph.Prompt("Read the following text and classify it.", answer_opener='{"label": "'),
                 pooling="last+mean",                 # keep token and mean-pool so each head can choose
                 revision=rev,                        # pin the Hub commit (model and chat template)
                 dtype="bf16")                        # use "fp16" on GPUs without bf16 (e.g. T4)

print(bb.verify_readout(data, "YES", "NO"))           # generation-path diagnostic; it does not check extracted features
feats = bb.extract(data, layers="auto", cache="feats/")   # one pass; layers from half to full depth

bank = ph.HeadBank(feats, data)                       # no shared layer: each head picks its own on val
bank.add("spam", layer="auto", pooling="auto")
bank.add("toxic", layer="auto", pooling="auto")
bank.add("positive", layer="auto", pooling="auto")
bank.fit(select_n_boot=300)                           # layer, pooling, C on val; calibration + threshold on calib
print(bank.evaluate("test"))

bank.export("bundle/", backbone=bb)                   # servable bundle; linear heads saved as .npz (no pickle)
```

This is the recipe the text benchmark uses, including `select_n_boot=300` for the layer-selection bootstrap (the default is 1000;
it is slower and may pick slightly different layers), except for the input limit: the 11-label benchmark also passed
`adapter_options={"max_input_tokens": 256}` to `Backbone`, and the default is 512. A cheaper, simpler alternative is one shared layer for every head:
`ph.HeadBank(feats, data, layer=k)` and `add(name)`; a head can also take a fixed `layer=18, pooling="mean"`.

What each split is for: **train** fits the heads, **val** picks settings (layer, pooling, regularisation),
**calib** calibrates probabilities and sets thresholds, **test** reports the result. Every head needs both classes
in train, val and calib (`fit` raises otherwise). The default threshold maximises F1 on calib. To target a precision
or recall instead, pass `threshold={"precision": 0.9}` (or `{"recall": ...}`) to `add`; if no threshold reaches the
target on calib, `fit` raises `ValueError`, and because `fit` is all-or-nothing, none of the requested heads is updated. A `HeadBank` warns when its test split is evaluated more than
once; the count is per `HeadBank` object, so a new bank starts again at zero.

Calibration and thresholds reflect the class prevalence, the inputs and the label definitions of the calib sample. If you
balance or subsample your data, use a deployment-representative calib split; a precision target met on calib is not a
production guarantee (see "A head on data from another source" for a measured example).

## What you can build

Examples from the benchmarks, all trained and evaluated with the code above:

| Input | Model in the benchmarks | Heads |
|---|---|---|
| Messages and comments | `Qwen3-4B-Instruct-2507` | SMS spam, email spam, toxic, insult, obscene, identity attack, positive sentiment, 4 news topics |
| Images | `Qwen3-VL-2B-Instruct` | 10 CIFAR-10 objects, "animal" |
| Video | `Qwen3-VL-2B-Instruct` | 10 UCF101 actions |

## Guides

### Serve a bundle

Export with `backbone=` so the bundle records how to rebuild the backbone. In a new process, rebuild it from the
bundle, check it, and stop it at the deepest layer the heads read:

```python
import probehead as ph

bundle = ph.Bundle.load("bundle/")
bb = ph.Backbone(**bundle.backbone_kwargs())          # model, revision, prompt, pooling, dtype, modality, frames
bundle.check_backbone(bb)                             # raises BackboneMismatch if it is not the exported backbone
bb.truncate(max(bundle.layers))                       # drop the layers above the deepest one the heads read

new_data = ph.Dataset.from_csv("new.csv")             # columns: id, input (no split or label columns needed)
out = bundle.predict(bb.extract(new_data, layers=bundle.layers))
out["spam"]["p"], out["spam"]["decision"]             # calibrated probability and thresholded decision
```

A backbone built with your own `model_adapter` object must be rebuilt by hand. A bundle exported without `backbone=` holds only the heads; `backbone_kwargs()` raises, and you must build a
matching backbone yourself (`predict` still checks it). The same recipe works for the built-in toy model. A bundle
exported from a backbone with a LoRA adapter stores only the adapter's hash; distribute the adapter directory with
the bundle and pass the loaded adapter to `backbone_kwargs`, which checks it against the recorded hash:

```python
ref = ph.load_adapter("adapters/sentiment")
bb = ph.Backbone(**bundle.backbone_kwargs(adapter=ref))   # LoRA bundles
bundle.check_backbone(bb)
```

`out["_policy"]` combines the heads: `any_fired`, `top_reason` (the head furthest above its threshold) and
`soft_or` = 1 − Π(1 − pᵢ). `soft_or` assumes the heads are independent; it is a heuristic, not a calibrated
probability.

The model's forward pass is the slow step. In the text benchmark, scoring 11 heads on its output took 0.05 ms per text on a 2-core CPU,
against 40–80 ms per text for the Qwen3-4B forward pass on one T4 (batched throughput). Your timings will vary with hardware and batch size.

`predict` takes `Features` (or one layer's `FeatureView`), so it can check that the backbone, layer and pooling
match what the heads were trained on. A plain array needs `unsafe=True`, and every head must read the same layer and pooling.

Bundles carry a version hash that detects corrupted or edited files. It is a checksum, not a signature; to sign a
bundle, pass a secret: `bank.export("bundle/", backbone=bb, key=secret)` and `ph.Bundle.load("bundle/", key=secret)`
(HMAC-SHA256). Bundles with pickled custom heads also need `allow_pickle=True` on load.

### Images and video

Same API with a vision-language model (`modality="vision"`). `input` can be a PIL image, an `H×W×3` array, an
image path, a list of frames, a `T×H×W×3` array or a video file (`.mp4`, `.mov`, `.avi`, `.webm`, `.mkv`, `.m4v`;
frames are sampled evenly). `text_col` adds a caption or transcript to the prompt.

```python
bb = ph.Backbone("Qwen/Qwen3-VL-2B-Instruct", ph.Prompt("Watch the video and classify it."),
                 modality="vision", frames=8, dtype="bf16")
```

### Models larger than one GPU

`device="auto"` spreads the model over the available GPUs. The 8B benchmarks below ran this way on two T4s.

```python
bb = ph.Backbone("Qwen/Qwen3-8B", prompt, dtype="fp16", device="auto")
```

### Qwen4 (text)

```python
bb = ph.Backbone("Qwen/Qwen4-35B-A3B", prompt, dtype="bf16", device="auto")
```

Needs `transformers` ≥ 5.26. In the `transformers` Qwen4 implementation each layer outputs several residual
streams; probehead reads all of them, so features are wider than the hidden size. CI covers Qwen4 text with a tiny
random model. The released checkpoint was benchmarked on three text datasets (see Benchmarks) in bf16 on one 96 GB GPU,
with its 41 GB n-gram table kept in system RAM by [`benchmarks/paper/qwen4_place.py`](https://github.com/viveksinghUB/probehead/blob/main/benchmarks/paper/qwen4_place.py). Qwen4 image and video input is not tested.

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

## How it works, in detail

- **Generation is a linear read-out.** For a YES/NO answer, P(YES | YES or NO) = σ((w_YES − w_NO) · h / s), where
  h is the final hidden state after the model's final norm (norm(h_L), with h_L the residual after the last layer),
  w are rows of the output embedding, and s is the model's logit scale where it has one (Granite; otherwise s = 1).
  The output layer's bias is assumed to be zero. `verify_readout` checks this identity on your model. The heads
  themselves are fit on a different vector: the raw residual after layer k (before the final norm), pooled as above.
  At full depth that is h_L before the norm, not norm(h_L).
- **Earlier layers are often as good, on data like your validation split.** `select_layer` fits the same head at several depths and keeps the cheapest
  one whose paired-bootstrap 95% lower bound of ΔAUROC versus the reference is ≥ −0.005. The reference is the
  deepest extracted layer, which is full depth when you extract with `layers="auto"` on an untruncated backbone (on a truncated one it is the deepest layer available). In the benchmarks, 8 of 11
  text heads, 10 of 11 CIFAR-10 heads and all 10 UCF101 heads chose a layer below full depth. Forward hooks capture
  every requested layer in one pass, and the pass stops at the deepest one.
- **Pooling is chosen on validation.** `pooling="last"` reads the answer token, `"mean"` averages all tokens,
  `"last+mean"` keeps both. `pooling="auto"` picks per head on the validation split.

## Guard rails

| Guard | What it prevents |
|---|---|
| Four splits with one job each (train / val / calib / test); a warning when one bank evaluates test again | tuning on the numbers you report |
| `group_col` leakage check | the same group (e.g. reposts) on both sides of a split. `evaluate`'s bootstrap intervals still resample records, not groups, so they ignore within-group dependence |
| Platt calibration with smoothed targets; F1 and balanced-accuracy thresholds sit in the middle of a tied gap | saturated probabilities on easy tasks |
| Backbone key (model, revision, prompt, frames, dtype, pooling, adapter options such as `max_input_tokens`, LoRA hash) on caches, heads and bundles | heads running on a different model, prompt or settings. Also pin `revision=`: a changed chat template on the Hub is not visible otherwise |
| Append-only feature cache with atomic writes and checkpoints | lost or corrupted features when a long GPU job is interrupted |
| Cache rows keyed by content (input + side text; files by path, size and modification time), not just id | stale features after you edit a record or change `text_col` |
| Bundles verified against their version hash (optional HMAC key); pickled custom heads need `allow_pickle=True` | loading corrupted or edited bundles; running code from untrusted files |
| Error on non-finite features | fp16 overflow turning into meaningless scores |

## FAQ

**Does it work with API models (OpenAI, Anthropic, Gemini)?**
No. It needs hidden states, so it runs open-weight models on your own hardware.

**Which models are supported?**
Hugging Face chat models through `HFTextAdapter` and Qwen-style VLMs through `HFVisionAdapter`. CI runs tiny random
Qwen3, Qwen4 (text) and Qwen2.5-VL models; the benchmarks use Qwen3-4B-Instruct-2507, Qwen3-8B, Qwen4-35B-A3B, Qwen3-VL-2B-Instruct,
Qwen3-VL-8B-Instruct and IBM Granite 3.3 (2B and 8B Instruct). Other model families are not tested. Please report results with the "Model support" issue
template.

**Does a bigger model help?**
A little, at a high price. Within one release (IBM Granite 3.3), going from 2B to 8B added 0.008 AUROC over five folds
(interval 0.002 to 0.014); about half of that comes from the rare `obscene` label, and without it the gain is 0.004
(interval −0.004 to 0.012). The measured full-depth GPU cost is 5.4× higher ($8.48 vs $46.08 per 1M texts, with 2B on
one T4 and 8B on two). Test on your own data before paying for a larger model.

**How much labelled data do I need?**
In the five-fold text benchmark each fold has about 5,000 training, 1,080 validation and 1,080 calibration records
in total, and each head uses the records from its own source, so per-head counts are smaller. With fewer labels accuracy drops:
counting train, validation and calibration together, a head fixed at full depth scored 0.920 mean AUROC with 48 labels
per head and 0.934 with 96 (five folds, nine labels), and small validation splits cause the problem described under
Limitations. Run `evaluate` on your
own data; its confidence intervals cover the sampling of test records, not group dependence, retraining or model selection.

**Multi-class or multi-label?**
Heads are binary. Multi-label: one head per label. Multi-class: one head per class, then take the argmax of the
calibrated probabilities (this is how the CIFAR-10 and UCF101 top-1 numbers are computed from the 10 class heads; the
CIFAR-10 `animal` head is an extra binary head, not one of the classes, and is not part of the argmax).

**How does it compare with fine-tuning?**
Over five folds, a ModernBERT-base fine-tuned per label reached 0.948 mean AUROC and a multi-task one 0.950, against
0.945 for probehead; neither difference is significant (per label: +0.003, interval −0.012 to 0.019). One encoder trained
on all five datasets at once reached 0.955 (+0.010, interval −0.001 to 0.020; +0.001 without the rare `obscene` label) and scores every label in one pass, which
is much cheaper to serve ($0.66 vs $10.92 per 1M texts on a T4). To fine-tune the backbone itself,
`ph.adapt` trains a LoRA adapter for binary text tasks (see "LoRA adaptation"). In the
[SST-2 pilot](#sst-2-sentiment-pilot-local-qwen-vs-hosted-gpt), the probe at layer 21 of frozen Qwen3-4B
classified 813 of 872 reviews correctly and skipped the last 15 decoder layers.

**What hardware do I need?**
Enough to run the model's forward pass. The benchmarks ran on one NVIDIA T4 (16 GB) in fp16 for the 4B and 2B models,
and on two T4s for the 8B models; Qwen4-35B-A3B ran in bf16 on one 96 GB GPU. Heads train on a CPU. The SST-2 pilot ran in BF16 on Apple Silicon with `mps`.

**Can I add a head later without re-running the model?**
Yes. With `extract(..., cache=...)`, new heads, new labels or a new threshold rule refit from the cached features.
Features extracted with `pooling="last+mean"` also contain `last` and `mean`. A new prompt, model or input limit needs a
new forward pass, and so does `mean` or `last+mean` if you extracted only `last`.

**Is it robust to prompt injection?**
Not specifically. The text you classify is part of the prompt. See [SECURITY.md](https://github.com/viveksinghUB/probehead/blob/main/SECURITY.md) and test on
adversarial examples before using it for moderation or abuse detection.

**Does it ship trained classifiers?**
No. You bring the model and the labels.

## Limitations

- On the rare `obscene` text label probehead (0.831 mean AUROC over five folds) trailed tuned TF-IDF (0.836) and a
  per-label fine-tuned ModernBERT (0.872). On long legal documents (ECtHR) tuned TF-IDF scored 0.935 against 0.924.
- `select_layer` breaks ties toward the cheaper layer, so on saturated tasks it can trade a few tenths of a point for
  speed. A bank runs at the depth of its deepest head: on CIFAR-10, 10 of 11 heads chose layer 14 but the bird head
  chose 28/28, so the 11-head bank runs at full depth.
- With a small validation split, many choices can reach a perfect validation score, and equal scores go to the cheapest
  layer. On the UCF101 subset (42–55 validation clips per fold), 49 of the 50 selected heads reached validation AUROC 1.000
  and chose layer 14. Over five folds the chosen heads reached 94.8% top-1 and mean F1 0.854 on test, against 98.8% and
  0.958 for a fixed full-depth head (`layer=feats.num_layers, pooling="last+mean"`); the F1 gap is significant, the top-1
  gap is not. In the earlier single-split run, in text, images and video alike, the chosen heads fell 0.02–0.03 AUROC
  behind the fixed head at the smallest validation sizes tested (about 16 texts or 24 images per head; for video, 3 clips in total, shared by all heads, with only 2–3 of the 10 heads having a positive among them). These are averages over the heads and runs that remained evaluable, not a working all-heads setup at that size. When several heads reach validation
  AUROC 1.000, use a larger validation split or fix `layer=`/`pooling=` yourself.
- The earlier single-split run removed exact duplicate texts only; the five-fold results keep near-duplicate texts
  (MinHash Jaccard ≥ 0.8) in one split. Use `group_col` on your own data where possible.
- The video benchmark calibrates on 47–53 clips per fold, so its calibration error is noisier than the others.
- Linear heads can only use what the backbone already represents.
- The input is part of the prompt, so prompt injection can try to steer the decision (see SECURITY.md).
- fp16 can overflow on some models; probehead raises an error on non-finite features. Use bf16 where the GPU
  supports it.

## LoRA adaptation

`ph.adapt()` trains a PEFT LoRA adapter for a binary text task on the `train` split. If present,
the `val` split selects the best epoch; `calib` and `test` are not used. By default, the two output
strings are inferred from the task column. Override them with `TrainConfig(extra={"label_texts":
{"0": "negative", "1": "positive"}})`. Adaptation currently supports Hugging Face causal text
models and the `attn` / `mlp` LoRA target groups.

```python
adapter = ph.adapt(
    bb, data, task="positive",
    lora=ph.LoRA(r=8, alpha=16, targets=("attn", "mlp")),
    train=ph.TrainConfig(epochs=2, output_dir="adapters/sentiment"),
)
adapted_bb = bb.with_adapter(adapter)
```

Install the LoRA extra with `pip install "probehead[lora,hf]"`.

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

## Contributing & citation

Issues and pull requests are welcome: see [CONTRIBUTING.md](https://github.com/viveksinghUB/probehead/blob/main/CONTRIBUTING.md). To cite probehead, use
[CITATION.cff](https://github.com/viveksinghUB/probehead/blob/main/CITATION.cff). Licensed under Apache-2.0.
