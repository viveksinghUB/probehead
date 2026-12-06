<div align="center">

# probehead

**Turn any LLM or VLM into a fast, calibrated, multi-head classifier.**<br>
Text · images · documents · video. One forward pass, many questions. Ships no weights.

[![CI](https://github.com/viveksinghUB/probehead/actions/workflows/ci.yml/badge.svg)](https://github.com/viveksinghUB/probehead/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/viveksinghUB/probehead/blob/main/LICENSE)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![transformers](https://img.shields.io/badge/transformers-4.57%20%7C%205.x-orange)

</div>

You already have a model that *understands* your data: Qwen3, Qwen4, Llama, Qwen-VL. probehead turns it
into a production classifier without generating a single token:

1. **Prompt the model to the point of decision.** The prompt ends in `{"label": "`, so the last token's
   hidden state is the model's verdict, before it is put into words.
2. **Read that one vector** at a layer chosen by a statistical test, and stop the forward pass there.
3. **Put small calibrated heads on it**: spam, toxicity, sentiment, topic, … all from the *same* read.

Illustrative:

```
text / image / video ──► your LLM or VLM ──► hidden state at the decision token (layer k) ──┬─► spam?        0.97
                         (frozen, cut at k)                                                 ├─► toxic?       0.03
                                                                                            ├─► positive?    0.88
                                                                                            └─► …any new head, trained on a CPU in seconds
```

<!-- GLANCE -->
## At a glance

Free Colab T4, public data, test split used once. Cost assumes $0.35/h (GCP on-demand T4).

| task | probehead | best baseline | zero-shot, same model (calibrated) | serving cost, all heads |
|---|---|---|---|---|
| **Text**: 11 heads from one `Qwen3-4B-Instruct-2507` pass (spam ×2, toxicity ×4, sentiment, 4 topics); AUROC · F1 · ECE↓ | **0.957** · **0.855**\* · **0.034**\* | TF-IDF + LR: 0.896 · 0.743\* · 0.043\* | 0.888 · 0.724\* · 0.052\* | layer 36/36: $7.77 per 1M |
| **Images**: CIFAR-10 (10 classes, 1782 training items, 429 test) with `Qwen3-VL-2B-Instruct` | 98.1% top-1 · F1 0.978 · ECE 0.013 | CLIP ViT-L/14 probe: 96.5% top-1 · F1 0.952 · ECE 0.011 | **98.6%** top-1 · F1 0.955 · ECE 0.012 | layer 28/28: $3.11 per 1M |
| **Video**: UCF101 subset (10 classes, 255 training items, 75 test) with `Qwen3-VL-2B-Instruct` | **100.0%** top-1 · F1 0.923 · ECE 0.078 | CLIP ViT-L/14 probe: **100.0%** top-1 · F1 0.963 · ECE 0.061 | 92.0% top-1 · F1 0.894 · ECE 0.065 | layer 14/28: $7.63 per 1M |

\* Text: the `obscene` head's zero-shot F1/ECE are pending, so the starred means leave `obscene` out for every method (same heads in every column). A rerun on a Kaggle T4 (2026-12-07) reproduced the raw scores exactly, but calibration flattened this head's scores to a constant (AUROC 0.5), which the calibrator should never do; under investigation. AUROC/PR-AUC here are ranking-only (raw scores); ECE/F1 pending the fix.

- **One read, many heads:** the 11 text heads share one forward pass ($7.77 per 1M texts for all of them). A deployment that only needs sms_spam, email_spam, news_sports reads layer 18/36: 2.0× faster, $3.89 per 1M.
- **Readout check** (`verify_readout`, generation's P(YES) vs the linear read-out, max abs diff on 16 test items): Text (Qwen3-4B-Instruct-2507) 0.0003, Images (Qwen3-VL-2B-Instruct) 0.0037, Video (Qwen3-VL-2B-Instruct) 0.0008.
- **Where probehead loses (text):** `sms_spam` AUROC: TF-IDF + LR 0.994 vs 0.986; `obscene` AUROC: TF-IDF + LR 0.911 vs 0.892.
- **Where probehead loses (images):** top-1: zero-shot, same model (calibrated) 98.6% vs 98.1%.
- **Where probehead loses (video):** `is_BalanceBeam` AUROC: CLIP ViT-L/14 probe 1.000, zero-shot, same model (calibrated) 1.000 vs 0.979; mean F1: CLIP ViT-L/14 probe 0.963 vs 0.923; mean ECE (lower is better): CLIP ViT-L/14 probe 0.061 vs 0.078; mean ECE (lower is better): zero-shot, same model (calibrated) 0.065 vs 0.078.
<!-- /GLANCE -->

<!-- RESULTS -->
## Results (free Colab T4)

Public datasets, deterministic splits, every choice (pooling, layer, C, calibration, threshold) made on validation/calibration data; test is used once. Cost assumes $0.35/h for a T4. Full per-head tables: [benchmarks/RESULTS.md](https://github.com/viveksinghUB/probehead/blob/main/benchmarks/RESULTS.md). Raw numbers: `benchmarks/results/*.json`.

### Text: 11 heads, one forward pass · `Qwen/Qwen3-4B-Instruct-2507`

8960 items · test 1208 · prompt *"Read the following text and classify it."*

| method | mean AUROC | mean F1 | mean ECE ↓ |
|---|---|---|---|
| probehead (val-selected) | 0.957 | 0.855\* | 0.034\* |
| decision token, full depth | 0.947 | 0.832\* | 0.037\* |
| mean-pool, full depth | 0.949 | 0.855\* | 0.035\* |
| token + mean-pool, full depth | 0.955 | 0.835\* | 0.037\* |
| TF-IDF + LR | 0.896 | 0.743\* | 0.043\* |
| zero-shot, same model (calibrated) | 0.888 | 0.724\* | 0.052\* |

\* mean F1 covers the 10 heads every method has; `obscene` left out of all rows. Why: A rerun on a Kaggle T4 (2026-12-07) reproduced the raw scores exactly, but calibration flattened this head's scores to a constant (AUROC 0.5), which the calibrator should never do; under investigation. AUROC/PR-AUC here are ranking-only (raw scores); ECE/F1 pending the fix.
\* mean ECE covers the 10 heads every method has; `obscene` left out of all rows. Why: A rerun on a Kaggle T4 (2026-12-07) reproduced the raw scores exactly, but calibration flattened this head's scores to a constant (AUROC 0.5), which the calibrator should never do; under investigation. AUROC/PR-AUC here are ranking-only (raw scores); ECE/F1 pending the fix.

| read at layer | heads whose val-chosen layer this is | items/s | ms/item | speed-up | $ per 1M items (T4) |
|---|---|---|---|---|---|
| 18 / 36 | sms_spam (mean), email_spam (mean), news_sports (last+mean) | 25.0 | 40.0 | 2.01× | $3.89 |
| 25 / 36 | toxic (mean), insult (mean) | 17.9 | 55.9 | 1.44× | $5.43 |
| 29 / 36 | obscene (last+mean), positive (last) | 15.5 | 64.7 | 1.24× | $6.29 |
| 32 / 36 | news_scitech (mean) | 14.1 | 71.2 | 1.13× | $6.92 |
| 36 / 36 | identity_attack (mean), news_world (last+mean), news_business (mean) | 12.5 | 79.9 | 1.00× | $7.77 |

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
| 14 / 28 | is_airplane (last), is_automobile (last), is_cat (mean), is_deer (mean), is_dog (mean), is_frog (mean), is_horse (last), is_ship (mean), is_truck (mean), animal (last) | 42.1 | 23.8 | 1.33× | $2.31 |
| 28 / 28 | is_bird (last) | 31.3 | 32.0 | 0.99× | $3.11 |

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

<!-- /RESULTS -->

## Install

```bash
pip install "probehead[hf]"          # or: pip install "probehead[hf] @ git+https://github.com/viveksinghUB/probehead"
```

Requires PyTorch ≥ 2.6 (safe `torch.load` defaults). Tested with `transformers` 4.57 and 5.26 on Python 3.10–3.13 (Qwen4 needs ≥ 5.26).

## Quickstart: one backbone, many heads (text)

```python
import probehead as ph

data = ph.Dataset.from_csv("messages.csv")          # columns: id, input, split, spam, toxic, ...
# split ∈ {train, val, calib, test}; leave a label empty where it's unknown

bb = ph.Backbone("Qwen/Qwen3-4B-Instruct-2507",
                 ph.Prompt("Read the following text and classify it.", answer_opener='{"label": "'),
                 dtype="bf16")                       # "fp16" on T4s

print(bb.verify_readout(data, "YES", "NO"))          # proves we read the decision point
feats = bb.extract(data, layers="auto", cache="feats/")

choice = ph.select_layer(feats, data, task="spam")   # cheapest layer that's no worse than full depth
print(choice.report())

bank = ph.HeadBank(feats, data, layer=choice.layer)
bank.add("spam").add("toxic", threshold={"precision": 0.9}).add("positive")
bank.fit()                                           # CPU, seconds: C on val, Platt + threshold on calib
print(bank.evaluate("test"))                         # AUROC ± CI, PR-AUC vs base rate, ECE, P/R/F1

bank.export("bundle/", backbone=bb)                  # versioned, no pickle for linear heads
```

Serving: `bb.truncate(choice.layer)` drops the unused layers (less memory, faster), and
`ph.Bundle.load("bundle/").predict(bb.extract(new_data, layers=[choice.layer]))`.
`predict` takes `Features` (or one layer's `FeatureView`) so it can check the backbone, layer and pooling;
a bare array needs `unsafe=True`.

### Each head picks its own layer and pooling

Extract once with `pooling="last+mean"` at the candidate layers; every head reads its own slice of that pass.
`"auto"` chooses on validation (the same rule the benchmarks use).

```python
bb = ph.Backbone(model, prompt, pooling="last+mean")
feats = bb.extract(data, layers="auto", cache="feats/")
bank = (ph.HeadBank(feats, data)
        .add("spam", layer="auto", pooling="auto")     # cheapest good layer, best pooling, on val
        .add("toxic", layer=18, pooling="mean")
        .fit())
bank.export("bundle/", backbone=bb)
b = ph.Bundle.load("bundle/")
b.predict(bb.extract(new_data, layers=b.layers))       # one pass serves every head
```

Bundles carry a version hash that catches corrupted or edited files. It is a checksum, not a signature;
for that, pass a secret: `bank.export(path, key=secret)` and `Bundle.load(path, key=secret)` (HMAC-SHA256).

### Images, documents and video

Same API, with a VLM. `input` can be a PIL image, an image path, a list of frames, a `T×H×W×3` array or a
video file; `text_col` adds a caption or transcript to the prompt.

```python
bb = ph.Backbone("Qwen/Qwen3-VL-2B-Instruct", ph.Prompt("Watch the video and classify it."),
                 modality="vision", frames=8, dtype="bf16")
```

### Qwen4

```python
bb = ph.Backbone("Qwen/Qwen4-35B-A3B", prompt, dtype="bf16")    # text: no remote code needed
bb = ph.Backbone("Qwen/Qwen4-35B-A3B", prompt, modality="vision",
                 adapter_options={"trust_remote_code": True})   # images/video: Qwen's own processor
```

Qwen4's hyper-connections give each layer four residual streams; probehead reads all of them
(features are 4 × hidden size). This is covered by the test suite with a tiny random Qwen4.

## Why it works

- **Generation already is a linear head.** P(YES) over {YES, NO} = σ((w_YES − w_NO) · h). probehead
  re-fits that head on your labels, calibrates it, and adds as many more as you like.
  `verify_readout` checks this identity on your model (results for the benchmark models are listed above).
- **The decision forms before the last layer.** `select_layer` fits the same head at several depths and
  keeps the cheapest one whose paired-bootstrap 95% lower bound of ΔAUROC is ≥ −0.005 versus full depth.
  Because decoders are causal, one pass with hooks gives every depth at once, and the forward pass stops at the
  deepest layer you need.
- **Pooling is a choice, made on validation.** `pooling="last"` reads the decision token, `"mean"` averages
  every token, `"last+mean"` keeps both. Which wins depends on the task and prompt, so the benchmarks pick it
  per head on the validation split (never on test) and report every variant; `HeadBank` does the same with
  `pooling="auto"`.

## Guard rails (the boring part that makes numbers trustworthy)

| Guard | What it prevents |
|---|---|
| Four splits, one job each (train / val / calib / test) and a warning when test is reopened | tuning on the numbers you report |
| `group_col` leakage check | reposts or near-duplicates on both sides of a split |
| Platt with smoothed targets, threshold in the middle of tied gaps | saturated probabilities and missed positives on easy tasks |
| `BackboneID` (model + revision + prompt + frames + dtype + pooling + adapter options + LoRA hash) on caches, heads and bundles | heads silently running on the wrong model, prompt or settings (pin `revision=` too: a chat template changed on the Hub isn't visible otherwise) |
| Atomic, append-only feature cache with checkpoints | lost or corrupted features when a long GPU job is interrupted |
| Bundles verified against their version hash (optional HMAC key); pickled custom heads need `allow_pickle=True` | corrupted or edited bundles (edits by anyone without the key, if you sign) and code execution from untrusted files |
| Feature cache rows keyed by content (input + side text), not just id | stale features after you edit a record or change `text_col` |
| Non-finite feature check | fp16 overflow turning into garbage scores |
| Truncation test: cut model == cached layer-k features | serving a different model than you evaluated |

## How it compares

Linear probes on LLM hidden states are well known; probehead's contribution is packaging them for
**shipping multimodal classifiers**, not inventing probing.

| | probehead | [lmprobe](https://pypi.org/project/lmprobe/) | research probing tools (TransformerLens, nnsight, lm_probe) | HF `*ForSequenceClassification` | [SetFit](https://github.com/huggingface/setfit) |
|---|---|---|---|---|---|
| Goal | production classifiers | text safety monitoring | interpretability | fine-tune one task | few-shot text |
| Modalities | text, image, doc, video | text | mostly text | per model | text |
| Many heads from one forward pass | ✅ | – | – | one model per task | one model per task |
| Layer selection with a significance test + real truncation | ✅ | layer sweep / auto | analysis only | – | – |
| Calibration + per-head thresholds | ✅ (Platt + rules) | probability calibration for its SVM probe; no threshold rules | – | – | – |
| Readout verified against generation | ✅ | – | – | – | – |
| GPU training needed | no (heads on CPU) | no | no | yes | yes (small) |

Related research: *Decoder-as-a-Probe* (an LVLM decoder linearised into a prompt-programmable probe) and work
showing that prompt conditioning makes the LVLM last token beat the vision backbone for few-shot classification.

## FAQ

**Does it work with API models (OpenAI, Anthropic, Gemini)?**
No. It needs hidden states, so it runs open-weight models locally or on your GPU.

**Which models are supported?**
Any Hugging Face chat model through `HFTextAdapter`, and Qwen-style VLMs through `HFVisionAdapter`. The test suite
runs Qwen3, Qwen4 (MoE, text) and Qwen2.5-VL; the benchmarks use Qwen3-4B and Qwen3-VL-2B. Other families (Llama,
Gemma, Mistral) should work through the text adapter but aren't in CI yet. Reports are welcome via the
"Model support" issue template.

**How much labelled data do I need?**
In the benchmarks each text head trained on roughly 900–1,800 examples, the CIFAR-10 heads on 1,782 images
and the UCF101 heads on 255 clips (10 classes).
Linear heads on a large model need far less data than fine-tuning, but there's no learning-curve study yet. Run
`select_layer` and `evaluate` on your own data: the confidence intervals tell you whether you have enough.

**Multi-class or multi-label?**
Heads are binary. Multi-label: one head per label. Multi-class: one head per class and take the argmax of the
calibrated probabilities (that's how the CIFAR-10 and UCF101 top-1 numbers are computed).

**How does it compare with fine-tuning the model?**
Not benchmarked yet. Fine-tuning (LoRA, or `*ForSequenceClassification`) trains one model per task on a GPU;
probehead trains every head on a CPU in seconds from one shared, frozen read. LoRA adaptation (`ph.adapt`) and a
head-to-head comparison are planned for 0.2.

**What hardware do I need?**
Whatever runs the model's forward pass. The benchmarks ran on a free Colab T4 (16 GB) with a 4B text model and a
2B VLM in fp16. Use `dtype="bf16"` on Ampere or newer GPUs. CPU works for small models and for the tests. Apple
`mps` isn't tested.

**Can I add a head later without re-running the model?**
Yes. Features are cached (`extract(..., cache=...)`), so new heads, new labels or a new threshold rule refit on a
CPU in seconds. Only a new prompt, model or pooling needs a new forward pass.

**Is it robust to adversarial or prompt-injection inputs?**
Not specifically. The text you classify sits inside the prompt. See [SECURITY.md](https://github.com/viveksinghUB/probehead/blob/main/SECURITY.md)
for mitigations, and test on adversarial examples before using it for moderation or abuse detection.

**Does it ship trained classifiers?**
No weights or bundles are shipped. You bring the model and the labels.

## Limitations

- Easy, label-rich text tasks (spam) are also solved by TF-IDF, and for scene-level video/image labels a CLIP
  probe (a much smaller model) is a strong baseline (it won on our small UCF101 subset). probehead's edge is semantic tasks
  and many heads from one read. The benchmark tables show every comparison.
- Validation selection breaks ties toward the cheaper layer, so on saturated tasks it can trade a few tenths of
  a point for speed. A bank runs at the depth of its deepest head: on CIFAR-10, 10 of 11 heads chose layer 14
  but the bird head chose 28/28, so the full 11-head system runs at full depth.
- The text benchmark removes exact duplicate texts only; Civil Comments has near-duplicates, which can make
  every method's text scores slightly optimistic. Use `group_col` for your own data when you can.
- Small calibration sets give noisier probabilities (the video benchmark calibrates on 30 clips; compare its ECE with the other benchmarks).
- Linear heads read what the backbone already represents. If a concept isn't there, add LoRA (`ph.adapt`,
  coming in 0.2) or use a bigger model.
- Inputs to classify are part of the prompt, so prompt injection can try to steer the decision; test on
  adversarial data for safety-critical uses (see SECURITY.md).
- fp16 can overflow on some models; prefer bf16 where the GPU supports it (the library raises a clear error).
- Qwen4 vision needs `trust_remote_code=True` (Qwen's processor isn't in transformers yet). Only text Qwen4
  is covered by CI.

## Roadmap

- 0.2: `ph.adapt()` LoRA training (decision and decision+reason targets) with frozen-vs-adapted comparison.
- Audio adapter (Qwen2-Audio / Qwen-Omni), nested CV for small label sets, cascades, an agent tool schema.

## Contributing & citation

See [CONTRIBUTING.md](https://github.com/viveksinghUB/probehead/blob/main/CONTRIBUTING.md). If probehead helps your work, please cite it via [CITATION.cff](https://github.com/viveksinghUB/probehead/blob/main/CITATION.cff).
Apache-2.0.
