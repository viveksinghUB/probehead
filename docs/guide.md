# probehead guide

Start with the [README](../README.md). This page covers serving, other model types, LoRA, how it works,
limitations and common questions.

## Versions, pinning and a quick check

PyTorch ≥ 2.6 is installed with probehead. CI runs Python 3.10–3.12 with `transformers` 4.57 and Python 3.12–3.13 with
`transformers` ≥ 5.26; versions between those two are untested.

Pin the model to a commit, so neither its weights nor its chat template can change under your heads:

```python
from huggingface_hub import model_info

rev = model_info("Qwen/Qwen3-4B-Instruct-2507").sha       # store this value
bb = ph.Backbone("Qwen/Qwen3-4B-Instruct-2507", prompt, revision=rev, dtype="bf16")
print(bb.verify_readout(data, "YES", "NO"))               # checks the generation path, not the extracted features
```

## Choosing layers, splits and thresholds

The main text benchmark result uses `layer="auto"` and `pooling="auto"` for each head, with `select_n_boot=300` for the layer-selection bootstrap (the default is 1000;
it is slower and may pick slightly different layers), except for the input limit: the 11-label benchmark also passed
`adapter_options={"max_input_tokens": 256}` to `Backbone`, and the default is 512. The README example uses a simpler alternative, one shared layer for every head:
`ph.HeadBank(feats, data, layer=k)` and `add(name)`; a head can also take a fixed `layer=18, pooling="mean"`.

What each split is for: **train** fits the heads, **val** picks settings (layer, pooling, regularisation),
**calib** calibrates probabilities and sets thresholds, **test** reports the result. Every head needs both classes
in train, val and calib (`fit` raises otherwise). The default threshold maximises F1 on calib. To target a precision
or recall instead, pass `threshold={"precision": 0.9}` (or `{"recall": ...}`) to `add`; if no threshold reaches the
target on calib, `fit` raises `ValueError`, and because `fit` is all-or-nothing, none of the requested heads is updated. A `HeadBank` warns when its test split is evaluated more than
once; the count is per `HeadBank` object, so a new bank starts again at zero.

Calibration and thresholds reflect the class prevalence, the inputs and the label definitions of the calib sample. If you
balance or subsample your data, use a deployment-representative calib split; a precision target met on calib is not a
production guarantee (see [a measured example](benchmarks.md#a-head-on-data-from-another-source)).

## Serve a bundle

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

## Images and video

Same API with a vision-language model (`modality="vision"`). `input` can be a PIL image, an `H×W×3` array, an
image path, a list of frames, a `T×H×W×3` array or a video file (`.mp4`, `.mov`, `.avi`, `.webm`, `.mkv`, `.m4v`;
frames are sampled evenly). `text_col` adds a caption or transcript to the prompt.

```python
bb = ph.Backbone("Qwen/Qwen3-VL-2B-Instruct", ph.Prompt("Watch the video and classify it."),
                 modality="vision", frames=8, dtype="bf16")
```

## Models larger than one GPU

`device="auto"` spreads the model over the available GPUs. The 8B benchmarks ran this way on two T4s.

```python
bb = ph.Backbone("Qwen/Qwen3-8B", prompt, dtype="fp16", device="auto")
```

## Qwen4 (text)

```python
bb = ph.Backbone("Qwen/Qwen4-35B-A3B", prompt, dtype="bf16", device="auto")
```

Needs `transformers` ≥ 5.26. In the `transformers` Qwen4 implementation each layer outputs several residual
streams; probehead reads all of them, so features are wider than the hidden size. CI covers Qwen4 text with a tiny
random model. The released checkpoint was benchmarked on three text datasets (see [benchmarks](benchmarks.md)) in bf16 on one 96 GB GPU,
with its 41 GB n-gram table kept in system RAM by [`benchmarks/paper/qwen4_place.py`](https://github.com/viveksinghUB/probehead/blob/main/benchmarks/paper/qwen4_place.py). Qwen4 image and video input is not tested.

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

## How it works, in detail

- **Generation is a linear read-out.** For a YES/NO answer, P(YES | YES or NO) = σ((w_YES − w_NO) · h / s), where
  h is the final hidden state after the model's final norm (norm(h_L), with h_L the residual after the last layer),
  w are rows of the output embedding, and s is the model's logit scale where it has one (Granite; otherwise s = 1).
  The output layer's bias is assumed to be zero. `verify_readout` checks this identity on your model. The heads
  themselves are fit on a different vector: the raw residual after layer k (before the final norm), pooled over the answer token, all tokens, or both.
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
| Backbone key (model, revision, prompt, frames, dtype, pooling, adapter options such as `max_input_tokens`, registered adapter, LoRA hash) on caches, heads and bundles | heads running on a different model, prompt or settings. Also pin `revision=`: a changed chat template on the Hub is not visible otherwise |
| Append-only feature cache with atomic writes and checkpoints | lost or corrupted features when a long GPU job is interrupted |
| Cache rows keyed by content (input + side text; files by path, size and modification time), not just id | stale features after you edit a record or change `text_col` |
| Bundles verified against their version hash (optional HMAC key); pickled custom heads need `allow_pickle=True` | loading corrupted or edited bundles; running code from untrusted files |
| Error on non-finite features | fp16 overflow turning into meaningless scores |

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
`ph.adapt` trains a LoRA adapter for binary text tasks (see [LoRA adaptation](#lora-adaptation)). In the
[SST-2 pilot](benchmarks.md#sst-2-sentiment-pilot-local-qwen-vs-hosted-gpt), the probe at layer 21 of frozen Qwen3-4B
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
