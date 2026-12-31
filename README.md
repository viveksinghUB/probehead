<div align="center">

# probehead

**Turn an open-weight LLM or VLM into many calibrated classifiers, from one forward pass.**<br>
Text · images · video · Apache-2.0

[![CI](https://github.com/viveksinghUB/probehead/actions/workflows/ci.yml/badge.svg)](https://github.com/viveksinghUB/probehead/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/viveksinghUB/probehead/blob/main/LICENSE)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![transformers](https://img.shields.io/badge/transformers-4.57%20%7C%20%E2%89%A55.26-orange)

</div>

Pick a Hugging Face model and bring labelled examples. probehead reads the model's hidden state at the point where it
would answer, and fits a small calibrated classifier (a "head") for each label. All heads share one forward pass. If you
save the extracted features, adding a label for the same inputs later needs no GPU.

```
text / image / video ──► your LLM or VLM ──► hidden state at the answer token (layer k) ──┬─► head: spam
                         (frozen, can be cut at k)                                        ├─► head: toxic
                                                                                          ├─► head: positive
                                                                                          └─► … add heads without re-running the model
```

## Install

```bash
pip install "probehead[hf]"
```

Python ≥ 3.10. Real models need a GPU or Apple Silicon in practice; the demo below needs neither.

## Try it (no GPU, no download)

```python
import probehead as ph
from probehead.adapters.toy import make_toy_dataset

data = make_toy_dataset(600)                              # synthetic data, labels "eligible" and "promo"
bb = ph.Backbone("toy/causal-tiny", ph.Prompt("Classify this."), dtype="fp32")
feats = bb.extract(data, progress=False)                  # one forward pass, several layers
bank = ph.HeadBank(feats, data, layer=feats.num_layers).add("eligible").add("promo").fit()
print(bank.evaluate("test"))                              # AUROC with interval, ECE, precision, recall, F1
```

## Use your own data

You need a CSV with `id`, `input`, `split` and one 0/1 column per label (leave unknown labels empty):

```python
import probehead as ph

data = ph.Dataset.from_csv("messages.csv")                # id, input, split, spam, toxic

bb = ph.Backbone("Qwen/Qwen3-4B-Instruct-2507",
                 ph.Prompt("Read the following text and classify it.", answer_opener='{"label": "'),
                 pooling="last+mean",
                 dtype="bf16")                            # "fp16" on GPUs without bf16, such as a T4
feats = bb.extract(data, cache="feats/")                  # the slow step; cached for later labels

bank = ph.HeadBank(feats, data, layer=feats.num_layers)   # every head reads the last layer
bank.add("spam")
bank.add("toxic", threshold={"precision": 0.9})
bank.fit()
print(bank.evaluate("test"))
bank.export("bundle/", backbone=bb)
```

Start with this fixed setup. `bank.add("spam", layer="auto", pooling="auto")` chooses the layer and pooling for each label
on `val` instead. In our text benchmarks that was not significantly more accurate, and with about 50 labelled examples per
label it was worse. It can pick an earlier layer, but the model still has to run up to the deepest layer any head reads.

| Split | Used for |
|---|---|
| `train` | fitting the heads |
| `val` | choosing regularisation, and layer and pooling if set to `auto` |
| `calib` | calibrating probabilities and setting thresholds; make it look like your real traffic |
| `test` | the final score, ideally once |

Each label needs positive and negative examples in `train`, `val` and `calib`. For production, also pass
`revision="<commit>"` to `Backbone`, so the model can't change under your heads.

## Serve it

```python
bundle = ph.Bundle.load("bundle/")
bb = ph.Backbone(**bundle.backbone_kwargs())
bundle.check_backbone(bb)                                 # raises if this is not the model the heads were fit on
bb.truncate(max(bundle.layers))                           # drop layers no head reads

new = ph.Dataset.from_csv("new.csv")                      # id, input
out = bundle.predict(bb.extract(new, layers=bundle.layers))
out["spam"]["p"], out["spam"]["decision"]                 # calibrated probability, yes/no
```

Images and video work the same way with a vision-language model: see the [guide](https://github.com/viveksinghUB/probehead/blob/main/docs/guide.md#images-and-video).

## Should you use it?

**Yes, if** you have many labels on the same inputs, labels that change, few labelled examples, or labels that depend on
meaning rather than keywords.

**Be careful with probabilities when labels are few.** With about 50 labelled examples per label, the heads can rank inputs
well, but their probabilities are not reliable, even after calibration. Check them on held-out data before you rely on them.

**Probably not, if** you have a fixed set of labels, plenty of labelled data and high volume. A small fine-tuned encoder is
about as accurate and much cheaper to run. probehead also can't use API-only models, because it needs hidden states.

<!-- SUMMARY -->
| 11 text labels, 5 test folds | Mean AUROC |
|---|---|
| **probehead**, `Qwen3-4B-Instruct-2507` | 0.945 |
| ModernBERT-base, fine-tuned, one model for all five datasets | 0.955 |
| ModernBERT-base, fine-tuned, one model per dataset | 0.950 |
| `bge-large` embeddings + the same heads | 0.936 |
| TF-IDF (tuned) | 0.903 |
| Zero-shot prompt, same Qwen model | 0.884 |
<!-- /SUMMARY -->

The probehead row uses `auto`; the fixed setup scores 0.944. The differences between that row, ModernBERT and `bge-large`
are not statistically significant. Costs, images, video, safety datasets and the cases where probehead loses are in the [benchmarks](https://github.com/viveksinghUB/probehead/blob/main/docs/benchmarks.md).

## Learn more

- [Guide](https://github.com/viveksinghUB/probehead/blob/main/docs/guide.md): layers and thresholds, serving, images and video, large models, LoRA, limitations, FAQ
- [Benchmarks](https://github.com/viveksinghUB/probehead/blob/main/docs/benchmarks.md): every result, with intervals and costs
- [Changelog](https://github.com/viveksinghUB/probehead/blob/main/CHANGELOG.md) · [Security](https://github.com/viveksinghUB/probehead/blob/main/SECURITY.md) · [Contributing](https://github.com/viveksinghUB/probehead/blob/main/CONTRIBUTING.md) · [Cite](https://github.com/viveksinghUB/probehead/blob/main/CITATION.cff)

Licensed under Apache-2.0.
