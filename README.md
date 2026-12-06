<div align="center">

# probehead

**Turn any LLM or VLM into a fast, calibrated, multi-head classifier.**<br>
Text · images · documents · video. One forward pass, many questions. Ships no weights.

[![CI](https://github.com/viveksinghUB/probehead/actions/workflows/ci.yml/badge.svg)](https://github.com/viveksinghUB/probehead/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![transformers](https://img.shields.io/badge/transformers-4.57%20%7C%205.x-orange)

</div>

You already have a model that *understands* your data: Qwen3, Qwen4, Llama, Qwen-VL. probehead turns it
into a production classifier without generating a single token:

1. **Prompt the model to the point of decision.** The prompt ends in `{"label": "`, so the last token's
   hidden state is the model's verdict, before it is put into words.
2. **Read that one vector** at a layer chosen by a statistical test, and stop the forward pass there.
3. **Put small calibrated heads on it**: spam, toxicity, sentiment, topic, … all from the *same* read.

```
text / image / video ──► your LLM or VLM ──► hidden state at the decision token (layer k) ──┬─► spam?        0.97
                         (frozen, cut at k)                                                 ├─► toxic?       0.03
                                                                                            ├─► positive?    0.88
                                                                                            └─► …any new head, trained on a CPU in seconds
```

<!-- RESULTS -->
> Benchmark tables (text, images, video on a free Colab T4) are being generated and will appear here.
<!-- /RESULTS -->

## Install

```bash
pip install "probehead[hf] @ git+https://github.com/viveksinghUB/probehead"
```

Requires PyTorch. Works with `transformers` 4.57+ and 5.x (Qwen4 needs ≥ 5.26).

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
`ph.Bundle.load("bundle/").predict(bb.extract(new_data, layers=[choice.layer]).at(choice.layer))`.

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
  `verify_readout` checks this identity on your model (it held to within 0.003 on Qwen2.5-VL-3B in fp16).
- **The decision forms before the last layer.** `select_layer` fits the same head at several depths and
  keeps the cheapest one whose paired-bootstrap 95% lower bound of ΔAUROC is ≥ −0.005 versus full depth.
  Because decoders are causal, one pass with hooks gives every depth at once, and the forward pass stops at the
  deepest layer you need.
- **Pooling is a choice, made on validation.** `pooling="last"` reads the decision token, `"mean"` averages
  every token, `"last+mean"` keeps both. Which wins depends on the task and prompt, so the benchmarks pick it
  per head on the validation split (never on test) and report every variant.

## Guard rails (the boring part that makes numbers trustworthy)

| Guard | What it prevents |
|---|---|
| Four splits, one job each (train / val / calib / test) and a warning when test is reopened | tuning on the numbers you report |
| `group_col` leakage check | reposts or near-duplicates on both sides of a split |
| Platt with smoothed targets, threshold in the middle of tied gaps | saturated probabilities and missed positives on easy tasks |
| `BackboneID` (model + revision + prompt + frames + dtype + LoRA hash) on caches, heads and bundles | heads silently running on the wrong model or prompt |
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
| Calibration + per-head thresholds | ✅ | – | – | – | – |
| Readout verified against generation | ✅ | – | – | – | – |
| GPU training needed | no (heads on CPU) | no | no | yes | yes (small) |

Related research: *Decoder-as-a-Probe* (an LVLM decoder linearised into a prompt-programmable probe) and work
showing that prompt conditioning makes the LVLM last token beat the vision backbone for few-shot classification.

## Limitations

- Easy, label-rich text tasks (spam) are also solved by TF-IDF; probehead's edge is on semantic tasks, many
  heads at once, and images/video. The benchmark tables show both.
- Linear heads read what the backbone already represents. If a concept isn't there, add LoRA (`ph.adapt`,
  coming in 0.2) or use a bigger model.
- fp16 can overflow on some models; prefer bf16 where the GPU supports it (the library raises a clear error).
- Qwen4 vision needs `trust_remote_code=True` (Qwen's processor isn't in transformers yet). Only text Qwen4
  is covered by CI.

## Roadmap

- 0.2: `ph.adapt()` LoRA training (decision and decision+reason targets) with frozen-vs-adapted comparison.
- Audio adapter (Qwen2-Audio / Qwen-Omni), nested CV for small label sets, cascades, an agent tool schema.

## Contributing & citation

See [CONTRIBUTING.md](CONTRIBUTING.md). If probehead helps your work, please cite it via [CITATION.cff](CITATION.cff).
Apache-2.0.
