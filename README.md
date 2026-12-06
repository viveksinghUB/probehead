# probehead

Build and validate a fast, calibrated, multi-head video classifier on top of a
vision-language model **you choose**. The library ships no weights: you bring the
model and the labels, and it gives you the recipe plus the evidence that it works.

**The idea.** Prompt the VLM so that the last prompt token is where it is about to
answer (`... {"decision": "`). Read that token's hidden state at a chosen layer,
skip the rest of the model, and put small calibrated heads on top. One prefill
pass answers many questions, with no decoding, and new questions train on a CPU in seconds.

```python
import probehead as so

bb = so.Backbone("Qwen/Qwen2.5-VL-7B-Instruct",
                 so.Prompt(question="Is this video eligible for the feed?"),
                 frames=6, dtype="bf16")

data = so.Dataset.from_csv("labels.csv", video_col="path", text_col="transcript",
                           split_col="split", group_col="asset_id")   # train/val/calib/test

feats = bb.extract(data, layers="auto", cache="feats/")        # GPU, once per video
choice = so.select_layer(feats, data, task="eligible")         # cheapest layer that's no worse
print(choice.report())

bank = so.HeadBank(feats, data, layer=choice.layer)
bank.add("eligible", threshold="f1")
bank.add("suggestive", threshold={"precision": 0.90})
bank.add("eligible_mlp", task="eligible", head=so.SklearnHead(MLPClassifier()))
bank.fit()                                                      # CPU: C on val, Platt + τ on calib
print(bank.evaluate("test"))                                    # AUROC ± CI, PR-AUC vs base rate, ECE, P/R/F1

bank.export("bundle/", backbone=bb)
```

## What each step does

| Step | What happens | Guard rails |
|---|---|---|
| `Dataset` | Four splits, each with one job: train fits, val chooses, calib calibrates, test reports | Raises `LeakageError` if a group (e.g. a reposted asset) is in two splits |
| `Backbone.extract` | One forward pass per video; hidden state of the last prompt token at every candidate layer | Cache keyed by backbone id; only missing videos are recomputed |
| `select_layer` | Fits the same head at each layer and compares it with full depth on val | Paired bootstrap; a layer passes only if the 95% lower bound of ΔAUROC ≥ −margin |
| `HeadBank.fit` | Standardize → L2 logistic regression (C chosen on val) → Platt on calib → threshold rule on calib | Warns when the best C is at the grid edge, or when train and calib base rates differ |
| `HeadBank.evaluate` | AUROC with bootstrap CI, PR-AUC next to the base rate, ECE, precision/recall/F1 at τ, share of borderline cases | Warns each time the test split is reopened |
| `export` / `Bundle` | Manifest + folded head weights + version hash; `predict` returns p, decision, margin, borderline, and a policy (any fired, top reason, soft-OR) | Refuses features from another backbone (`BackboneMismatch`) or layer |

## Backbone identity (why LoRA can't silently break things)

A `BackboneID` covers the base model, revision, prompt, frame count, dtype and
**LoRA adapter hash**. Feature caches, head banks and bundles are stamped with its key.
`bb.with_adapter(ref)` creates a new key, so heads fit on the frozen base won't run on
adapted features: you re-extract, refit and compare.

```python
ref = so.load_adapter("my_peft_adapter/")      # trained elsewhere for now
bb2 = bb.with_adapter(ref)
f2 = bb2.extract(data, layers=[choice.layer], cache="feats/")
print(so.compare(feats.at(choice.layer), f2.at(choice.layer), data, "eligible",
                 names=("frozen", "lora")))   # paired bootstrap on val
```

`so.adapt(bb, data, target="decision" | "decision+reason", lora=so.LoRA(r=16, alpha=32))`
has a fixed interface and validates its arguments, but raises `NotImplementedError` until v0.2.

## Models

| Model id prefix | Adapter | Status |
|---|---|---|
| `toy/...` | tiny causal transformer, CPU | tested; used by the test suite |
| `Qwen/...VL...` | `adapters/qwen_vl.py` (transformers + optional PEFT) | **written, not yet run on GPU** |

To add a model family, subclass `so.ModelAdapter` (`load` + `readout`) and call
`so.register_adapter(matches, factory)`.

## Install & test

```bash
pip install -e ".[dev]"          # core + pytest
pip install -e ".[qwen,lora]"    # real models
pytest -q                        # 12 tests, ~10 s on CPU
python examples/quickstart_toy.py
```

## Roadmap

**v0.1, first GPU run (next)**
- Run the Qwen adapter: check shapes, left padding and the readout position.
- **Readout equivalence check:** a head initialised from the LM head's `w_FAIL − w_PASS`
  must reproduce generation's p_fail. That proves the readout is correct.
- Batch-1 vs batched consistency in bf16; run heads in fp32.
- `truncate(model, layer)` for serving that actually stops at the chosen layer
  (respecting hybrid-attention layer patterns), verified against cached features.
- Zero-shot generation baseline in the report, so users see what the heads add.

**v0.2: LoRA**
- `adapt()` on PEFT: decision target, single GPU, 7–9B models, cost estimate up front.
- `compare()` report built in: frozen vs adapted.

**v0.3**
- Reason targets, multi-GPU, warm start, merging adapters for serving.
- Small-data mode (nested group CV when four splits are too small).
- Near-duplicate audit (MD5 + dHash on frames, transcript hashes).
- Cascades and an agent tool schema.

## Not included

Weights, data, or prompts from any production system.
