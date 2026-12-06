# Changelog

## 0.1.0 (2026-12-06)

First public release. Benchmarks (text, CIFAR-10, UCF101) in `benchmarks/`.

- `Backbone` for any Hugging Face text LLM (`HFTextAdapter`) or VLM (`HFVisionAdapter`: images,
  documents and video). Tested architectures: Qwen3, Qwen4 (MoE, hyper-connections), Qwen2.5-VL, Qwen3-VL.
  Works with transformers 4.57 and 5.x.
- Readout through forward hooks with early exit at the deepest requested layer; `pooling` = decision token,
  mean over tokens, or both (padding-invariant, exact under truncation).
- `extract` checkpoints its cache, so interrupted runs resume; clear error on non-finite (fp16-overflow) features.
- `verify_readout`: proves the readout equals generation's own P(YES).
- `zero_shot`: generation baseline from the same model.
- `select_layer`: cheapest layer that is no worse than full depth (paired bootstrap, non-inferiority).
- `Backbone.truncate`: drop the unused layers for serving; reproduces cached features exactly.
- `HeadBank`: many heads on one feature vector; L2 logistic heads (C on val, warm-started),
  Platt with smoothed targets and per-head threshold rules on calib, test-reopen warnings,
  policy layer (any fired / top reason / soft-OR), versioned bundles (no pickle for linear heads).
- Guards: `BackboneID` mismatch errors, group leakage checks.
- `adapt()` LoRA interface (training lands in 0.2) and `load_adapter` for PEFT adapters.

Hardening from an independent pre-release review:
- Bootstrap intervals never loop forever on single-class splits; `evaluate` warns and reports AUROC as missing.
- `BackboneID` includes adapter options (max tokens, resolution, chat-template kwargs) and a feature-format version.
- Feature cache: append-only shards per layer with atomic writes and locked compaction; nothing is discarded or corrupted.
- `Bundle.load` verifies files against the version hash; pickled custom heads require `allow_pickle=True`.
- Labels: NaN/None/"" are missing; non-binary values raise. The split column is optional for serving data.
- `zero_shot(..., logit=True)` returns the exact logit gap (no probability saturation).
- Video files are sampled without decoding the whole clip into memory.

Fixes from a second external review:
- `HeadBank.add` copies the head object: one instance passed to several heads no longer shares (and overwrites) weights.
- Feature-cache rows are keyed by content (input and side text), so editing a record or changing `text_col` recomputes.
- Per-head `layer=` and `pooling=` (including `"auto"`, chosen on val with the benchmarks' rule); one `last+mean`
  pass serves every head; bundle format 2 records each head's layer and pooling (`Bundle.layers`). The benchmarks now
  use this public API.
- `predict` takes `Features`/`FeatureView`; raw arrays need `unsafe=True`.
- Bundle version hash described as a checksum; optional HMAC signing with `key=`.
- `with_adapter` keeps a custom `model_adapter`; `extract` on a truncated backbone defaults to the serving layer;
  `select_layer(reference=0)` is honoured; dropped chat-template kwargs now warn.
- NaN/empty split means "no split"; NaN/empty group on a split record is an error (no leakage bypass).
- Results tables: means over the heads every method has; "where probehead loses" generated from the results;
  video/image F1 and ECE in the headline table; bolding only for the best value.
- CI fails (instead of skipping) when tiny test models can't be built; tiny-model cache keyed by transformers version.
