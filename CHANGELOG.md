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

Fixes from a third independent review:
- Passing an already-loaded adapter to `Backbone` works again (no copying); backbone keys use the adapter's
  constructor settings only, so loaded and unloaded adapters give the same key.
- `Features.save(cache, data)` / `Features.load(cache, backbone, data)` use the content-keyed rows and return
  the dataset's ids; caches record their pooling.
- Bundle HMAC covers the full SHA-256 of the manifest and length-prefixed file digests (the 12-character version
  is for display); empty keys are rejected; `.`/`..` file names are rejected; format-1 bundles still load.
- Cache fingerprints hash tensors, Series and other array-likes by content (never a truncated `repr`).
- NumPy integer layers are accepted and stored as ints.
- `extract` compacts a layer only past 16 shards, so small incremental runs don't rewrite the cache.
- A bank fit on `last+mean` features also serves single-pooling features when every head reads that pooling.
- The benchmark-harness test skips cleanly in the sdist, which doesn't ship `benchmarks/`.

Calibration fix (found by the zero-shot rerun):
- `Platt.fit` could diverge on skewed scores (undamped Newton reached a slope of ~4e9 on the `obscene` zero-shot
  scores, so every probability saturated and AUROC fell to 0.5). It now starts from the base-rate model and only
  accepts steps that lower the loss, so it always reaches the single optimum; where the old fit converged, results
  agree to 1e-8. The logistic function no longer overflows. Regression test uses the real scores.
- Benchmarks: the text zero-shot baseline is complete for all 11 heads (rerun on a Kaggle T4).
