# Changelog

## 0.4.0 — 2026-12-23

Correctness fixes across the library, stricter input checks, and a shorter README (details moved to `docs/`). Some
invalid inputs that were silently accepted now raise.

### Fixed

- Data: reordering `data.records` after loading no longer mixes up labels; ids, splits and group leakage are checked
  again before fitting, selecting, comparing, evaluating and adapting. CSV files with a byte-order mark load. Group ids
  are compared as strings. Missing ids, unknown split names and labels that only round to 0 or 1 are rejected.
- Feature cache: different inputs can no longer share a key (crafted text, nested lists, object arrays, palette images).
  Keys of ordinary text, arrays and RGB images are unchanged. A cache or bundle made from a branch or tag
  (`revision="main"`) is rejected once the model resolves to another commit. Compaction is skipped where the directory
  can't be locked. Adapters that reuse their output buffer no longer corrupt earlier batches.
- Backbone: adapters added with `register_adapter` are part of the backbone key, and changing a custom adapter's settings
  afterwards raises. `frames` must be a positive integer. `zero_shot` rejects two identical answers.
- Metrics: `compare` and `select_layer` report the observed AUROC difference, not the bootstrap mean. `evaluate` ranks by
  the raw score, so saturated probabilities no longer lower AUROC. Misaligned arrays, invalid probabilities, `n_boot` and
  `alpha` raise.
- Heads: NumPy threshold rules are exported as numbers. The "widen the grid" warning no longer appears when every C
  scores the same. Custom heads need only `fit` and `logit`. Calibration and C selection require both classes.
- LoRA: `adapt` refuses to overwrite the adapter it continues, refuses adapters that also train base weights, saves
  through a temporary directory, runs one at a time per process, restores the MPS random state, and treats missing
  inputs and reasons as missing.
- Text and vision: generation checks take the same lock as extraction, so backbones sharing one model can't disturb each
  other. Tokenizer or processor and model load from the same commit. Text cut inside a multi-token character no longer
  ends in a replacement character. Unsupported architectures fail when loading.
- Vision: extraction runs the whole vision-language model on every architecture. Videos whose stored frame count is wrong
  are sampled over their real length. `pathlib.Path` inputs work and empty videos raise.
- Vision: float images in the 0-1 range raise instead of turning black; dropped chat-template options give a warning.

### Changed

- Backbones using an adapter from `register_adapter` get a new key: extract and fit again for those. Built-in and
  `model_adapter=` backbones keep their keys. `register_adapter` takes an optional `name=`.
- Lists of frames, nested values and palette images get new cache keys and are extracted again.

## 0.3.3 — 2026-12-22

Documentation release: the library code is unchanged from 0.3.2.

### Added

- The SST-2 pilot compares ten Qwen3-4B exit layers and reports per-example predictions
  and single-review inference latency. Validation selected layer 21, which scored 93.23% accuracy
  and reduced median latency by 38.5% relative to layer 36 on an Apple M3.

### Changed

- The README results tables and figure are regenerated from the latest benchmark result files.

## 0.3.2 — 2026-12-14

### Fixed

- Feature caches convert to float32 before checking for non-finite values, so finite values too large for float32
  (such as 1e300) are rejected before anything is written instead of poisoning later reads. Non-numeric arrays
  raise `TypeError`.
- `HeadBank.evaluate` checks its input features for NaN or infinite values, like `predict`.
- `Backbone.truncate` rejects non-integer layers (including `True`) and waits for running extractions;
  extraction and `adapt()` on the same backbone no longer interleave. While `adapt()` runs, other calls on that
  backbone wait, so adapted features can never be cached under the frozen backbone's key. Calls from several
  threads on one backbone now run one at a time.
- Platt calibration's fallback (constant calib scores, or no positive relation between scores and labels) now
  returns the calib split's prevalence; it previously returned the smoothed Platt target mean. Calibration on
  ordinary scores is unchanged.
- `Bundle.load` retries a missing or mismatched head file even when the manifest did not change, then raises the
  last error.
- `LogisticHead`: the near-constant-column rule is the same as in 0.3.0 and earlier again (absolute standard
  deviation below 1e-8); 0.3.1 had made it relative to each column's magnitude. Fits match 0.2.1 on ordinary
  features (a regression test compares against stored 0.2.1 outputs).

### Added

- `Platt.status` (`ok`, `constant_scores`, `no_positive_relation` or `precision_loss`), reported as
  `calibration_status` in a head's `info`, as `calibration` in `evaluate` rows and in bundle manifests (older
  bundles without it still load).
- `Bundle.check_backbone` compares the commit the backbone actually loaded with the one recorded at export: it
  raises on a mismatch once the model is loaded and warns before that. This matters for bundles exported from a
  backbone without a pinned `revision`.

### Changed

- `LogisticHead` passes `alpha=1/C` to scikit-learn when the installed version supports it (`C` is deprecated in
  scikit-learn 1.10), and `C` otherwise. Results are identical.
- README: validation and calibration splits are described separately; timing claims name their benchmark and
  hardware.

## 0.3.1 — 2026-12-14

Patch release: a regression fix, further input and numerical checks, and corrections to the README.

### Fixed

- `HeadBank(view, data)` and prediction from a `FeatureView` built directly (without a known model depth) raised
  `TypeError`; the view's layer is now used as the depth. `HeadBank.source_pooling` returns the features' source
  pooling.
- `Platt.fit` no longer overflows on scores near the float64 limit: it centres on the midrange, raises a clear
  `ValueError` when scores cannot be normalised, and warns and falls back to the base rate when distinct scores
  collapse to one value after scaling.
- `LogisticHead.fit` rejects non-finite features, scales columns by their largest magnitude so that very large finite
  features no longer overflow the standardisation, and raises if the fitted weights are not finite.
- After `add()` replaces a head, `predict`, `evaluate` and `export` raise a `ValueError` listing the heads that have
  no fitted head, instead of silently serving the rest. Call `fit()` again.
- `predict` and `evaluate` raise a `ValueError` naming the head and the first rows when an input feature is NaN or
  infinite, even if the head would still produce a finite score.
- `Backbone` loading and truncation are guarded by a lifecycle lock, so two threads on a cold backbone do not load
  the model twice. The per-model extraction lock is kept in a module-level registry, so a model can again be
  `copy.deepcopy`-ed or pickled after extraction.
- `adapt()`: with `train.warm_start`, passing a `lora=` that differs from `LoRA()` in any field raises (the saved
  rank, alpha, dropout and targets are used, so omit `lora=`); training raises and saves nothing if the LoRA weights
  are not finite after an optimizer step.
- `select_layer` validates `margin`, `n_boot` and `reference` (bools, non-integers and negative or NaN margins are
  rejected); `extract` validates `batch_size`; `Features` rejects a `num_layers` below its largest layer;
  `FeatureCache.write` refuses non-finite features and writes nothing.

### Documentation

- The `export` and `Bundle.load` guarantee is now conditional: a reader gets the complete previous or complete new
  bundle, or a "retry" error if the bundle keeps changing while it is read.
- The `verify_readout` docstring no longer claims the answer position is semantically correct; it checks the
  generation-logit calculation at the end of the prompt.
- README: the toy quickstart uses `layer=feats.num_layers` and no longer says only the model name and data change;
  the real-model quickstart gets a runnable pinned revision (`huggingface_hub.model_info(...).sha`) and notes the `hf`
  extra and GPU memory; video validation is described as all 50 selected heads scoring 1.000, with the tie-break
  as a possible mechanism and the candidates' scores not recorded; the Granite comparison reports the mean paired gain
  and its per-split range; the multiclass FAQ separates the class heads from the CIFAR-10 `animal` head; benchmark
  links for the paper numbers point to the `paper-run1` tag.
- The 0.3.0 upgrade table now notes that 0.2.x saved every `LogisticHead` subclass as `.npz`, so an overridden
  `logit()` was lost on load.
- `benchmarks/paper/summarize.py` labels the pooled E7 aggregate.

### Benchmarks

- External feature views (CLIP, sentence embeddings) use layer 1 as their label, since 0.3.0 rejects
  layer 0.

## 0.3.0 — 2026-12-14

Behaviour changes and fixes since 0.2.1. Several calls that 0.2.x accepted now raise an error; see "Upgrading from
0.2.x" below.

### Upgrading from 0.2.x

| In 0.2.x | In 0.3.0 | What to do |
|---|---|---|
| `bank.fit(names=[])` fit every head | fits nothing (a no-op); unknown names raise | Use `fit()` to fit every head |
| `ids=[]` in `Backbone.zero_shot` and `verify_readout` meant all records | `ValueError` | Pass `ids=None` for all records |
| Backbone identity attributes (model, prompt, pooling, frames, dtype, revision, adapter, adapter options) could be assigned | read-only (`AttributeError`; `adapter_options` returns a copy) | Construct a new `Backbone` with the new setting |
| `add(name)` on an existing name replaced the spec silently | warns and drops the fitted head | Call `fit()` again before `predict` or `export` |
| Every `LogisticHead`, including subclasses, was saved as `.npz`, so a subclass that overrode `logit()` loaded back as a plain `LogisticHead` without its override; other custom heads were pickled | only an exact `LogisticHead` is saved as `.npz`; its subclasses are pickled | Load such bundles with `Bundle.load(path, allow_pickle=True)` (trusted bundles only), or use `LogisticHead` itself |
| `select_layer(split="test"\|"calib")` was allowed | `ValueError` unless `allow_held_out=True` | Select on `val`; opt in only if you accept that the chosen layer sees those labels |
| Bundle format `probehead-bundle/2` | writes `/3`: head files named by content hash, full SHA-256 `digest` | Bundles from 0.2.x still load in 0.3.0; 0.2.x cannot read `/3` bundles, so upgrade serving hosts first |
| Malformed inputs were often accepted | new validation errors (non-finite or non-binary labels, empty calib split, bad threshold rules, odd `last+mean` widths, duplicate ids, malformed manifests, cache width or pooling mismatches) | Fix the input; the messages name the head or file |
| Serving recipe read `bundle.manifest["backbone"]` by hand | `Bundle.backbone_kwargs()` and `Bundle.check_backbone(bb)` | See "Serve a bundle" in the README |
| 0.2.x bundles recorded neither `modality` nor `adapter_options` | 0.2.x bundles load and predict. For them `backbone_kwargs()` assumes the default `modality` and `adapter_options`, and raises if the defaults do not reproduce the recorded backbone key | Rebuild the backbone by hand and check it with `check_backbone(bb)`, or re-export with 0.3.0 |

### Changed

- `select_layer` / `compare`: heads always fit on train with C chosen on val; `split` only picks the scored rows.
  Warns when the reference is not full depth.
- `HeadBank.export`: refuses an empty bank, checks the backbone before writing, and updates an existing bundle
  directory with one atomic manifest rename (head files are named by content hash, so a reader sees either the
  complete previous bundle or the complete new one). It stores the full SHA-256 `digest`, which `Bundle.load`
  verifies (older bundles fall back to the short version). With `backbone=` it also records `modality` and
  `adapter_options`.
- `HeadBank.fit` is all-or-nothing and rejects unknown names. `add()` rejects `_policy` and empty names.
- `evaluate(band=)`; unrounded thresholds in `Report.to_dict()`; the test-reuse warning counts only successful,
  per-instance evaluations. `soft_or` is computed in log space and documented as an independence heuristic.
  The base-rate warning also fires on large relative shifts for rare labels.
- `choose_threshold` is O(n log n) and gives equivalent thresholds on ordinary inputs; the midpoint between
  adjacent floats is now computed so that it separates them. Infeasible precision or recall targets raise
  `ValueError`.
- `Features.save` refuses derived pooling views, and feature caches check pooling, layer count and widths.
- `adapt()`: `decision+reason` targets are valid JSON; the seed is applied inside `torch.random.fork_rng`, so the caller's torch RNG state is unchanged; gradient accumulation is token-weighted
  like validation; model changes during setup are undone on failure; `lr` must be finite; `load_adapter` rejects
  missing or empty directories. Forward hooks are removed if registration fails.
- README: the quickstart is the benchmarked per-head recipe with the default F1 threshold (precision targets are
  shown separately); the serving example uses `Bundle.backbone_kwargs()` and `check_backbone`, with a LoRA note and
  a signing example that passes `backbone=`; the read-out description separates the raw residual the heads read
  from the normed state in the generation identity; benchmark standard deviations are computed once from the
  per-split values (CIFAR-10 top-1 97.4% ± 1.0, UCF101 93.6% ± 3.7); single-split serving costs are the timings
  at the deepest chosen layer; the smallest-validation experiment is described correctly (about 16 texts or 24
  images per head; for video 3 clips in total); links to benchmark artifacts are absolute.

- `predict`, `Bundle.predict` and `evaluate` raise a `ValueError` naming the head and the first offending rows when a
  score is NaN or infinite, instead of returning `p=NaN` with `decision=False`.
- `band` is validated (finite, >= 0) in `predict` and `evaluate`, and the report records it.
- `HeadBank.export` removes unreferenced head files only when it holds the directory lock.
- `adapt()` with `train.warm_start` reads the saved adapter's config and raises if an explicit `lora=` setting
  conflicts with it. `adapt()` also writes its effective settings to `probehead_adapt.json` in the adapter
  directory, so newly trained adapters hash differently from 0.2.x ones; adapters trained with 0.2.x keep their
  hash. It raises on a non-finite loss and saves nothing, reads labels only for train and val records, and restores
  per-module train/eval flags.
- Hook-based extraction takes a per-model lock, so concurrent extractions on one Hugging Face model are serialised.
- `Features.load` checks the cache against the backbone's pooling (and depth and hidden size when known) and checks
  the rows it reads for non-finite values.
- Layer keys given as NumPy integers are normalised to `int`.

### Added

- `Bundle.backbone_kwargs(adapter=...)` and `Bundle.check_backbone(bb)`. For a LoRA bundle, pass the loaded adapter:
  `ref = ph.load_adapter(path); bb = ph.Backbone(**bundle.backbone_kwargs(adapter=ref))`. Its hash must equal the
  recorded one.
- Input validation in `Platt.fit`, `LogisticHead.fit`, `Features`/`FeatureView` and `Backbone.extract`
  (layer lists, adapter output shapes).

### Not yet fixed

- Bootstrap confidence intervals in `evaluate` resample rows, not groups, so they do not account for related
  records even when `group_col` is used for splitting.
- `torch` is a base dependency; there is no scoring-only install.


## 0.2.1

Documentation only.

- README: removed the claim that 64 labels per head beat TF-IDF trained on all labels. A tuned TF-IDF (word and
  character n-grams, class weights chosen on val) reaches 0.912 ± 0.007 AUROC over five splits, above that
  64-label result; probehead (0.948 ± 0.006) stays ahead. Removed the learning-curve figure.
- README: the comparison with a fine-tuned ModernBERT now reports the paired interval (no detectable difference;
  an encoder lead of about 0.01 is not ruled out) instead of "a tie", and drops the encoder learning-curve points,
  which were undertrained.
- README: the UCF101 headline is the protocol's own result (93.6% ± 3.6); the fixed full-depth result is labelled
  as a comparison made after the fact.

## 0.2.0

- `adapt()`: PEFT LoRA fine-tuning for binary Hugging Face causal text models, with validation-selected
  checkpoints, optional decision-plus-reason targets, warm starts and saved adapter refs
  (`pip install "probehead[lora,hf]"`).
- `verify_readout` divides by the model's `logits_scaling` when it has one (IBM Granite), so the read-out check
  matches generation on those models.
- Benchmarks: results over five random splits, a fine-tuned ModernBERT-base baseline, learning curves, IBM Granite
  3.3 (2B and 8B), a validation-size study and an SST-2 pilot with LoRA and a hosted GPT baseline. The README
  headline numbers are now five-split means.
- README: advice to fix heads at full depth when a small validation split ties at a perfect score.

## 0.1.0

First public release.

- `Backbone`: Hugging Face chat models (`HFTextAdapter`) and Qwen-style VLMs (`HFVisionAdapter`: images and
  video). CI covers tiny random Qwen3, Qwen4 (text) and Qwen2.5-VL models; the benchmarks use
  Qwen3-4B-Instruct-2507 and Qwen3-VL-2B-Instruct.
- Read-out through forward hooks; the forward pass stops at the deepest requested layer. `pooling`: answer
  token (`"last"`), mean over tokens (`"mean"`) or both (`"last+mean"`).
- `extract`: feature cache keyed by backbone and by record content, with checkpoints so interrupted runs resume;
  error on non-finite features.
- `verify_readout`: compares the read-out with the model's own P(YES). `zero_shot`: the model's P(YES) as a
  baseline.
- `select_layer`: cheapest layer not worse than full depth (paired bootstrap, non-inferiority margin 0.005).
  `compare`: paired comparison of two feature sets.
- `Backbone.truncate`: removes unused layers for serving.
- `HeadBank`: many heads on one extraction, each with its own layer and pooling (or `"auto"`, chosen on val);
  L2 logistic heads (C chosen on val), Platt calibration and per-head threshold rules on calib, a warning when
  test is evaluated again, and a policy summary (any fired / top reason / soft-OR).
- Bundles: manifest plus `.npz` weights for linear heads (no pickle), version hash, optional HMAC signing,
  `Bundle.layers` for serving.
- Guards: backbone-key mismatch errors, group leakage check.
- `load_adapter`: use a LoRA adapter trained with PEFT.
- Benchmarks in `benchmarks/`: text (11 heads), CIFAR-10 and a UCF101 subset, with TF-IDF, CLIP and calibrated
  zero-shot baselines, each at two model sizes (Qwen3-4B / Qwen3-8B, Qwen3-VL-2B / Qwen3-VL-8B).
- Models larger than one GPU load across several with `device="auto"`.
