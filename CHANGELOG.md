# Changelog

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
