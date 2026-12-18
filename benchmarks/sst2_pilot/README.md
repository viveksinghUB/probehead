# Reproducing the SST-2 pilot

**Expected result.** The [layer sweep](#compare-early-exits) selected layer 21 of 36 on validation.
It scored 93.23% accuracy (813/872) and 0.9323 macro F1. On an Apple M3, the median time per review
fell from 334.1 ms at layer 36 to 205.4 ms at layer 21 (1.63× speedup). Hardware and runtime affect timing.

Install the benchmark dependencies with `pip install -e ".[hf,lora]" pandas pyarrow`. The run configuration,
model revisions, prompts, split sizes, and original aggregate results are in
`../results/sst2_pilot/sst2_benchmark.json`.

## Rebuild the original full-depth analysis

```bash
python benchmarks/sst2_pilot/reproduce.py
```

This downloads the pinned SST-2 snapshot, reconstructs the balanced 1,600/200/200 fit, validation,
and calibration split, excludes train/test sentence duplicates, verifies that each recorded
prediction CSV matches the same 872 held-out examples in the same order, and regenerates accuracy,
macro-F1, and paired bootstrap intervals in `reproduced_analysis.json`. It does not spend API
credits or rerun model inference; the prediction records used for the reported results are included.

## Compare early exits

```bash
python benchmarks/sst2_pilot/layer_sweep.py --device mps
```

The script reuses the pilot split and pinned Qwen3-4B checkpoint. One forward pass per batch
collects last-token features at ten depths. The feature cache defaults to `feats/sst2_layers`.
The recorded sweep used Probehead at commit `7c4214a`. The JSON records the library versions.
Each layer gets its own logistic probe, with regularization chosen on the 200 validation
examples and Platt calibration and an F1 threshold fitted on the 200 calibration examples.

Before scoring the 872 held-out examples, `probehead.select_layer` chooses the earliest
candidate whose paired 95% lower bound for the validation AUROC difference from layer 36
is at least −0.005 (2,000 bootstrap samples, seed 42). The held-out comparison across all
depths is exploratory. The selection criterion applies to validation AUROC only.

For latency, each request reads a single layer and stops there. Each layer sees three warm-up
reviews and the same 20 timed reviews at batch size one, with the order of layers rotated
between reviews. The timer includes tokenization, the uncached forward pass, CPU readout and
calibrated prediction. Model loading and training are excluded. Compare these timings within
this sweep because the separate LoRA profile uses batches of eight.

See the [results](../results/sst2_pilot/sst2_benchmark.md#early-exit-layer-comparison),
[metrics and timings](../results/sst2_pilot/layer_sweep.json) and
[per-example predictions](../results/sst2_pilot/layer_predictions.csv).

## Profile full-depth inference

This historical profile measures layer 36. For layer 21, use the sweep above. See the
[LoRA training caveat](../results/sst2_pilot/sst2_benchmark.md#lora-fine-tuning) before interpreting the original scores.

The benchmark machine's LoRA adapter is not included because it contains model weights. After
retraining it locally, compare warmed inference with:

```bash
python benchmarks/sst2_pilot/profile_inference.py \
  --adapter-dir outputs/qwen3-4b-sst2-lora \
  --device mps \
  --n-examples 128
```

The profile uses the same deterministic sample, 16 warmup examples per arm, batch size 8, BF16,
and full-depth Qwen3-4B. It excludes model load time and records throughput, mean batch latency,
platform, and library versions in `inference_profile.json`. Set `--device cuda` or `cpu` as needed.

Recorded on Apple Silicon/MPS: probehead full-depth hidden-state inference processed 112 measured
examples in 79.831 s (1.40 examples/s; 5.70 s per batch of 8). LoRA YES/NO scoring processed the
same 112 examples in 99.902 s (1.12 examples/s; 7.14 s per batch). In this run, LoRA took 25.1%
longer; probehead throughput was 25.0% higher. These timings measure warmed model inference, not
training or checkpoint loading. `profile_inference.py` can rerun this comparison on another device.
