# Reproducing the SST-2 pilot

Install the benchmark dependencies with `pip install -e ".[hf,lora]"`. The run configuration,
model revisions, prompts, split sizes, and original aggregate results are in
`../results/sst2_pilot/sst2_benchmark.json`.

## Rebuild the split and analysis

```bash
python benchmarks/sst2_pilot/reproduce.py
```

This downloads the pinned SST-2 snapshot, reconstructs the balanced 1,600/200/200 fit, validation,
and calibration split, excludes train/test sentence duplicates, verifies that each recorded
prediction CSV matches the same 872 held-out examples in the same order, and regenerates accuracy,
macro-F1, and paired bootstrap intervals in `reproduced_analysis.json`. It does not spend API
credits or rerun model inference; the prediction records used for the reported results are included.

## Profile local inference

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
