# SST-2 benchmark run log: Qwen3-4B comparison vs GPT-6 Luna

**Validation selected layer 21 of 36.** The probe classified 813/872 reviews correctly (93.23% accuracy,
0.9323 macro F1) and took 205.4 ms per review at the median, down from 334.1 ms at layer 36.
See the [ten-layer comparison](#early-exit-layer-comparison) for the 1.63× speedup measurement.

## Setup

- Dataset: [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2), snapshot `8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb`.
- Held-out evaluation: all 872 examples in the dataset's labeled validation partition, used only as test.
- Fitting data sampled from the official training partition with seed 42: 1600 train, 200 validation, 200 calibration. Exact duplicate sentences across test and fitting data were excluded.
- Local model: `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f17c01a7cc42f958dc650907174af0554`), run in BF16 on MPS with 36 layers and batch size 8.
- Shared question: “Is the sentiment of this sentence positive?”

## Results on the same 872 test examples

| Method | Accuracy | Macro F1 | AUROC | PR-AUC | ECE | Runtime |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B zero-shot, YES/NO answer-token score | 0.896 | 0.895 | 0.965 | 0.971 | 0.092 | 229.0s |
| **Qwen3-4B probehead, layer 21 (validation choice)** | 0.9323 | 0.9323 | 0.9837 | 0.9831 | 0.0209 | [See sweep](#early-exit-layer-comparison) |
| **Qwen3-4B probehead, layer 24 (highest observed accuracy)** | **0.9415** | 0.9415 | 0.9845 | 0.9828 | 0.0184 | [See sweep](#early-exit-layer-comparison) |
| Qwen3-4B probehead, layer 36 | 0.9335 | 0.9335 | 0.9789 | 0.9735 | 0.0145 | 616.2s feature extraction |
| Qwen3-4B LoRA ([historical](#lora-fine-tuning)) | 0.928 | 0.928 | 0.988 | 0.988 | 0.091 | 2657.6s training + evaluation |
| ChatGPT (`gpt-6-luna`) | 0.913 | 0.913 | — | — | — | 276.0s (4 concurrent requests) |

The probehead used training labels to fit the logistic head, validation labels to select regularization, and calibration labels for Platt calibration and the F1 threshold. These supervised results should be interpreted separately from zero-shot results.

## Original full-depth comparisons (95% bootstrap intervals)

- ChatGPT minus Qwen3-4B zero-shot: accuracy +1.7 points (CI +0.1 to +3.4); macro-F1 +1.7 points (CI +0.1 to +3.5).
- Qwen3-4B probehead minus ChatGPT: accuracy +2.1 points (CI +0.2 to +4.0); macro-F1 +2.1 points (CI +0.3 to +4.0). This compares a supervised probehead with zero-shot ChatGPT.


## LoRA fine-tuning

**Historical results only.** The original local script passed class IDs 0 and 1 directly to the vocabulary loss
instead of the token IDs for NO and YES. Its validation loss used the opposite label order. These comparisons
refer to the original layer 36 probe. Rerun with corrected targets before drawing conclusions about LoRA.

- Fine-tuned minus Qwen3-4B zero-shot: accuracy +0.032 (95% paired bootstrap CI +0.016 to +0.049); macro-F1 +0.033 (CI +0.016 to +0.050).
- Fine-tuned minus Qwen3-4B probehead: accuracy -0.006 (95% paired bootstrap CI -0.018 to +0.007); macro-F1 -0.006 (CI -0.018 to +0.007).
- Fine-tuned minus GPT-6 Luna: accuracy +0.015 (95% paired bootstrap CI -0.003 to +0.032); macro-F1 +0.015 (CI -0.003 to +0.033).

PEFT LoRA used rank 8, alpha 16, dropout 0.05, two epochs, batch size 4 with accumulation 2, and learning rate 0.0001. The original validation loss selected epoch 1. The 872-item test set was evaluated once after selection. Adapter saved at `outputs/qwen3-4b-sst2-lora`.

## Early exit layer comparison

**Layer 21** was the earliest tested layer to pass the validation rule. It skips 15 of 36 decoder layers and reduced median latency by 38.5% relative to layer 36. It classified 813 of 872 held-out reviews correctly, one fewer than the full-depth probe. The accuracy difference was −0.11 percentage points (paired 95% bootstrap interval −1.26 to +1.03 points).

| Layer | Validation AUROC | Held-out accuracy | Macro F1 | Correct / 872 | Median ms | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 0.8771 | 77.75% | 0.7772 | 678 | 62.3 | 5.36× |
| 12 | 0.9841 | 82.45% | 0.8211 | 719 | 120.1 | 2.78× |
| 15 | 0.9925 | 89.33% | 0.8933 | 779 | 151.9 | 2.20× |
| 18 | 0.9943 | 91.28% | 0.9128 | 796 | 173.6 | 1.92× |
| **21** | 0.9956 | 93.23% | 0.9323 | 813 | 205.4 | 1.63× |
| **24** | 0.9953 | **94.15%** | 0.9415 | **821** | 235.0 | 1.42× |
| 27 | 0.9944 | 94.04% | 0.9404 | 820 | 266.8 | 1.25× |
| 30 | 0.9953 | 94.04% | 0.9404 | 820 | 303.8 | 1.10× |
| 33 | 0.9950 | 94.04% | 0.9404 | 820 | 309.7 | 1.08× |
| 36 | 0.9955 | 93.35% | 0.9335 | 814 | 334.1 | 1.00× |

Layer 24 had the highest observed held-out accuracy, seven more correct answers than layer 36. This is an exploratory finding across ten depths. Its paired 95% accuracy difference interval (−0.69 to +2.18 points) includes zero. Confirm any accuracy gain on fresh data.

Each probe used the original split, model, prompt, last-token pooling and calibration procedure. Layer 36 reproduced all 872 original decisions. Probehead selected the earliest layer whose paired 95% lower bound on validation AUROC relative to layer 36 was at least −0.005. Selection used 200 validation examples and 2,000 bootstrap resamples with seed 42. The held-out accuracy intervals are pointwise.

Timings are from a separate Apple M3 run on MPS in BF16. Each depth used three warm-ups and the same 20 timed reviews at batch size one, rotating the layer order. The timer covered tokenization through the calibrated decision with an uncached early exit. Speedup divides the layer 36 median by each layer's median in this run.

[Reproduce the sweep](../../sst2_pilot/README.md#compare-early-exits) · [Metrics and raw times](layer_sweep.json) · [Predictions](layer_predictions.csv)

## Original full-depth inference speed profile

A warmed profile sampled 128 held-out texts with seed 42, used 16 examples per arm for warmup, then timed the remaining 112 in batches of 8 on Apple Silicon MPS (BF16). Model loading was excluded. Probehead's full-depth hidden-state forward took 79.831s (1.40 examples/s; 5.70s per batch); LoRA YES/NO scoring took 99.902s (1.12 examples/s; 7.14s per batch). In this run, LoRA inference took 25.1% longer; probehead throughput was 25.0% higher. The timing includes the transformer forward and hidden-state readout for probehead, and next-token logits plus YES/NO scoring for LoRA; training is excluded. The probehead's calibrated linear head is a small post-processing step and is not timed separately. See `inference_profile.json` and `benchmarks/sst2_pilot/README.md` for the command and methodology.

For context, the separate GPT-6 Luna API run completed 872 requests in 276.03s at four concurrent requests (3.16 examples/s end-to-end). The deterministic 128-item latency sample had p50 1.057s and p95 2.625s per API request. These timings include network/provider latency and use different batching/concurrency, so they are not a hardware-only or strictly apples-to-apples comparison.

## ChatGPT arm

Selected hosted baseline: `gpt-6-luna`, the cost-sensitive text model in the [OpenAI model catalog](https://developers.openai.com/api/docs/models). Completed 872 one-text-per-request classifications with the fixed YES/NO prompt. Wall time 276.0s using 4 concurrent requests; input/output tokens: 39429/4360. Estimated token cost at catalog rates: $0.0061. The API returned hard labels only, so probability metrics are omitted for this arm. Raw responses are in `sst2_chatgpt_predictions.csv`; per-example GPT predictions with sentence text and gold labels are in `sst2_chatgpt_full_predictions.csv`.
