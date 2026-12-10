# SST-2 benchmark run log: Qwen3-4B comparison vs GPT-6 Luna

**Status:** All reported benchmark arms complete.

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
| Qwen3-4B probehead, supervised linear head | **0.934** | **0.934** | **0.979** | **0.974** | **0.015** | 616.2s feature extraction |
| Qwen3-4B LoRA fine-tuned, supervised | 0.928 | 0.928 | 0.988 | 0.988 | 0.091 | 2657.6s training + evaluation |
| ChatGPT (`gpt-6-luna`) | 0.913 | 0.913 | — | — | — | 276.0s (4 concurrent requests) |

The probehead used training labels to fit the logistic head, validation labels to select regularization, and calibration labels for Platt calibration and the F1 threshold. These supervised results should be interpreted separately from zero-shot results.

## Paired comparison (95% bootstrap intervals)

- ChatGPT minus Qwen3-4B zero-shot: accuracy +1.7 points (CI +0.1 to +3.4); macro-F1 +1.7 points (CI +0.1 to +3.5).
- Qwen3-4B probehead minus ChatGPT: accuracy +2.1 points (CI +0.2 to +4.0); macro-F1 +2.1 points (CI +0.3 to +4.0). This compares a supervised probehead with zero-shot ChatGPT.


## LoRA fine-tuning

- Fine-tuned minus Qwen3-4B zero-shot: accuracy +0.032 (95% paired bootstrap CI +0.016 to +0.049); macro-F1 +0.033 (CI +0.016 to +0.050).
- Fine-tuned minus Qwen3-4B probehead: accuracy -0.006 (95% paired bootstrap CI -0.018 to +0.007); macro-F1 -0.006 (CI -0.018 to +0.007).
- Fine-tuned minus GPT-6 Luna: accuracy +0.015 (95% paired bootstrap CI -0.003 to +0.032); macro-F1 +0.015 (CI -0.003 to +0.033).

PEFT LoRA used rank 8, alpha 16, dropout 0.05, two epochs, batch size 4 with accumulation 2, and learning rate 0.0001. The best epoch was 1, selected by validation binary cross-entropy. The 872-item test set was evaluated once after selection. Adapter saved at `outputs/qwen3-4b-sst2-lora`.

## Inference speed profile

A warmed profile sampled 128 held-out texts with seed 42, used 16 examples per arm for warmup, then timed the remaining 112 in batches of 8 on Apple Silicon MPS (BF16). Model loading was excluded. Probehead's full-depth hidden-state forward took 79.831s (1.40 examples/s; 5.70s per batch); LoRA YES/NO scoring took 99.902s (1.12 examples/s; 7.14s per batch). In this run, LoRA inference took 25.1% longer; probehead throughput was 25.0% higher. The timing includes the transformer forward and hidden-state readout for probehead, and next-token logits plus YES/NO scoring for LoRA; training is excluded. The probehead's calibrated linear head is a small post-processing step and is not timed separately. See `inference_profile.json` and `benchmarks/sst2_pilot/README.md` for the command and methodology.

For context, the separate GPT-6 Luna API run completed 872 requests in 276.03s at four concurrent requests (3.16 examples/s end-to-end). The deterministic 128-item latency sample had p50 1.057s and p95 2.625s per API request. These timings include network/provider latency and use different batching/concurrency, so they are not a hardware-only or strictly apples-to-apples comparison.

## ChatGPT arm

Selected hosted baseline: `gpt-6-luna`, the cost-sensitive text model in the [OpenAI model catalog](https://developers.openai.com/api/docs/models). Completed 872 one-text-per-request classifications with the fixed YES/NO prompt. Wall time 276.0s using 4 concurrent requests; input/output tokens: 39429/4360. Estimated token cost at catalog rates: $0.0061. The API returned hard labels only, so probability metrics are omitted for this arm. Raw responses are in `sst2_chatgpt_predictions.csv`; per-example GPT predictions with sentence text and gold labels are in `sst2_chatgpt_full_predictions.csv`.
