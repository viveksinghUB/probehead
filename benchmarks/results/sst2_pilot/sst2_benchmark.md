# SST-2 benchmark run log: Qwen size comparison vs GPT-6 Luna

**Status:** All three benchmark arms complete.

## Setup

- Dataset: [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2), snapshot `8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb`.
- Held-out evaluation: all 872 examples in the dataset's labeled validation partition, used only as test.
- Fitting data sampled from the official training partition with seed 42: 1600 train, 200 validation, 200 calibration. Exact duplicate sentences across test and fitting data were excluded.
- Local models: `Qwen/Qwen3-0.6B` (`c1899de289a04d12100db370d81485cdf75e47ca`) and `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f17c01a7cc42f958dc650907174af0554`). The 4B BF16 model ran locally on MPS with 36 layers and batch size 8.
- Shared question: “Is the sentiment of this sentence positive?”

## Results on the same 872 test examples

| Method | Accuracy | Macro F1 | AUROC | PR-AUC | ECE | Runtime |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B zero-shot, YES/NO answer-token score | 0.514 | 0.348 | 0.856 | 0.857 | 0.422 | 86.4s |
| Qwen3-0.6B probehead, supervised linear head | 0.846 | 0.844 | 0.946 | 0.946 | 0.040 | 244.0s feature extraction |
| Qwen3-4B zero-shot, YES/NO answer-token score | 0.896 | 0.895 | 0.965 | 0.971 | 0.092 | 229.0s |
| Qwen3-4B probehead, supervised linear head | **0.934** | **0.934** | **0.979** | **0.974** | **0.015** | 616.2s feature extraction |
| Qwen3-4B LoRA fine-tuned, supervised | 0.928 | 0.928 | 0.988 | 0.988 | 0.091 | 2657.6s training + evaluation |
| ChatGPT (`gpt-6-luna`) | 0.913 | 0.913 | — | — | — | 276.0s (4 concurrent requests) |

The zero-shot threshold predicted positive for almost every example; its ranking AUROC is stronger than its hard-label accuracy. The probehead used training labels to fit the logistic head, validation labels to select regularization, and calibration labels for Platt calibration and the F1 threshold. These supervised results should be interpreted separately from zero-shot results.

## Paired comparison (95% bootstrap intervals)

- ChatGPT minus Qwen3-4B zero-shot: accuracy +1.7 points (CI +0.1 to +3.4); macro-F1 +1.7 points (CI +0.1 to +3.5).
- Qwen3-4B probehead minus ChatGPT: accuracy +2.1 points (CI +0.2 to +4.0); macro-F1 +2.1 points (CI +0.3 to +4.0). This compares a supervised probehead with zero-shot ChatGPT.
- Qwen3-4B probehead minus Qwen3-0.6B probehead: accuracy +8.7 points (CI +6.1 to +11.5); macro-F1 +9.0 points (CI +6.3 to +11.7).
- Qwen3-4B zero-shot minus Qwen3-0.6B zero-shot: accuracy +38.2 points (CI +33.9 to +42.6); macro-F1 +54.8 points (CI +51.7 to +57.6).


## LoRA fine-tuning

- Fine-tuned minus Qwen3-4B zero-shot: accuracy +0.032 (95% paired bootstrap CI +0.016 to +0.049); macro-F1 +0.033 (CI +0.016 to +0.050).
- Fine-tuned minus Qwen3-4B probehead: accuracy -0.006 (95% paired bootstrap CI -0.018 to +0.007); macro-F1 -0.006 (CI -0.018 to +0.007).
- Fine-tuned minus GPT-6 Luna: accuracy +0.015 (95% paired bootstrap CI -0.003 to +0.032); macro-F1 +0.015 (CI -0.003 to +0.033).

PEFT LoRA used rank 8, alpha 16, dropout 0.05, two epochs, batch size 4 with accumulation 2, and learning rate 0.0001. The best epoch was 1, selected by validation binary cross-entropy. The 872-item test set was evaluated once after selection. Adapter saved at `outputs/qwen3-4b-sst2-lora`.

## ChatGPT arm

Selected hosted baseline: `gpt-6-luna`, the cost-sensitive text model in the [OpenAI model catalog](https://developers.openai.com/api/docs/models). Completed 872 one-text-per-request classifications with the fixed YES/NO prompt. Wall time 276.0s using 4 concurrent requests; input/output tokens: 39429/4360. Estimated token cost at catalog rates: $0.0061. The API returned hard labels only, so probability metrics are omitted for this arm. Raw responses are in `sst2_chatgpt_predictions.csv`.
