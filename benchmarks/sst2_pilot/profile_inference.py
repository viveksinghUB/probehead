"""Compare warmed full-depth probehead and LoRA inference on the same SST-2 texts.

Example:
  python benchmarks/sst2_pilot/profile_inference.py \
    --adapter-dir outputs/qwen3-4b-sst2-lora

The adapter directory is produced by the LoRA reproduction step and is intentionally
not committed because it contains model weights.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import random
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import probehead as ph

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmarks/results/sst2_pilot"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
PROMPT = "Is the sentiment of this sentence positive?"
OPENER = '{"label": "'
BATCH_SIZE = 8
WARMUP_EXAMPLES = 16


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize(device)


def batches(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def summarize(name: str, seconds: float, n_examples: int, metadata: dict) -> dict:
    n_batches = (n_examples + BATCH_SIZE - 1) // BATCH_SIZE
    return {
        "name": name,
        "examples": n_examples,
        "batch_size": BATCH_SIZE,
        "measured_batches": n_batches,
        "wall_seconds": round(seconds, 3),
        "examples_per_second": round(n_examples / seconds, 2),
        "mean_batch_ms": round(seconds * 1000 / n_batches, 2),
        **metadata,
    }


def profile_probehead(rows: list[dict], device: str) -> dict:
    records = [{"id": row["id"], "input": row["text"]} for row in rows]
    data = ph.Dataset.from_records(records, text_col=None)
    bb = ph.Backbone(MODEL, ph.Prompt(PROMPT, answer_opener=OPENER),
                     dtype="bf16", device=device, adapter_options={"max_input_tokens": 128})
    depth = bb.num_layers
    warm_ids = data.ids[:WARMUP_EXAMPLES]
    bb.extract(data, layers=[depth], batch_size=BATCH_SIZE, ids=warm_ids, progress=False)
    sync(device)
    start = time.perf_counter()
    bb.extract(data, layers=[depth], batch_size=BATCH_SIZE,
               ids=data.ids[WARMUP_EXAMPLES:], progress=False)
    sync(device)
    seconds = time.perf_counter() - start
    result = summarize("probehead_full_depth", seconds, len(data.ids) - WARMUP_EXAMPLES,
                       {"layers": depth, "dtype": "bf16", "device": device,
                        "measured_work": "full transformer forward + final hidden-state readout"})
    del bb
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return result


def profile_lora(rows: list[dict], adapter_dir: Path, device: str) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map=device, local_files_only=True,
    )
    model = PeftModel.from_pretrained(model, adapter_dir, local_files_only=True).eval()
    model.config.use_cache = False
    yes_ids = tokenizer.encode("YES", add_special_tokens=False)
    no_ids = tokenizer.encode("NO", add_special_tokens=False)
    if len(yes_ids) != 1 or len(no_ids) != 1:
        raise ValueError(f"YES and NO must each be one token; got {yes_ids} and {no_ids}")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def encode(row, tokenizer):
        user = f"{PROMPT}\n\nText:\n{row['text']}"
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": user}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False,
        )
        ids = chat["input_ids"] if hasattr(chat, "keys") else chat
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return list(ids) + tokenizer.encode(OPENER, add_special_tokens=False)

    encoded = [encode(row, tokenizer) for row in rows]
    input_device = model.get_input_embeddings().weight.device

    def run(part, model, input_device, pad_id, yes_ids, no_ids):
        width = max(map(len, part))
        input_ids = torch.full((len(part), width), pad_id, dtype=torch.long)
        attention = torch.zeros((len(part), width), dtype=torch.long)
        for i, seq in enumerate(part):
            input_ids[i, width - len(seq):] = torch.tensor(seq)
            attention[i, width - len(seq):] = 1
        with torch.inference_mode():
            logits = model(input_ids=input_ids.to(input_device),
                           attention_mask=attention.to(input_device), use_cache=False).logits[:, -1, :]
            _ = torch.softmax(logits[:, [yes_ids[0], no_ids[0]]].float(), dim=-1)

    parts = list(batches(encoded, BATCH_SIZE))
    for part in parts[:max(1, WARMUP_EXAMPLES // BATCH_SIZE)]:
        run(part, model, input_device, pad_id, yes_ids, no_ids)
    sync(device)
    measured = parts[WARMUP_EXAMPLES // BATCH_SIZE:]
    sync(device)
    start = time.perf_counter()
    for part in measured:
        run(part, model, input_device, pad_id, yes_ids, no_ids)
    sync(device)
    seconds = time.perf_counter() - start
    result = summarize("lora_yes_no_scoring", seconds,
                       sum(map(len, measured)),
                       {"dtype": "bf16", "device": device,
                        "measured_work": "full transformer forward + YES/NO score"})
    del model, tokenizer
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--n-examples", type=int, default=128)
    parser.add_argument("--output", type=Path, default=RESULTS / "inference_profile.json")
    args = parser.parse_args()
    prediction_file = RESULTS / "sst2_qwen3_4b_predictions.csv"
    with prediction_file.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not WARMUP_EXAMPLES < args.n_examples <= len(rows):
        parser.error(f"--n-examples must be between {WARMUP_EXAMPLES + 1} and {len(rows)}")
    selected = sorted(random.Random(42).sample(range(len(rows)), args.n_examples))
    rows = [rows[i] for i in selected]
    profile = {
        "model": MODEL,
        "environment": {"platform": platform.platform(), "machine": platform.machine(),
                        "python": sys.version.split()[0], "torch": torch.__version__},
        "test_texts": len(rows),
        "sample_seed": 42,
        "warmup_examples_per_arm": WARMUP_EXAMPLES,
        "measurement": "single pass over remaining held-out texts; load time excluded",
        "results": [profile_probehead(rows, args.device),
                    profile_lora(rows, args.adapter_dir, args.device)],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2) + "\n")
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
