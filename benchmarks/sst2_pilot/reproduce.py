"""Rebuild the SST-2 split and recompute metrics/CIs from the recorded predictions.

This reproduces the analysis without rerunning costly local inference or paid API calls.
Model revisions, prompts, and inference settings are recorded in sst2_benchmark.json.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from probehead.metrics import paired_bootstrap

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmarks/results/sst2_pilot"
DATASET = "stanfordnlp/sst2"
REVISION = "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb"
SEED = 42
N_PER_CLASS = 1000


def rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load_splits():
    train_file = hf_hub_download(DATASET, "data/train-00000-of-00001.parquet",
                                 repo_type="dataset", revision=REVISION)
    test_file = hf_hub_download(DATASET, "data/validation-00000-of-00001.parquet",
                                repo_type="dataset", revision=REVISION)
    train = pd.read_parquet(train_file).dropna(subset=["sentence", "label"]).drop_duplicates("sentence")
    test = pd.read_parquet(test_file).dropna(subset=["sentence", "label"]).drop_duplicates("sentence")
    test_texts = set(test["sentence"].astype(str))
    train = train[~train["sentence"].astype(str).isin(test_texts)]
    sampled = train.groupby("label", group_keys=False).sample(n=N_PER_CLASS, random_state=SEED).reset_index(drop=True)
    fit, held = train_test_split(sampled, test_size=0.20, random_state=SEED, stratify=sampled["label"])
    val, calib = train_test_split(held, test_size=0.50, random_state=SEED, stratify=held["label"])
    return fit, val, calib, test


def main() -> None:
    fit, val, calib, test = load_splits()
    expected = [{"id": f"sst2-official-val:{int(row.idx)}", "text": str(row.sentence),
                 "gold_positive": int(row.label)} for row in test.itertuples(index=False)]
    names = ("sst2_qwen3_4b_predictions.csv", "sst2_finetune_predictions.csv",
             "sst2_chatgpt_full_predictions.csv")
    predictions = {}
    for filename in names:
        actual = rows(RESULTS / filename)
        if len(actual) != len(expected):
            raise ValueError(f"{filename}: expected {len(expected)} rows, got {len(actual)}")
        for want, got in zip(expected, actual):
            for key, value in want.items():
                actual_value = str(got[key])
                expected_value = str(value)
                if key == "text":
                    actual_value, expected_value = actual_value.strip(), expected_value.strip()
                if actual_value != expected_value:
                    raise ValueError(f"{filename}: test order/content mismatch at {want['id']} ({key}): "
                                     f"expected {expected_value!r}, got {actual_value!r}")
        predictions[filename] = actual

    y = [int(r["gold_positive"]) for r in expected]
    arm_cols = {
        "qwen3_4b_zero_shot": ("sst2_qwen3_4b_predictions.csv", "qwen3_4b_zero_shot_prediction"),
        "qwen3_4b_probehead": ("sst2_qwen3_4b_predictions.csv", "qwen3_4b_probehead_prediction"),
        "qwen3_4b_lora": ("sst2_finetune_predictions.csv", "finetuned_prediction"),
        "gpt6_luna": ("sst2_chatgpt_full_predictions.csv", "chatgpt_prediction"),
    }
    preds = {name: [int(r[col]) for r in predictions[file]] for name, (file, col) in arm_cols.items()}
    summary = {
        "dataset_revision": REVISION,
        "seed": SEED,
        "split_sizes": {"train": len(fit), "val": len(val), "calib": len(calib), "test": len(test)},
        "metrics": {name: {"accuracy": float(accuracy_score(y, p)),
                           "macro_f1": float(f1_score(y, p, average="macro"))}
                    for name, p in preds.items()},
        "paired_bootstrap_n": 2000,
        "paired_bootstrap_seed": SEED,
        "comparisons": {},
    }
    for name, pred in preds.items():
        if name == "qwen3_4b_probehead":
            continue
        for baseline_name in ("qwen3_4b_probehead", "gpt6_luna"):
            if name == baseline_name:
                continue
            key = f"{name}_minus_{baseline_name}"
            acc = paired_bootstrap(y, pred, preds[baseline_name], metric=accuracy_score,
                                   n=2000, seed=SEED)
            f1 = paired_bootstrap(y, pred, preds[baseline_name],
                                  metric=lambda yy, pp: f1_score(yy, pp, average="macro"),
                                  n=2000, seed=SEED)
            summary["comparisons"][key] = {
                "accuracy": {"mean_delta": float(acc[0]), "ci95": [float(acc[1]), float(acc[2])]},
                "macro_f1": {"mean_delta": float(f1[0]), "ci95": [float(f1[1]), float(f1[2])]},
            }
    out = RESULTS / "reproduced_analysis.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Validated {len(test)} held-out examples across {len(names)} prediction files.")
    print(f"Recomputed metrics and paired bootstrap intervals: {out}")


if __name__ == "__main__":
    main()
