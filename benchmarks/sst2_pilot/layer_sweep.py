"""Compare SST-2 sentiment probes at fixed Qwen3-4B depths."""
import argparse
import json
import platform
import random
import time

import numpy as np
import pandas as pd
import torch
from reproduce import RESULTS, REVISION, SEED, load_splits
from sklearn import __version__ as sklearn_version
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import __version__ as transformers_version

import probehead as ph
from probehead.metrics import ece, paired_bootstrap

LAYERS = [6, 12, 15, 18, 21, 24, 27, 30, 33, 36]
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
WARMUP = 3
MEASURED = 20
N_BOOT = 2000


def dataset():
    records = []
    for split, frame in zip(("train", "val", "calib", "test"), load_splits()):
        prefix = "official-val" if split == "test" else split
        records.extend({"id": f"sst2-{prefix}:{int(row.idx)}", "input": str(row.sentence),
                        "positive": int(row.label), "split": split}
                       for row in frame.itertuples(index=False))
    return ph.Dataset.from_records(records, text_col=None)


def backbone(device):
    pilot = json.loads((RESULTS / "sst2_benchmark.json").read_text())
    return ph.Backbone(MODEL, ph.Prompt(pilot["prompt"], answer_opener='{"label": "'),
                       revision=pilot["models"][MODEL]["revision"], device=device,
                       dtype="bf16", adapter_options={"max_input_tokens": 128})


def profile(bb, data, banks):
    # Each request stops after its one requested layer. Never time a cache hit.
    ids = random.Random(SEED).sample(data.split_ids("test"), WARMUP + MEASURED)
    layers = list(banks)
    times = {k: [] for k in layers}
    for i, rid in enumerate(ids):
        # Rotate the starting depth to balance first/last positions across texts.
        offset = i % len(layers)
        for k in layers[offset:] + layers[:offset]:
            start = time.perf_counter()
            single = bb.extract(data, ids=[rid], layers=[k], batch_size=1, progress=False)
            banks[k].predict(single)  # CPU predictions require the GPU readout to finish.
            elapsed = (time.perf_counter() - start) * 1000
            if i >= WARMUP:
                times[k].append(round(elapsed, 3))
    return ids[WARMUP:], times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--cache", default="feats/sst2_layers")
    args = parser.parse_args()
    data = dataset()
    bb = backbone(args.device)
    ids = data.split_ids("test")
    pilot = pd.read_csv(RESULTS / "sst2_qwen3_4b_predictions.csv")
    if pilot.id.tolist() != ids or pilot.text.str.strip().tolist() != [
        data.record(rid)["input"].strip() for rid in ids
    ]:
        raise ValueError("Held-out IDs or texts differ from the original pilot")
    features = bb.extract(data, layers=LAYERS, batch_size=8, cache=args.cache, checkpoint_every=10)
    choice = ph.select_layer(features, data, "positive", split="val", n_boot=N_BOOT, seed=SEED)
    print(choice.report(), flush=True)
    banks = {k: ph.HeadBank(features, data, layer=k).add("positive", threshold="f1").fit()
             for k in LAYERS}

    y = data.labels("positive", ids)
    if not np.array_equal(pilot.gold_positive, y):
        raise ValueError("Held-out labels differ from the original pilot")
    test = features.subset(ids, LAYERS)
    scores = {k: bank.predict(test)["positive"] for k, bank in banks.items()}
    ref = scores[choice.reference]["decision"]
    timed_ids, times = profile(bb, data, banks)
    report = {
        "model": MODEL, "revision": bb.revision, "dataset_revision": REVISION, "seed": SEED,
        "device": args.device, "platform": platform.platform(), "torch": torch.__version__,
        "transformers": transformers_version, "scikit_learn": sklearn_version,
        "probehead": ph.__version__, "dtype": bb.dtype, "pooling": bb.pooling, "extract_batch": 8,
        "split_sizes": {s: len(data.split_ids(s)) for s in ("train", "val", "calib", "test")},
        "selection": {"split": "val", "metric": "AUROC", "margin": choice.margin,
                      "reference": choice.reference, "selected_layer": choice.layer,
                      "bootstrap_samples": N_BOOT, "candidates": choice.rows},
        "reference_decision_matches": int(np.sum(ref == pilot.qwen3_4b_probehead_prediction)),
        "timing": {"batch_size": 1, "warmup_per_layer": WARMUP, "measured_ids": timed_ids,
                   "scope": "uncached early exit and calibrated head, rotating depth order"},
        "layers": [],
    }
    predictions = pd.DataFrame({"id": ids, "gold_positive": y})
    for k, result in scores.items():
        p, pred = result["p"], result["decision"]
        predictions[f"L{k}_p"] = p
        predictions[f"L{k}_decision"] = pred.astype(int)
        _, lo, hi = paired_bootstrap(y, pred, ref, metric=lambda a, b: np.mean(a == b),
                                     n=N_BOOT, seed=SEED)
        report["layers"].append({
            "layer": k, "C": banks[k].heads["positive"].head.C, "threshold": result["threshold"],
            "accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
            "auroc": roc_auc_score(y, p), "ece": ece(y, p), "correct": int(np.sum(y == pred)),
            "accuracy_delta_vs_reference_ci95": [lo, hi],
            "median_ms": float(np.median(times[k])), "times_ms": times[k],
        })
    (RESULTS / "layer_sweep.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    predictions.to_csv(RESULTS / "layer_predictions.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
