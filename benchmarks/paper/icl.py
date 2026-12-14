"""In-context learning baseline (GPU): k labelled examples in the prompt, at the E2 label budgets.

    python benchmarks/paper/icl.py --model Qwen/Qwen3-4B-Instruct-2507 --k 8 32

For each label in CURVE_TASKS, k training examples from fold 0 (half positive) go in the
prompt before the YES/NO question; the score is the model's logit gap YES - NO at the
answer, read for every test record of fold 0. Reported: test AUROC (threshold-free; no
calibration data is used, so the k examples are the whole label budget).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from common_paper import LC_SEEDS, fold_splits, save_json  # noqa: E402

import probehead as ph  # noqa: E402
from probehead.metrics import auroc  # noqa: E402

CURVE_TASKS = ("positive", "toxic", "news_scitech", "sms_spam")


def demos(data, task, pool, k, seed, words=60):
    y = data.labels(task, pool)
    rng = np.random.default_rng(seed)
    pos = [pool[i] for i in rng.permutation(np.where(y == 1)[0])[: k // 2]]
    neg = [pool[i] for i in rng.permutation(np.where(y == 0)[0])[: k - len(pos)]]
    chosen = [pool_i for pool_i in rng.permutation(pos + neg)]
    lines = []
    for i in chosen:
        t = " ".join(str(data.record(i)["input"]).split()[:words])
        lines.append(f"Text: {t}\nAnswer: {'YES' if data.labels(task, [i])[0] == 1 else 'NO'}")
    return "\n\n".join(lines)


def main():
    import text_multihead as tm
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--k", type=int, nargs="*", default=[8, 32])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tasks", nargs="*", default=list(CURVE_TASKS))
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="paper_out")
    a = ap.parse_args()
    data = tm.build_dataset(1500)
    groups = json.load(open(os.path.join(HERE, "..", "results", "paper", "groups_text.json")))
    ids = list(data.ids)
    sp = dict(zip(ids, fold_splits(ids, [groups[i] for i in ids], 0)))
    res = {"model": a.model, "fold": 0, "k": a.k, "results": {}}
    path = os.path.join(a.out, f"icl_{a.model.split('/')[-1].lower()}.json")
    impl, L = None, None
    for task in a.tasks:
        pool = [i for i in ids if sp[i] == "train" and data.labels(task, [i])[0] >= 0]
        test = [i for i in ids if sp[i] == "test" and data.labels(task, [i])[0] >= 0][: a.limit or None]
        yt = data.labels(task, test)
        for k in a.k:
            for seed in LC_SEEDS[: a.seeds]:
                q = ("Here are labelled examples.\n\n" + demos(data, task, pool, k, seed) + "\n\nNow the new text. "
                     + tm.ZS[task] + " Answer YES or NO.")
                bb = ph.Backbone(a.model, ph.Prompt(question=q, answer_opener='{"answer": "'), dtype="fp16",
                                 device=a.device, adapter_options={"max_input_tokens": 256}, model_adapter=impl)
                if impl is None:
                    L = bb.num_layers                # loads the model once
                    impl = bb._impl
                else:
                    bb._loaded, bb.full_layers = True, L
                t0 = time.time()
                z = bb.zero_shot(data, "YES", "NO", ids=test, batch_size=a.batch_size, logit=True)
                row = {"auroc": round(float(auroc(yt, z)), 4), "n_test": len(test), "seconds": round(time.time() - t0, 1)}
                res["results"].setdefault(task, {}).setdefault(str(k), {})[str(seed)] = row
                print(f"ICL {task} k={k} seed={seed}: AUROC {row['auroc']:.3f} ({row['seconds']}s)", flush=True)
                save_json(res, path)


if __name__ == "__main__":
    main()
