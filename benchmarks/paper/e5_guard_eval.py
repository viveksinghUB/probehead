"""E5 guard evaluation (CPU): Qwen3Guard scores calibrated per fold exactly like zero-shot; SAFETY_PLAN.md.

    python benchmarks/paper/e5_guard_eval.py BUNDLE.npz GUARD.npz --tasks toxicity jailbreaking --out paper_out

Uses the bundle's folds (``Bundle.fold``, the same splits as ``cpu_v2.py folds``): Platt scaling and the F1
threshold are fitted on each fold's calib records, the report is on its test records (``cpu_v2.report``).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from common_paper import Bundle, save_json, split_digests  # noqa: E402
from cpu_v2 import ctx, ids_of, report, tag_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("guard")
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="paper_out")
    a = ap.parse_args()
    b = Bundle(a.bundle)
    g = np.load(a.guard)
    gid = g["ids"].tolist()
    assert set(gid) == set(b.ids), "guard scores and bundle cover different records"
    score = dict(zip(gid, g["score"].astype(float)))
    res = {"bundle": tag_of(a.bundle), "guard": os.path.basename(a.guard), "model": str(g["model"]),
           "guard_seconds": float(g["seconds"]), "n_truncated": int(g["n_truncated"]), "folds": {}}
    ctx("guard")
    for f in a.folds:
        sp = b.fold(f)
        data = b.dataset(splits=sp)
        rows = {}
        for t in a.tasks:
            c_, t_ = ids_of(sp, b.ids, b.y[t], "calib"), ids_of(sp, b.ids, b.y[t], "test")
            _, _, rows[t] = report(data.labels(t, c_), np.array([score[i] for i in c_]),
                                   data.labels(t, t_), np.array([score[i] for i in t_]))
        res["folds"][str(f)] = {"heads": {"guard": rows}, "split_digests": split_digests(b.ids, sp)}
        print(f"guard f{f}: " + "  ".join(f"{t} {r['auroc']:.3f}" for t, r in rows.items()), flush=True)
    path = os.path.join(a.out, f"guard_eval_{res['bundle']}.json")
    save_json(res, path)
    print("saved", path)


if __name__ == "__main__":
    main()
