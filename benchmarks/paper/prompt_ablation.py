"""Prompt ablation (CPU): the paper's two probes on each arm's features, then the paired comparison.

    python benchmarks/paper/prompt_ablation.py average OUT.npz BUNDLE BUNDLE BUNDLE     # the meta-avg arm
    python benchmarks/paper/prompt_ablation.py fit BUNDLE --arm describe [--folds 0 1]
    python benchmarks/paper/prompt_ablation.py report [--kind text]

Fits go through ``cpu_v2.evaluate_split`` unchanged (probes only), on the paper's folds; every fold's split digests must
equal the stored ones. The plan and decision rule are in PROMPT_ABLATION_PLAN.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cpu_v2  # noqa: E402
import summarize_v2 as sv  # noqa: E402
from common_paper import Bundle, file_sha256, save_json, split_digests  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "paper")
MODEL = "qwen3-4b-instruct-2507"
PROBES = {"Fixed": "probe_full", "Chosen": "probe_auto"}
SANITY_MEAN, SANITY_FOLD = 0.003, 0.006        # allowed |classify - stored| in Fixed-probe AUROC
MIN_GAIN = 0.005                               # smallest mean AUROC change called a difference


def stored(kind):
    with open(os.path.join(OUT, f"folds_{kind}_{MODEL}.json")) as f:
        return json.load(f)


def average(out, paths):
    """Mean of the pooled states of several bundles with the same records, labels, layers and pooling."""
    zs = [np.load(p, allow_pickle=False) for p in paths]
    first = zs[0]
    feats = [k for k in first.files if k.startswith("X/")]
    for z in zs[1:]:
        if set(z.files) != set(first.files) or any(not np.array_equal(z[k], first[k]) for k in first.files
                                                   if k not in feats and k != "meta"):
            raise ValueError("the bundles differ in records, labels or layers")
    metas = [json.loads(str(z["meta"])) for z in zs]
    meta = {**metas[0], "prompt_arm": "meta-avg", "averaged": [m["prompt_arm"] for m in metas],
            "extract_seconds": round(sum(m["extract_seconds"] for m in metas), 1)}
    meta.pop("prompt", None)
    arrays = {k: first[k] for k in first.files if k not in feats and k != "meta"}
    for k in feats:
        arrays[k] = np.mean([z[k].astype(np.float32) for z in zs], 0).astype(np.float16)
    np.savez(out, **arrays, meta=np.array(json.dumps(meta)))


def fit(path, arm, folds):
    b = Bundle(path)
    if b.meta.get("prompt_arm") != arm:
        raise SystemExit(f"{path} holds arm {b.meta.get('prompt_arm')!r}, not {arm!r}")
    kind = b.meta["kind"]
    ref, feats, res = stored(kind)["folds"], b.features(), {}
    b.text, b.zs = None, {}                    # probes only
    for f in folds:
        t0, sp = time.time(), b.fold(f)
        if split_digests(b.ids, sp) != ref[str(f)]["split_digests"]:
            raise SystemExit(f"fold {f}: the split differs from the paper's")
        rows, _, choices, _ = cpu_v2.evaluate_split(b, sp, b.tasks, feats, other_fpr=False)
        res[str(f)] = {"heads": rows, "summary": cpu_v2.summarize(rows), "choices": {
            t: {k: c[k] for k in ("layer", "pooling", "val_auroc", "C")} for t, c in choices.items()}}
        print(f"{kind} {arm} f{f}", {m: s["auroc"] for m, s in res[str(f)]["summary"].items()}, f"{time.time() - t0:.0f}s", flush=True)
        save_json({"kind": kind, "arm": arm, "model": b.meta["model"], "prompt": b.meta.get("prompt"),
                   "averaged": b.meta.get("averaged"), "records": len(b.ids), "extract_seconds": b.meta["extract_seconds"],
                   "bundle_sha256": file_sha256(path), "library": cpu_v2.library_info(), "folds": res},
                  os.path.join(OUT, f"prompt_ablation_{kind}_{arm}.json"))


def report(kind):
    ref = stored(kind)
    ratio, _ = sv.ratios(ref)
    pre = f"prompt_ablation_{kind}_"
    arms = {}
    for n in sorted(os.listdir(OUT)):
        if n.startswith(pre) and n != f"{pre}summary.json":
            with open(os.path.join(OUT, n)) as f:
                arms[n[len(pre):-5]] = json.load(f)
    folds = sorted(ref["folds"])
    for a, r in arms.items():
        if sorted(r["folds"]) != folds:
            raise SystemExit(f"{a}: folds {sorted(r['folds'])}")

    def per(r, m, metric):
        return np.array([np.mean([h[metric] for h in r["folds"][f]["heads"][m].values()]) for f in folds])
    base = arms["classify"]
    d = per(base, "probe_full", "auroc") - per(ref, "probe_full", "auroc")
    res = {"kind": kind, "test_over_train": round(ratio, 5),
           "sanity": {"stored_fixed_auroc": round(float(per(ref, "probe_full", "auroc").mean()), 4), "classify_minus_stored": [
               round(float(x), 5) for x in d], "pass": bool(abs(d.mean()) <= SANITY_MEAN and abs(d).max() <= SANITY_FOLD)}, "arms": {}}
    for a, r in arms.items():
        row = res["arms"][a] = {"ms_per_text": round(1000 * r["extract_seconds"] / r["records"], 1)}
        for label, m in PROBES.items():
            row[label] = {k: {"mean": round(float(per(r, m, k).mean()), 4), "sd": round(float(per(r, m, k).std(ddof=1)), 4)}
                          for k in ("auroc", "pr_auc", "f1", "ece")}
            if a != "classify":
                row[label]["minus_classify"] = {k: sv.nb_interval(per(r, m, k) - per(base, m, k), ratio)
                                                for k in ("auroc", "pr_auc", "f1", "ece")}
                row[label]["per_label_auroc"] = {t: sv.nb_interval(
                    [r["folds"][f]["heads"][m][t]["auroc"] - base["folds"][f]["heads"][m][t]["auroc"] for f in folds], ratio)
                    for t in base["folds"]["0"]["heads"][m]}
    others = [a for a in arms if a != "classify"]
    if others:
        res["holm_fixed_auroc"] = sv.holm({a: res["arms"][a]["Fixed"]["minus_classify"]["auroc"]["p"] for a in others})
    if "describe" in arms:
        x = res["arms"]["describe"]["Fixed"]["minus_classify"]["auroc"]
        res["decision"] = ("describe helps" if x["lo"] > 0 and x["mean"] >= MIN_GAIN else
                           "describe hurts" if x["hi"] < 0 and x["mean"] <= -MIN_GAIN else "no clear difference")
    save_json(res, os.path.join(OUT, f"{pre}summary.json"))
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("average")
    p.add_argument("out")
    p.add_argument("bundles", nargs="+")
    p = sub.add_parser("fit")
    p.add_argument("bundle")
    p.add_argument("--arm", required=True)
    p.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    p = sub.add_parser("report")
    p.add_argument("--kind", default="text")
    a = ap.parse_args()
    if a.cmd == "average":
        average(a.out, a.bundles)
    elif a.cmd == "fit":
        fit(a.bundle, a.arm, a.folds)
    else:
        print(json.dumps(report(a.kind), indent=1))


if __name__ == "__main__":
    main()
