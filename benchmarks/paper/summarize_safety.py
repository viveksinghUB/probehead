"""SAFETY_PLAN.md questions 1-3, 5, 6: paired AUROC differences over five folds, Nadeau-Bengio intervals;
question 4 (shift): per-fold AUROC and F1 only, no interval (different training sets).

    python benchmarks/paper/summarize_safety.py --out benchmarks/results/paper/safety_summary.json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from summarize_v2 import FOLDS, nb_interval, need, ratios  # noqa: E402

RES = os.path.join(HERE, "..", "results", "paper")
B = "qwen3-4b-instruct-2507"


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def per_fold(kind):
    """{method: {fold: {task: row}}} for every method run on this dataset, plus the split digests per fold."""
    fj = load(f"folds_{kind}_{B}.json")
    per = {m: {f: fj["folds"][f]["heads"][m] for f in FOLDS} for m in fj["folds"]["0"]["heads"]}
    dig = {f: fj["folds"][f]["split_digests"] for f in FOLDS}
    for mode in ("perlabel", "multitask"):
        p = os.path.join(RES, f"e1v2_{kind}_{mode}_modernbert-base.json")
        if os.path.exists(p):
            e = load(os.path.basename(p))
            per[f"modernbert_{mode}"] = {f: e["folds"][f]["heads"] for f in FOLDS}
            for f in FOLDS:
                if "split_digests" in e["folds"][f]:
                    need(e["folds"][f]["split_digests"] == dig[f], f"{kind} modernbert {mode} f{f}: splits differ")
    g = load(f"guard_eval_{kind}_{B}.json")
    for f in FOLDS:
        need(g["folds"][f]["split_digests"] == dig[f], f"{kind} guard f{f}: splits differ")
    per["qwen3guard"] = {f: g["folds"][f]["heads"]["guard"] for f in FOLDS}
    return per, ratios(fj)[0], list(fj["folds"]["0"]["heads"]["probe_auto"])


def mean_over(per, m, tasks, metric="auroc"):
    for f in FOLDS:
        need(set(tasks) <= set(per[m][f]), f"{m} f{f}: missing tasks {set(tasks) - set(per[m][f])}")
    return np.array([np.mean([per[m][f][t][metric] for t in tasks]) for f in FOLDS])


def compare(per, r, tasks, others, base="probe_auto", metrics=("auroc",)):
    out = {"tasks": tasks, "ratio": round(r, 4), "means": {}, "minus": {}}
    for m in [base, *others]:
        out["means"][m] = {k: round(float(mean_over(per, m, tasks, k).mean()), 4) for k in metrics}
    for m in others:
        out["minus"][m] = {k: nb_interval(mean_over(per, base, tasks, k) - mean_over(per, m, tasks, k), r)
                           for k in metrics}
    return out


def verdict(iv, metric="auroc"):
    """For ECE lower is better, so a negative difference puts the probe ahead."""
    s = -1 if metric == "ece" else 1
    lo, hi = sorted((s * iv["lo"], s * iv["hi"]))
    return "ahead" if lo > 0 else "behind" if hi < 0 else "not significantly different"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(RES, "safety_summary.json"))
    a = ap.parse_args()
    out = {}
    per, r, tasks = per_fold("beavertails")
    out["q1_beavertails_all_heads"] = compare(per, r, tasks, ["probe_full", "modernbert_multitask", "embed", "tfidf", "tfidf_tuned"])
    out["q2_beavertails_guard"] = compare(per, r, ["unsafe"], ["qwen3guard", "probe_full", "zero_shot"],
                                         metrics=("auroc", "f1", "ece"))
    per, r, tasks = per_fold("toxicchat")
    out["q2_toxicchat_guard"] = compare(per, r, ["toxicity"], ["qwen3guard", "probe_full"], metrics=("auroc", "f1", "ece"))
    out["q2_toxicchat_guard_jailbreaking"] = compare(per, r, ["jailbreaking"], ["qwen3guard"], metrics=("auroc", "f1", "ece"))
    out["q3_toxicchat_both_heads"] = compare(per, r, tasks, ["probe_full", "modernbert_perlabel", "modernbert_multitask",
                                                             "embed", "tfidf", "tfidf_tuned", "zero_shot"])
    per, r, tasks = per_fold("aegis")
    out["q5_aegis_all_heads"] = compare(per, r, tasks, ["probe_full", "modernbert_multitask", "embed", "tfidf", "tfidf_tuned"])
    out["q6_aegis_guard"] = compare(per, r, ["unsafe"], ["qwen3guard", "probe_full", "zero_shot"],
                                    metrics=("auroc", "f1", "ece"))
    sh = load("e5_shift_toxic_to_toxicchat.json")
    own = per_fold("toxicchat")[0]
    q4 = {"note": "main-benchmark toxic head applied to ToxicChat test folds; per fold, no interval",
          "token_limit_difference_allowed": sh["token_limit_difference_allowed"], "per_fold": {}}
    for f in FOLDS:
        q4["per_fold"][f] = {f"shift_{m}": {k: sh["folds"][f][m]["target_test_fold"][k] for k in ("auroc", "f1")}
                             for m in ("probe_auto", "probe_full")}
        q4["per_fold"][f].update({f"own_{m}": {k: own[m][f]["toxicity"][k] for k in ("auroc", "f1")}
                                  for m in ("probe_auto", "probe_full", "qwen3guard", "zero_shot")})
    q4["means"] = {m: {k: round(float(np.mean([q4["per_fold"][f][m][k] for f in FOLDS])), 4) for k in ("auroc", "f1")}
                   for m in q4["per_fold"]["0"]}
    out["q4_shift_toxic_to_toxicchat"] = q4
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    for q, v in out.items():
        if q.startswith("q4"):
            continue
        print(f"{q} ({len(v['tasks'])} heads, ratio {v['ratio']}); means " +
              ", ".join(f"{m} {x['auroc']:.4f}" for m, x in v["means"].items()))
        for m, d in v["minus"].items():
            for k, iv in d.items():
                print(f"   probe_auto - {m:22s} {k:5s} {iv['mean']:+.4f} [{iv['lo']:+.4f}, {iv['hi']:+.4f}]  {verdict(iv, k)}")
    print("q4 shift means: " + ", ".join(f"{m} {v['auroc']:.3f}/{v['f1']:.3f}" for m, v in q4["means"].items()))
    print("saved", a.out)


if __name__ == "__main__":
    main()
