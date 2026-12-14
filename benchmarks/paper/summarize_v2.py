"""The fold-evaluation numbers of the paper, from benchmarks/results/paper/*.json, into one JSON.

Covers the fold results, label budgets, in-context learning, the encoder learning curve and the
clean timings. The single-split studies of the earlier run (validation size, calibration maps,
Granite timings, Qwen 8B) come from that run's own result files (e6_*, e7_*, e8_*, speed.json).
Values are kept to 6 decimals so that the paper rounds once.

    python benchmarks/paper/summarize_v2.py          # writes results/paper/paper_v2_numbers.json

Folds: 5 disjoint test folds. A method's score per fold is the mean over heads; we report
mean ± sd over folds. Paired differences use the Nadeau-Bengio corrected resampled t interval,
because training sets overlap across folds: var * (1/k + n_test/n_train), t with k-1 df.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
from scipy import stats

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "paper")
SOURCES = {"sms": ["sms_spam"], "enron": ["email_spam"], "civil": ["toxic", "insult", "obscene", "identity_attack"],
           "sst2": ["positive"], "ag": ["news_world", "news_sports", "news_business", "news_scitech"]}
METRICS = ("auroc", "pr_auc", "f1", "ece", "brier")


def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def ms(v):
    v = np.asarray(v, float)
    return {"mean": round(float(v.mean()), 6), "sd": round(float(v.std(ddof=1)), 6) if len(v) > 1 else 0.0,
            "n": int(len(v))}


def nb_interval(d, test_over_train):
    d = np.asarray(d, float)
    k = len(d)
    se = np.sqrt(d.var(ddof=1) * (1 / k + test_over_train))
    h = stats.t.ppf(0.975, k - 1) * se
    return {"mean": round(float(d.mean()), 6), "lo": round(float(d.mean() - h), 6), "hi": round(float(d.mean() + h), 6),
            "per_fold": [round(float(x), 6) for x in d]}


def fold_heads(folds_json):
    """{method: {fold: {task: row}}} from a folds_*.json."""
    out = {}
    for f, x in folds_json["folds"].items():
        for m, heads in x["heads"].items():
            out.setdefault(m, {})[f] = heads
    return out


def add_encoder(per, path_tpl, data):
    for mode in ("perlabel", "multitask"):
        e = load(path_tpl.format(data=data, mode=mode))
        if e:
            per[f"encoder_{mode}"] = {f: v["heads"] for f, v in e["folds"].items()}


def method_table(per, tasks=None, ratio=None):
    folds = sorted(next(iter(per.values())))
    tab, per_fold = {}, {}
    for m, fh in per.items():
        if sorted(fh) != folds:
            continue
        rows = {}
        for k in METRICS:
            vals = []
            for f in folds:
                hs = [h for t, h in fh[f].items() if (tasks is None or t in tasks) and h.get(k) is not None]
                vals.append(np.mean([h[k] for h in hs]) if hs else np.nan)
            rows[k] = ms(vals)
            if k == "auroc":
                per_fold[m] = vals
        tab[m] = rows
    diffs = {}
    if "probe_auto" in per_fold and ratio:
        for m, v in per_fold.items():
            if m != "probe_auto":
                diffs[m] = nb_interval(np.array(v) - np.array(per_fold["probe_auto"]), ratio)
    return tab, diffs


def macro_by_source(per):
    out = {}
    for m, fh in per.items():
        vals = []
        for heads in fh.values():
            src = [np.mean([heads[t]["auroc"] for t in ts if t in heads]) for ts in SOURCES.values()
                   if any(t in heads for t in ts)]
            vals.append(np.mean(src))
        out[m] = ms(vals)
    return out


def ratio_of(folds_json):
    """n_test / n_train for the Nadeau-Bengio correction: mean over folds."""
    assert len(folds_json["folds"]) == 5, f"{folds_json.get('bundle')}: expected 5 folds"
    return float(np.mean([x["split_counts"]["test"] / x["split_counts"]["train"]
                          for x in folds_json["folds"].values()]))


def main():
    res = {}
    # ---- text, Qwen3-4B
    t = load("folds_text_qwen3-4b-instruct-2507.json")
    if t:
        per = fold_heads(t)
        add_encoder(per, "e1v2_{data}_{mode}_modernbert-base.json", "text")
        r = ratio_of(t)
        tab, diffs = method_table(per, ratio=r)
        res["text"] = {"table": tab, "paired_vs_probe_auto": diffs, "macro_by_source": macro_by_source(per),
                       "test_over_train": round(r, 3)}
        fpr = {}
        for x in t["folds"].values():
            for m, d in x["cross_source_fpr"].items():
                if d:
                    fpr.setdefault(m, []).append(np.mean(list(d.values())))
        res["text"]["cross_source_fpr"] = {m: ms(v) for m, v in fpr.items()}
        res["text"]["per_label_auroc"] = {m: {k: round(float(np.mean([per[m][f][k]["auroc"] for f in per[m]])), 4)
                                              for k in per["probe_auto"]["0"]} for m in per}
        res["text"]["cross_source_fpr_by_head"] = {
            m: {k: round(float(np.mean([x["cross_source_fpr"][m][k] for x in t["folds"].values()])), 4)
                for k in t["folds"]["0"]["cross_source_fpr"][m]}
            for m in t["folds"]["0"]["cross_source_fpr"] if t["folds"]["0"]["cross_source_fpr"][m]}
        res["text"]["mean_pooling_heads"] = sum(c["pooling"] == "mean" for x in t["folds"].values()
                                                for c in x["choices"].values())
        res["text"]["early_layer_heads"] = {f: sum(c["layer"] < 36 for c in x["choices"].values())
                                            for f, x in t["folds"].items()}
    # ---- E3 datasets
    for d in ("goemotions", "ecthr", "irony"):
        x = load(f"folds_{d}_qwen3-4b-instruct-2507.json")
        if x:
            per = fold_heads(x)
            add_encoder(per, "e1v2_{data}_{mode}_modernbert-base.json", d)
            tab, diffs = method_table(per, ratio=ratio_of(x))
            res[d] = {"table": tab, "paired_vs_probe_auto": diffs, "heads": len(next(iter(x["folds"].values()))["choices"])}
            zs = per.get("zero_shot")
            if zs:
                zt = sorted(next(iter(zs.values())))
                if len(zt) < res[d]["heads"]:           # zero-shot covers a subset: compare on that subset only
                    st, sd = method_table(per, tasks=zt, ratio=ratio_of(x))
                    res[d]["zero_shot_subset"] = {"tasks": zt, "table": st, "paired_vs_probe_auto": sd}
                    res[d]["table"].pop("zero_shot", None)
                    res[d]["paired_vs_probe_auto"].pop("zero_shot", None)
    # ---- vision
    for d in ("image_qwen3-vl-2b-instruct", "video_qwen3-vl-2b-instruct"):
        x = load(f"folds_{d}.json")
        if x:
            per = fold_heads(x)
            tab, diffs = method_table(per, ratio=ratio_of(x))
            top1 = {m: ms([x["folds"][f]["top1"][m] for f in sorted(x["folds"])]) for m in ("probe_auto", "probe_full")}
            res[d.split("_")[0]] = {"table": tab, "paired_vs_probe_auto": diffs, "top1": top1}
    # ---- model size (Granite)
    g2, g8 = load("folds_text_granite-3.3-2b-instruct.json"), load("folds_text_granite-3.3-8b-instruct.json")
    if g2 and g8:
        out = {}
        for m in ("probe_auto", "probe_full", "zero_shot", "tfidf_tuned"):
            a = [np.mean([h["auroc"] for h in g2["folds"][f]["heads"][m].values()]) for f in sorted(g2["folds"])]
            b = [np.mean([h["auroc"] for h in g8["folds"][f]["heads"][m].values()]) for f in sorted(g8["folds"])]
            out[m] = {"2b": ms(a), "8b": ms(b), "8b_minus_2b": nb_interval(np.array(b) - np.array(a), ratio_of(g2))}
        for m in ("probe_auto", "probe_full"):          # the gap without the rarest label
            a = [np.mean([h["auroc"] for t, h in g2["folds"][f]["heads"][m].items() if t != "obscene"])
                 for f in sorted(g2["folds"])]
            b = [np.mean([h["auroc"] for t, h in g8["folds"][f]["heads"][m].items() if t != "obscene"])
                 for f in sorted(g8["folds"])]
            out[m]["8b_minus_2b_without_obscene"] = nb_interval(np.array(b) - np.array(a), ratio_of(g2))
        res["granite"] = out
    # ---- label budgets (every label counted)
    bud = load("budget_text_qwen3-4b-instruct-2507.json")
    if bud:
        B_all = list(map(str, bud["budgets"]))
        common = [t for t, c in bud["curve"].items() if all(B in c for B in B_all)]
        curve = {"labels": common, "split": bud.get("split"),
                 "valid_draws": {t: {B: len(c.get(B, {})) for B in B_all} for t, c in bud["curve"].items()}}
        for B in B_all:
            per_label = {t: {m: float(np.mean([d[m]["auroc"] for d in bud["curve"][t][B].values()]))
                             for m in next(iter(bud["curve"][t][B].values()))} for t in common}
            methods = sorted(next(iter(per_label.values())))
            row = {m: ms([per_label[t][m] for t in common]) for m in methods}
            diff = [per_label[t]["probe_full"] - per_label[t]["zero_shot"] for t in common]
            row["probe_full_minus_zero_shot"] = {**ms(diff), "labels_ahead": int(sum(x > 0 for x in diff))}
            curve[B] = row
        res["budget"] = curve
    icl = load("icl_qwen3-4b-instruct-2507.json")
    if icl:
        res["icl"] = {k: {t: ms([r["auroc"] for r in v[k].values()]) for t, v in icl["results"].items() if k in v}
                      for k in map(str, icl["k"])}
    cur = load("e1v2_text_curve_modernbert-base.json")
    if cur:
        res["encoder_curve"] = {t: {n: ms([r["auroc"] for r in v.values()]) for n, v in c.items()}
                                for t, c in cur["curve"].items()}
    sp = load("speed_clean.json")
    if sp:
        res["speed"] = sp
    with open(os.path.join(R, "paper_v2_numbers.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    for k, v in res.items():
        if "table" in v:
            print(f"\n== {k}")
            for m, rows in v["table"].items():
                print(f"  {m:18s} " + "  ".join(f"{q} {rows[q]['mean']:.3f}±{rows[q]['sd']:.3f}" for q in ("auroc", "f1", "ece")))
            for m, d in v.get("paired_vs_probe_auto", {}).items():
                print(f"  {m:18s} - probe_auto: {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]")
            if "top1" in v:
                print("  top1", v["top1"])
    if "granite" in res:
        print("\n== granite 8B-2B", {m: x["8b_minus_2b"] for m, x in res["granite"].items()})
    print("\nsaved", sorted(glob.glob(os.path.join(R, "paper_v2_numbers.json"))))


if __name__ == "__main__":
    main()
