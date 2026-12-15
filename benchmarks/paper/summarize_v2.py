"""The fold-evaluation numbers of the paper, from benchmarks/results/paper/*.json, into one JSON.

Covers the fold results, label budgets, in-context learning, the encoder learning curve and the
clean timings. The single-split studies of the earlier run (validation size, calibration maps,
Granite timings, Qwen 8B) come from that run's own result files (e6_*, e7_*, e8_*, speed.json).
Values are kept to 6 decimals so that the paper rounds once.

    python benchmarks/paper/summarize_v2.py            # strict: every expected input, fold and task
    python benchmarks/paper/summarize_v2.py --lenient  # partial results while runs are in progress

Folds: 5 disjoint test folds. A method's score per fold is the mean over heads; we report
mean ± sd over folds. Paired differences use the Nadeau-Bengio corrected resampled t interval,
an approximation to the dependence that overlapping training sets induce:
var * (1/k + r), t with k-1 df, r = mean over folds of n_test / n_train. The intervals are not
adjusted for multiplicity; the primary family (four main-benchmark AUROC contrasts) also gets
Holm-adjusted p-values. ``denominator_sensitivity`` repeats the main intervals with
r = n_test / (n_train + n_val + n_calib).

Strict mode fails (SummaryError) on a missing input, fold keys other than 0-4, a method whose
task set differs between folds or from the reference method (except declared subsets), and
non-finite metrics. The output is written with allow_nan=False.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
from scipy import stats

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "paper")
SOURCES = {"sms": ["sms_spam"], "enron": ["email_spam"], "civil": ["toxic", "insult", "obscene", "identity_attack"],
           "sst2": ["positive"], "ag": ["news_world", "news_sports", "news_business", "news_scitech"]}
METRICS = ("auroc", "pr_auc", "f1", "ece", "brier", "log_loss")
FOLDS = ["0", "1", "2", "3", "4"]
PRIMARY = ("tfidf_tuned", "zero_shot", "embed", "encoder_multitask")    # main-benchmark AUROC family
SUBSETS = {("goemotions", "zero_shot")}           # methods declared to cover a subset of the labels
BUDGET_SUBSET = ["positive", "toxic", "news_scitech", "sms_spam"]   # the encoder learning-curve labels
EXPECTED = ["folds_text_qwen3-4b-instruct-2507.json", "folds_goemotions_qwen3-4b-instruct-2507.json",
            "folds_ecthr_qwen3-4b-instruct-2507.json", "folds_irony_qwen3-4b-instruct-2507.json",
            "folds_image_qwen3-vl-2b-instruct.json", "folds_video_qwen3-vl-2b-instruct.json",
            "folds_text_granite-3.3-2b-instruct.json", "folds_text_granite-3.3-8b-instruct.json",
            "budget_text_qwen3-4b-instruct-2507.json", "icl_qwen3-4b-instruct-2507.json",
            "e1v2_text_curve_modernbert-base.json", "e1v2_text_perlabel_modernbert-base.json",
            "e1v2_text_multitask_modernbert-base.json", "e1v2_goemotions_multitask_modernbert-base.json",
            "e1v2_ecthr_multitask_modernbert-base.json", "e1v2_irony_perlabel_modernbert-base.json",
            "speed_clean.json"]
STRICT = True


class SummaryError(Exception):
    pass


def need(cond, msg):
    if not cond:
        raise SummaryError(msg)


def load(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        need(not STRICT, f"missing input {name}")
        return None
    return json.load(open(p))


def r6(x):
    return round(float(x), 6)


def ms(v):
    v = np.asarray(v, float)
    need(np.all(np.isfinite(v)), f"non-finite values {v}")
    return {"mean": r6(v.mean()), "sd": r6(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": int(len(v))}


def nb_interval(d, ratio):
    d = np.asarray(d, float)
    need(np.all(np.isfinite(d)), f"non-finite paired differences {d}")
    k = len(d)
    se = math.sqrt(d.var(ddof=1) * (1 / k + ratio))
    h = stats.t.ppf(0.975, k - 1) * se
    p = float(2 * stats.t.sf(abs(d.mean()) / se, k - 1)) if se > 0 else 0.0
    return {"mean": r6(d.mean()), "lo": r6(d.mean() - h), "hi": r6(d.mean() + h), "p": r6(p),
            "per_fold": [r6(x) for x in d]}


def holm(pvals):
    """Holm step-down adjusted p-values, {name: p_adj}."""
    order = sorted(pvals, key=pvals.get)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvals[k]))
        out[k] = r6(running)
    return out


def fold_heads(folds_json):
    """{method: {fold: {task: row}}} from a folds_*.json."""
    out = {}
    for f, x in folds_json["folds"].items():
        for m, heads in x["heads"].items():
            out.setdefault(m, {})[f] = heads
    return out


def add_encoder(per, data):
    for mode in ("perlabel", "multitask"):
        name = f"e1v2_{data}_{mode}_modernbert-base.json"
        expected = name in EXPECTED
        p = os.path.join(R, name)
        if not os.path.exists(p):
            need(not (STRICT and expected), f"missing input {name}")
            continue
        e = json.load(open(p))
        per[f"encoder_{mode}"] = {f: v["heads"] for f, v in e["folds"].items()}


def check(per, dataset, ref="probe_auto"):
    """Strict structure: folds exactly 0-4, the same tasks on every fold, finite metrics."""
    need(ref in per, f"{dataset}: no {ref} results")
    ref_tasks = set(per[ref]["0"]) if "0" in per[ref] else set()
    for m, fh in per.items():
        need(sorted(fh) == FOLDS, f"{dataset}/{m}: folds {sorted(fh)} != {FOLDS}")
        tasks = [set(fh[f]) for f in FOLDS]
        need(all(t == tasks[0] for t in tasks), f"{dataset}/{m}: task set differs between folds")
        if (dataset, m) in SUBSETS:
            need(tasks[0] < ref_tasks, f"{dataset}/{m}: declared subset is not a subset of {ref}")
        else:
            need(tasks[0] == ref_tasks, f"{dataset}/{m}: tasks {sorted(tasks[0] ^ ref_tasks)} differ from {ref}")
        for f in FOLDS:
            for t, h in fh[f].items():
                for k in ("auroc", "pr_auc", "f1", "ece", "brier"):
                    if k in h:
                        need(h[k] is not None and math.isfinite(h[k]), f"{dataset}/{m}/f{f}/{t}: {k}={h[k]}")


def per_fold_metric(fh, k, tasks):
    out = []
    for f in FOLDS:
        hs = [fh[f][t][k] for t in tasks if t in fh[f] and fh[f][t].get(k) is not None]
        need(len(hs) == len(tasks) or not STRICT, f"metric {k}: {len(hs)} of {len(tasks)} tasks present")
        out.append(float(np.mean(hs)) if hs else float("nan"))
    return out


def method_table(per, tasks, ratio, base="probe_auto", metrics=METRICS):
    """Table over ``tasks`` (the same tasks for every method) and paired differences against ``base``."""
    tab, pf = {}, {}
    for m, fh in per.items():
        if not all(t in fh["0"] for t in tasks):
            continue
        rows = {}
        for k in metrics:
            if all(k in fh[f][t] for f in FOLDS for t in tasks):
                v = per_fold_metric(fh, k, tasks)
                rows[k] = ms(v)
                pf.setdefault(k, {})[m] = v
        tab[m] = rows
    paired = {k: {m: nb_interval(np.array(v) - np.array(pf[k][base]), ratio) for m, v in pf[k].items() if m != base}
              for k in pf if base in pf[k]}
    return tab, paired


def macro_by_source(per):
    out = {}
    for m, fh in per.items():
        vals = []
        for f in FOLDS:
            heads = fh[f]
            src = [np.mean([heads[t]["auroc"] for t in ts if t in heads]) for ts in SOURCES.values()
                   if any(t in heads for t in ts)]
            vals.append(np.mean(src))
        out[m] = ms(vals)
    return out


def ratios(folds_json):
    """(n_test / n_train, n_test / n_development): means over folds."""
    need(sorted(folds_json["folds"]) == FOLDS, f"{folds_json.get('bundle')}: folds {sorted(folds_json['folds'])}")
    c = [x["split_counts"] for x in folds_json["folds"].values()]
    tr = float(np.mean([x["test"] / x["train"] for x in c]))
    dev = float(np.mean([x["test"] / (x["train"] + x["val"] + x["calib"]) for x in c]))
    return tr, dev


def firing(fold_x):
    """Cross-source firing rates (the old files call them cross_source_fpr)."""
    return fold_x.get("cross_source_firing_rate", fold_x.get("cross_source_fpr", {}))


def leave_one_source_out(per, ratio):
    """Main AUROC contrasts against probe_auto with each source's labels dropped in turn."""
    all_tasks = list(per["probe_auto"]["0"])
    out = {}
    for s, ts in SOURCES.items():
        keep = [t for t in all_tasks if t not in ts]
        _, paired = method_table(per, keep, ratio, metrics=("auroc",))
        out[f"without_{s}"] = {"labels": len(keep), "paired_vs_probe_auto": paired["auroc"]}
    return out


def dataset_block(x, per, name):
    check(per, name)
    r, r_dev = ratios(x)
    tasks = list(per["probe_auto"]["0"])
    tab, paired = method_table(per, tasks, r)
    _, paired_full = method_table(per, tasks, r, base="probe_full")
    out = {"table": tab, "paired_vs_probe_auto": paired["auroc"], "paired_by_metric": paired,
           "paired_vs_probe_full": paired_full, "test_over_train": r6(r), "test_over_development": r6(r_dev),
           "heads": len(tasks)}
    for m in per:
        if (name, m) in SUBSETS:
            sub = sorted(per[m]["0"])
            st, sd = method_table(per, sub, r)
            out[f"{m}_subset"] = {"tasks": sub, "table": st, "paired_vs_probe_auto": sd["auroc"], "paired_by_metric": sd}
            out["table"].pop(m, None)
    return out, r, r_dev


def main():
    res = {}
    t = load("folds_text_qwen3-4b-instruct-2507.json")
    if t:
        per = fold_heads(t)
        add_encoder(per, "text")
        out, r, r_dev = dataset_block(t, per, "text")
        res["text"] = out
        res["text"]["macro_by_source"] = macro_by_source(per)
        res["text"]["leave_one_source_out"] = leave_one_source_out(per, r)
        prim = {m: out["paired_vs_probe_auto"][m]["p"] for m in PRIMARY if m in out["paired_vs_probe_auto"]}
        need(len(prim) == len(PRIMARY) or not STRICT, f"primary family incomplete: {sorted(prim)}")
        res["text"]["primary_family"] = {"metric": "auroc", "contrasts": list(prim), "holm_p": holm(prim)}
        tasks = list(per["probe_auto"]["0"])
        _, alt = method_table(per, tasks, r_dev, metrics=("auroc",))
        res["text"]["denominator_sensitivity"] = {"test_over_development": r6(r_dev),
                                                  "paired_vs_probe_auto": alt["auroc"]}
        fr = {}
        for x in t["folds"].values():
            for m, d in firing(x).items():
                if d:
                    fr.setdefault(m, []).append(np.mean(list(d.values())))
        res["text"]["cross_source_firing_rate"] = {m: ms(v) for m, v in fr.items()}
        res["text"]["cross_source_firing_rate_note"] = ("share of other sources' records (labels unknown for the head) "
                                                       "that a head predicts positive; not a false-positive rate")
        f0 = firing(t["folds"]["0"])
        res["text"]["cross_source_firing_rate_by_head"] = {
            m: {k: r6(np.mean([firing(x)[m][k] for x in t["folds"].values()])) for k in f0[m]} for m in f0 if f0[m]}
        res["text"]["per_label_auroc"] = {m: {k: r6(np.mean([per[m][f][k]["auroc"] for f in FOLDS])) for k in tasks}
                                          for m in per}
        res["text"]["mean_pooling_heads"] = sum(c["pooling"] == "mean" for x in t["folds"].values()
                                                for c in x["choices"].values())
        res["text"]["early_layer_heads"] = {f: sum(c["layer"] < 36 for c in x["choices"].values())
                                            for f, x in t["folds"].items()}
        res["text"]["max_selected_layer"] = {f: max(c["layer"] for c in x["choices"].values())
                                             for f, x in t["folds"].items()}
    for d in ("goemotions", "ecthr", "irony"):
        x = load(f"folds_{d}_qwen3-4b-instruct-2507.json")
        if x:
            per = fold_heads(x)
            add_encoder(per, d)
            res[d], _, _ = dataset_block(x, per, d)
            res[d]["max_selected_layer"] = {f: max(c["layer"] for c in y["choices"].values())
                                            for f, y in x["folds"].items()}
    for d in ("image_qwen3-vl-2b-instruct", "video_qwen3-vl-2b-instruct"):
        x = load(f"folds_{d}.json")
        if x:
            per = fold_heads(x)
            name = d.split("_")[0]
            out, r, _ = dataset_block(x, per, name)
            top1 = {m: [x["folds"][f]["top1"][m] for f in FOLDS] for m in ("probe_auto", "probe_full")}
            out["top1"] = {m: ms(v) for m, v in top1.items()}
            out["top1_full_minus_auto"] = nb_interval(np.array(top1["probe_full"]) - np.array(top1["probe_auto"]), r)
            ch = [c for y in x["folds"].values() for c in y["choices"].values()]
            out["choices"] = {"heads": len(ch), "val_auroc_ge_0.9995": sum(c.get("val_auroc", 0) >= 0.9995 for c in ch),
                              "layer_pooling_counts": {f"{a}/{b}": sum((c["layer"], c["pooling"]) == (a, b) for c in ch)
                                                       for a, b in sorted({(c["layer"], c["pooling"]) for c in ch})}}
            res[name] = out
    g2, g8 = load("folds_text_granite-3.3-2b-instruct.json"), load("folds_text_granite-3.3-8b-instruct.json")
    if g2 and g8:
        p2, p8 = fold_heads(g2), fold_heads(g8)
        check(p2, "granite-2b")
        check(p8, "granite-8b")
        need(set(p2) == set(p8), "granite: different methods for 2B and 8B")
        r = ratios(g2)[0]
        out = {}
        for m in ("probe_auto", "probe_full", "zero_shot", "tfidf_tuned"):
            tasks = sorted(p2[m]["0"])
            need(tasks == sorted(p8[m]["0"]), f"granite/{m}: different tasks for 2B and 8B")
            out[m] = {}
            for k in ("auroc", "f1", "ece"):
                a, b = per_fold_metric(p2[m], k, tasks), per_fold_metric(p8[m], k, tasks)
                key = "" if k == "auroc" else f"_{k}"
                out[m].update({f"2b{key}": ms(a), f"8b{key}": ms(b),
                               f"8b_minus_2b{key}": nb_interval(np.array(b) - np.array(a), r)})
            if m in ("probe_auto", "probe_full"):
                keep = [t for t in tasks if t != "obscene"]
                a, b = per_fold_metric(p2[m], "auroc", keep), per_fold_metric(p8[m], "auroc", keep)
                out[m]["8b_minus_2b_without_obscene"] = nb_interval(np.array(b) - np.array(a), r)
        res["granite"] = out
    bud = load("budget_text_qwen3-4b-instruct-2507.json")
    if bud:
        B_all = list(map(str, bud["budgets"]))
        attempts = 5
        common = [t for t, c in bud["curve"].items() if all(B in c for B in B_all)]
        curve = {"labels": common, "split": bud.get("split"),
                 "valid_draws": {t: {B: len(c.get(B, {})) for B in B_all} for t, c in bud["curve"].items()},
                 "attempted_draws_per_label": attempts}
        for B in B_all:
            row = {}
            for k in ("auroc", "ece", "f1"):
                per_label = {t: {m: float(np.mean([d[m][k] for d in bud["curve"][t][B].values()]))
                                 for m in next(iter(bud["curve"][t][B].values()))} for t in common}
                methods = sorted(next(iter(per_label.values())))
                for m in methods:          # AUROC at row[method] (the layout the figure and table scripts read)
                    (row if k == "auroc" else row.setdefault(k, {}))[m] = ms([per_label[t][m] for t in common])
                if k == "auroc":
                    diff = [per_label[t]["probe_full"] - per_label[t]["zero_shot"] for t in common]
                    row["probe_full_minus_zero_shot"] = {**ms(diff), "labels_ahead": int(sum(x > 0 for x in diff))}
                    row["probe_full_minus_probe_auto"] = ms([per_label[t]["probe_full"] - per_label[t]["probe_auto"]
                                                             for t in common])
                    sub = [t for t in BUDGET_SUBSET if t in per_label]
                    row["encoder_curve_labels"] = {"labels": sub, **{m: r6(np.mean([per_label[t][m] for t in sub]))
                                                                     for m in methods},
                                                   "per_label": {t: {m: r6(per_label[t][m]) for m in methods}
                                                                 for t in sub}}
            n_ok = sum(len(c.get(B, {})) for c in bud["curve"].values())
            row["feasibility"] = {"valid": n_ok, "attempted": attempts * len(bud["curve"]),
                                  "labels_with_a_valid_draw": sum(B in c for c in bud["curve"].values())}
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
        ns = sorted({n for c in cur["curve"].values() for n in c}, key=int)
        res["encoder_curve_mean"] = {n: r6(np.mean([res["encoder_curve"][t][n]["mean"] for t in cur["curve"]
                                                    if n in cur["curve"][t]])) for n in ns}
    sp = load("speed_clean.json")
    if sp:
        res["speed"] = sp
    with open(os.path.join(R, "paper_v2_numbers.json"), "w") as fh:
        json.dump(res, fh, indent=1, allow_nan=False)
    for k, v in res.items():
        if isinstance(v, dict) and "table" in v:
            print(f"\n== {k}")
            for m, rows in v["table"].items():
                print(f"  {m:18s} " + "  ".join(f"{q} {rows[q]['mean']:.3f}±{rows[q]['sd']:.3f}"
                                               for q in ("auroc", "f1", "ece") if q in rows))
            for m, d in v.get("paired_vs_probe_auto", {}).items():
                print(f"  {m:18s} - probe_auto: {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]")
    if "text" in res:
        print("\nprimary family (Holm):", res["text"]["primary_family"]["holm_p"])
    print("\nsaved", os.path.join(R, "paper_v2_numbers.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lenient", action="store_true", help="allow missing inputs (runs in progress)")
    a = ap.parse_args()
    STRICT = not a.lenient
    main()
