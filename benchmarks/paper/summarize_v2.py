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
task set differs between folds or from the reference method (except declared subsets), a metric
present for only some heads, and non-finite metrics. The output is written with allow_nan=False.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter

import numpy as np
from scipy import stats

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "paper")
SOURCES = {"sms": ["sms_spam"], "enron": ["email_spam"], "civil": ["toxic", "insult", "obscene", "identity_attack"],
           "sst2": ["positive"], "ag": ["news_world", "news_sports", "news_business", "news_scitech"]}
METRICS = ("auroc", "pr_auc", "f1", "ece", "brier", "log_loss")
FOLDS = ["0", "1", "2", "3", "4"]
PRIMARY = ("tfidf_tuned", "zero_shot", "embed", "encoder_multitask")    # main-benchmark AUROC family
BUDGET_RECIPES = {"early": {"epochs": 4, "min_steps": 200, "every": 10}, "short": {"epochs": 20, "min_steps": 0, "every": 20}}
SUBSETS = {("goemotions", "zero_shot"): {"neutral", "admiration", "approval", "gratitude", "annoyance", "amusement",
                                        "curiosity", "love"}}    # methods declared to cover exactly these labels
QWEN4 = "qwen4-35b-a3b"                           # second backbone, run on three of the datasets
BUDGET_SUBSET = ["positive", "toxic", "news_scitech", "sms_spam"]   # the encoder learning-curve labels
EXPECTED = ["folds_text_qwen3-4b-instruct-2507.json", "folds_goemotions_qwen3-4b-instruct-2507.json",
            "folds_ecthr_qwen3-4b-instruct-2507.json", "folds_irony_qwen3-4b-instruct-2507.json",
            "folds_image_qwen3-vl-2b-instruct.json", "folds_video_qwen3-vl-2b-instruct.json",
            "folds_text_granite-3.3-2b-instruct.json", "folds_text_granite-3.3-8b-instruct.json",
            "budget_text_qwen3-4b-instruct-2507.json", "icl_qwen3-4b-instruct-2507.json",
            "e1v2_text_curve_modernbert-base.json", "e1v2_text_perlabel_modernbert-base.json",
            "e1v2_text_multitask_modernbert-base.json", "e1v2_text_single_modernbert-base.json",
            "e1v2_goemotions_multitask_modernbert-base.json",
            "e1v2_ecthr_multitask_modernbert-base.json", "e1v2_irony_perlabel_modernbert-base.json",
            *[f"e4_lora_{d}_qwen3-4b-instruct-2507.json" for d in ("text", "goemotions", "irony")],
            *[f"{k}_text_granite-3.3-{s}-instruct.json" for k in ("budget48", "budgetablation", "fixedlayer", "depthrules")
              for s in ("2b", "8b")],
            "speed_clean.json", "speed_mix.json", "speed_clean_repeat.json", "fold_audit.json",
            "ablation_text_qwen3-4b-instruct-2507.json",
            "ablation_goemotions_qwen3-4b-instruct-2507.json", "ablation_irony_qwen3-4b-instruct-2507.json",
            "ablation_image_qwen3-vl-2b-instruct.json", "ablation_video_qwen3-vl-2b-instruct.json",
            *[f"depthcap_{d}_qwen3-4b-instruct-2507.json" for d in ("text", "goemotions", "ecthr")],
            *[f"depthrules_{d}_qwen3-4b-instruct-2507.json" for d in ("text", "goemotions", "ecthr")],
            "depthcap_goemotions_qwen4-35b-a3b.json", *[f"serve_{d}.json" for d in ("text", "goemotions", "ecthr")],
            *[f"budget_text_qwen3-4b-instruct-2507_f{f}.json" for f in (1, 2, 3, 4)], "addcost_text_qwen3-4b-instruct-2507.json",
            "prefix_ecthr_qwen3-4b-instruct-2507.json", "e1v2_text_budget_modernbert-base.json",
            "e1v2_text_budget-early_modernbert-base.json", "e1v2_text_budget-short_modernbert-base.json",
            "budgetablation_text_qwen3-4b-instruct-2507.json", "budgetcalib_text_qwen3-4b-instruct-2507.json",
            *[f"depthnoise_{d}_qwen3-4b-instruct-2507.json" for d in ("text", "goemotions", "ecthr")],
            *[f"depthquality_{d}_qwen3-4b-instruct-2507.json" for d in ("text", "goemotions", "ecthr")],
            *[f"budget48_{d}_qwen3-4b-instruct-2507.json" for d in ("text", "trec", "emotion")],
            *[f"fixedlayer_{d}_qwen3-4b-instruct-2507.json" for d in ("text", "trec", "emotion")], "serve_zeroshot_goemotions.json",
            *[f"crossfit_{d}_qwen3-4b-instruct-2507.json" for d in ("text", "trec", "emotion")],
            *[f"budgetcontrols_{d}_qwen3-4b-instruct-2507.json" for d in ("text", "trec", "emotion")],
            *[f"zscalib_{d}_qwen3-4b-instruct-2507.json" for d in ("text", "trec", "emotion")], "ties_video_qwen3-vl-2b-instruct.json",
            *[f"budget_{d}_qwen3-4b-instruct-2507{f}.json" for d in ("trec", "emotion") for f in ("", "_f1", "_f2", "_f3", "_f4")],
            *[f"ties_{d}_qwen3-4b-instruct-2507.json" for d in ("text", "goemotions", "irony")],
            *[f"folds_{d}_qwen4-35b-a3b.json" for d in ("text", "goemotions", "irony")]]
SOURCE_OF = {"sms_spam": "sms", "email_spam": "enron", "positive": "sst2",
             **{t: "civil" for t in ("toxic", "insult", "obscene", "identity_attack")},
             **{f"news_{t}": "ag" for t in ("world", "sports", "business", "scitech")}}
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
    if se > 0:
        p = float(2 * stats.t.sf(abs(d.mean()) / se, k - 1))
    else:                                         # no variance: identical results are no evidence of a difference
        need(not d.any(), f"paired differences are constant but not zero: {d}")
        p = 1.0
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
    for mode in ("perlabel", "multitask", "single"):
        name = f"e1v2_{data}_{mode}_modernbert-base.json"
        expected = name in EXPECTED
        p = os.path.join(R, name)
        if not os.path.exists(p):
            need(not (STRICT and expected), f"missing input {name}")
            continue
        e = json.load(open(p))
        per[f"encoder_{mode}"] = {f: v["heads"] for f, v in e["folds"].items()}
    name = f"e4_lora_{data}_qwen3-4b-instruct-2507.json"      # LoRA on the probed model, one pass for all labels
    p = os.path.join(R, name)
    if os.path.exists(p):
        per["lora_single"] = {f: v["heads"] for f, v in json.load(open(p))["folds"].items()}
    else:
        need(not (STRICT and name in EXPECTED), f"missing input {name}")


def check(per, dataset, ref="probe_auto"):
    """Strict structure: folds exactly 0-4, the same tasks on every fold, finite metrics."""
    need(ref in per, f"{dataset}: no {ref} results")
    ref_tasks = set(per[ref]["0"]) if "0" in per[ref] else set()
    for m, fh in per.items():
        need(sorted(fh) == FOLDS, f"{dataset}/{m}: folds {sorted(fh)} != {FOLDS}")
        tasks = [set(fh[f]) for f in FOLDS]
        need(all(t == tasks[0] for t in tasks), f"{dataset}/{m}: task set differs between folds")
        if (dataset, m) in SUBSETS:
            need(tasks[0] == SUBSETS[(dataset, m)] and tasks[0] < ref_tasks,
                 f"{dataset}/{m}: tasks {sorted(tasks[0])} are not the declared subset of {ref}")
        else:
            need(tasks[0] == ref_tasks, f"{dataset}/{m}: tasks {sorted(tasks[0] ^ ref_tasks)} differ from {ref}")
        present = {k for f in FOLDS for h in fh[f].values() for k in METRICS if k in h}
        need("auroc" in present, f"{dataset}/{m}: no AUROC")
        for f in FOLDS:
            for t, h in fh[f].items():
                for k in METRICS:                 # a metric is there for every head or for none
                    need((k in h) == (k in present), f"{dataset}/{m}/f{f}/{t}: {k} is missing")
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


def group_diff(per, a, b, tasks):
    """Per-fold mean AUROC difference a - b over ``tasks``."""
    return np.array([np.mean([per[a][f][t]["auroc"] - per[b][f][t]["auroc"] for t in tasks]) for f in FOLDS])


def weighting_block(per, ratio, method="encoder_single"):
    """How the shared encoder's AUROC contrasts depend on the weighting of labels and sources."""
    tasks = list(per["probe_auto"]["0"])
    keep = [t for t in tasks if t != "obscene"]
    return {f"{method}_minus_{b}": {
        "equal_weight_per_source": nb_interval(np.mean([group_diff(per, method, b, ts) for ts in SOURCES.values()], 0), ratio),
        "without_obscene": nb_interval(group_diff(per, method, b, keep), ratio)} for b in ("probe_auto", "probe_full")}


def qwen4_block(q4, folds_json, dataset):
    """Qwen4 probes against the Qwen3-4B probes and the encoders on the same folds.

    The main question: main benchmark, AUROC, q4_probe_auto against encoder_single.
    """
    need(sorted(q4["folds"]) == FOLDS, f"qwen4 {dataset}: folds {sorted(q4['folds'])}")
    per, new = fold_heads(folds_json), fold_heads(q4)
    add_encoder(per, dataset)
    compared = 0
    for f in FOLDS:
        a, b = q4["folds"][f], folds_json["folds"][f]
        need(a["split_counts"] == b["split_counts"], f"qwen4 {dataset} f{f}: different split sizes")
        if "split_digests" in b:                  # not stored by the oldest fold runs (irony)
            need(a["split_digests"] == b["split_digests"], f"qwen4 {dataset} f{f}: different splits")
        for m in ("tfidf", "tfidf_tuned"):        # refitted in the Qwen4 run; does not depend on the backbone
            need(set(new[m][f]) == set(per[m][f]), f"qwen4 {dataset} f{f}: {m} tasks differ")
            for t, row in new[m][f].items():
                need(abs(row["auroc"] - per[m][f][t]["auroc"]) < 1e-9, f"qwen4 {dataset} f{f}: {m}/{t} differs")
                compared += 1
    for m in ("probe_auto", "probe_full", "zero_shot"):
        per[f"q4_{m}"] = new[m]
    check({m: v for m, v in per.items() if not m.endswith("zero_shot")}, dataset)
    zt = sorted(per["zero_shot"]["0"])
    for f in FOLDS:
        need(sorted(per["q4_zero_shot"][f]) == zt == sorted(per["zero_shot"][f]), f"qwen4 {dataset} f{f}: zero-shot tasks")
    r, _ = ratios(folds_json)
    tasks = list(per["probe_auto"]["0"])
    tab, _ = method_table(per, tasks, r)
    keep = [m for m in tab if m.startswith(("q4_probe", "probe", "encoder"))]
    out = {"heads": len(tasks), "tfidf_scores_identical": compared, "table": {m: tab[m] for m in keep}}
    for base in ("probe_auto", "probe_full", *[m for m in keep if m.startswith("encoder")], "q4_probe_full"):
        _, pd = method_table(per, tasks, r, base=base)
        out[f"minus_{base}"] = {k: {m: pd[k][m] for m in ("q4_probe_auto", "q4_probe_full") if m != base}
                                for k in ("auroc", "f1")}
    zs, zd = method_table({m: per[m] for m in ("q4_zero_shot", "zero_shot", "q4_probe_auto", "probe_auto")}, zt, r,
                          base="zero_shot")
    out["zero_shot"] = {"tasks": zt, "table": zs, "q4_minus_4b": zd["auroc"]["q4_zero_shot"]}
    gain = {p: np.array(per_fold_metric(per[f"{p}probe_auto"], "auroc", tasks))
            - np.array(per_fold_metric(per[f"{p}probe_full"], "auroc", tasks)) for p in ("q4_", "")}
    # did prompting gain more than the probe? paired, on the labels that have zero-shot questions
    z = {m: np.array(per_fold_metric(per[m], "auroc", zt)) for m in ("q4_zero_shot", "zero_shot", "q4_probe_auto", "probe_auto")}
    out["zero_shot"]["gain_minus_probe_gain"] = nb_interval(
        (z["q4_zero_shot"] - z["zero_shot"]) - (z["q4_probe_auto"] - z["probe_auto"]), r)
    out["selection_gain_q4_minus_4b"] = nb_interval(gain["q4_"] - gain[""], r)
    out["max_selected_layer"] = {f: max(c["layer"] for c in x["choices"].values()) for f, x in q4["folds"].items()}
    if dataset == "text":
        rest = [t for t in tasks if t not in SOURCES["civil"]]
        out["minus_encoder_single_by_group"] = {
            g: nb_interval(group_diff(per, "q4_probe_auto", "encoder_single", ts), r)
            for g, ts in (("civil", SOURCES["civil"]), ("other_labels", rest))}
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


def ablation_block(ab, folds_json, name):
    """Layer x pooling arms against the fixed probe, calibration maps, and near-ties in the selector's candidates."""
    need(sorted(ab["folds"]) == FOLDS, f"ablation {name}: folds {sorted(ab['folds'])}")
    r, _ = ratios(folds_json)
    tasks = sorted(ab["folds"]["0"]["heads"]["full_lastmean"])
    for f in FOLDS:            # the two arms that the fold runs also have must agree with them exactly
        for arm, m in (("auto_auto", "probe_auto"), ("full_lastmean", "probe_full")):
            for t in tasks:
                a, b = ab["folds"][f]["heads"][arm][t], folds_json["folds"][f]["heads"][m][t]
                need(all(a[k] == b[k] for k in ("auroc", "f1", "ece")), f"ablation {name} f{f} {arm}/{t} != {m}")

    def v(arm, k):
        return np.array([np.mean([ab["folds"][f]["heads"][arm][t][k] for t in tasks]) for f in FOLDS])
    out = {"heads": len(tasks), "test_over_train": r6(r), "arms": {}, "calibration": {}}
    for arm in ab["folds"]["0"]["heads"]:
        out["arms"][arm] = {k: ms(v(arm, k)) for k in ("auroc", "f1", "ece")}
        if arm != "full_lastmean":
            out["arms"][arm]["minus_fixed"] = {k: nb_interval(v(arm, k) - v("full_lastmean", k), r)
                                               for k in ("auroc", "f1")}
    for arm, by_task in ab["folds"]["0"]["calibration"].items():
        def c(mp, k, arm=arm):
            return np.array([np.mean([ab["folds"][f]["calibration"][arm][t][mp][k] for t in tasks]) for f in FOLDS])
        out["calibration"][arm] = {mp: {k: ms(c(mp, k)) for k in ("ece", "brier", "log_loss")}
                                   for mp in by_task[tasks[0]]}
        out["calibration"][arm]["platt_minus"] = {mp: {k: nb_interval(c("platt", k) - c(mp, k), r) for k in ("ece", "brier", "log_loss")}
                                                  for mp in ("none", "temperature", "isotonic")}
    ties, chosen = [], {}
    for f in FOLDS:
        for t in tasks:
            rows = [x["auroc"] for rs in ab["folds"][f]["trace"][t].values() for x in rs]
            ties.append(sum(x >= max(rows) - 5e-5 for x in rows))
            ch = ab["folds"][f]["choices"]["full_auto"][t]["pooling"]
            chosen[ch] = chosen.get(ch, 0) + 1
    out["candidates_per_head"] = len(rows)
    out["candidates_tied_at_best_val_auroc"] = {"median": float(np.median(ties)), "min": min(ties), "max": max(ties),
                                                "heads_with_more_than_one": sum(x > 1 for x in ties), "heads": len(ties)}
    out["pooling_chosen_at_full_depth"] = chosen
    deep = Counter(str(ab["folds"][f]["choices"]["argmax"][t]["layer"]) for f in FOLDS for t in tasks
                   if "argmax" in ab["folds"][f]["choices"])
    if deep:
        out["argmax_layers"] = dict(sorted(deep.items()))
    return out


def budget_folds_block(runs):
    """Label budgets on all five folds: labels valid in every fold and budget; mean over labels per fold.

    No interval: the draws of different folds come from overlapping pools and the Nadeau-Bengio ratio has no
    sensible value when a budget's training set is far smaller than the test set. SD over folds and counts instead.
    """
    need([str(r["fold"]) for r in runs] == FOLDS, "budget: folds missing")
    fps = [{k: v for k, v in r["fingerprint"].items() if k != "fold"} for r in runs]
    need(all(f == fps[0] for f in fps), "budget: the folds were run with different setups")
    B_all = list(map(str, runs[0]["budgets"]))
    tasks = list(runs[0]["curve"])
    common = [t for t in tasks if all(B in r["curve"].get(t, {}) for r in runs for B in B_all)]
    out = {"labels": common, "folds": len(runs), "by_budget": {}}
    for B in B_all:
        def cell(r, t, m, k, B=B):
            return float(np.mean([d[m][k] for d in r["curve"][t][B].values()]))
        methods = sorted(next(iter(runs[0]["curve"][common[0]][B].values())))
        row = {"methods": {}, "probe_full_minus": {}}
        for m in methods:
            row["methods"][m] = {k: ms([np.mean([cell(r, t, m, k) for t in common]) for r in runs])
                                 for k in ("auroc", "ece", "f1")}
            if m != "probe_full":
                d = np.array([[cell(r, t, "probe_full", "auroc") - cell(r, t, m, "auroc") for t in common] for r in runs])
                row["probe_full_minus"][m] = {**ms(d.mean(1)), "per_fold": [r6(x) for x in d.mean(1)],
                                              "folds_ahead": int((d.mean(1) > 0).sum()),
                                              "labels_ahead": int((d.mean(0) > 0).sum())}
        dr = [x for r in runs for t in r["draws"] for x in r["draws"][t].get(B, {}).values()]
        row["draws"] = {"attempted": len(dr), "valid": sum("rejected" not in x for x in dr),
                        "counts_seen": sorted({tuple(x["counts"].values()) for x in dr if "rejected" not in x})}
        row["valid_draws_by_label"] = {t: sum(len(r["curve"][t].get(B, {})) for r in runs) for t in tasks}
        out["by_budget"][B] = row
    return out


def budget_robust_block(runs, labels):
    """Does one source or label carry the small-budget result? Fixed minus Chosen and minus bge, AUROC.

    Per label (draws averaged within a fold, then folds), with each source's labels left out, and the spread between
    accepted draws of the same label and fold. Descriptive: no interval, as in ``budget_folds_block``.
    """
    out = {"labels": labels, "by_budget": {}}
    for B in map(str, runs[0]["budgets"]):
        row = {}
        for name, m in (("minus_chosen", "probe_auto"), ("minus_embed", "embed"), ("minus_zero_shot", "zero_shot")):
            per, sds, every = {}, [], []
            for t in labels:
                d = [[x["probe_full"]["auroc"] - x[m]["auroc"] for x in r["curve"][t][B].values()] for r in runs]
                need(all(d), f"budget robustness: {t}/{B} has a fold without draws")
                per[t] = float(np.mean([np.mean(x) for x in d]))
                every += [v for x in d for v in x]
                sds += [float(np.std(x, ddof=1)) for x in d if len(x) > 1]
            src = {s: [t for t in labels if SOURCE_OF[t] == s] for s in dict.fromkeys(SOURCE_OF[t] for t in labels)}
            row[name] = {"mean": r6(np.mean(list(per.values()))), "by_label": {t: r6(x) for t, x in per.items()},
                         "without_source": {s: r6(np.mean([per[t] for t in labels if t not in ts])) for s, ts in src.items()},
                         "draws_ahead": [sum(x > 0 for x in every), len(every)],
                         "median_sd_between_draws": r6(np.median(sds)) if sds else None}
        out["by_budget"][B] = row
    return out


def budget_stability_block(runs_by_data, labels, B="48"):
    """How stable are the Fixed probe's mean leads at one budget? Descriptive ranges for ``labels`` ((dataset, task) pairs).

    Draws are not independent (folds share records), so there is no interval: ranges over folds, over labels and over
    the means that leave one source (main benchmark) or one label out, and the spread between draws of one cell.
    """
    group = {(d, t): SOURCE_OF[t] if d == "text" else d for d, t in labels}
    out = {"labels": len(labels)}
    for name, m in (("minus_chosen", "probe_auto"), ("minus_embed", "embed"), ("minus_zero_shot", "zero_shot")):
        cell = {(d, t): [[x["probe_full"]["auroc"] - x[m]["auroc"] for x in r["curve"][t][B].values()]
                         for r in sorted(runs_by_data[d], key=lambda r: r["fold"])] for d, t in labels}
        need(all(len(c) == 5 and all(c) for c in cell.values()), "budget stability: a fold without draws")
        M = np.array([[np.mean(x) for x in cell[k]] for k in labels])
        folds, per, every = M.mean(0), M.mean(1), [v for c in cell.values() for x in c for v in x]
        less = {"source": [per[[group[k] != g for k in labels]].mean() for g in dict.fromkeys(group.values())],
                "label": [np.delete(per, i).mean() for i in range(len(per))]}
        out[name] = {"mean": r6(M.mean()), "folds": [r6(folds.min()), r6(folds.max())], "labels": [r6(per.min()), r6(per.max())],
                     "labels_ahead": int((per > 0).sum()), "draws_ahead": [sum(v > 0 for v in every), len(every)],
                     "median_sd_between_draws": r6(np.median([np.std(x, ddof=1) for c in cell.values() for x in c if len(x) > 1])),
                     **{f"without_one_{k}": [r6(min(v)), r6(max(v))] for k, v in less.items()}}
    return out


def budget_new_block(by_data):
    """Small budgets on datasets not used before (SMALLBUDGET_PLAN.md): the planned contrasts and their verdicts.

    ``by_data``: {dataset: five fold runs}. Labels need a valid draw at every budget in every fold; scores are averaged
    over draws, then labels (equal weight, both datasets pooled), then folds.
    """
    names = {"probe_full": "minus_fixed", "probe_auto": "minus_chosen", "embed": "minus_embed", "zero_shot": "minus_zero_shot"}
    labels, attempted, valid = [], {}, {}
    for d, runs in by_data.items():
        need(sorted(str(r["fold"]) for r in runs) == FOLDS, f"new-data budgets: {d} folds missing")
        fps = [{k: v for k, v in r["fingerprint"].items() if k != "fold"} for r in runs]
        need(all(f == fps[0] for f in fps), f"new-data budgets: {d} folds were run with different setups")
        need(runs[0]["budgets"] == [48, 192], "new-data budgets: unexpected budgets")
        for t in runs[0]["draws"]:
            if all(r["curve"].get(t, {}).get(B) for r in runs for B in ("48", "192")):
                labels.append((d, t))
            for B in ("48", "192"):
                dr = [x for r in runs for x in r["draws"][t][B].values()]
                attempted[B] = attempted.get(B, 0) + len(dr)
                valid.setdefault(B, {})[f"{d}/{t}"] = sum("rejected" not in x for x in dr)
    out = {"labels": [f"{d}/{t}" for d, t in labels], "attempted": attempted, "valid": valid, "by_budget": {}}
    for B in ("48", "192"):
        runs = {d: sorted(rs, key=lambda r: r["fold"]) for d, rs in by_data.items()}
        val = {m: {q: np.array([[np.mean([x[m][q] for x in runs[d][f]["curve"][t][B].values()]) for d, t in labels]
                                for f in range(5)]) for q in ("auroc", "ece", "brier")} for m in names}     # folds x labels
        row = {"methods": {m: {q: ms(a.mean(1)) for q, a in v.items()} for m, v in val.items()}, "probe_full_minus": {}}
        for m, name in names.items():
            if m == "probe_full":
                continue
            d = val["probe_full"]["auroc"] - val[m]["auroc"]
            every = [x["probe_full"]["auroc"] - x[m]["auroc"] for ds, t in labels for r in runs[ds] for x in r["curve"][t][B].values()]
            data = {ds: float(np.mean(d[:, [i for i, (e, _) in enumerate(labels) if e == ds]])) for ds in by_data}
            mean, folds = float(d.mean()), d.mean(1)
            verdict = ("replicates" if mean >= 0.01 and (folds > 0).all() and min(data.values()) > 0
                       else "does not replicate" if mean <= 0 else "mixed")
            row["probe_full_minus"][name] = {"mean": r6(mean), "per_fold": [r6(x) for x in folds], "verdict": verdict,
                                             "by_dataset": {k: r6(x) for k, x in data.items()},
                                             "by_label": {f"{ds}/{t}": r6(x) for (ds, t), x in zip(labels, d.mean(0))},
                                             "draws_ahead": [sum(x > 0 for x in every), len(every)]}
        out["by_budget"][B] = row
    return out


def budget_calib_block(bc, runs, labels):
    """Calibration maps for the Fixed probe on the label-budget draws; the Platt arm must be the stored probe run."""
    need(sorted(bc["folds"]) == FOLDS, "budget calibration: folds missing")
    maps, qs = ("none", "platt", "temperature", "isotonic", "base_rate"), ("auroc", "ece", "brier", "log_loss")
    out = {"labels": labels, "by_budget": {}}
    for B in map(str, bc["budgets"]):
        val = {m: {q: [] for q in qs} for m in maps}
        for r in runs:
            fold = {m: {q: [] for q in qs} for m in maps}
            for t in labels:
                new, old = bc["folds"][str(r["fold"])][t][B], r["curve"][t][B]
                need(set(new) == set(old), f"budget calibration: {r['fold']}/{t}/{B} has other draws than the probe run")
                for s in new:
                    for q in qs:
                        need(abs(new[s]["platt"][q] - old[s]["probe_full"][q]) < 2e-4, f"budget calibration: {t}/{B}/{s} {q}")
                for m in maps:
                    for q in qs:
                        fold[m][q].append(float(np.mean([x[m][q] for x in new.values()])))
            for m in maps:
                for q in qs:
                    val[m][q].append(float(np.mean(fold[m][q])))
        out["by_budget"][B] = {m: {q: {**ms(v), "folds_below_platt": int(sum(a < b for a, b in zip(v, val["platt"][q])))}
                                   for q, v in val[m].items()} for m in maps}
    return out


def zs_calib_block(files, runs_by_data, labels):
    """Zero-shot prompting calibrated on a draw's calib share or on all its records, next to the Fixed probe.

    Scores use the draws and labels of the probe comparison; the calib arm must be the stored zero-shot run.
    ``usable`` counts, over every label with a zero-shot question, the draws on which each pipeline can be fitted.
    """
    qs, out = ("auroc", "ece", "brier", "log_loss"), {"labels": [f"{d}/{t}" for d, t in labels], "by_budget": {}}
    for d, z in files.items():
        need(sorted(z["folds"]) == FOLDS, f"zero-shot calibration: {d} folds missing")
    for B in ("48", "192"):
        val, use = {m: {q: [] for q in qs} for m in ("calib", "all", "fixed_probe")}, {}
        for f in range(5):
            fold = {m: {q: [] for q in qs} for m in val}
            for d, t in labels:
                new = files[d]["folds"][str(f)][t][B]
                old = next(r for r in runs_by_data[d] if int(r["fold"]) == f)["curve"][t][B]
                need({s for s, x in new.items() if x["probe_usable"]} == set(old), f"zero-shot calibration: {f}/{t}/{B} draws")
                need(all(new[s]["all"]["n"] == int(B) for s in old), f"zero-shot calibration: {f}/{t}/{B} budget not used in full")
                need(all(abs(new[s]["calib"][q] - x["zero_shot"][q]) < 2e-4 for s, x in old.items() for q in qs),
                     f"zero-shot calibration: {f}/{t}/{B} differs from the stored run")
                for q in qs:
                    for m in ("calib", "all"):
                        fold[m][q].append(float(np.mean([new[s][m][q] for s in old])))
                    fold["fixed_probe"][q].append(float(np.mean([x["probe_full"][q] for x in old.values()])))
            for m in val:
                for q in qs:
                    val[m][q].append(float(np.mean(fold[m][q])))
        for d, z in files.items():
            for t in z["folds"]["0"]:
                rows = [x for f in FOLDS for x in z["folds"][f][t][B].values()]
                use[f"{d}/{t}"] = {"draws": len(rows), "probe": sum(x["probe_usable"] for x in rows),
                                   "zero_shot_all": sum(x["all_usable"] for x in rows)}
        out["by_budget"][B] = {**{m: {q: ms(v) for q, v in x.items()} for m, x in val.items()}, "usable": use,
                               "folds_all_below": {m: {q: sum(a < b for a, b in zip(val["all"][q], val[m][q])) for q in qs[1:]}
                                                   for m in ("calib", "fixed_probe")}}
    return out


def budget_rejections(runs_by_data, B="48"):
    """Draws rejected at budget B, and how many held at least three records of each class over all roles: those fail on
    how the draw was split, not for want of labels."""
    dr = [x for runs in runs_by_data.values() for r in runs for t in r["draws"] for x in r["draws"][t].get(B, {}).values()]
    rej = [(sum(x["positives"].values()), sum(x["counts"].values())) for x in dr if "rejected" in x]
    return {"attempted": len(dr), "rejected": len(rej), "with_three_of_each_class": sum(p >= 3 and n - p >= 3 for p, n in rej)}


def budget_controls_block(files, runs_by_data, zs, cf, labels):
    """Small-budget controls: selectors that differ only on ties, and the Fixed probe cross-fitted on the whole draw.

    The control run's fixed arm must be the stored Fixed probe; Chosen comes from the stored runs, zero-shot calibrated
    on all records from ``zscalib``, the centred cross-fit from ``crossfit`` (its pooled arm must be the control's). Averages: draws, then labels, then folds; each arm on exactly the same draws.
    """
    qs, out = ("auroc", "ece", "brier", "log_loss"), {"labels": [f"{d}/{t}" for d, t in labels], "by_budget": {}}
    for d, x in files.items():
        need(sorted(x["folds"]) == FOLDS, f"budget controls: {d} folds missing")
    names = ("fixed", "chosen", "shallow", "deep", "crossfit", "crossfit_centred", "zero_shot_all")
    for B in ("48", "192"):
        val, ties, tied, oof = {m: {q: [] for q in qs} for m in names}, [], [], []
        for f in range(5):
            fold = {m: {q: [] for q in qs} for m in names}
            for d, t in labels:
                new = files[d]["folds"][str(f)][t][B]
                old = next(r for r in runs_by_data[d] if int(r["fold"]) == f)["curve"][t][B]
                need(set(new) == set(old), f"budget controls: {d}/{f}/{t}/{B} has other draws than the probe run")
                need(all("crossfit" in x for x in new.values()), f"budget controls: {d}/{f}/{t}/{B} lacks a cross-fit")
                need(all(abs(x["fixed"][q] - old[s]["probe_full"][q]) < 2e-4 for s, x in new.items() for q in qs),
                     f"budget controls: {d}/{f}/{t}/{B} fixed arm is not the stored Fixed probe")
                cen = cf[d]["folds"][str(f)][t][B]
                need(all(abs(cen[s]["pooled"][q] - x["crossfit"][q]) < 2e-4 for s, x in new.items() for q in qs),
                     f"budget controls: {d}/{f}/{t}/{B} pooled cross-fit differs between the two runs")
                oof += [(cen[s]["pooled"]["oof_auroc"], cen[s]["centred"]["oof_auroc"]) for s in new]
                ties += [x["fixed_ties_best"] for x in new.values()]
                tied += [x["n_tied"] for x in new.values()]
                src = {**{m: [x[m] for x in new.values()] for m in ("fixed", "shallow", "deep", "crossfit")},
                       "chosen": [old[s]["probe_auto"] for s in new], "crossfit_centred": [cen[s]["centred"] for s in new],
                       "zero_shot_all": [zs[d]["folds"][str(f)][t][B][s]["all"] for s in new]}
                for m, rows in src.items():
                    for q in qs:
                        fold[m][q].append(float(np.mean([x[q] for x in rows])))
            for m in names:
                for q in qs:
                    val[m][q].append(float(np.mean(fold[m][q])))
        diff = {m: [a - b for a, b in zip(val[m]["auroc"], val["fixed"]["auroc"])] for m in names if m != "fixed"}
        out["by_budget"][B] = {
            "methods": {m: {q: ms(v) for q, v in x.items()} for m, x in val.items()}, "draws": len(ties),
            "auroc_minus_fixed": {m: {"mean": r6(np.mean(v)), "per_fold": [r6(x) for x in v]} for m, v in diff.items()},
            "folds_crossfit_better": {c: {m: {q: sum((a > b) if q == "auroc" else (a < b) for a, b in zip(val[c][q], val[m][q]))
                                              for q in qs} for m in ("fixed", "zero_shot_all")} for c in ("crossfit", "crossfit_centred")},
            "oof_auroc": {"pooled": r6(np.mean([a for a, _ in oof])), "centred": r6(np.mean([b for _, b in oof]))},
            "fixed_ties_best": sum(ties), "median_tied": float(np.median(tied))}
    return out


def budget48_block(files, runs_by_data, zs, cf, labels):
    """``ablation_v3.py budget48``: crossed tie preferences, whole-budget arms and class-aware allocation at 48 labels.

    ``ties`` and ``arms`` average draws, labels and folds over the valid draws of ``labels``; ``alloc`` uses every
    attempted draw of every label. The repeated arms must equal the stored runs. The rules are those of the docstring.
    """
    qs = ("auroc", "ece", "brier", "log_loss")
    sides, orders = ("shallow", "middle", "deep"), ("last_first", "lastmean_first")
    tie = {k: [] for k in ("fixed", "random", *(f"{a}/{o}" for a in sides for o in orders))}
    names = ("fixed", "fixed_cf", "fixed_nested", "bge", "bge_cf", "bge_nested", "constant", "zero_shot_all")
    val, n, same = {m: {q: [] for q in qs} for m in names}, 0, dict.fromkeys(tie, 0)
    n_nested, gap = 0, {q: [] for q in qs}
    for d, x in files.items():
        need(sorted(x["folds"]) == FOLDS and x["budget"] == 48, f"budget48: {d} folds missing")
    for f in FOLDS:
        ft, fa = {k: [] for k in tie}, {m: {q: [] for q in qs} for m in names}
        for d, t in labels:
            new = files[d]["folds"][f][t]
            old = next(r for r in runs_by_data[d] if str(r["fold"]) == f)["curve"][t]["48"]
            use = [s for s in new if new[s]["valid"]]
            need(set(use) == set(old), f"budget48: {d}/{f}/{t} has other valid draws than the probe run")
            need(all(set(names) - {"zero_shot_all", "fixed_nested", "bge_nested"} <= set(new[s]["arms"]) for s in use),
                 f"budget48: {d}/{f}/{t} lacks an arm on a valid draw")
            inner = [s for s in use if "fixed_nested" in new[s]["arms"] and "bge_nested" in new[s]["arms"]]
            need(len(inner) > 0, f"budget48: {d}/{f}/{t} has no draw with a nested choice of C")
            n_nested += len(inner)
            for q in qs:                                    # nested against val-chosen C on the same draws
                gap[q].append(np.mean([new[s]["arms"]["fixed_nested"][q] - new[s]["arms"]["fixed_cf"][q] for s in inner]))
            for s in use:
                a = new[s]["arms"]
                for got, pub in ((a["fixed"], old[s]["probe_full"]), (a["bge"], old[s]["embed"]),
                                 (a["fixed_cf"], cf[d]["folds"][f][t]["48"][s]["centred"])):
                    need(all(abs(got[q] - pub[q]) < 2e-4 for q in qs), f"budget48: {d}/{f}/{t}/{s} differs from a stored arm")
            row = [new[s]["ties"] for s in use]
            n += len(row)
            for k in tie:
                ft[k].append(np.mean([x[k] if k in ("fixed", "random") else x[k]["auroc"] for x in row]))
                same[k] += sum(k not in ("fixed", "random") and (x[k]["layer"], x[k]["pooling"]) == (36, "last+mean") for x in row)
            for m in names:
                src = [zs[d]["folds"][f][t]["48"][s]["all"] if m == "zero_shot_all" else new[s]["arms"][m] for s in (inner if m.endswith("nested") else use)]
                for q in qs:
                    fa[m][q].append(np.mean([x[q] for x in src]))
        for k in tie:
            tie[k].append(float(np.mean(ft[k])))
        for m in names:
            for q in qs:
                val[m][q].append(float(np.mean(fa[m][q])))
    loss = {k: float(np.mean(tie["fixed"]) - np.mean(v)) for k, v in tie.items()}
    lead = {a: [x - y for x, y in zip(val[f"fixed{a}"]["auroc"], val[f"bge{a}"]["auroc"])] for a in ("", "_cf", "_nested")}
    recovered = {o: r6(1 - loss[f"deep/{o}"] / loss[f"shallow/{o}"]) for o in orders}
    out = {"draws": n, "draws_nested": n_nested, "nested_minus_val_C": {q: r6(np.mean(v)) for q, v in gap.items()},
           "ties": {k: {"auroc": ms(v), "loss_vs_fixed": r6(loss[k]), "is_fixed": same[k],
                                    "folds_below_fixed": sum(a < b for a, b in zip(v, tie["fixed"]))} for k, v in tie.items()},
           "recovered_by_going_deep": recovered, "depth_rule_holds": all(v > 0.5 for v in recovered.values()),
           "arms": {m: {q: ms(v) for q, v in x.items()} for m, x in val.items()},
           "probe_minus_bge": {k or "split": {"mean": r6(np.mean(v)), "folds_ahead": sum(x > 0 for x in v)} for k, v in lead.items()}}
    ways = {"split_fixed": "fixed", "split_bge": "bge", "strat_fixed": "strat_fixed", "strat_bge": "strat_bge",
            "nested_fixed": "fixed_nested", "nested_bge": "bge_nested", "zero_shot_all": None}
    every = [(d, t) for d, x in files.items() for t in x["folds"]["0"]]
    use, both, back, k = dict.fromkeys(ways, 0), {w: {q: [] for q in qs} for w in ways if not w.startswith("split")}, \
        {w: [] for w in ways}, {"attempted": 0, "common": 0}
    for f in FOLDS:
        fb, fall = {w: {q: [] for q in qs} for w in both}, {w: [] for w in ways}
        for d, t in every:
            rows = []
            for s, x in files[d]["folds"][f][t].items():
                z = zs[d]["folds"][f][t]["48"][s]
                rows.append({w: (z["all"] if z["all_usable"] else None) if a is None else x["arms"].get(a) for w, a in ways.items()})
            k["attempted"] += len(rows)
            for w in ways:
                use[w] += sum(r[w] is not None for r in rows)
                fall[w].append(np.mean([r[w]["auroc"] if r[w] else 0.5 for r in rows]))
            ok = [r for r in rows if all(r[w] for w in both)]
            k["common"] += len(ok)
            for w in both:
                for q in qs:
                    if ok:
                        fb[w][q].append(np.mean([r[w][q] for r in ok]))
        for w in ways:
            back[w].append(float(np.mean(fall[w])))
        for w in both:
            for q in qs:
                both[w][q].append(float(np.mean(fb[w][q])))
    out["alloc"] = {**k, "labels": len(every), "usable": use, "common_scores": {w: {q: ms(v) for q, v in x.items()} for w, x in both.items()},
                    "auroc_with_fallback": {w: ms(v) for w, v in back.items()}}
    return out


def budget_ablation_block(ab, runs, labels):
    """Fixed or selected layer x pooling on the probe's label-budget draws, minus the fixed probe. No interval (see above)."""
    need(sorted(ab["folds"]) == FOLDS, "budget ablation: folds missing")
    arms = list(ab["arms"])
    need(set(arms) == {"full_lastmean", "auto_lastmean", "full_auto", "auto_auto"}, f"budget ablation: arms {arms}")
    out = {"labels": labels, "by_budget": {}}
    for B in map(str, ab["budgets"]):
        cells = {a: np.zeros((len(runs), len(labels))) for a in arms}
        for i, r in enumerate(runs):
            for j, t in enumerate(labels):
                new, old = ab["folds"][str(r["fold"])][t][B], r["curve"][t][B]
                need(set(new) == set(old), f"budget ablation: {r['fold']}/{t}/{B} has other draws than the probe run")
                for arm, m in (("full_lastmean", "probe_full"), ("auto_auto", "probe_auto")):
                    for s in new:
                        need(abs(new[s][arm]["auroc"] - old[s][m]["auroc"]) < 1e-9, f"budget ablation: {t}/{B}/{s} {arm}")
                for a in arms:
                    cells[a][i, j] = np.mean([x[a]["auroc"] for x in new.values()])
        row = {"auroc": {a: ms(c.mean(1)) for a, c in cells.items()}, "minus_fixed": {}}
        for a in arms:
            if a != "full_lastmean":
                d = cells[a] - cells["full_lastmean"]
                row["minus_fixed"][a] = {**ms(d.mean(1)), "per_fold": [r6(x) for x in d.mean(1)],
                                         "folds_behind": int((d.mean(1) < 0).sum()), "labels_behind": int((d.mean(0) < 0).sum())}
        out["by_budget"][B] = row
    return out


def ties_block(tb, folds_json):
    """Two best-val selectors that differ only in the depth preferred on ties."""
    need(sorted(tb["folds"]) == FOLDS, "ties: folds missing")
    for f in FOLDS:
        want = set(folds_json["folds"][f]["heads"]["probe_full"])
        need(set(tb["folds"][f]["heads"]) == {"ties_shallowest", "ties_deepest"}
             and all(set(h) == want for h in tb["folds"][f]["heads"].values()), f"ties f{f}: heads differ from the fold run")
    r, _ = ratios(folds_json)
    out = {}
    for k in ("auroc", "f1"):
        v = {a: np.array([np.mean([h[k] for h in tb["folds"][f]["heads"][a].values()]) for f in FOLDS])
             for a in ("ties_shallowest", "ties_deepest")}
        fix = np.array([np.mean([h[k] for h in folds_json["folds"][f]["heads"]["probe_full"].values()]) for f in FOLDS])
        out[k] = {**{a: ms(x) for a, x in v.items()},
                  **{f"{a}_minus_fixed": nb_interval(x - fix, r) for a, x in v.items()},
                  "deepest_minus_shallowest": nb_interval(v["ties_deepest"] - v["ties_shallowest"], r)}
    out["choices"] = {a: dict(Counter(f"{c['layer']}/{c['pooling']}" for f in FOLDS for c in tb["folds"][f]["choices"][a].values()))
                      for a in ("ties_shallowest", "ties_deepest")}
    return out


def budget_encoder_block(enc, runs, labels):
    """ModernBERT against the probe's methods on label-budget draws with the same seeds (the encoder's draws only).

    No interval, for the reason given in ``budget_folds_block``: per-fold differences and counts instead.
    """
    need(sorted(enc["curve"]) == FOLDS, "budget encoder: folds missing")
    out = {"labels": labels, "draws_per_cell": enc["draws_per_cell"], "by_budget": {}}
    for B in map(str, enc["budgets"]):
        cells = {}                                    # method -> metric -> folds x labels
        for r in runs:
            for t in labels:
                rows = enc["curve"][str(r["fold"])][t][B]
                need(len(rows) == enc["draws_per_cell"], f"budget encoder: {r['fold']}/{t}/{B} has {len(rows)} draws")
                stored = r["curve"][t][B]
                need(set(rows) <= set(stored), f"budget encoder: {r['fold']}/{t}/{B} draw not in the probe run")
                by = {"encoder": list(rows.values())}
                for m in next(iter(stored.values())):
                    by[m] = [stored[s][m] for s in rows]
                for m, xs in by.items():
                    for k in ("auroc", "f1", "ece"):
                        v = float(np.mean([x[k] for x in xs]))
                        need(np.isfinite(v), f"budget encoder: {m}/{k} not finite")
                        cells.setdefault(m, {}).setdefault(k, []).append(v)
        arr = {m: {k: np.array(v).reshape(len(runs), len(labels)) for k, v in x.items()} for m, x in cells.items()}
        row = {"methods": {m: {k: ms(v.mean(1)) for k, v in x.items()} for m, x in arr.items()}, "minus_encoder": {}}
        for m in ("probe_full", "probe_auto", "embed", "zero_shot"):
            d = arr[m]["auroc"] - arr["encoder"]["auroc"]
            row["minus_encoder"][m] = {**ms(d.mean(1)), "per_fold": [r6(x) for x in d.mean(1)],
                                       "folds_ahead": int((d.mean(1) > 0).sum()),
                                       "by_label": {t: r6(x) for t, x in zip(labels, d.mean(0))}}
        out["by_budget"][B] = row
    return out


def speed_block(mix, usd_per_hour=0.35):
    """Mean time per text over three random samples with the benchmark's source mix."""
    if not mix:
        return None
    runs = list(mix["samples"].values())
    mix_want = {"sms": 83, "enron": 86, "civil": 171, "sst2": 86, "ag": 86}
    need(len(runs) == 3 and all(r["texts"] == 512 and r["sources"] == mix_want for r in runs),
         "speed: expected three samples of 512 texts with the benchmark's source mix")

    def row(xs):
        v = [x["ms_per_item"] for x in xs]
        return {"ms_per_item": round(float(np.mean(v)), 2), "ms_min": min(v), "ms_max": max(v),
                "usd_per_1M_items_T4": round(float(np.mean(v)) / 3.6 * usd_per_hour, 2)}
    out = {"samples": len(runs), "texts": 512, "gpu": mix["gpu"],
           "probe": {k: {"layer": int(k), **row([r["probe"][k] for r in runs])} for k in runs[0]["probe"]}}
    for m in ("modernbert_base", "bge_large", "modernbert_base_bs16", "bge_large_bs16"):
        out[m] = row([r[m] for r in runs])
    full = out["probe"][max(out["probe"], key=int)]["ms_per_item"]
    out["share_of_full_probe_pass"] = {m: r6(out[m]["ms_per_item"] / full) for m in
                                       ("modernbert_base", "bge_large", "modernbert_base_bs16", "bge_large_bs16")}
    return out


def depthcap_block(dc, folds_json, speed):
    """One shared layer for the whole bank, chosen on val: test AUROC against full depth, and measured cost."""
    need(sorted(dc["folds"]) == FOLDS, f"depthcap: folds {sorted(dc['folds'])}")
    r, _ = ratios(folds_json)
    layers = [str(k) for k in dc["layers"]]
    te = {k: np.array([dc["folds"][f]["by_cap"][k]["test_auroc"] for f in FOLDS]) for k in layers}
    caps = [str(dc["folds"][f]["chosen_cap"]) for f in FOLDS]
    at_cap = np.array([te[k][i] for i, k in enumerate(caps)])
    cost = {k: speed["probe"][k]["ms_per_item"] if speed else None for k in layers}
    return {"rule": dc["rule"], "by_layer": {k: {"test_auroc": ms(te[k]), "ms_per_item": cost[k],
                                                 "minus_full": nb_interval(te[k] - te[layers[-1]], r)}
                                             for k in layers[:-1]} | {
                layers[-1]: {"test_auroc": ms(te[layers[-1]]), "ms_per_item": cost[layers[-1]]}},
            "chosen_cap": caps, "at_chosen_cap": ms(at_cap),
            "chosen_minus_full": nb_interval(at_cap - te[layers[-1]], r),
            "mean_ms_at_chosen_cap": r6(np.mean([cost[k] for k in caps])) if speed else None, "ms_full": cost[layers[-1]]}


def backbone_check_block(b48, ab, fl, dr, labels, B="48"):
    """The 48-label and shared-depth findings on another backbone (rules: ``granite`` in ``ablation_v3.py``).

    Draws are averaged within a label, then labels, then folds; differences are per fold. ``*_holds`` applies the rules.
    """
    for x, name in ((b48, "budget48"), (ab, "budget"), (fl, "fixedlayer"), (dr, "depthrules")):
        need(sorted(x["folds"]) == FOLDS and x["bundle"] == b48["bundle"], f"backbone check: {name} folds or bundle")
    sides, orders = ("shallow", "middle", "deep"), ("last_first", "lastmean_first")
    layers, full = [str(k) for k in fl["layers"]], str(fl["layers"][-1])
    names = ["fixed", "bge", "auto_auto", "auto_lastmean", "full_auto", "random", *(f"{a}/{o}" for a in sides for o in orders),
             *layers, "cv"]
    val, n, n_cv = {m: [] for m in names}, 0, 0
    for f in FOLDS:
        per = {m: [] for m in names}
        for t in labels:
            new, a, x = b48["folds"][f][t], ab["folds"][f][t][B], fl["folds"][f][t][B]
            use = [s for s in new if new[s]["valid"]]
            need(len(use) > 0 and set(use) == set(a) == set(x), f"backbone check: {f}/{t} has other draws in one of the runs")
            row = {m: [] for m in names}
            for s in use:
                arm, tie = new[s]["arms"], new[s]["ties"]
                for got in (a[s]["full_lastmean"]["auroc"], x[s][full]["auroc"]):
                    need(abs(got - arm["fixed"]["auroc"]) < 2e-4, f"backbone check: {f}/{t}/{s} Fixed probe differs between runs")
                k = x[s]["cv_layer"]
                n, n_cv = n + 1, n_cv + (k is None)
                got = {"fixed": arm["fixed"]["auroc"], "bge": arm["bge"]["auroc"], "random": tie["random"],
                       **{m: a[s][m]["auroc"] for m in ("auto_auto", "auto_lastmean", "full_auto")},
                       **{f"{i}/{o}": tie[f"{i}/{o}"]["auroc"] for i in sides for o in orders},
                       **{m: x[s][m]["auroc"] for m in layers}, "cv": x[s][full if k is None else str(k)]["auroc"]}
                for m in names:
                    row[m].append(got[m])
            for m in names:
                per[m].append(np.mean(row[m]))
        for m in names:
            val[m].append(float(np.mean(per[m])))
    minus = {m: {"mean": r6(np.mean(np.subtract(v, val["fixed"]))), "folds_ahead": int(sum(x > y for x, y in zip(v, val["fixed"])))}
             for m, v in val.items() if m != "fixed"}
    recovered = {o: r6(1 - minus[f"deep/{o}"]["mean"] / minus[f"shallow/{o}"]["mean"]) for o in orders}
    leads = {}
    for m, key in (("auto_auto", "fixed_over_chosen"), ("bge", "fixed_over_bge")):
        d = np.subtract(val["fixed"], val[m])
        leads[key] = {"mean": r6(d.mean()), "folds_ahead": int((d > 0).sum()), "holds": bool(d.mean() >= 0.01 and (d > 0).all())}
    H = [dr["folds"][f]["heads"] for f in FOLDS]
    tasks, ks, tol, depth = list(H[0]), [str(k) for k in dr["layers"]], dr["tolerance"], {}
    for name, agg in (("mean", np.mean), ("every_head", np.min)):
        at = [next(k for k in ks if agg([h[t]["val_auroc"][k] - h[t]["val_auroc"][ks[-1]] for t in tasks]) >= -tol - 1e-12) for h in H]
        d = np.array([[h[t]["test_auroc"][k] - h[t]["test_auroc"][ks[-1]] for t in tasks] for h, k in zip(H, at)])
        depth[name] = {"layers": at, "share_of_layers": r6(np.mean([int(k) / int(ks[-1]) for k in at])),
                       "test_minus_full": r6(d.mean()), "labels_losing_over_0.01": sorted(t for t, x in zip(tasks, d.mean(0)) if x < -0.01),
                       "banks_losing_over_0.01": int((d.min(1) < -0.01).sum())}
    shallower = np.mean([int(k) for k in depth["mean"]["layers"]]) < np.mean([int(k) for k in depth["every_head"]["layers"]])
    return {"bundle": b48["bundle"], "draws": n, "cv_not_run": n_cv, "layers": layers, "auroc": {m: ms(v) for m, v in val.items()},
            "minus_fixed": minus, **leads, "recovered_by_going_deep": recovered,
            "ties_hold": all(v > 0.5 for v in recovered.values()), "depth": {"heads": len(tasks), **depth, "holds": bool(shallower)}}


def depthrules_block(dr, dc, folds_json, speed):
    """Which layer a bank runs to when the shared rule's pooling, tolerance and point estimate are applied per head.

    ``point``: each head takes the shallowest layer whose own val AUROC is within the tolerance of full depth;
    ``shared_every_head``: the shallowest single layer that keeps every head within the tolerance (the published
    shared rule applies the tolerance to the mean over heads, so losses on some heads can offset gains on others);
    ``layer_only``: each head's layer from the bootstrap selector; ``shared``: the published shared layer.
    ``by_label``: test AUROC at the shared layer minus full depth, averaged over folds.
    """
    need(sorted(dr["folds"]) == FOLDS and dr["layers"] == dc["layers"], "depthrules: folds or layers differ")
    r, _ = ratios(folds_json)
    layers, full, tol = [str(k) for k in dr["layers"]], str(dr["layers"][-1]), dr["tolerance"]
    H = [dr["folds"][f]["heads"] for f in FOLDS]
    tasks = list(H[0])
    need(all(list(h) == tasks for h in H), "depthrules: tasks differ between folds")
    for f, h in zip(FOLDS, H):
        for k in layers:
            for q in ("val_auroc", "test_auroc"):
                got, pub = np.mean([h[t][q][k] for t in tasks]), dc["folds"][f]["by_cap"][k][q]
                need(abs(got - pub) < 2e-4, f"depthrules: fold {f} layer {k} {q} {got} is not the depthcap value {pub}")
    pick = {"point": [{t: next(k for k in layers if h[t]["val_auroc"][k] >= h[t]["val_auroc"][full] - tol) for t in tasks}
                      for h in H],
            "shared_every_head": [dict.fromkeys(tasks, next(k for k in layers if all(
                h[t]["val_auroc"][k] >= h[t]["val_auroc"][full] - tol for t in tasks))) for h in H],
            "layer_only": [{t: str(h[t]["layer_only"]) for t in tasks} for h in H],
            "shared": [{t: str(dc["folds"][f]["chosen_cap"]) for t in tasks} for f in FOLDS]}
    base = np.array([np.mean([h[t]["test_auroc"][full] for t in tasks]) for h in H])
    ms_ = {k: speed["probe"][k]["ms_per_item"] for k in layers}
    out, at = {"heads": len(tasks), "tolerance": tol, "full": ms(base), "ms_full": ms_[full], "rules": {}}, {}
    for name, ps in pick.items():
        at[name] = np.array([np.mean([h[t]["test_auroc"][p[t]] for t in tasks]) for h, p in zip(H, ps)])
        depth = [str(max(int(k) for k in p.values())) for p in ps]
        cost = float(np.mean([ms_[k] for k in depth]))
        out["rules"][name] = {"bank_depth": depth, "test_auroc": ms(at[name]), "minus_full": nb_interval(at[name] - base, r),
                              "heads_below_full": int(sum(k != full for p in ps for k in p.values())),
                              "ms_at_bank_depth": r6(cost), "share_of_full": r6(cost / ms_[full])}
    out["point_minus_shared"] = nb_interval(at["point"] - at["shared"], r)
    lab = {t: r6(np.mean([h[t]["test_auroc"][p[t]] - h[t]["test_auroc"][full] for h, p in zip(H, pick["shared"])]))
           for t in tasks}
    v = np.array(list(lab.values()))
    worst = min(lab, key=lab.get)
    out["by_tolerance"] = {}                   # the two one-layer rules at other tolerances, from the same stored scores
    for x in (0.0, 0.0025, 0.005, 0.01):
        row = {}
        for name, agg in (("shared", np.mean), ("shared_every_head", np.min)):
            ks = [next(k for k in layers if agg([h[t]["val_auroc"][k] - h[t]["val_auroc"][full] for t in tasks]) >= -x - 1e-12)
                  for h in H]
            te = [np.mean([h[t]["test_auroc"][k] - h[t]["test_auroc"][full] for t in tasks]) for h, k in zip(H, ks)]
            row[name] = {"bank_depth": ks, "share_of_full": r6(np.mean([ms_[k] for k in ks]) / ms_[full]),
                         "minus_full": r6(np.mean(te))}
        out["by_tolerance"][str(x)] = row
    need(all(out["by_tolerance"]["0.005"][n]["bank_depth"] == out["rules"][n]["bank_depth"] for n in ("shared", "shared_every_head")),
         "depthrules: tolerance sweep does not reproduce the published layers")
    out["by_label"] = {"shared_minus_full": lab, "median": r6(np.median(v)), "worst": worst, "worst_diff": lab[worst],
                       "loses_over_0.005": sorted(t for t in tasks if lab[t] < -0.005),
                       "loses_over_0.01": sorted(t for t in tasks if lab[t] < -0.01)}
    # single label-fold pairs (the two rules, and layer 25 on every fold), overall and on folds that stop early
    ways = {"shared": pick["shared"], "shared_every_head": pick["shared_every_head"], "fixed_25": [dict.fromkeys(tasks, "25")] * len(H)}
    out["label_folds"] = {}
    for name, ps in ways.items():
        x = np.array([[h[t]["test_auroc"][p[t]] - h[t]["test_auroc"][full] for t in tasks] for h, p in zip(H, ps)])
        early = np.array([p[tasks[0]] != full for p in ps])
        out["label_folds"][name] = {"pairs": x.size, "pairs_early": int(early.sum() * len(tasks)), "worst": r6(x.min()),
                                    "labels_early": len(tasks) if early.any() else 0,
                                    **{f"over_{c}": int((x < -c).sum()) for c in (0.005, 0.01)},
                                    **{f"labels_over_{c}": int((x.mean(0) < -c).sum()) for c in (0.005, 0.01)}}
    # whole banks (one per fold): how many labels of each lose more than a limit, for the one-layer rules and each fixed layer
    out["banks"] = {}
    for name, ps in {**{n: pick[n] for n in ("shared", "shared_every_head")},
                     **{f"fixed_{k}": [dict.fromkeys(tasks, k)] * len(H) for k in layers[:-1]}}.items():
        x = np.array([[h[t]["test_auroc"][p[t]] - h[t]["test_auroc"][full] for t in tasks] for h, p in zip(H, ps)])
        out["banks"][name] = {"depth": [p[tasks[0]] for p in ps], "worst_label": [r6(v) for v in x.min(1)],
                              **{f"labels_over_{c}": (x < -c).sum(1).tolist() for c in (0.005, 0.01, 0.02)}}
    out["labels_losing_at_fixed_layer"] = {}
    for k in layers[:-1]:
        x = np.mean([[h[t]["test_auroc"][k] - h[t]["test_auroc"][full] for t in tasks] for h in H], axis=0)
        out["labels_losing_at_fixed_layer"][k] = {str(c): int((x < -c).sum()) for c in (0.005, 0.01)}
    return out


def depthnoise_block(noise, rules):
    """``ablation_v3.py depthnoise``: the depth rules when no layer truly differs from full depth (its docstring has the rules).

    ``labels_losing`` adds up the datasets; the null counts are convolved, since the datasets share no records.
    """
    out = {"by_data": {}, "labels_losing": {}}
    for d, x in noise.items():
        need(sorted(x["folds"]) == FOLDS, f"depthnoise: {d} folds missing")
        need([str(x["folds"][f]["mean_rule_layer"]) for f in FOLDS] == rules[d]["rules"]["shared"]["bank_depth"],
             f"depthnoise: {d} mean-rule layers are not the published ones")
        out["by_data"][d] = {
            "heads": len(x["tasks"]),
            "null_stops_early": {k: r6(np.mean([x["folds"][f]["null_stops_early"][k] for f in FOLDS])) for k in ("every_head", "mean")},
            "null_pass": {k: {m: r6(np.mean([x["folds"][f]["null_pass"][k][m] for f in FOLDS])) for m in x["folds"]["0"]["null_pass"][k]}
                          for k in ("every_head", "mean")},
            "median_val_noise_sd": r6(np.median([s for f in FOLDS for s in x["folds"][f]["val_noise_sd"].values()]))}
    for c in ("0.005", "0.01"):
        obs, null = 0, np.ones(1)
        for d, x in noise.items():
            y = x["labels_losing_at_mean_rule_layer"][c]
            need(y["observed"] == rules[d]["label_folds"]["shared"][f"labels_over_{c}"], f"depthnoise: {d} observed losses differ")
            obs, null = obs + y["observed"], np.convolve(null, np.array(y["null_counts"]) / sum(y["null_counts"]))
        out["labels_losing"][c] = {"observed": obs, "null_mean": r6(null @ np.arange(len(null))),
                                   "null_p95": int(np.searchsorted(np.cumsum(null), 0.95)), "p_null_at_least_observed": r6(null[obs:].sum())}
    return out


def bank_risk_block(noise, rules):
    """Banks in which at least one label loses more than a limit, with the count that test-sample noise alone would give.

    One bank per dataset and fold. The rule for reading the counts is in the docstring of ``ablation_v3.py`` (depthnoise).
    """
    out = {}
    for name in next(iter(rules.values()))["banks"]:
        depth = {d: rules[d]["banks"][name]["depth"] for d in rules}
        full = {d: str(x["full"]) for d, x in noise.items()}
        early = {d: [k != full[d] for k in depth[d]] for d in depth}
        row = {"banks": sum(map(len, depth.values())), "stop_early": sum(map(sum, early.values())),
               "stop_early_by_data": {d: sum(v) for d, v in early.items()},
               "worst_label": min(min(rules[d]["banks"][name]["worst_label"]) for d in rules), "over": {}}
        for c in ("0.005", "0.01", "0.02"):
            hit = {d: [n > 0 for n in rules[d]["banks"][name][f"labels_over_{c}"]] for d in rules}
            null = np.ones(1)
            for d, x in noise.items():
                for f, k in zip(FOLDS, depth[d]):
                    p = 0.0 if k == full[d] else x["folds"][f]["null_bank_loses"][c][k]
                    null = np.convolve(null, [1 - p, p])
            n, p95 = sum(map(sum, hit.values())), int(np.searchsorted(np.cumsum(null), 0.95))
            row["over"][c] = {"observed": n, "by_data": {d: sum(v) for d, v in hit.items()},
                              "null_mean": r6(null @ np.arange(len(null))), "null_p95": p95, "above_noise": n > p95}
        out[name] = row
    return out


def depthquality_block(dq, rules, folds_json):
    """``ablation_v3.py depthquality``: F1 and probability quality of the one-layer banks, and what Platt scaling adds.

    ``at``: each one-layer rule or fixed layer against full depth. ``platt``: full depth, calibrated minus raw.
    """
    need(sorted(dq["folds"]) == FOLDS, "depthquality: folds missing")
    r, _ = ratios(folds_json)
    H = [dq["folds"][f]["heads"] for f in FOLDS]
    tasks, full = list(H[0]), str(dq["layers"][-1])
    for f, h in zip(FOLDS, H):                 # full depth must be the published Fixed probe
        for t in tasks:
            pub = folds_json["folds"][f]["heads"]["probe_full"][t]
            need(all(abs(h[t][full][m] - pub[m]) < 1e-3 for m in ("auroc", "f1", "ece")), f"depthquality: f{f} {t} is not the Fixed probe")

    def v(m, depth, raw=False):
        return np.array([np.mean([(h[t][k]["raw"] if raw else h[t][k])[m] for t in tasks]) for h, k in zip(H, depth)])
    out, top = {"heads": len(tasks), "at": {}, "platt": {}}, [full] * len(H)
    for name, x in rules["banks"].items():
        k = x["depth"]
        out["at"][name] = {m: {**ms(v(m, k)), "minus_full": nb_interval(v(m, k) - v(m, top), r)}
                           for m in ("auroc", "f1", "brier", "log_loss", "ece")}
        out["at"][name]["raw_brier"] = ms(v("brier", k, True))
    out["at"]["full"] = {m: ms(v(m, top)) for m in ("auroc", "f1", "brier", "log_loss", "ece")}
    for m in ("brier", "log_loss", "ece"):
        d = v(m, top) - v(m, top, True)
        out["platt"][m] = {"raw": ms(v(m, top, True)), "platt": ms(v(m, top)), "platt_minus_raw": nb_interval(d, r)}
    return out


def serve_speed(sv):
    """``serve_v2.py`` timings of the shared-layer banks in the shape of the ``speed.py`` files."""
    return {"probe": {k[len("shared_"):]: x for k, x in sv["systems"].items() if k.startswith("shared_")}}


def fixed_layer_block(files, runs_by_data, labels):
    """``ablation_v3.py fixedlayer``: each fixed layer, and the cross-validated one, against full depth on the budget draws.

    When the cross-validation could not be run on a draw, its layer is full depth (counted in ``cv_not_run``).
    """
    layers = next(iter(files.values()))["layers"]
    top, out = str(max(layers)), {"labels": len(labels), "layers": layers, "by_budget": {}}
    for x in files.values():
        need(sorted(x["folds"]) == FOLDS and x["layers"] == layers, "fixed layers: folds missing or other layers")
    for B in map(str, next(iter(files.values()))["budgets"]):
        arms, picks, not_run = [str(k) for k in layers] + ["cv"], Counter(), 0
        cell = {a: {q: np.zeros((len(labels), 5)) for q in ("auroc", "ece", "brier")} for a in arms}
        for i, (d, t) in enumerate(labels):
            for r in runs_by_data[d]:
                f = str(r["fold"])
                draws, old = files[d]["folds"][f][t][B], r["curve"][t][B]
                need(set(draws) == set(old), f"fixed layers: {d}/{f}/{t}/{B} has other valid draws than the probe run")
                for s, x in draws.items():
                    need(all(abs(x[top][q] - old[s]["probe_full"][q]) < 2e-4 for q in ("auroc", "ece")),
                         f"fixed layers: {d}/{f}/{t}/{B}/{s} differs from the stored Fixed probe")
                    not_run += x["cv_layer"] is None
                    picks[str(x["cv_layer"] or top)] += 1
                for a in arms:
                    for q in cell[a]:
                        cell[a][q][i, int(f)] = np.mean([x[str(x["cv_layer"] or top) if a == "cv" else a][q]
                                                         for x in draws.values()])
        row = {"draws": sum(picks.values()), "cv_picks": {k: picks[k] for k in arms[:-1]}, "cv_not_run": not_run, "arms": {}}
        for a in arms:
            diff = cell[a]["auroc"] - cell[top]["auroc"]
            row["arms"][a] = {**{q: r6(c.mean()) for q, c in cell[a].items()}, "minus_full": r6(diff.mean()),
                              "folds": [r6(diff.mean(0).min()), r6(diff.mean(0).max())],
                              "folds_ahead": int((diff.mean(0) > 0).sum()), "folds_behind": int((diff.mean(0) < 0).sum()),
                              "labels_ahead": int((diff.mean(1) > 0).sum())}
        out["by_budget"][B] = row
    return out


def fixed_layer_verdicts(parts):
    """The rule written before the run: better or worse only with the same sign on both benchmarks, 4+ of 5 folds on each."""
    out = {}
    for B, row in parts["main"]["by_budget"].items():
        for a in row["arms"]:
            x = [parts[p]["by_budget"][B]["arms"][a] for p in ("main", "new_data")]
            better = all(y["minus_full"] > 0 and y["folds_ahead"] >= 4 for y in x)
            worse = all(y["minus_full"] < 0 and y["folds_behind"] >= 4 for y in x)
            out.setdefault(B, {})[a] = "better" if better else "worse" if worse else "not separated"
    return out


def serve_zeroshot_block(z, sv):
    """Zero-shot prompting for every GoEmotions label against the Fixed probe, timed in one run."""
    need(z["split_digests"] == sv["split_digests"] and z["labels"] == sv["labels"], "zero-shot timing: splits or labels differ")
    return {**{k: z[k] for k in ("records", "batch_size", "reps", "labels", "gpu", "torch", "transformers")},
            "systems": {s: {k: x[k] for k in ("ms_per_item", "ms_per_item_reps", "time_over_full_depth", "latency_ms", "quality",
                                             "against_no_cache") if k in x} for s, x in z["systems"].items()}}


def serve_block(sv, folds_json):
    """Direct timings of trained systems on fold 0; the splits must be the published ones."""
    pub = folds_json["folds"]["0"]
    need(sv["fold"] == 0 and sv["labels"] == len(pub["heads"]["probe_auto"]), f"serve {sv['data']}: fold or labels differ")
    if "split_digests" in pub:
        need(sv["split_digests"] == pub["split_digests"], f"serve {sv['data']}: splits differ from the published fold 0")
    sy = sv["systems"]
    need({"chosen", "encoder"} <= set(sy), f"serve {sv['data']}: systems {sorted(sy)}")
    for s, x in sy.items():
        if "against_cached_features" in x:
            need(x["against_cached_features"]["mean_abs_dp"] < 0.01, f"serve {sv['data']} {s}: live scores differ from cached")
    return {**{k: sv[k] for k in ("records", "batch_size", "reps", "labels", "gpu", "torch", "transformers")}, "systems": {
        s: {k: x[k] for k in ("ms_per_item", "ms_per_item_reps", "time_over_full_depth", "latency_ms", "usd_per_1M_items_T4",
                              "quality")} | ({"layers": x["layers"]} if "layers" in x else {}) for s, x in sy.items()}}


def prefix_block(px, folds_json):
    """TF-IDF on the token prefix the probed model reads; the whole-text arms must equal the stored fold results."""
    need(sorted(px["folds"]) == FOLDS, f"prefix: folds {sorted(px['folds'])}")
    per = fold_heads(folds_json)
    for m in ("tfidf", "tfidf_tuned"):
        for f in FOLDS:
            for k, row in px["folds"][f]["heads"][f"{m}/whole"].items():
                need(abs(row["auroc"] - per[m][f][k]["auroc"]) < 1e-9, f"prefix: {m}/{f}/{k} differs from the folds file")
        per[f"{m}_prefix"] = {f: px["folds"][f]["heads"][f"{m}/first_{px['max_tokens']}"] for f in FOLDS}
    check(per, "ecthr prefix")
    r, _ = ratios(folds_json)
    tasks = list(per["probe_auto"]["0"])
    out = {"max_tokens": px["max_tokens"], "records": px["records"], "records_clipped": px["records_clipped"]}
    for base in ("probe_auto", "probe_full", "tfidf", "tfidf_tuned"):
        tab, pd = method_table(per, tasks, r, base=base)
        out[f"minus_{base}"] = {q: {m: pd[q][m] for m in ("tfidf_prefix", "tfidf_tuned_prefix")} for q in ("auroc", "f1")}
    out["table"] = {m: tab[m] for m in ("tfidf_prefix", "tfidf_tuned_prefix")}
    return out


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
        if "encoder_single" in per:
            res["text"]["shared_encoder_weighting"] = weighting_block(per, r)
        if "lora_single" in per:
            res["text"]["lora_weighting"] = weighting_block(per, r, "lora_single")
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
            px = load("prefix_ecthr_qwen3-4b-instruct-2507.json") if d == "ecthr" else None
            if px:
                res[d]["tfidf_on_model_prefix"] = prefix_block(px, x)
    for d in ("text", "goemotions", "irony"):
        q4, x = load(f"folds_{d}_{QWEN4}.json"), load(f"folds_{d}_qwen3-4b-instruct-2507.json")
        if q4 and x:
            res.setdefault("qwen4", {})[d] = qwen4_block(q4, x, d)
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
    sp, first = speed_block(load("speed_mix.json")), load("speed_clean.json")
    if sp:
        res["speed"] = sp
    if first:
        res["speed_first_512"] = first            # the earlier timing sample: SMS, Enron and Civil Comments only
    again = load("speed_clean_repeat.json")
    if again:
        res["speed_first_512_repeat"] = again
    audit = load("fold_audit.json")
    if audit:
        need(all(all(x["stored_scores_agree"].values()) and all(x["rebuilt_matches_bundle"].values())
                 for d in audit["datasets"].values() for x in d["folds"].values()), "fold audit: a fold differs")
        res["fold_audit"] = {**{d: x["verification"] for d, x in audit["datasets"].items()},
                             "small_budget_recipes": audit["small_budget_recipes"]}
    runs = [bud] + [load(f"budget_text_qwen3-4b-instruct-2507_f{f}.json") for f in (1, 2, 3, 4)]
    if all(runs):
        res["budget_folds"] = budget_folds_block(runs)
        new = {d: [x for x in (load(f"budget_{d}_qwen3-4b-instruct-2507{s}.json") for s in ("", "_f1", "_f2", "_f3", "_f4")) if x]
               for d in ("trec", "emotion")}
        if all(new.values()):
            res["budget_new_data"] = budget_new_block(new)
        zc = {d: load(f"zscalib_{d}_qwen3-4b-instruct-2507.json") for d in ("text", "trec", "emotion")}
        if all(zc.values()) and all(new.values()):
            res["zero_shot_calibration"] = {
                "main": zs_calib_block({"text": zc["text"]}, {"text": runs}, [("text", t) for t in res["budget_folds"]["labels"]]),
                "new_data": zs_calib_block({d: zc[d] for d in new}, new,
                                           [tuple(x.split("/")) for x in res["budget_new_data"]["labels"]])}
        if all(new.values()):
            res["budget_rejections_48"] = {"main": budget_rejections({"text": runs}), "new_data": budget_rejections(new)}
        ct = {d: load(f"budgetcontrols_{d}_qwen3-4b-instruct-2507.json") for d in ("text", "trec", "emotion")}
        cf = {d: load(f"crossfit_{d}_qwen3-4b-instruct-2507.json") for d in ("text", "trec", "emotion")}
        if all(ct.values()) and all(cf.values()) and all(zc.values()) and all(new.values()):
            res["budget_controls"] = {
                "main": budget_controls_block({"text": ct["text"]}, {"text": runs}, zc, cf,
                                              [("text", t) for t in res["budget_folds"]["labels"]]),
                "new_data": budget_controls_block({d: ct[d] for d in new}, new, zc, cf,
                                                  [tuple(x.split("/")) for x in res["budget_new_data"]["labels"]])}
        b4 = {d: load(f"budget48_{d}_qwen3-4b-instruct-2507.json") for d in ("text", "trec", "emotion")}
        if all(b4.values()) and all(cf.values()) and all(zc.values()) and all(new.values()):
            res["budget48"] = {
                "main": budget48_block({"text": b4["text"]}, {"text": runs}, zc, cf, [("text", t) for t in res["budget_folds"]["labels"]]),
                "new_data": budget48_block({d: b4[d] for d in new}, new, zc, cf,
                                           [tuple(x.split("/")) for x in res["budget_new_data"]["labels"]])}
        fl = {d: load(f"fixedlayer_{d}_qwen3-4b-instruct-2507.json") for d in ("text", "trec", "emotion")}
        if all(fl.values()) and all(new.values()):
            parts = {"main": fixed_layer_block({"text": fl["text"]}, {"text": runs}, [("text", t) for t in res["budget_folds"]["labels"]]),
                     "new_data": fixed_layer_block({d: fl[d] for d in new}, new,
                                                   [tuple(x.split("/")) for x in res["budget_new_data"]["labels"]])}
            res["budget_fixed_layer"] = {**parts, "verdicts": fixed_layer_verdicts(parts)}
        for size, model in (("qwen", "qwen3-4b-instruct-2507"), ("2b", "granite-3.3-2b-instruct"), ("8b", "granite-3.3-8b-instruct")):
            x = [load(f"{k}_text_{model}.json") for k in ("budget48", "budgetablation", "fixedlayer", "depthrules")]
            if all(x):
                res.setdefault("granite_checks", {})[size] = backbone_check_block(*x, res["budget_folds"]["labels"])
        bc = load("budgetcalib_text_qwen3-4b-instruct-2507.json")
        if bc:
            res["budget_calibration"] = budget_calib_block(bc, runs, res["budget_folds"]["labels"])
        res["budget_robust"] = budget_robust_block(runs, res["budget_folds"]["labels"])
        if all(new.values()):
            res["budget_stability"] = {
                "main": budget_stability_block({"text": runs}, [("text", t) for t in res["budget_folds"]["labels"]]),
                "new_data": budget_stability_block(new, [tuple(x.split("/")) for x in res["budget_new_data"]["labels"]])}
        eb = load("e1v2_text_budget_modernbert-base.json")
        if eb:
            res["budget_encoder"] = budget_encoder_block(eb, runs, res["budget_folds"]["labels"])
        for recipe in ("early", "short"):
            er = load(f"e1v2_text_budget-{recipe}_modernbert-base.json")
            if er:
                need(er["recipe"] == recipe, f"budget encoder: file for {recipe} holds recipe {er['recipe']}")
                need(er["recipe_config"] == BUDGET_RECIPES[recipe], f"budget encoder: {recipe} ran {er['recipe_config']}")
                need({f: {t: {B: sorted(r) for B, r in c.items()} for t, c in x.items()} for f, x in er["curve"].items()}
                     == {f: {t: {B: sorted(c[B]) for B in map(str, er["budgets"])} for t, c in x.items()}
                         for f, x in eb["curve"].items()}, f"budget encoder: {recipe} uses other draws than the original run")
                block = budget_encoder_block(er, runs, res["budget_folds"]["labels"])
                block["recipe_config"] = er["recipe_config"]
                for B, row in block["by_budget"].items():
                    row["chosen_epochs"] = dict(sorted(Counter(
                        d["best_epoch"] for x in er["curve"].values() for c in x.values() for d in c[B].values()).items()))
                res.setdefault("budget_encoder_recipes", {})[recipe] = block
        ba = load("budgetablation_text_qwen3-4b-instruct-2507.json")
        if ba:
            res["budget_ablation"] = budget_ablation_block(ba, runs, res["budget_folds"]["labels"])
    res["ablation"] = {}
    for d in ("text", "goemotions", "irony", "image", "video"):
        bundle = f"{d}_{'qwen3-vl-2b-instruct' if d in ('image', 'video') else 'qwen3-4b-instruct-2507'}"
        ab, x = load(f"ablation_{bundle}.json"), load(f"folds_{bundle}.json")
        if ab and x:
            res["ablation"][d] = ablation_block(ab, x, d)
        tb = load(f"ties_{bundle}.json") if d != "image" else None
        if tb and x:
            res.setdefault("ties", {})[d] = ties_block(tb, x)
    dc = load("depthcap_text_qwen3-4b-instruct-2507.json")
    if dc and t and sp:
        res["depthcap"] = depthcap_block(dc, t, sp)
    zt, zv = load("serve_zeroshot_goemotions.json"), load("serve_goemotions.json")
    if zt and zv:
        res["serve_zeroshot"] = serve_zeroshot_block(zt, zv)
    for d in ("text", "goemotions", "ecthr"):
        sv, x = load(f"serve_{d}.json"), load(f"folds_{d}_qwen3-4b-instruct-2507.json")
        if sv and x:
            res.setdefault("serve", {})[d] = serve_block(sv, x)
        if sv and x and dc and d == "text":      # the shared-layer serving estimate; "depthcap" has the backbone time
            cap = depthcap_block(dc, x, serve_speed(sv))
            res["depthcap_serving"] = {"chosen_cap": cap["chosen_cap"], "ms_full": cap["ms_full"],
                                       "mean_ms_at_chosen_cap": cap["mean_ms_at_chosen_cap"],
                                       "share_of_full": r6(cap["mean_ms_at_chosen_cap"] / cap["ms_full"])}
        dr, dk = load(f"depthrules_{d}_qwen3-4b-instruct-2507.json"), load(f"depthcap_{d}_qwen3-4b-instruct-2507.json")
        if dr and dk and sv and x:
            res.setdefault("depthrules", {})[d] = depthrules_block(dr, dk, x, serve_speed(sv))
        dq = load(f"depthquality_{d}_qwen3-4b-instruct-2507.json")
        if dq and d in res.get("depthrules", {}):
            res.setdefault("depthquality", {})[d] = depthquality_block(dq, res["depthrules"][d], x)
        dj = load(f"depthcap_{d}_qwen3-4b-instruct-2507.json") if d != "text" else None
        if dj and x:
            res.setdefault("depthcap_shared_inputs", {})[d] = depthcap_block(dj, x, serve_speed(sv) if sv else None)
    dn = {d: load(f"depthnoise_{d}_qwen3-4b-instruct-2507.json") for d in ("text", "goemotions", "ecthr")}
    if all(dn.values()) and set(dn) <= set(res.get("depthrules", {})):
        res["depthnoise"] = depthnoise_block(dn, res["depthrules"])
        if all("null_bank_loses" in f for x in dn.values() for f in x["folds"].values()):
            res["bank_risk"] = bank_risk_block(dn, res["depthrules"])
    dq, x = load(f"depthcap_goemotions_{QWEN4}.json"), load(f"folds_goemotions_{QWEN4}.json")
    if dq and x:
        res["depthcap_qwen4_goemotions"] = depthcap_block(dq, x, None)
    ac = load("addcost_text_qwen3-4b-instruct-2507.json")
    if ac:
        res["addcost"] = ac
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
