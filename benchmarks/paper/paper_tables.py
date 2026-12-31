"""LaTeX tables for the paper's appendix, generated from results/paper/paper_v2_numbers.json.

    python benchmarks/paper/paper_tables.py OUT_DIR      # writes OUT_DIR/tab_*.tex

No number in these tables is typed by hand. Differences are probe minus baseline (positive
favours the Chosen probe), Nadeau-Bengio corrected 95% intervals, as in the paper.
"""
from __future__ import annotations

import json
import os
import sys

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "paper")
NAMES = {"tfidf_tuned": "TF-IDF, tuned", "zero_shot": "Zero-shot", "embed": "bge-large",
         "encoder_multitask": "ModernBERT, multi-task", "encoder_perlabel": "ModernBERT, per label",
         "encoder_single": "ModernBERT, shared", "lora_single": "Qwen3-4B + LoRA"}
SHORT = {"tfidf_tuned": "TF-IDF, tuned", "zero_shot": "Zero-shot", "embed": "bge-large",
         "encoder_multitask": "ModernBERT, per source"}
# the main benchmark trains its encoders per label (11 models), per source (5) or jointly (1);
# GoEmotions and ECtHR have one source, so their multi-task encoder keeps the name in NAMES
MAIN_NAMES = {**NAMES, "encoder_multitask": "ModernBERT, per source", "encoder_single": "ModernBERT, joint"}
SRC = {"sms": "SMS Spam", "enron": "Enron", "civil": "Civil Comments", "sst2": "SST-2", "ag": "AG News"}


def flip(d, n=3):
    """Baseline minus probe in the file; the tables show probe minus baseline."""
    return f"${-d['mean']:+.{n}f}$ [${-d['hi']:+.{n}f}$, ${-d['lo']:+.{n}f}$]"


def robustness(v) -> str:
    t = v["text"]
    cols = ["tfidf_tuned", "zero_shot", "embed", "encoder_multitask"]
    rows = [("All 11", t["paired_vs_probe_auto"])]
    rows += [(f"No {SRC[k.removeprefix('without_')]} ({x['labels']})", x["paired_vs_probe_auto"])
             for k, x in t["leave_one_source_out"].items()]
    den = t["denominator_sensitivity"]
    rows.append((f"All 11, ratio {den['test_over_development']:.2f}\\textsuperscript{{a}}",
                 den["paired_vs_probe_auto"]))
    out = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
           "Labels & " + " & ".join(SHORT[c] for c in cols) + r" \\", r"\midrule"]
    out += [f"{name} & " + " & ".join(flip(d[c]) for c in cols) + r" \\" for name, d in rows]
    h = t["primary_family"]["holm_p"]
    out += [r"\midrule", "Holm $p$, all 11 & " + " & ".join(f"{h[c]:.3f}" for c in cols) + r" \\",
            r"\bottomrule", r"\end{tabular}",
            r"\\[2pt]\textsuperscript{a}\,Interval ratio $n_{\text{test}}/n_{\text{train+val+calib}}$ instead of "
            r"$n_{\text{test}}/n_{\text{train}}$."]
    return "\n".join(out)


def operational(v) -> str:
    ds = [("text", "Main (11)", ("encoder_perlabel", "encoder_multitask", "encoder_single")),
          ("goemotions", "GoEmotions (18)", ("encoder_multitask",)), ("ecthr", "ECtHR (8)", ("encoder_multitask",)),
          ("irony", "Irony (1)", ("encoder_perlabel",))]
    out = [r"\begin{tabular}{llccc}", r"\toprule", r"Dataset & Baseline & PR-AUC & F1 & Brier $\downarrow$ \\",
           r"\midrule"]
    for d, label, encs in ds:
        pm = v[d]["paired_by_metric"]
        for b in (*encs, "embed"):
            # Brier: lower is better, so probe minus baseline > 0 favours the baseline; shown as is
            names = MAIN_NAMES if d == "text" else NAMES
            out.append(f"{label} & {names[b]} & {flip(pm['pr_auc'][b])} & {flip(pm['f1'][b])} & "
                       f"{flip(pm['brier'][b])}" + r" \\")
            label = ""
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def budget(v) -> str:
    b = v["budget_folds"]["by_budget"]
    Bs = list(b)
    ms = [("probe_full", "Probe, Fixed"), ("probe_auto", "Probe, Chosen"), ("embed", "bge-large"),
          ("zero_shot", "Zero-shot"), ("tfidf_tuned", "TF-IDF, tuned")]
    out = [r"\begin{tabular}{ll" + "c" * len(Bs) + "}", r"\toprule",
           "Metric & Method & " + " & ".join(Bs) + r" \\", r"\midrule"]
    for k, kname in (("ece", r"ECE $\downarrow$"), ("f1", "F1")):
        for i, (m, name) in enumerate(ms):
            out.append(f"{kname if i == 0 else ''} & {name} & " + " & ".join(f"{b[B]['methods'][m][k]['mean']:.3f}" for B in Bs)
                       + r" \\")
        out.append(r"\midrule")
    out.append(r"Valid draws & all 11 labels & " + " & ".join(
        f"{b[B]['draws']['valid']}/{b[B]['draws']['attempted']}" for B in Bs) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def draws(v) -> str:
    b = v["budget_folds"]["by_budget"]
    out = [r"\begin{tabular}{l" + "c" * len(b) + "}", r"\toprule", "Label & " + " & ".join(b) + r" \\", r"\midrule"]
    for t in next(iter(b.values()))["valid_draws_by_label"]:
        name = t.replace("_", r"\_")
        out.append(f"\\texttt{{{name}}} & " + " & ".join(str(x["valid_draws_by_label"][t]) for x in b.values()) + r" \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def iv(d, n=3):
    """Difference as stored, with its interval."""
    return f"${d['mean']:+.{n}f}$ [${d['lo']:+.{n}f}$, ${d['hi']:+.{n}f}$]"


ARMS = [("auto_lastmean", "chosen", "last+mean"), ("full_auto", "full", "chosen"), ("auto_auto", "chosen", "chosen"),
        ("ties_deepest", "best val", "best val"), ("full_last", "full", "last"), ("min_last", "shallowest", "last")]


def ablation(v) -> str:
    """Arm minus the fixed probe: AUROC on the text datasets, F1 on video (its AUROC is saturated)."""
    cols = [("text", "auroc", "Main, AUROC"), ("goemotions", "auroc", "GoEmotions, AUROC"),
            ("irony", "auroc", "Irony, AUROC"), ("video", "f1", "Video, F1")]
    out = [r"\begin{tabular}{llcccc}", r"\toprule", "Layer & Pooling & " + " & ".join(c[2] for c in cols) + r" \\",
           r"\midrule"]
    for arm, layer, pool in ARMS:
        cells = []
        for d, k, _ in cols:
            x = (v["ties"][d][k]["ties_deepest_minus_fixed"] if arm == "ties_deepest"
                 else v["ablation"][d]["arms"][arm]["minus_fixed"][k])
            cells.append("identical" if x["mean"] == x["lo"] == x["hi"] == 0 else iv(x))
        out.append(f"{layer} & {pool} & " + " & ".join(cells) + r" \\")
    out += [r"\midrule", r"\multicolumn{2}{l}{Fixed probe} & " + " & ".join(
        f"{v['ablation'][d]['arms']['full_lastmean'][k]['mean']:.3f}" for d, k, _ in cols) + r" \\",
        r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def calibmaps(v) -> str:
    maps = [("none", "None"), ("platt", "Platt"), ("temperature", "Temperature"), ("isotonic", "Isotonic")]
    ds = [("text", "Main (11)"), ("goemotions", "GoEmotions (18)"), ("irony", "Irony (1)"), ("image", "CIFAR-10 (11)"),
          ("video", "UCF101 (10)")]
    out = [r"\begin{tabular}{lccccccccc}", r"\toprule",
           r" & \multicolumn{5}{c}{ECE $\downarrow$} & \multicolumn{4}{c}{Log-loss $\downarrow$} \\",
           "Dataset & " + " & ".join(n for _, n in maps) + r" & Platt $-$ none & "
           + " & ".join(n for _, n in maps) + r" \\", r"\midrule"]
    for d, name in ds:
        c = v["ablation"][d]["calibration"]["full_lastmean"]
        out.append(f"{name} & " + " & ".join(f"{c[m]['ece']['mean']:.3f}" for m, _ in maps)
                   + f" & {iv(c['platt_minus']['none']['ece'])} & "
                   + " & ".join(f"{c[m]['log_loss']['mean']:.3f}" for m, _ in maps) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def depthcap(v) -> str:
    d = v["depthcap"]
    out = [r"\begin{tabular}{lccc}", r"\toprule", r"Layer for all heads & Test AUROC & Minus full depth & ms per text \\",
           r"\midrule"]
    for k, x in d["by_layer"].items():
        out.append(f"{k} & ${x['test_auroc']['mean']:.3f} \\pm {x['test_auroc']['sd']:.3f}$ & "
                   f"{iv(x['minus_full']) if 'minus_full' in x else '--'} & {x['ms_per_item']:.2f}" + r" \\")
    a = d["at_chosen_cap"]
    out += [r"\midrule", f"Shared layer (per fold) & ${a['mean']:.3f} \\pm {a['sd']:.3f}$ & {iv(d['chosen_minus_full'])} & "
            f"{d['mean_ms_at_chosen_cap']:.2f}" + r" \\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def depthcap_shared(v) -> str:
    """One layer for all heads where every record has every label; times are end to end (serve_v2.py)."""
    out = [r"\begin{tabular}{lcccccc}", r"\toprule",
           r" & \multicolumn{3}{c}{GoEmotions (18 heads)} & \multicolumn{3}{c}{ECtHR (8 heads)} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
           r"Layer for all heads & AUROC & Minus full depth & ms & AUROC & Minus full depth & ms \\", r"\midrule"]
    ds = [v["depthcap_shared_inputs"][d] for d in ("goemotions", "ecthr")]
    for k in ds[0]["by_layer"]:
        xs = [d["by_layer"][k] for d in ds]
        out.append(f"{k} & " + " & ".join(f"${x['test_auroc']['mean']:.3f}$ & {iv(x['minus_full']) if 'minus_full' in x else '--'}"
                                           f" & {x['ms_per_item']:.1f}" for x in xs) + r" \\")
    out += [r"\midrule", "Shared layer (per fold) & " + " & ".join(
        f"${d['at_chosen_cap']['mean']:.3f}$ & {iv(d['chosen_minus_full'])} & {d['mean_ms_at_chosen_cap']:.1f}" for d in ds) + r" \\",
        r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def depthrules(v) -> str:
    """Per-head against shared depth with the same pooling, tolerance and point estimate."""
    names = {"layer_only": "Per head, bootstrap bound", "point": "Per head, point estimate",
             "shared_every_head": "One layer, every head within tolerance", "shared": "One layer, mean within tolerance"}
    out = [r"\begin{tabular}{llcccc}", r"\toprule",
           r"Dataset & Layer chosen & Bank depth, folds 0--4 & AUROC & Minus full depth & Time \\", r"\midrule"]
    for i, (d, label) in enumerate((("text", "Main (11)"), ("goemotions", "GoEmotions (18)"), ("ecthr", "ECtHR (8)"))):
        x = v["depthrules"][d]
        if i:
            out.append(r"\addlinespace")
        for j, (k, name) in enumerate(names.items()):
            y = x["rules"][k]
            out.append(f"{label if j == 0 else ''} & {name} & {', '.join(y['bank_depth'])} & ${y['test_auroc']['mean']:.3f}$ & "
                       f"{iv(y['minus_full']) if y['heads_below_full'] else 'full depth'} & {100 * y['share_of_full']:.0f}\\% \\\\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def budget_robust(v) -> str:
    """Fixed probe minus Chosen and minus bge-large at small budgets, per label and with a source left out."""
    b = v["budget_robust"]["by_budget"]
    cols = [(B, m) for B in ("48", "192") for m in ("minus_chosen", "minus_embed")]
    out = [r"\begin{tabular}{lcccc}", r"\toprule", r" & \multicolumn{2}{c}{48 labels} & \multicolumn{2}{c}{192 labels} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Fixed probe minus & Chosen & bge-large & Chosen & bge-large \\", r"\midrule"]

    def line(name, f):
        return f"{name} & " + " & ".join(f"${f(b[B][m]):+.3f}$" for B, m in cols) + r" \\"
    out += [line("\\texttt{" + t.replace("_", "\\_") + "}", lambda x, t=t: x["by_label"][t]) for t in v["budget_robust"]["labels"]]
    out += [r"\midrule", line("Mean, nine labels", lambda x: x["mean"])]
    out += [line(f"Without {SRC[s]}", lambda x, s=s: x["without_source"][s]) for s in b["48"]["minus_chosen"]["without_source"]]
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def budget_stability(v) -> str:
    """How stable are the Fixed probe's leads at 48 labels? Descriptive ranges, no interval."""
    b, rows = v["budget_stability"], {"minus_chosen": "Chosen", "minus_embed": "bge-large", "minus_zero_shot": "Zero-shot"}
    cols = ("folds", "without_one_source", "without_one_label", "labels")
    out = [r"\begin{tabular}{lcccccccc}", r"\toprule", r"Fixed probe & & & Leave one & Leave one & & Labels & Draws & SD between \\",
           r"minus & Mean & Folds & source out & label out & Single labels & ahead & ahead & draws \\"]
    for part, name in (("main", "Main benchmark, nine labels"), ("new_data", "TREC and emotion, eight labels")):
        out += [r"\midrule", rf"\multicolumn{{9}}{{l}}{{\emph{{{name}}}}} \\"]
        for m, label in rows.items():
            x = b[part][m]
            out.append(f"{label} & ${x['mean']:+.3f}$ & " + " & ".join("${:+.3f}$, ${:+.3f}$".format(*x[c]) for c in cols)
                       + f" & {x['labels_ahead']} of {b[part]['labels']} & {x['draws_ahead'][0]} of {x['draws_ahead'][1]}"
                       + f" & {x['median_sd_between_draws']:.3f} \\\\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def cost_main(v) -> str:
    """AUROC, F1, Brier score and batched time of the banks that score all labels of a record."""
    ds = [("text", "Main (11 labels)", "encoder_single"), ("goemotions", "GoEmotions (18)", "encoder_multitask"),
          ("ecthr", "ECtHR (8)", "encoder_multitask")]
    out = [r"\begin{tabular}{l" + "cccc" * 3 + "}", r"\toprule",
           "".join(rf" & \multicolumn{{4}}{{c}}{{{n}}}" for _, n, _ in ds) + r" \\",
           r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
           "System" + r" & AUROC & F1 & Brier & ms" * 3 + r" \\", r"\midrule"]

    def cell(x, t):
        return f"{x['auroc']['mean']:.3f} & {x['f1']['mean']:.3f} & {x['brier']['mean']:.3f} & " + ("--" if t is None else f"{t:.1f}")

    def bank(d, k):
        sv, r = v["serve"][d]["systems"], v["depthrules"][d]
        t = sv["shared_36"]["ms_per_item"] if k == "full" else sv["shared_25"]["ms_per_item"] if k == "fixed_25" \
            else r["rules"][k]["ms_at_bank_depth"]
        return cell(v["depthquality"][d]["at"][k], t)
    for k, n in (("full", "Probe, Fixed"), ("fixed_25", "Probe, layer 25"), ("shared_every_head", "Shared, every head (est.)"),
                 ("shared", "Shared, mean (est.)")):
        out.append(f"{n} & " + " & ".join(bank(d, k) for d, _, _ in ds) + r" \\")
    out.append("ModernBERT, shared & " + " & ".join(
        cell(v[d]["table"][m], v["serve"][d]["systems"]["encoder"]["ms_per_item"]) for d, _, m in ds) + r" \\")
    lora = [cell(v[d]["table"]["lora_single"], v["serve"][d]["systems"].get("lora", {}).get("ms_per_item"))
            if "lora_single" in v[d]["table"] else "-- & -- & -- & --" for d, _, _ in ds]
    out.append("Qwen3-4B + LoRA & " + " & ".join(lora) + r" \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def calib_main(v) -> str:
    """What Platt scaling adds to the Fixed probe with full supervision: Brier score and log-loss."""
    out = [r"\begin{tabular}{lcccccc}", r"\toprule", r" & \multicolumn{3}{c}{Brier $\downarrow$} & \multicolumn{3}{c}{Log-loss $\downarrow$} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
           "Dataset" + r" & Raw & Platt & Platt $-$ raw" * 2 + r" \\", r"\midrule"]
    for d, n in (("text", "Main (11 heads)"), ("goemotions", "GoEmotions (18)"), ("ecthr", "ECtHR (8)"), ("irony", "Irony (1)")):
        line = [n]
        for m in ("brier", "log_loss"):
            if d == "irony":
                c = v["ablation"][d]["calibration"]["full_lastmean"]
                a, b, x = c["none"][m]["mean"], c["platt"][m]["mean"], c["platt_minus"]["none"][m]
            else:
                c = v["depthquality"][d]["platt"][m]
                a, b, x = c["raw"]["mean"], c["platt"]["mean"], c["platt_minus_raw"]
            line += [f"{a:.4f}", f"{b:.4f}", f"${x['mean']:+.4f}$ [${x['lo']:+.4f}$, ${x['hi']:+.4f}$]"]
        out.append(" & ".join(line) + r" \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def depthquality(v) -> str:
    """F1, Brier score and log-loss of the one-layer banks minus full depth."""
    names = {"shared": "Limit on the mean", "shared_every_head": "Limit on every head"}
    ds = [("text", "Main benchmark"), ("goemotions", "GoEmotions"), ("ecthr", "ECtHR")]
    out = [r"\begin{tabular}{lccc}", r"\toprule", r"Stopping layer & F1 & Brier $\downarrow$ & Log-loss $\downarrow$ \\"]
    for d, n in ds:
        out += [r"\midrule", rf"\multicolumn{{4}}{{l}}{{\emph{{{n}}}}} \\"]
        for k, x in v["depthquality"][d]["at"].items():
            if k == "full":
                continue
            if all(i == "36" for i in v["depthrules"][d]["banks"][k]["depth"]):
                out.append(names[k] + r" & \multicolumn{3}{c}{full depth on every fold} \\")
                continue
            c = [f"${x[m]['minus_full']['mean']:+.{p}f}$ [${x[m]['minus_full']['lo']:+.{p}f}$, ${x[m]['minus_full']['hi']:+.{p}f}$]"
                 for m, p in (("f1", 3), ("brier", 4), ("log_loss", 4))]
            out.append(f"{names.get(k) or 'Layer ' + k.split('_')[1]} & " + " & ".join(c) + r" \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def bank_risk(v) -> str:
    """Banks with at least one label above a loss limit, and the number that test-sample noise alone would give."""
    names = {"shared": "Limit on the mean", "shared_every_head": "Limit on every head"}
    out = [r"\begin{tabular}{lcccccccc}", r"\toprule",
           r" & & \multicolumn{3}{c}{A label loses $>$0.01} & \multicolumn{3}{c}{A label loses $>$0.02} & \\",
           r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
           r"Stopping layer & Stop early & Observed & Noise & 95\% & Observed & Noise & 95\% & Worst label \\", r"\midrule"]
    for n, x in v["bank_risk"].items():
        if n == "fixed_18":
            out.append(r"\midrule")
        cells = [f"{y['observed']} & {y['null_mean']:.1f} & {y['null_p95']}" for y in (x["over"]["0.01"], x["over"]["0.02"])]
        out.append(f"{names.get(n) or 'Layer ' + n.split('_')[1] + ' on every fold'} & {x['stop_early']} & " + " & ".join(cells)
                   + rf" & ${x['worst_label']:.3f}$ \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def budget_fixed_layer(v) -> str:
    """Fixed layers and a cross-validated layer against full depth on the label-budget draws."""
    b = v["budget_fixed_layer"]
    cells = [(p, B) for p in ("main", "new_data") for B in b["main"]["by_budget"]]
    rows = [str(k) for k in b["main"]["layers"]]
    out = [r"\begin{tabular}{l" + "ccc" * len(cells) + "}", r"\toprule",
           r" & \multicolumn{6}{c}{Main benchmark} & \multicolumn{6}{c}{TREC and emotion} \\",
           r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}",
           "".join(rf" & \multicolumn{{3}}{{c}}{{{B} labels}}" for _, B in cells) + r" \\",
           "Layer" + r" & AUROC & $\Delta$ & folds" * len(cells) + r" \\", r"\midrule"]
    for a in [*rows, "cv"]:
        line = [f"{a} (Fixed probe)" if a == rows[-1] else "cross-validated" if a == "cv" else a]
        for p, B in cells:
            x = b[p]["by_budget"][B]["arms"][a]
            line.append(f"{x['auroc']:.3f} & " + ("-- & --" if a == rows[-1] else f"${x['minus_full']:+.3f}$ & {x['folds_ahead']}"))
        out.append(" & ".join(line) + r" \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def budget_new(v) -> str:
    """The small-budget comparison on two new datasets: AUROC per label and mean, then ECE and Brier score."""
    n = v["budget_new_data"]
    cols = ("minus_chosen", "minus_embed", "minus_zero_shot")
    b, ds = n["by_budget"], {"trec": "TREC", "emotion": "Emotion"}
    out = [r"\begin{tabular}{lcccccc}", r"\toprule", r" & \multicolumn{3}{c}{48 labels} & \multicolumn{3}{c}{192 labels} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
           "Fixed probe minus & " + " & ".join(["Chosen & bge-large & Zero-shot"] * 2) + r" \\", r"\midrule"]

    def line(name, f):
        return f"{name} & " + " & ".join(f"${f(b[B]['probe_full_minus'][c]):+.3f}$" for B in ("48", "192") for c in cols) + r" \\"
    out += [line(f"{ds[t.split('/')[0]]}, \\texttt{{{t.split('/')[1]}}}", lambda x, t=t: x["by_label"][t]) for t in n["labels"]]
    out += [r"\midrule"] + [line(f"Mean, {ds[d]}", lambda x, d=d: x["by_dataset"][d]) for d in ds]
    out += [line("Mean, all eight labels", lambda x: x["mean"])]
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def budget_maps(v) -> str:
    """Calibration maps for the Fixed probe at small budgets: test ECE, Brier score and log-loss."""
    b = v["budget_calibration"]["by_budget"]
    names = {"none": "None (raw head)", "platt": "Platt (used here)", "temperature": "Temperature", "isotonic": "Isotonic",
             "base_rate": "Constant: calib base rate"}
    out = [r"\begin{tabular}{l" + "ccc" * len(b) + "}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{B} labels}}" for B in b) + r" \\",
           "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(b))),
           "Map & " + " & ".join("ECE & Brier & Log-loss" for _ in b) + r" \\", r"\midrule"]
    out += [f"{n} & " + " & ".join(f"{x[m][q]['mean']:.3f}" for x in b.values() for q in ("ece", "brier", "log_loss")) + r" \\"
            for m, n in names.items()]
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def zs_calib(v) -> str:
    """Zero-shot prompting calibrated on the calib share or on all records of a draw, against the Fixed probe."""
    names = {"calib": "Zero-shot, calib share only", "all": "Zero-shot, all records", "fixed_probe": "Fixed probe, calib share"}
    out = [r"\begin{tabular}{lcccccc}", r"\toprule", r" & \multicolumn{3}{c}{48 labels} & \multicolumn{3}{c}{192 labels} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", "Platt scaling fitted on & " + " & ".join(["ECE & Brier & Log-loss"] * 2) + r" \\"]
    for part, title in (("main", "Main benchmark, nine labels"), ("new_data", "TREC and TweetEval emotion, eight labels")):
        b = v["zero_shot_calibration"][part]["by_budget"]
        out += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\emph{{{title}}}}} \\"]
        out += [f"{n} & " + " & ".join(f"{b[B][m][q]['mean']:.3f}" for B in ("48", "192") for q in ("ece", "brier", "log_loss"))
                + r" \\" for m, n in names.items()]
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def budget_controls(v) -> str:
    """Whole-budget arms at 48 labels: AUROC and probability quality."""
    names = {"fixed": "Fixed, 60:20:20 split", "pooled": "Fixed, all records, pooled scores", "fixed_cf": "Fixed, all records, centred scores",
             "fixed_nested": r"Fixed, all records, centred, nested $C$", "bge": "bge-large, 60:20:20 split",
             "bge_cf": "bge-large, all records, centred scores", "bge_nested": r"bge-large, all records, centred, nested $C$",
             "zero_shot_all": "Zero-shot, calibrated on all records", "constant": "Base rate of all records"}
    out = [r"\begin{tabular}{lcccccccc}", r"\toprule",
           r" & \multicolumn{4}{c}{Main benchmark, nine labels} & \multicolumn{4}{c}{TREC and emotion, eight labels} \\",
           r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}", "Method" + 2 * r" & AUROC & ECE & Brier & Log-loss" + r" \\", r"\midrule"]
    for m, n in names.items():
        cells = []
        for part in ("main", "new_data"):
            x = v["budget_controls"][part]["by_budget"]["48"]["methods"]["crossfit"] if m == "pooled" else v["budget48"][part]["arms"][m]
            cells += [f"{x[q]['mean']:.3f}" for q in ("auroc", "ece", "brier", "log_loss")]
        out.append(f"{n} & " + " & ".join(cells) + r" \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def budget_ties(v) -> str:
    """Tie preferences at 48 labels: test AUROC lost against the Fixed probe, and how often the pick is the Fixed probe."""
    b, orders = v["budget48"], {"last_first": "last, mean, last+mean", "lastmean_first": "last+mean, mean, last"}
    out = [r"\begin{tabular}{llcccc}", r"\toprule",
           rf" & & \multicolumn{{2}}{{c}}{{Main benchmark ({b['main']['draws']} draws)}}"
           rf" & \multicolumn{{2}}{{c}}{{TREC and emotion ({b['new_data']['draws']} draws)}} \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
           r"Layer preferred on ties & Pooling order on ties & AUROC lost & Picks Fixed & AUROC lost & Picks Fixed \\", r"\midrule"]
    for side in ("shallow", "middle", "deep"):
        for o, name in orders.items():
            x = [b[p]["ties"][f"{side}/{o}"] for p in ("main", "new_data")]
            out.append(f"{dict(shallow='shallowest', middle='middle', deep='deepest')[side]} & {name} & "
                       + " & ".join(f"{c['loss_vs_fixed']:.3f} & {c['is_fixed']}" for c in x) + r" \\")
    x = [b[p]["ties"]["random"] for p in ("main", "new_data")]
    out.append("mean over all tied candidates & & " + " & ".join(f"{c['loss_vs_fixed']:.3f} & --" for c in x) + r" \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def granite_checks(v) -> str:
    """The 48-label and shared-depth comparisons on Qwen3-4B and both Granite 3.3 models (main benchmark)."""
    g = [v["granite_checks"][k] for k in ("qwen", "2b", "8b")]
    out = [r"\begin{tabular}{lccc}", r"\toprule", r" & Qwen3-4B & Granite 2B & Granite 8B \\", r"\midrule",
           "Fixed probe, AUROC at 48 labels & " + " & ".join(f"{x['auroc']['fixed']['mean']:.3f}" for x in g) + r" \\",
           r"\multicolumn{4}{l}{\emph{Difference to the Fixed probe (folds ahead of it)}} \\"]
    for m, name in (("auto_auto", "Chosen probe"), ("auto_lastmean", "Layer-only probe"), ("bge", "bge-large"),
                    ("shallow/last_first", "ties shallowest, last first"), ("shallow/lastmean_first", "ties shallowest, last+mean first"),
                    ("deep/last_first", "ties deepest, last first"), ("deep/lastmean_first", "ties deepest, last+mean first"),
                    ("cv", "cross-validated layer")):
        out.append(f"{name} & " + " & ".join(f"${x['minus_fixed'][m]['mean']:+.3f}$ ({x['minus_fixed'][m]['folds_ahead']})" for x in g) + r" \\")
    out.append(r"\multicolumn{4}{l}{\emph{Shared depth, full supervision}} \\")
    for k, name in (("mean", "limit on the mean"), ("every_head", "limit on every head")):
        out.append(f"{name}: layers on the five folds & " + " & ".join(", ".join(x["depth"][k]["layers"]) for x in g) + r" \\")
        out.append(f"{name}: mean share of layers & " + " & ".join(f"{100 * x['depth'][k]['share_of_layers']:.0f}\\%" for x in g) + r" \\")
        out.append(f"{name}: labels losing over 0.01 & " + " & ".join(f"{len(x['depth'][k]['labels_losing_over_0.01'])} of {x['depth']['heads']}" for x in g) + r" \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def budget_alloc(v) -> str:
    """Every attempted draw of 48 labels: how many each procedure can use, and its scores."""
    names = {"split_fixed": "Fixed, random 60:20:20", "split_bge": "bge-large, random 60:20:20",
             "strat_fixed": "Fixed, class-aware 60:20:20", "strat_bge": "bge-large, class-aware 60:20:20",
             "nested_fixed": r"Fixed, all records, nested $C$", "nested_bge": r"bge-large, all records, nested $C$",
             "zero_shot_all": "Zero-shot, calibrated on all records"}
    a = [v["budget48"][p]["alloc"] for p in ("main", "new_data")]
    out = [r"\begin{tabular}{lcccccccc}", r"\toprule",
           r" & \multicolumn{4}{c}{Main benchmark, all 11 labels} & \multicolumn{4}{c}{TREC and emotion, all nine labels} \\",
           r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
           " & Usable" + r" & \multicolumn{2}{c}{Common draws} & All draws & Usable & \multicolumn{2}{c}{Common draws} & All draws \\",
           "Procedure" + "".join(rf" & of {x['attempted']} & AUROC & Brier & AUROC" for x in a) + r" \\", r"\midrule"]
    for w, n in names.items():
        cells = []
        for x in a:
            c = x["common_scores"].get(w)
            cells += [str(x["usable"][w]), *([f"{c['auroc']['mean']:.3f}", f"{c['brier']['mean']:.3f}"] if c else ["--", "--"]),
                      f"{x['auroc_with_fallback'][w]['mean']:.3f}"]
        out.append(f"{n} & " + " & ".join(cells) + r" \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def serve(v) -> str:
    """Trained systems timed from raw record to calibrated probabilities: ms per record, and single-record latency."""
    ds = ("text", "goemotions", "ecthr")
    out = [r"\begin{tabular}{lcccccc}", r"\toprule", r" & \multicolumn{2}{c}{Main (11 labels)} & "
           r"\multicolumn{2}{c}{GoEmotions (18)} & \multicolumn{2}{c}{ECtHR (8)} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
           r"System & ms & p50 / p95 & ms & p50 / p95 & ms & p50 / p95 \\", r"\midrule"]
    names = {f"shared_{k}": f"Probe bank, all heads at layer {k}" for k in (18, 22, 25, 29, 32)}
    names |= {"shared_36": "Probe, Fixed (layer 36)", "chosen": "Probe, Chosen",
              "encoder": "ModernBERT, joint or multi-task", "lora": "Qwen3-4B + LoRA, merged"}
    for s, name in names.items():
        cells = []
        for d in ds:
            x = v["serve"][d]["systems"].get(s)
            cells.append(f"{x['ms_per_item']:.1f} & {x['latency_ms']['p50']:.0f} / {x['latency_ms']['p95']:.0f}" if x else "-- & --")
        out.append(f"{name} & " + " & ".join(cells) + r" \\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def addcost(v) -> str:
    f = v["addcost"]["fit"]
    out = [r"\begin{tabular}{lcc}", r"\toprule", r"Method & 1 new head (s) & 10 new heads (s) \\", r"\midrule"]
    for m, name in (("bge", "bge-large + head"), ("tfidf_tuned", "TF-IDF, tuned"), ("probe_full", "Probe, Fixed"),
                    ("probe_auto", "Probe, Chosen")):
        out.append(f"{name} & {f[m]['1']['wall_s']:.1f} & {f[m]['10']['wall_s']:.1f}" + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def qwen4(v) -> str:
    """Two backbones on the same folds: means, and the Chosen Qwen4 probe minus each reference."""
    ds = [("text", "Main (11)"), ("goemotions", "GoEmotions (18)"), ("irony", "Irony (1)")]
    enc = {"text": "encoder_single", "goemotions": "encoder_multitask", "irony": "encoder_perlabel"}
    q = v["qwen4"]

    def row(name, f):
        return f"{name} & " + " & ".join(f(d, q[d]) for d, _ in ds) + r" \\"

    def cell(m):
        return lambda d, x: (lambda t: f"${t['auroc']['mean']:.3f} \\pm {t['auroc']['sd']:.3f}$ / {t['f1']['mean']:.3f} / "
                             f"{t['ece']['mean']:.3f}")(x["table"][m if m != "encoder" else enc[d]])

    def zs(m):
        return lambda d, x: f"${x['zero_shot']['table'][m]['auroc']['mean']:.3f}$" + (
            "" if len(x["zero_shot"]["tasks"]) == x["heads"] else r"\textsuperscript{a}")

    def diff(base, k="auroc"):
        return lambda d, x: iv(x[f"minus_{base if base != 'encoder' else enc[d]}"][k]["q4_probe_auto"])
    return "\n".join([
        r"\begin{tabular}{lccc}", r"\toprule", " & " + " & ".join(n for _, n in ds) + r" \\", r"\midrule",
        r"\multicolumn{4}{l}{\emph{AUROC / F1 / ECE}} \\",
        row("Qwen4 probe, Chosen", cell("q4_probe_auto")), row("Qwen4 probe, Fixed", cell("q4_probe_full")),
        row("Qwen3-4B probe, Chosen", cell("probe_auto")), row("Qwen3-4B probe, Fixed", cell("probe_full")),
        row("ModernBERT (variant in caption)", cell("encoder")), r"\midrule",
        r"\multicolumn{4}{l}{\emph{Zero-shot AUROC}} \\",
        row("Qwen4", zs("q4_zero_shot")), row("Qwen3-4B", zs("zero_shot")), r"\midrule",
        r"\multicolumn{4}{l}{\emph{Qwen4 probe, Chosen, minus}} \\",
        row("ModernBERT, AUROC\\textsuperscript{b}", diff("encoder")), row("Qwen3-4B probe, Chosen, AUROC", diff("probe_auto")),
        row("Qwen3-4B probe, Chosen, F1", diff("probe_auto", "f1")), row("Qwen4 probe, Fixed, AUROC", diff("q4_probe_full")),
        r"\bottomrule", r"\end{tabular}",
        r"\\[2pt]\textsuperscript{a}\,Eight labels with zero-shot questions. \textsuperscript{b}\,The main-benchmark contrast was "
        r"the main question of this exploratory comparison."])


def main(out_dir):
    v = json.load(open(os.path.join(R, "paper_v2_numbers.json")))
    os.makedirs(out_dir, exist_ok=True)
    for name, fn in (("robustness", robustness), ("operational", operational), ("budget_calib", budget),
                     ("draws", draws), ("ablation", ablation), ("calibmaps", calibmaps), ("depthcap", depthcap),
                     ("depthcap_shared", depthcap_shared), ("serve", serve), ("depthrules", depthrules), ("bank_risk", bank_risk),
                     ("cost_main", cost_main), ("calib_main", calib_main), ("depthquality", depthquality),
                     ("budget_robust", budget_robust), ("budget_maps", budget_maps), ("budget_new", budget_new), ("zs_calib", zs_calib), ("budget_controls", budget_controls),
                     ("budget_ties", budget_ties), ("budget_stability", budget_stability), ("budget_fixed_layer", budget_fixed_layer), ("budget_alloc", budget_alloc), ("granite_checks", granite_checks),
                     ("addcost", addcost), ("qwen4", qwen4)):
        p = os.path.join(out_dir, f"tab_{name}.tex")
        with open(p, "w") as fh:
            fh.write("% generated by benchmarks/paper/paper_tables.py from paper_v2_numbers.json; do not edit\n"
                     + fn(v) + "\n")
        print("wrote", p)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "paper_tables")
