"""LaTeX tables for the paper's appendix, generated from results/paper/paper_v2_numbers.json.

    python benchmarks/paper/paper_tables.py OUT_DIR      # writes OUT_DIR/tab_*.tex

No number in these tables is typed by hand. Differences are probe minus baseline (positive
favours the probe chosen on val), Nadeau-Bengio corrected 95% intervals, as in the paper.
"""
from __future__ import annotations

import json
import os
import sys

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "paper")
NAMES = {"tfidf_tuned": "TF-IDF, tuned", "zero_shot": "Zero-shot", "embed": "bge-large",
         "encoder_multitask": "ModernBERT, multi-task", "encoder_perlabel": "ModernBERT, per label"}
SHORT = {"tfidf_tuned": "TF-IDF, tuned", "zero_shot": "Zero-shot", "embed": "bge-large", "encoder_multitask": "ModernBERT MT"}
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
    ds = [("text", "Main (11)", "encoder_multitask"), ("goemotions", "GoEmotions (18)", "encoder_multitask"),
          ("ecthr", "ECtHR (8)", "encoder_multitask"), ("irony", "Irony (1)", "encoder_perlabel")]
    out = [r"\begin{tabular}{llccc}", r"\toprule", r"Dataset & Baseline & PR-AUC & F1 & Brier $\downarrow$ \\",
           r"\midrule"]
    for d, label, enc in ds:
        pm = v[d]["paired_by_metric"]
        for b in (enc, "embed"):
            # Brier: lower is better, so probe minus baseline > 0 favours the baseline; shown as is
            out.append(f"{label} & {NAMES[b]} & {flip(pm['pr_auc'][b])} & {flip(pm['f1'][b])} & "
                       f"{flip(pm['brier'][b])}" + r" \\")
            label = ""
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def budget(v) -> str:
    b = v["budget_folds"]["by_budget"]
    Bs = list(b)
    ms = [("probe_full", "Probe, fixed"), ("probe_auto", "Probe, chosen on val"), ("embed", "bge-large"),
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
        ("argmax", "best val", "best val"), ("full_last", "full", "last"), ("min_last", "shallowest", "last")]


def ablation(v) -> str:
    """Arm minus the fixed probe: AUROC on the text datasets, F1 on video (its AUROC is saturated)."""
    cols = [("text", "auroc", "Main, AUROC"), ("goemotions", "auroc", "GoEmotions, AUROC"),
            ("irony", "auroc", "Irony, AUROC"), ("video", "f1", "Video, F1")]
    out = [r"\begin{tabular}{llcccc}", r"\toprule", "Layer & Pooling & " + " & ".join(c[2] for c in cols) + r" \\",
           r"\midrule"]
    for arm, layer, pool in ARMS:
        cells = []
        for d, k, _ in cols:
            x = v["ablation"][d]["arms"][arm]["minus_fixed"][k]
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
    out = [r"\begin{tabular}{lccccc}", r"\toprule", "Dataset & " + " & ".join(n for _, n in maps)
           + r" & Platt $-$ none \\", r"\midrule"]
    for d, name in ds:
        c = v["ablation"][d]["calibration"]["full_lastmean"]
        out.append(f"{name} & " + " & ".join(f"{c[m]['ece']['mean']:.3f}" for m, _ in maps)
                   + f" & {iv(c['platt_minus']['none']['ece'])}" + r" \\")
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
    out += [r"\midrule", f"Chosen on val per fold & ${a['mean']:.3f} \\pm {a['sd']:.3f}$ & {iv(d['chosen_minus_full'])} & "
            f"{d['mean_ms_at_chosen_cap']:.2f}" + r" \\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def addcost(v) -> str:
    f = v["addcost"]["fit"]
    out = [r"\begin{tabular}{lcc}", r"\toprule", r"Method & 1 new head (s) & 10 new heads (s) \\", r"\midrule"]
    for m, name in (("bge", "bge-large + head"), ("tfidf_tuned", "TF-IDF, tuned"), ("probe_full", "Probe, fixed"),
                    ("probe_auto", "Probe, chosen on val")):
        out.append(f"{name} & {f[m]['1']['wall_s']:.1f} & {f[m]['10']['wall_s']:.1f}" + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def main(out_dir):
    v = json.load(open(os.path.join(R, "paper_v2_numbers.json")))
    os.makedirs(out_dir, exist_ok=True)
    for name, fn in (("robustness", robustness), ("operational", operational), ("budget_calib", budget),
                     ("draws", draws), ("ablation", ablation), ("calibmaps", calibmaps), ("depthcap", depthcap), ("addcost", addcost)):
        p = os.path.join(out_dir, f"tab_{name}.tex")
        with open(p, "w") as fh:
            fh.write("% generated by benchmarks/paper/paper_tables.py from paper_v2_numbers.json; do not edit\n"
                     + fn(v) + "\n")
        print("wrote", p)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "paper_tables")
