"""Vector figures for the paper, drawn from results/paper/*.json.

    python benchmarks/paper/paper_figures.py OUT_DIR
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "paper")
ACCENT, GREY, LIGHT, INK, INK2 = "#257de0", "#9e9e9e", "#d9d9d9", "#191919", "#555555"
ORANGE, AQUA = "#f47230", "#00a888"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": LIGHT, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def load(name):
    with open(os.path.join(R, name)) as f:
        return json.load(f)


def text_methods(out):
    a = load("e8_text_qwen3-4b-instruct-2507.json")["across_splits"]
    e1 = load("e1_modernbert-base.json")["resplits"]
    per = [np.mean([v["auroc"] for v in rows.values()]) for rows in e1.values()]
    rows = [("Probe, chosen on val", a["probehead_auto"]["auroc"]["mean"], a["probehead_auto"]["auroc"]["sd"], ACCENT),
            ("Probe, fixed full depth", a["full_last+mean"]["auroc"]["mean"], a["full_last+mean"]["auroc"]["sd"], ACCENT),
            ("ModernBERT-base, fine-tuned", float(np.mean(per)), float(np.std(per, ddof=1)), GREY),
            ("TF-IDF + LR", a["tfidf_lr"]["auroc"]["mean"], a["tfidf_lr"]["auroc"]["sd"], GREY),
            ("Zero-shot, calibrated", a["zero_shot"]["auroc"]["mean"], a["zero_shot"]["auroc"]["sd"], GREY)]
    fig, ax = plt.subplots(figsize=(6.0, 1.9))
    for i, (_name, mu, s, c) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([mu - s, mu + s], [y, y], color=c, lw=1.6, solid_capstyle="round")
        ax.plot(mu, y, "o", ms=6, color=c, mec="white", mew=1.2)
        ax.text(mu + s + 0.0015, y, f"{mu:.3f} $\\pm$ {s:.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], color=INK)
    ax.set_xlim(0.87, 0.985)
    ax.set_xlabel("mean test AUROC over 11 text labels (5 splits)")
    ax.grid(axis="x", color=LIGHT, lw=0.6)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "text_results.pdf"))
    plt.close(fig)


def learning_curve(out):
    d = load("e2_text_qwen3-4b-instruct-2507.json")
    cur = load("e1_curve_modernbert-base.json")["curve"]
    lab = [str(s) for s in d["sizes"]]
    x = np.arange(len(lab))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.4), gridspec_kw={"width_ratios": [1.5, 1]})
    ph = [d["mean_auroc"][s]["probehead"] for s in lab]
    tf = [d["mean_auroc"][s]["tfidf_lr"] for s in lab]
    a1.axhline(d["mean_auroc_zero_shot"], color=GREY, lw=0.9, ls=(0, (4, 3)))
    a1.plot(x, tf, "-o", color=GREY, lw=1.4, ms=4, mec="white", mew=1)
    a1.plot(x, ph, "-o", color=ACCENT, lw=1.8, ms=5, mec="white", mew=1)
    a1.text(0.1, d["mean_auroc_zero_shot"] + 0.008, "zero-shot", color=INK2, fontsize=8)
    a1.text(x[-1], ph[-1] + 0.02, "probe", color=ACCENT, fontsize=8, ha="right")
    a1.text(x[-1], tf[-1] - 0.07, "TF-IDF", color=INK2, fontsize=8, ha="right")
    a1.set_xticks(x)
    a1.set_xticklabels(lab)
    a1.set_ylim(0.6, 1.0)
    a1.set_xlabel("training labels per head")
    a1.set_ylabel("mean test AUROC")
    a1.set_title("(a) 11 labels: probe vs TF-IDF", fontsize=9, color=INK, loc="left")
    tasks = list(cur)
    sizes = ["32", "128", "512"]
    enc = [np.mean([np.mean([r["auroc"] for r in cur[t][n].values()]) for t in tasks]) for n in sizes]
    phs = [np.mean([np.mean([d["curve"][t][n][s]["probehead"]["auroc"] for s in ("0", "1", "2")]) for t in tasks])
           for n in sizes]
    xx = np.arange(len(sizes))
    a2.plot(xx, enc, "-o", color=GREY, lw=1.4, ms=4, mec="white", mew=1)
    a2.plot(xx, phs, "-o", color=ACCENT, lw=1.8, ms=5, mec="white", mew=1)
    a2.text(xx[0] + 0.1, enc[0], "ModernBERT", color=INK2, fontsize=8, va="center")
    a2.text(xx[0], phs[0] + 0.02, "probe", color=ACCENT, fontsize=8)
    a2.set_xticks(xx)
    a2.set_xticklabels(sizes)
    a2.set_ylim(0.6, 1.0)
    a2.set_xlabel("training labels per head")
    a2.set_title("(b) 4 labels: probe vs fine-tuned", fontsize=9, color=INK, loc="left")
    for a in (a1, a2):
        a.grid(axis="y", color=LIGHT, lw=0.6)
        a.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "learning_curve.pdf"))
    plt.close(fig)


def val_size(out):
    series = [("Text", "e6_text_qwen3-4b-instruct-2507.json", ACCENT),
              ("CIFAR-10", "e6_image_qwen3-vl-2b-instruct.json", ORANGE),
              ("UCF101 subset", "e6_video_qwen3-vl-2b-instruct.json", AQUA)]
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    ax.axhline(0, color=GREY, lw=0.8)
    for name, f, c in series:
        d = load(f)
        pts = []
        for fr in sorted({r["frac"] for r in d["runs"]}, reverse=True):
            rs = [r for r in d["runs"] if r["frac"] == fr]
            n = np.mean([np.mean([h["n_val"] for h in r["heads"].values()]) for r in rs])
            gap = np.mean([r["mean_test_auroc_auto"] - r["mean_test_auroc_full"] for r in rs])
            pts.append((n, gap))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=c, lw=1.6, ms=4, mec="white", mew=1,
                label=name)
    ax.set_xscale("log")
    ax.set_xticks([3, 10, 30, 100, 300])
    ax.set_xticklabels(["3", "10", "30", "100", "300"])
    ax.set_xlabel("validation records per head (log scale)")
    ax.set_ylabel("test AUROC, chosen $-$ fixed")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(axis="y", color=LIGHT, lw=0.6)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "val_size.pdf"))
    plt.close(fig)


def budget_curve(out):
    """Fold-0 label budgets (train+val+calib counted), mean over the labels that have a draw at every budget."""
    c = load("budget_text_qwen3-4b-instruct-2507.json")["curve"]
    B = ["48", "96", "192", "384", "768"]
    tasks = [t for t in c if all(b in c[t] for b in B)]
    def mean(m):
        return [np.mean([np.mean([d[m]["auroc"] for d in c[t][b].values()]) for t in tasks]) for b in B]
    x = np.arange(len(B))
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    zs = mean("zero_shot")
    ax.plot(x, zs, color=GREY, lw=1.0, ls=(0, (4, 3)), label="calibrated zero-shot")
    ax.plot(x, mean("tfidf_tuned"), "-o", color=GREY, lw=1.4, ms=4, mec="white", mew=1, label="tuned TF-IDF")
    ax.plot(x, mean("embed"), "-o", color=ORANGE, lw=1.4, ms=4, mec="white", mew=1, label="bge-large + head")
    ax.plot(x, mean("probe_full"), "-o", color=AQUA, lw=1.6, ms=4, mec="white", mew=1, label="probe, fixed full depth")
    ax.plot(x, mean("probe_auto"), "-o", color=ACCENT, lw=1.8, ms=5, mec="white", mew=1, label="probe, chosen on val")
    ax.set_xticks(x)
    ax.set_xticklabels(B)
    ax.set_ylim(0.65, 1.0)
    ax.set_xlabel("labelled records per head (train + val + calib)")
    ax.set_ylabel("mean test AUROC")
    ax.grid(axis="y", color=LIGHT, lw=0.6)
    ax.tick_params(length=0)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "budget_curve.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    budget_curve(out)
    if os.path.exists(os.path.join(R, "e6_text_qwen3-4b-instruct-2507.json")):
        val_size(out)          # earlier single-split run
    print("wrote", sorted(f for f in os.listdir(out) if f.endswith(".pdf")))
