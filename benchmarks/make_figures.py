"""README figures, drawn from the results JSON (no hand-typed numbers).

    python benchmarks/make_figures.py      # writes docs/figures/*.png
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, "results", "paper")
OUT = os.path.join(HERE, "..", "docs", "figures")

ACCENT, GREY, LIGHT = "#257de0", "#9e9e9e", "#d9d9d9"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": LIGHT,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    with open(os.path.join(PAPER, name)) as f:
        return json.load(f)


def title(fig, main, sub):
    fig.text(0.02, 0.965, main, fontsize=14, color=INK, va="top", weight="bold")
    fig.text(0.02, 0.895, sub, fontsize=10.5, color=INK2, va="top")


def text_methods():
    e8 = load("e8_text_qwen3-4b-instruct-2507.json")
    e1 = load("e1_modernbert-base.json")
    a = {m: {k: {"mean": sum(r["summary"][m][k] for r in e8["resplits"].values()) / len(e8["resplits"]),
                 "sd": (sum((r["summary"][m][k] - sum(q["summary"][m][k] for q in e8["resplits"].values()) / len(e8["resplits"])) ** 2
                            for r in e8["resplits"].values()) / (len(e8["resplits"]) - 1)) ** 0.5}
             for k in ks} for m, ks in e8["across_splits"].items()}      # mean and sd from the raw per-split values
    per = [sum(v["auroc"] for v in rows.values()) / len(rows) for rows in e1["resplits"].values()]
    m = sum(per) / len(per)
    sd = (sum((x - m) ** 2 for x in per) / (len(per) - 1)) ** 0.5
    rows = [("probehead (Qwen3-4B, frozen)", a["probehead_auto"]["auroc"]["mean"], a["probehead_auto"]["auroc"]["sd"], True),
            ("ModernBERT-base, fine-tuned per label", m, sd, False),
            ("TF-IDF, word + char n-grams (tuned)", load("tfidf_strong.json")["mean"], load("tfidf_strong.json")["sd"], False),
            ("TF-IDF + logistic regression", a["tfidf_lr"]["auroc"]["mean"], a["tfidf_lr"]["auroc"]["sd"], False),
            ("zero-shot, same Qwen3-4B (calibrated)", a["zero_shot"]["auroc"]["mean"], a["zero_shot"]["auroc"]["sd"], False)]
    fig, ax = plt.subplots(figsize=(9, 4.0), dpi=150)
    fig.subplots_adjust(left=0.36, right=0.97, top=0.76, bottom=0.15)
    for i, (_name, mu, s, hi) in enumerate(rows):
        y = len(rows) - 1 - i
        c = ACCENT if hi else GREY
        ax.plot([mu - s, mu + s], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot(mu, y, "o", ms=9, color=c, mec="white", mew=2)
        ax.text(mu + s + 0.002, y, f"{mu:.3f} ± {s:.3f}", va="center", fontsize=10.5, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], color=INK)
    ax.set_xlim(0.87, 0.99)
    ax.set_xlabel("mean test AUROC over 11 text labels")
    ax.grid(axis="x", color=LIGHT, lw=0.8)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    title(fig, "Text: probehead and a fine-tuned encoder are within noise of each other",
          f"Mean test AUROC, 11 labels; dot = mean, line = ± 1 sd over {len(e8['resplits'])} random splits. probehead: one frozen pass for all heads")
    fig.savefig(os.path.join(OUT, "text_results.png"))
    plt.close(fig)


def learning_curve():
    d = load("e2_text_qwen3-4b-instruct-2507.json")
    sizes = d["sizes"]
    lab = [str(s) for s in sizes]
    x = list(range(len(sizes)))
    ph = [d["mean_auroc"][s]["probehead"] for s in lab]
    tf = [d["mean_auroc"][s]["tfidf_lr"] for s in lab]
    zs = d["mean_auroc_zero_shot"]
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=150)
    fig.subplots_adjust(left=0.08, right=0.72, top=0.78, bottom=0.15)
    ax.axhline(zs, color=GREY, lw=1.2, ls=(0, (5, 4)))
    ax.plot(x, tf, "-o", color=GREY, lw=2, ms=6, mec="white", mew=1.5)
    ax.plot(x, ph, "-o", color=ACCENT, lw=2.5, ms=8, mec="white", mew=2)
    for i in (0, lab.index("64"), len(lab) - 1):
        ax.annotate(f"{ph[i]:.3f}", (x[i], ph[i]), textcoords="offset points", xytext=(0, -18 if i == 0 else 10),
                    ha="center", fontsize=10.5, color=INK)
    ax.text(x[-1] + 0.15, ph[-1], "probehead", color=ACCENT, va="center", fontsize=11, weight="bold")
    ax.text(x[-1] + 0.15, tf[-1] - 0.012, f"TF-IDF + LR ({tf[-1]:.3f})", color=INK2, va="top", fontsize=10.5)
    ax.text(2.6, zs - 0.008, f"zero-shot, no labels ({zs:.3f})", color=INK2, va="top", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels(lab)
    ax.set_xlim(-0.3, len(x) - 0.7)
    ax.set_ylim(0.6, 1.0)
    ax.set_xlabel("training labels per head (all = 855 to 1,815)")
    ax.set_ylabel("mean test AUROC, 11 text labels")
    ax.grid(axis="y", color=LIGHT, lw=0.8)
    ax.tick_params(length=0)
    title(fig, "Mean test AUROC by training labels per head (one split)",
          "Training labels subsampled, 5 random draws per size; validation and calibration splits kept in full")
    fig.savefig(os.path.join(OUT, "learning_curve.png"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    text_methods()
    learning_curve()
    print("wrote", sorted(os.listdir(OUT)))
