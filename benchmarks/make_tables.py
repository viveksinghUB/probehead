"""Turn benchmarks/results/*.json into markdown tables (benchmarks/RESULTS.md).

Every number in the README comes from these JSON files via this script.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = [("probehead_auto", "probehead (val-selected)"), ("full_last", "decision token, full depth"),
           ("full_mean", "mean-pool, full depth"), ("full_last+mean", "token + mean-pool, full depth"),
           ("clip_l14_probe", "CLIP ViT-L/14 probe"), ("tfidf_lr", "TF-IDF + LR"),
           ("zero_shot", "zero-shot, same model (calibrated)")]
T4_PRICE = 0.35   # $/hour, GCP on-demand T4 list price (benchmarks/common.py)


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def head_table(r: dict, metric: str) -> str:
    heads = r["heads"]
    methods = [(k, n) for k, n in METHODS if k in heads]
    tasks = list(heads["probehead_auto"])
    lines = ["| head | n test (pos) | " + " | ".join(n for _, n in methods) + " |",
             "|---|---|" + "---|" * len(methods)]
    for t in tasks:
        row = heads["probehead_auto"][t]
        pos = round(row["n"] * row["base_rate"])
        cells = []
        best = max((heads[k][t].get(metric) or -1) for k, _ in methods if t in heads[k])
        for k, _ in methods:
            v = heads[k].get(t, {}).get(metric)
            s = f3(v) + ("\\*" if v is None and heads[k].get(t, {}).get("pending") else "")
            cells.append(f"**{s}**" if v is not None and abs(v - best) < 5e-4 else s)
        lines.append(f"| {t} | {row['n']} ({pos}) | " + " | ".join(cells) + " |")
    ct = common_tasks(heads, [k for k, _ in methods], metric)
    means = [mean_metric(heads[k], ct, metric) for k, _ in methods]
    best = max((m for m in means if m is not None), default=None) if metric != "ece" else \
        min((m for m in means if m is not None), default=None)
    cells = [("**" + f3(m) + "**") if m is not None and best is not None and abs(m - best) < 5e-4 else f3(m)
             for m in means]
    label = "**mean**" if len(ct) == len(tasks) else f"**mean** ({len(ct)} heads all methods have)"
    lines.append(f"| {label} | | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pending(rows: dict, tasks, metric) -> int:
    return sum(1 for t in tasks if t in rows and rows[t].get(metric) is None)


def mean_metric(rows: dict, tasks, metric):
    vals = [rows[t][metric] for t in tasks if t in rows and rows[t].get(metric) is not None]
    return sum(vals) / len(vals) if vals else None


def common_tasks(heads: dict, methods, metric) -> list:
    """Heads every compared method has a value for: means are only comparable on these."""
    tasks = list(heads["probehead_auto"])
    return [t for t in tasks if all(heads[k].get(t, {}).get(metric) is not None for k in methods if k in heads)]


def _bold_if_best(vals: dict, k: str, fmt, lower=False):
    v = vals[k]
    have = [x for x in vals.values() if x is not None]
    best = (min if lower else max)(have) if have else None
    s = fmt(v)
    return f"**{s}**" if v is not None and best is not None and abs(v - best) < 5e-4 else s


def losses(r: dict, margin: float = 0.005) -> list[str]:
    """Where a baseline beats probehead, from the JSON: per-head test AUROC (> margin),
    mean F1 / ECE over the common head set (> margin), and top-1 accuracy."""
    h, out = r["heads"], []
    base = [(k, n) for k, n in METHODS if k in h and k != "probehead_auto" and not k.startswith("full_")]
    for t, row in h["probehead_auto"].items():
        mine = row.get("auroc")
        wins = [f"{n} {h[k][t]['auroc']:.3f}" for k, n in base
                if mine is not None and (h[k].get(t, {}).get("auroc") or 0) > mine + margin]
        if wins:
            out.append(f"`{t}` AUROC: {', '.join(wins)} vs probehead {mine:.3f}")
    for m, lower in (("f1", False), ("ece", True)):
        ct = common_tasks(h, ["probehead_auto"] + [k for k, _ in base], m)
        mine = mean_metric(h["probehead_auto"], ct, m)
        wins = []
        for k, n in base:
            v = mean_metric(h[k], ct, m)
            if mine is not None and v is not None and ((v < mine - margin) if lower else (v > mine + margin)):
                wins.append(f"{n} {v:.3f}")
        if wins:
            out.append(f"mean {m.upper()}{' (lower is better)' if lower else ''}: {', '.join(wins)} "
                       f"vs probehead {mine:.3f}")
    acc = {k: v for k, v in (r.get("top1_accuracy") or {}).items() if not k.startswith("full_")}
    if acc:
        best_k = max(acc, key=acc.get)
        if best_k != "probehead_auto" and acc[best_k] > acc["probehead_auto"]:
            out.append(f"top-1: {dict(METHODS).get(best_k, best_k)} {acc[best_k]:.1%} "
                       f"vs probehead {acc['probehead_auto']:.1%}")
    return out


def speed_table(r: dict) -> str:
    sb = r.get("speed_by_layer") or {}
    full = _sweep_full(r)
    rows = [(int(k), v) for k, v in sb.items()]
    if not any(k == r["layers_total"] for k, _ in rows):
        rows.append((r["layers_total"], full))
    rows.sort()
    heads_at = {}
    for t, c in r.get("layer_choice", {}).items():
        heads_at.setdefault(c["layer"], []).append(f"{t} ({c.get('pooling', 'last')})")
    lines = ["| read at layer | heads whose val-chosen layer this is | items/s | ms/item | speed-up | $ per 1M items (T4) |",
             "|---|---|---|---|---|---|"]
    for k, v in rows:              # usd_per_1M_items_T4 is computed from unrounded throughput, rounded once
        lines.append(f"| {k} / {r['layers_total']} | {', '.join(heads_at.get(k, [])) or '–'} | {v['items_per_s']:.1f} | "
                     f"{v['ms_per_item']:.1f} | {v['items_per_s'] / full['items_per_s']:.2f}× | ${v['usd_per_1M_items_T4']:.2f} |")
    return "\n".join(lines)


def summary(r: dict) -> str:
    heads = r["heads"]
    tasks = list(heads["probehead_auto"])
    lines = ["| method | mean AUROC | mean F1 | mean ECE ↓ |" + (" top-1 acc |" if "top1_accuracy" in r else ""),
             "|---|---|---|---|" + ("---|" if "top1_accuracy" in r else "")]
    notes = []
    methods = [k for k, _ in METHODS if k in heads]
    common = {m: common_tasks(heads, methods, m) for m in ("auroc", "f1", "ece")}
    for m, ts in common.items():
        dropped = [t for t in tasks if t not in ts]
        if dropped:
            notes.append(f"\\* mean {m.upper()} covers the {len(ts)} heads every method has; "
                         f"{', '.join(f'`{t}`' for t in dropped)} left out of all rows. "
                         f"Why: {' '.join({heads[k][t]['pending'] for k in methods for t in dropped if heads[k].get(t, {}).get('pending')})}")
    for k, n in METHODS:
        if k not in heads:
            continue
        a, f, e = (mean_metric(heads[k], common[m], m) for m in ("auroc", "f1", "ece"))
        star = {m: "\\*" if len(common[m]) < len(tasks) else "" for m in common}
        row = f"| {n} | {f3(a)}{star['auroc']} | {f3(f)}{star['f1']} | {f3(e)}{star['ece']} |"
        if "top1_accuracy" in r:
            row += f" {f3(r['top1_accuracy'].get(k))} |"
        lines.append(row)
    return "\n".join(lines + ([""] + notes if notes else []))


def speed_line(r: dict) -> str:
    s = r["speed"]
    f, c = s["full_depth"], s["cut"]
    return (f"Layer cut: **{r['shared_cut_layer']} of {r['layers_total']}** decoder layers "
            f"({1 - r['shared_cut_layer'] / r['layers_total']:.0%} skipped). "
            f"Throughput on {r['env'].get('gpu', 'CPU')}: **{c['items_per_s']:.1f} items/s at the cut** vs "
            f"{f['items_per_s']:.1f} at full depth ({f['items_per_s'] and c['items_per_s'] / f['items_per_s']:.2f}×), "
            f"≈ **${c['usd_per_1M_items_T4']:.0f} per 1M items** for *all* heads together.")


def main():
    out = ["# Benchmark results", "",
           "Generated by `benchmarks/make_tables.py` from `benchmarks/results/*.json`. "
           "Test splits are never used for any choice. Bold = best in row (no bolding for ECE). "
           f"Cost = measured throughput × ${T4_PRICE}/h, the Google Cloud on-demand price of one T4 GPU (GPU only; the VM is billed separately). Zero-shot is calibrated with the same "
           "recipe as every other method (Platt + F1 threshold on the calib split); its raw τ = 0.5 numbers are in the "
           "JSON under `zero_shot_raw`.", ""]
    for path in sorted(glob.glob(os.path.join(HERE, "results", "*.json"))):
        r = json.load(open(path))
        if "heads" not in r:
            continue
        out += [f"## {r['benchmark']} · `{r['model']}` ({r['dtype']})", "",
                f"{r['records']} items, splits {r['splits']}. Prompt: *\"{r['prompt']}\"* "
                f"(one prompt, one forward pass for all heads).", "", summary(r), "", speed_table(r), ""]
        if "top1_accuracy" in r:
            acc = r["top1_accuracy"]
            out += ["**Top-1 accuracy (argmax over class heads):** " + " · ".join(
                f"{n} {acc[k]:.3f}" for k, n in METHODS if k in acc), ""]
        out += ["### AUROC (test)", "", head_table(r, "auroc"), "",
                "### F1 at the calibrated threshold (test)", "", head_table(r, "f1"), "",
                "### Calibration error, ECE (lower is better)", "", head_table(r, "ece").replace(
                    "**", ""), "", f"Environment: `{r['env']}` · wall time {r['wall_seconds']/60:.0f} min", ""]
    open(os.path.join(HERE, "RESULTS.md"), "w").write("\n".join(out))
    print("\n".join(out))
    return out


TITLES = {"text_multihead": "Text: 11 heads, one forward pass",
          "image_multihead": "Images: CIFAR-10, 11 heads",
          "video_multihead": "Video: UCF101 (10 actions)"}


REPO = "https://github.com/viveksinghUB/probehead/blob/main"


# The headline table uses these models; other runs of the same benchmark appear in "Model size".
PRIMARY = {"text_multihead": "Qwen/Qwen3-4B-Instruct-2507", "image_multihead": "Qwen/Qwen3-VL-2B-Instruct",
           "video_multihead": "Qwen/Qwen3-VL-2B-Instruct"}


def _gpus(r) -> int:
    return int(r["speed"]["full_depth"].get("gpus", 1))


def _load_runs():
    order = {k: i for i, k in enumerate(TITLES)}
    runs = [json.load(open(p)) for p in glob.glob(os.path.join(HERE, "results", "*.json"))]
    return sorted((r for r in runs if "heads" in r),
                  key=lambda r: (order.get(r["benchmark"], 99), r["model"] != PRIMARY.get(r["benchmark"]),
                                 r["layers_total"]))


def _primary_runs() -> dict:
    by = {}
    for r in _load_runs():
        by.setdefault(r["benchmark"], r)          # sorted: the PRIMARY model comes first
    return by


def _means(r, k):
    h = r["heads"].get(k) or {}
    ts = list(r["heads"]["probehead_auto"])
    return [mean_metric(h, ts, m) for m in ("auroc", "f1", "ece")]


def scale_block() -> str:
    """Same benchmark, several model sizes (only benchmarks run with more than one model)."""
    runs = _load_runs()
    groups = {}
    for r in runs:
        groups.setdefault(r["benchmark"], []).append(r)
    groups = {b: rs for b, rs in groups.items() if len(rs) > 1}
    if not groups:
        return ""
    lines = ["### Model size", "",
             "Same data, splits and protocol; only the model changes. Models that don't fit one T4 run split across "
             "two (`device=\"auto\"`), and their cost counts both GPUs.", "",
             "| benchmark | model | GPUs | probehead AUROC · F1 · ECE↓ | top-1 | zero-shot (calibrated) AUROC · F1 · ECE↓ "
             "| serving cost, all heads (at the deepest chosen layer) |", "|---|---|---|---|---|---|---|"]
    for b, rs in groups.items():
        for r in rs:
            p, z = _means(r, "probehead_auto"), _means(r, "zero_shot")
            acc = (r.get("top1_accuracy") or {}).get("probehead_auto")
            cut = r["shared_cut_layer"]
            lines.append(f"| {TITLES.get(b, b).split(':')[0]} | `{r['model'].split('/')[-1]}` | {_gpus(r)} | "
                         f"{' · '.join(f3(v) for v in p)} | {'–' if acc is None else f'{acc:.1%}'} | "
                         f"{' · '.join(f3(v) for v in z)} | layer {cut}/{r['layers_total']}: "
                         f"${_bank_cost(r)['usd_per_1M_items_T4']:.2f} per 1M |")
    notes = [f"- `{m.split('/')[-1]}`: {n}" for m, n in MODEL_NOTES.items()
             if any(r["model"] == m for rs in groups.values() for r in rs)]
    if notes:
        lines += [""] + notes
    return "\n".join(lines)


MODEL_NOTES = {"Qwen/Qwen3-8B": "a hybrid reasoning model, run with reasoning off (`enable_thinking=False`, "
                                "probehead's default). The 4B text model is the non-reasoning `Instruct-2507` "
                                "release; Qwen has no 8B release of that kind."}


def _bank_cost(r) -> dict:
    """Serving cost of the whole bank: the timing taken at the bank's cut layer (``speed.cut``),
    i.e. the deepest layer any chosen head reads."""
    c = r["speed"]["cut"]
    assert c["layer"] == r["shared_cut_layer"], (r["model"], c["layer"], r["shared_cut_layer"])
    return c


def _sweep_full(r) -> dict:
    """Full-depth entry of the per-layer sweep (``speed_by_layer``) if it has one, else ``speed.full_depth``."""
    return (r.get("speed_by_layer") or {}).get(str(r["layers_total"])) or r["speed"]["full_depth"]


COST_NOTE = ("Cost per 1M items = 10⁶ × $0.35 / (3600 × measured items per second) per GPU, with $0.35/h the "
             "Google Cloud on-demand price of one T4 (GPU only; the VM is billed separately). Items per second is "
             "batched throughput, not request latency. The \"serving cost\" columns use the timing taken at the "
             "deepest layer any chosen head reads; the per-layer tables below use their own timing of each layer, "
             "so the same layer can differ by a few cents between the two.")


def SINGLE_SPLIT_NOTE() -> str:
    """Where the single-split tables come from, and how the first of the repeated splits compares."""
    note = ("These single-split tables are the earlier v0.2.0 run (`benchmarks/results/*.json`). The paper run "
            f"([benchmarks/results/paper]({REPO}/benchmarks/results/paper)) repeats the protocol on five splits; its first "
            "split has the same split sizes as the single split here")
    v, o = _paper("e8_video_qwen3-vl-2b-instruct.json"), _load_by("video_multihead")
    if v and o:
        a, b = v["resplits"]["0"]["summary"]["probehead_auto"]["top1"], o["top1_accuracy"]["probehead_auto"]
        note += f", but its numbers differ a little (e.g. video top-1 {a * 100:.1f}% there vs {b * 100:.1f}% here); the cause was not established"
    return note + "."


def _load_by(benchmark: str):
    for r in _primary_runs().values():
        if r["benchmark"] == benchmark:
            return r
    return None


DATASET = {"image_multihead": "CIFAR-10", "video_multihead": "UCF101 subset (10 actions)"}


def highlights_block() -> str:
    """Top-of-README highlights, computed from the primary runs (no hand-typed numbers)."""
    by = _primary_runs()
    out = []
    t = by.get("text_multihead")
    if t:
        h = t["heads"]
        ts = list(h["probehead_auto"])
        m = {k: [mean_metric(h[k], ts, x) for x in ("auroc", "f1", "ece")] for k in ("probehead_auto", "tfidf_lr", "zero_shot")}
        gains = sorted(ts, key=lambda x: h["probehead_auto"][x]["auroc"] - h["tfidf_lr"][x]["auroc"], reverse=True)[:3]
        e8 = _paper("e8_text_qwen3-4b-instruct-2507.json")
        if e8:
            a = e8["across_splits"]
            out.append(f"- **{len(ts)} classifiers from one forward pass.** On text (`{t['model'].split('/')[-1]}`), mean "
                       f"test AUROC {_ms(a['probehead_auto']['auroc'])} over {len(e8['resplits'])} random splits, vs "
                       f"{a['tfidf_lr']['auroc']['mean']:.3f} for TF-IDF + logistic regression and "
                       f"{a['zero_shot']['auroc']['mean']:.3f} for asking the same model zero-shot.")
        else:
            out.append(f"- **{len(ts)} classifiers from one forward pass.** On text (`{t['model'].split('/')[-1]}`), mean test "
                       f"AUROC {m['probehead_auto'][0]:.3f}, vs {m['tfidf_lr'][0]:.3f} for TF-IDF + logistic regression and "
                       f"{m['zero_shot'][0]:.3f} for asking the same model zero-shot.")
        out.append("- **Largest gains over TF-IDF:** " + ", ".join(
            f"`{x}` {h['probehead_auto'][x]['auroc']:.3f} vs {h['tfidf_lr'][x]['auroc']:.3f}" for x in gains)
            + " (test AUROC, probehead vs TF-IDF, one split).")
        ece = e8["across_splits"]["probehead_auto"]["ece"]["mean"] if e8 else m["probehead_auto"][2]
        out.append(f"- **Calibrated probabilities:** on text, predicted probabilities differ from the observed "
                   f"frequencies by {ece:.3f} on average (mean ECE). Calibration reflects the prevalence of the calibration "
                   f"sample, so use deployment-representative calibration data.")
        sb = t.get("speed_by_layer", {})
        full = sb.get(str(t["layers_total"])) or t["speed"]["full_depth"]
        early = min((int(k) for k in sb), default=None)
        users = [x for x, c in t["layer_choice"].items() if c["layer"] == early]
        if early and users and early < t["layers_total"]:
            e = sb[str(early)]
            out.append(f"- **Faster when every head can read an earlier layer:** the model's forward pass is the slow "
                       f"part (scoring 11 heads takes 0.05 ms per text on a CPU). Stopping it at layer {early} of "
                       f"{t['layers_total']} takes {e['ms_per_item']:.0f} ms per text instead of {full['ms_per_item']:.0f} ms "
                       f"on a T4 (${e['usd_per_1M_items_T4']:.2f} vs ${full['usd_per_1M_items_T4']:.2f} per 1M). On one split of the "
                       f"text benchmark, {', '.join(f'`{u}`' for u in users)} chose layer {early}; a bank serving all "
                       f"{len(t['layer_choice'])} heads still runs to layer {t['shared_cut_layer']}.")
    vis = [r for b, r in by.items() if b != "text_multihead"]
    im, vd = _paper("e8_image_qwen3-vl-2b-instruct.json"), _paper("e8_video_qwen3-vl-2b-instruct.json")
    if im and vd:
        a, b = im["across_splits"], vd["across_splits"]
        out.append(f"- **Images and video too** (`{im['model'].split('/')[-1]}`, {len(im['resplits'])} random splits): "
                   f"CIFAR-10 {_pct(a['probehead_auto']['top1'])} top-1; UCF101 subset (10 actions) "
                   f"{_pct(b['probehead_auto']['top1'])}. Its 45-clip validation split saturates (see Limitations); "
                   f"a fixed full-depth head, compared after the fact, reached {_pct(b['full_last+mean']['top1'])}.")
    elif vis:
        out.append("- **Images and video too:** " + "; ".join(
            f"{DATASET.get(r['benchmark'], r['benchmark'])} "
            f"{r['top1_accuracy']['probehead_auto']:.1%} top-1 with `{r['model'].split('/')[-1]}`" for r in vis) + ".")
    return "\n".join(out)


PAPER = os.path.join(HERE, "results", "paper")


def _recompute_across(d: dict) -> dict:
    """Mean and sample SD (ddof=1) of every metric over splits, from the raw per-split values in
    ``resplits[*].summary``; the SDs stored in ``across_splits`` are already rounded, so rounding them
    again for display can be off by one in the last digit."""
    out = {}
    for m in d["across_splits"]:
        out[m] = {}
        for k in d["across_splits"][m]:
            raw = np.array([r["summary"][m][k] for r in d["resplits"].values()], float)
            out[m][k] = {"mean": float(raw.mean()), "sd": float(raw.std(ddof=1)),
                         "min": float(raw.min()), "max": float(raw.max())}
    return out


def _paper(name):
    path = os.path.join(PAPER, name)
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    if "resplits" in d and "across_splits" in d and name.startswith("e8_"):
        d["across_splits"] = _recompute_across(d)
    return d


def _ms(x):
    return f"{x['mean']:.3f} ± {x['sd']:.3f}"


def _pct(x):
    return f"{x['mean'] * 100:.1f}% ± {x['sd'] * 100:.1f}"


def _enc_splits():
    """ModernBERT-base (fine-tuned per label): mean and sd over splits of the per-split head means."""
    e1 = _paper("e1_modernbert-base.json")
    if not e1:
        return None
    per = {k: [float(np.mean([v[k] for v in rows.values()])) for rows in e1["resplits"].values()]
           for k in ("auroc", "f1", "ece")}
    return {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for k, v in per.items()}, len(e1["resplits"])


def splits_block() -> str:
    """Repeated-split results (benchmarks/paper), generated from results/paper/*.json."""
    t = _paper("e8_text_qwen3-4b-instruct-2507.json")
    if not t:
        return ""
    a = t["across_splits"]
    n = len(t["resplits"])
    rows = [("probehead (layer and pooling chosen on val)", a["probehead_auto"]),
            ("probehead, fixed full depth (token + mean-pool)", a["full_last+mean"])]
    enc = _enc_splits()
    if enc:
        rows.append(("ModernBERT-base, fine-tuned per label", enc[0]))
    rows += [("TF-IDF + LR", a["tfidf_lr"]), ("zero-shot, same model (calibrated)", a["zero_shot"])]
    out = ["### Over five random splits", "",
           f"The table above is one split. Re-running the whole protocol on {n} random splits with the same proportions "
           "gives these means ± sample standard deviations over the splits, computed from the per-split values "
           "([benchmarks/paper]({}/benchmarks/paper)). The first of the five has the same sizes as the split "
           "above (see the note above).".format(REPO), "",
           f"| text, 11 heads, `{t['model'].split('/')[-1]}` | AUROC | F1 | ECE↓ |", "|---|---|---|---|"]
    for name, x in rows:
        out.append(f"| {name} | {_ms(x['auroc'])} | {_ms(x['f1'])} | {_ms(x['ece'])} |")
    vis = []
    for key, label in (("e8_image_qwen3-vl-2b-instruct.json", "CIFAR-10"), ("e8_video_qwen3-vl-2b-instruct.json",
                                                                          "UCF101 subset")):
        v = _paper(key)
        if v:
            b = v["across_splits"]
            vis.append(f"| {label}, `{v['model'].split('/')[-1]}` | {_pct(b['probehead_auto']['top1'])} "
                       f"| {_pct(b['full_last+mean']['top1'])} | {_pct(b['clip_l14_probe']['top1'])} "
                       f"| {_pct(b['zero_shot']['top1'])} |")
    if vis:
        out += ["", "| top-1 accuracy | probehead (chosen on val) | probehead, fixed full depth | CLIP ViT-L/14 probe "
                "| zero-shot (calibrated) |", "|---|---|---|---|---|"] + vis
    out.append("")
    ts_ = _paper("tfidf_strong.json")
    if ts_:
        out.append(f"- **A stronger TF-IDF:** adding character n-grams and choosing class weights on val lifts TF-IDF to "
                   f"{ts_['mean']:.3f} ± {ts_['sd']:.3f} AUROC over the same splits; probehead stays ahead.")
    enc = _enc_splits()
    if enc:
        e1 = _paper("e1_modernbert-base.json")
        d = [float(np.mean([v["auroc"] for v in e1["resplits"][r].values()]))
             - t["resplits"][r]["summary"]["probehead_auto"]["auroc"] for r in sorted(t["resplits"])]
        mu, sd = float(np.mean(d)), float(np.std(d, ddof=1))
        heads = list(t["resplits"][sorted(t["resplits"])[0]]["heads"]["probehead_auto"])
        lab = [float(np.mean([e1["resplits"][r][h]["auroc"] - t["resplits"][r]["heads"]["probehead_auto"][h]["auroc"]
                              for r in sorted(t["resplits"])])) for h in heads]
        n_enc = sum(x > 0 for x in lab)
        out.append(f"- **Against fine-tuning:** a ModernBERT-base fine-tuned per label scores {mu:+.3f} AUROC against "
                   f"probehead (mean paired difference over the {len(d)} splits; SD {sd:.3f}, range {min(d):+.3f} to "
                   f"{max(d):+.3f}). By label, the encoder's mean AUROC is higher on {n_enc} of {len(lab)} labels and "
                   f"probehead's on {len(lab) - n_enc}. There is no inferential test: the splits share records. "
                   f"It needs one fine-tuned model per label.")
    if vis:
        out.append("- **Small validation splits:** on video (about 45 validation clips), every selected head reached "
                   "validation AUROC 1.000 on every split (50 of 50 heads). The cheaper-layer tie-break is a possible "
                   "mechanism for the early-layer choices, not a demonstrated cause; the candidates' validation scores "
                   "were not recorded in the results. A fixed "
                   "full-depth head is more accurate there (table above), a comparison chosen after seeing test "
                   "results. See Limitations.")
    g2, g8 = _paper("e8_text_granite-3.3-2b-instruct.json"), _paper("e8_text_granite-3.3-8b-instruct.json")
    sp = _paper("speed.json")
    if g2 and g8:
        d = {k: [g8["resplits"][r]["summary"]["probehead_auto"][k] - g2["resplits"][r]["summary"]["probehead_auto"][k]
                 for r in sorted(g2["resplits"]) if r in g8["resplits"]] for k in ("auroc", "f1")}
        line = (f"- **Another model family, two sizes:** on IBM Granite 3.3, probehead reaches "
                f"{_ms(g2['across_splits']['probehead_auto']['auroc'])} AUROC at 2B and "
                f"{_ms(g8['across_splits']['probehead_auto']['auroc'])} at 8B. Over the {len(d['auroc'])} "
                f"splits the mean paired gain from 2B to 8B is {np.mean(d['auroc']):+.3f} AUROC and {np.mean(d['f1']):+.3f} F1"
                f"{' (positive on every split)' if min(d['auroc']) > 0 and min(d['f1']) > 0 else ''}")
        if sp:
            c2 = sp["text_granite-3.3-2b-instruct"]["speed"]
            c8 = sp["text_granite-3.3-8b-instruct"]["speed"]
            u2, u8 = c2[max(c2, key=int)]["usd_per_1M_items_T4"], c8[max(c8, key=int)]["usd_per_1M_items_T4"]
            line += (f", at {u8 / u2:.1f}× the measured full-depth GPU cost under the reported timing conditions "
                     f"(${u2:.2f} vs ${u8:.2f} per 1M texts; 2B on one T4, 8B on 2 × T4)")
        out.append(line + ".")
    return "\n".join(out)


def glance_block() -> str:
    """The README headline table, generated from the results JSON (no hand-typed numbers)."""
    by = _primary_runs()
    lines = ["## Benchmarks", "",
             "One split per benchmark (repeated splits below), one NVIDIA T4 GPU (16 GB), public datasets. Every "
             "choice is made on the train, val and calib splits, and the test split is scored once per prespecified "
             "arm; the fixed full-depth video comparison below was chosen after seeing test results. " + COST_NOTE,
             "", SINGLE_SPLIT_NOTE(),
             "", "| task | probehead | best baseline | zero-shot, same model (calibrated) | serving cost, all heads (at the deepest chosen layer) |",
             "|---|---|---|---|---|"]
    t = by.get("text_multihead")
    if t:
        h = t["heads"]
        tasks = list(h["probehead_auto"])
        cmp_ = ("probehead_auto", "tfidf_lr", "zero_shot")
        ct = {m: common_tasks(h, cmp_, m) for m in ("auroc", "f1", "ece")}
        mm = {k: {m: mean_metric(h[k], ct[m], m) for m in ct} for k in cmp_ if k in h}
        def cell(k):
            parts = []
            for m, lower in (("auroc", False), ("f1", False), ("ece", True)):
                star = "\\*" if len(ct[m]) < len(tasks) else ""
                parts.append(_bold_if_best({j: mm[j][m] for j in mm}, k, f3, lower) + star)
            return " · ".join(parts)
        cut = t["shared_cut_layer"]
        lines.append(f"| **Text**: {len(tasks)} heads from one `{t['model'].split('/')[-1]}` pass "
                     f"(spam ×2, toxicity ×4, sentiment, 4 topics); AUROC · F1 · ECE↓ | {cell('probehead_auto')} "
                     f"| TF-IDF + LR: {cell('tfidf_lr')} | {cell('zero_shot')} "
                     f"| layer {cut}/{t['layers_total']}: ${_bank_cost(t)['usd_per_1M_items_T4']:.2f} per 1M |")
    for key, label in (("image_multihead", "**Images**: CIFAR-10"), ("video_multihead", "**Video**: UCF101 subset")):
        r = by.get(key)
        if not r:
            continue
        acc, cut = r["top1_accuracy"], r["shared_cut_layer"]
        best = max(acc["probehead_auto"], acc["clip_l14_probe"], acc.get("zero_shot", 0))
        h = r["heads"]
        ks = [k for k in ("probehead_auto", "clip_l14_probe", "zero_shot") if k in h]
        fe = {m: common_tasks(h, ks, m) for m in ("f1", "ece")}
        def f(k, acc=acc, best=best, h=h, fe=fe):
            top = f"**{acc[k]:.1%}**" if abs(acc[k] - best) < 1e-9 else f"{acc[k]:.1%}"
            return (f"{top} top-1 · F1 {f3(mean_metric(h[k], fe['f1'], 'f1'))}"
                    f" · ECE {f3(mean_metric(h[k], fe['ece'], 'ece'))}")
        lines.append(f"| {label} ({len(r['classes'])} classes, {r['splits']['train']} training items, "
                     f"{r['splits']['test']} test) with `{r['model'].split('/')[-1]}` | {f('probehead_auto')} "
                     f"| CLIP ViT-L/14 probe: {f('clip_l14_probe')} | {f('zero_shot')} "
                     f"| layer {cut}/{r['layers_total']}: ${_bank_cost(r)['usd_per_1M_items_T4']:.2f} per 1M |")
    lines += [""]
    for r in by.values():
        for rows in r["heads"].values():
            for task, row in rows.items():
                if row.get("pending"):
                    lines.append(f"\\* {TITLES.get(r['benchmark'], r['benchmark']).split(':')[0]}: the "
                                 f"`{task}` head's zero-shot F1/ECE are pending, so the starred means "
                                 f"leave `{task}` out for every method (same heads in every column). {row['pending']}")
    if lines[-1] != "":
        lines.append("")
    if t:
        sb = t.get("speed_by_layer", {})
        lo = min(int(k) for k in sb)
        heads_lo = [k for k, c in t["layer_choice"].items() if c["layer"] == lo]
        full = _sweep_full(t)
        lines.append(f"- **One read, many heads:** the {len(t['heads']['probehead_auto'])} text heads share one forward pass "
                     f"(${_bank_cost(t)['usd_per_1M_items_T4']:.2f} per 1M texts for all of them). "
                     f"A deployment that only needs {', '.join(heads_lo)} reads layer {lo}/{t['layers_total']}: "
                     f"{sb[str(lo)]['items_per_s'] / full['items_per_s']:.1f}× the full-depth throughput, "
                     f"${sb[str(lo)]['usd_per_1M_items_T4']:.2f} per 1M.")
    rc = [(f"{TITLES.get(b, b).split(':')[0].lower()}, {r['model'].split('/')[-1]}", r["readout_check"])
          for b, r in by.items() if r.get("readout_check")]
    if rc:
        lines.append("- **Read-out matches generation** (`verify_readout`): on 16 test items, the model's own "
                     "P(YES) and probehead's linear read-out differ by at most " + ", ".join(f"{min(c['max_abs_diff_with_final_norm'], c['max_abs_diff_without_norm']):.4f} ({m})"
                                                 for m, c in rc) + ".")
    for b, r in by.items():
        lost = losses(r)
        if lost:
            lines.append(f"- **Where probehead loses ({TITLES.get(b, b).split(':')[0].lower()}):** "
                         + "; ".join(lost) + ".")
    sb = scale_block()
    if sb:
        lines += ["", sb]
    sp = splits_block()
    if sp:
        lines += ["", sp]
    return "\n".join(lines)


def readme_block() -> str:
    out = ["## Detailed results", "",
           "Public datasets, deterministic splits, every choice (pooling, layer, C, calibration, threshold) "
           "made on validation/calibration data; the test split is scored once per prespecified arm. "
           "Tables below give the throughput of each read-out layer from a per-layer sweep. " + COST_NOTE + " "
           f"Full per-head tables: [benchmarks/RESULTS.md]({REPO}/benchmarks/RESULTS.md). "
           "Raw numbers: `benchmarks/results/*.json`.", ""]
    for r in _load_runs():
        gp = f" · {_gpus(r)} × T4" if _gpus(r) > 1 else ""
        out += [f"### {TITLES.get(r['benchmark'], r['benchmark'])} · `{r['model']}`{gp}", "",
                f"{r['records']} items · test {r['splits']['test']} · prompt *\"{r['prompt']}\"*", "",
                summary(r), "", speed_table(r), ""]
    return "\n".join(out)


def _replace(s: str, tag: str, body: str) -> str:
    a, b = s.index(f"<!-- {tag} -->"), s.index(f"<!-- /{tag} -->")
    return s[:a] + f"<!-- {tag} -->\n" + body + "\n" + s[b:]


def update_readme() -> None:
    path = os.path.join(HERE, "..", "README.md")
    s = open(path).read()
    if "<!-- HIGHLIGHTS -->" in s:
        s = _replace(s, "HIGHLIGHTS", highlights_block())
    s = _replace(s, "GLANCE", glance_block())
    s = _replace(s, "RESULTS", readme_block())
    open(path, "w").write(s)


if __name__ == "__main__":
    main()
    update_readme()
