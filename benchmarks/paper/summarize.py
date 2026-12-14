"""Print the headline numbers of every paper experiment from results/paper/*.json."""
import glob
import json
import os

import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "paper")


def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def f(x):
    return f"{x:.3f}"


for p in sorted(glob.glob(os.path.join(R, "e8_*.json"))):
    d = json.load(open(p))
    print(f"\nE8 {d['bundle']}  ({len(d['resplits'])} splits)")
    for m, ks in d.get("across_splits", {}).items():
        parts = []
        for k in ks:          # recompute from the raw per-split values: the stored SDs are already rounded
            raw = np.array([r["summary"][m][k] for r in d["resplits"].values()], float)
            mu, sd = raw.mean(), raw.std(ddof=1)
            if k == "top1":   # percent: convert before rounding
                parts.append(f"{k} {mu * 100:.1f}% ± {sd * 100:.1f} [{raw.min() * 100:.1f}, {raw.max() * 100:.1f}]")
            else:
                parts.append(f"{k} {mu:.3f}±{sd:.3f} [{raw.min():.3f},{raw.max():.3f}]")
        print(f"  {m:16s} " + "  ".join(parts))

e1 = next((json.load(open(p)) for p in glob.glob(os.path.join(R, "e1_modernbert*.json")) if "curve" not in p), None)
e8t = load("e8_text_qwen3-4b-instruct-2507.json")
if e1:
    print("\nE1 ModernBERT-base vs probehead (Qwen3-4B), per split: mean AUROC / F1 / ECE")
    for r, rows in e1["resplits"].items():
        enc = [np.mean([v[k] for v in rows.values()]) for k in ("auroc", "f1", "ece")]
        line = f"  r{r}: encoder {f(enc[0])} {f(enc[1])} {f(enc[2])}"
        if e8t and r in e8t["resplits"]:
            s = e8t["resplits"][r]["summary"]["probehead_auto"]
            line += f"   probehead {f(s['auroc'])} {f(s['f1'])} {f(s['ece'])}"
            ph_rows = e8t["resplits"][r]["heads"]["probehead_auto"]
            wins = sum(rows[t]["auroc"] > ph_rows[t]["auroc"] for t in rows)
            line += f"   encoder higher AUROC on {wins}/{len(rows)}"
        print(line)
    t0 = e1["resplits"].get("0", {})
    if t0 and e8t:
        print("  per label, split 0 (encoder vs probehead AUROC):")
        for t, v in t0.items():
            print(f"    {t:16s} {f(v['auroc'])} vs {f(e8t['resplits']['0']['heads']['probehead_auto'][t]['auroc'])}"
                  f"  (enc {v['test_items_per_s']}/s, epoch {v['best_epoch']})")

for p in sorted(glob.glob(os.path.join(R, "e2_*.json"))):
    d = json.load(open(p))
    print(f"\nE2 {d['bundle']}: mean AUROC over heads by train size (zero-shot {d.get('mean_auroc_zero_shot')})")
    for n, v in d.get("mean_auroc", {}).items():
        print(f"  n={n:>4}: probehead {f(v['probehead'])}  tfidf {f(v['tfidf_lr'])}")
c = next((json.load(open(p)) for p in glob.glob(os.path.join(R, "e1_curve_*.json"))), None)
e2t = load("e2_text_qwen3-4b-instruct-2507.json")
if c:
    print("\nE2 encoder points (mean over its 4 labels and 3 seeds) vs probehead / tfidf on the same labels and seeds")
    for n in ("32", "128", "512"):
        tasks = list(c["curve"])
        enc = np.mean([np.mean([r["auroc"] for r in c["curve"][t][n].values()]) for t in tasks])
        line = f"  n={n:>4}: encoder {f(enc)}"
        if e2t:
            for m in ("probehead", "tfidf_lr"):
                line += f"  {m} " + f(np.mean([np.mean([e2t['curve'][t][n][s][m]['auroc'] for s in ('0', '1', '2')])
                                              for t in tasks]))
        print(line)

for p in sorted(glob.glob(os.path.join(R, "e6_*.json"))):
    d = json.load(open(p))
    print(f"\nE6 {d['bundle']} (val records in full: {d['val_records_total']})")
    for frac in sorted({r["frac"] for r in d["runs"]}, reverse=True):
        rs = [r for r in d["runs"] if r["frac"] == frac]
        line = (f"  val x{frac:<7} n_val {np.mean([r['n_val'] for r in rs]):6.0f}  saturated "
                f"{np.mean([r['saturated_share'] for r in rs]):.2f}  test AUROC auto−full "
                f"{np.mean([r['mean_test_auroc_auto'] - r['mean_test_auroc_full'] for r in rs]):+.4f}")
        if all("top1_auto" in r for r in rs):
            line += (f"  top-1 auto {np.mean([r['top1_auto'] for r in rs]):.3f} full "
                     f"{np.mean([r['top1_full'] for r in rs]):.3f}")
        print(line)

for p in sorted(glob.glob(os.path.join(R, "e7_*.json"))):
    d = json.load(open(p))
    print(f"\nE7 {d['bundles']}  (pooled aggregate over all bundles: {d['summary']['score_sets']} score sets)")
    print(json.dumps(d["summary"], indent=1))
