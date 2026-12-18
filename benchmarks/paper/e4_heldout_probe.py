"""E4 held-out labels (CPU): the Fixed probe on LoRA-adapted states for a source the adapters never saw.

    python benchmarks/paper/e4_heldout_probe.py --feats-dir paper_out

LORA_PLAN.md item 5 (exploratory). ``e4_lora.py --exclude-source SRC`` trains LoRA on the other four sources' labels
and saves, per fold, the adapted model's features of every SRC record (last decoder layer, last+mean). Here the
Fixed probe recipe of ``cpu_v2.evaluate_split`` is fitted on those features for SRC's labels, exactly as on the
frozen model: ``probehead.HeadBank`` with ``layer=L, pooling="last+mean"`` (logistic regression, C chosen on val,
Platt scaling and the F1 threshold on calib), scored with ``common.scores_report`` on the fold's test records.
The frozen side is the stored Fixed probe (``probe_full``) of ``folds_text_qwen3-4b-instruct-2507.json``, same labels
and folds. A fold is compared only if its split digests (saved with the features) match the stored fold, unless
``--allow-split-mismatch`` (smoke tests with capped records).

Output: per source, label and fold both rows and their differences (adapted - frozen); per label and per source
(labels averaged within a fold) the paired fold differences with the Nadeau-Bengio interval
(``summarize_v2.nb_interval``, ratio n_test / n_train of the text folds) when at least two folds are present.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from common import scores_report  # noqa: E402
from common_paper import save_json  # noqa: E402
from summarize_v2 import SOURCES, nb_interval, ratios  # noqa: E402

import probehead as ph  # noqa: E402

FROZEN = os.path.join(HERE, "..", "results", "paper", "folds_text_qwen3-4b-instruct-2507.json")
METRICS = ("auroc", "pr_auc", "f1", "ece", "brier", "log_loss")


def load_feats(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    ys = {t: z[f"y/{t}"].astype(int) for t in meta["tasks"]}
    return [str(i) for i in z["ids"]], [str(s) for s in z["split"]], z["X"].astype(np.float32), ys, meta


def fixed_probe(ids, split, X, ys, layer, select_n_boot=300):
    """The Fixed probe of ``cpu_v2.evaluate_split`` on one fold: {task: (scores_report row, head info)}."""
    recs = []
    for n, i in enumerate(ids):
        r = {"id": i, "split": split[n]}
        for t, y in ys.items():
            r[t] = int(y[n]) if y[n] >= 0 else None
        recs.append(r)
    data = ph.Dataset.from_records(recs, text_col=None)
    feats = ph.Features(ids, {layer: X}, "lora-adapted", layer, "last+mean")
    bank = ph.HeadBank(feats, data)
    for t in ys:
        bank.add(f"full/{t}", task=t, layer=layer, pooling="last+mean")
    bank.fit(select_n_boot=select_n_boot)
    test_all = [i for i, s in zip(ids, split) if s == "test"]
    P = bank.predict(feats.subset(test_all, bank.layers))
    pos = {i: n for n, i in enumerate(test_all)}
    out = {}
    for t, y in ys.items():
        te = [i for i, s, v in zip(ids, split, y) if s == "test" and v >= 0]
        fh = bank.heads[f"full/{t}"]
        row = scores_report(data.labels(t, te), P[f"full/{t}"]["p"][[pos[i] for i in te]], fh.threshold)
        out[t] = (row, {k: fh.info.get(k) for k in ("C", "n_train", "n_val", "n_calib", "calibration_status")})
    return out


def paired(per_fold, ratio):
    """{metric: nb_interval} over folds of adapted - frozen, or the per-fold differences alone if < 2 folds."""
    out = {}
    for m in METRICS:
        d = [v[m] for v in per_fold.values() if v.get(m) is not None]
        if len(d) != len(per_fold):
            continue
        out[m] = nb_interval(d, ratio) if len(d) > 1 else {"per_fold": [round(float(x), 6) for x in d]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats-dir", default="paper_out", help="where e4_lora.py --exclude-source wrote its .npz")
    ap.add_argument("--model-tag", default="qwen3-4b-instruct-2507")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sources", nargs="*", default=list(SOURCES))
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--frozen", default=FROZEN, help="stored Fixed-probe fold results on the frozen model")
    ap.add_argument("--allow-split-mismatch", action="store_true",
                    help="smoke tests: compare folds whose splits differ from the stored ones")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    frozen = json.load(open(a.frozen))
    ratio = ratios(frozen)[0]
    sd = f"_seed{a.seed}" if a.seed else ""
    res = {"method": "Fixed probe (last layer, last+mean, C on val, Platt + F1 threshold on calib) on LoRA-adapted "
                     "states of a source excluded from LoRA training, vs the same probe on the frozen model",
           "frozen_file": os.path.basename(a.frozen), "probehead": ph.__version__, "nb_ratio": round(ratio, 6),
           "seed": a.seed, "sources": {}, "summary": {}}
    for src in a.sources:
        found = {}
        for f in a.folds:
            p = os.path.join(a.feats_dir, f"e4_lora_feats_text_{a.model_tag}_excl-{src}{sd}_f{f}.npz")
            if os.path.exists(p):
                found[f] = p
        if not found:
            print(f"{src}: no features in {a.feats_dir}", flush=True)
            continue
        srec = {"tasks": SOURCES[src], "folds": {}, "per_task": {}}
        for f, p in found.items():
            ids, split, X, ys, meta = load_feats(p)
            stored = frozen["folds"][str(f)]
            match = meta["split_digests"] == stored["split_digests"]
            if not match and not a.allow_split_mismatch:
                raise SystemExit(f"{p}: split digests differ from {a.frozen} fold {f}; "
                                 f"pass --allow-split-mismatch only for smoke tests")
            rows = fixed_probe(ids, split, X, ys, int(meta["layer"]))
            fold = {"file": os.path.basename(p), "splits_match_frozen": match, "best_step": meta.get("best_step"),
                    "split_counts": {s: split.count(s) for s in ("train", "val", "calib", "test")}, "heads": {}}
            for t, (row, info) in rows.items():
                fz = stored["heads"]["probe_full"][t]
                fold["heads"][t] = {"adapted": row, "adapted_head": info, "frozen": fz,
                                    "diff": {m: round(row[m] - fz[m], 6) for m in METRICS
                                             if row.get(m) is not None and fz.get(m) is not None}}
            srec["folds"][str(f)] = fold
            print(f"{src} f{f}: " + "  ".join(f"{t} AUROC {h['adapted']['auroc']:.4f} vs {h['frozen']['auroc']:.4f}"
                                              for t, h in fold["heads"].items()), flush=True)
        for t in SOURCES[src]:
            per = {f: x["heads"][t]["diff"] for f, x in srec["folds"].items()}
            srec["per_task"][t] = {
                "adapted": {m: round(float(np.mean([x["heads"][t]["adapted"][m] for x in srec["folds"].values()])), 6)
                            for m in METRICS},
                "frozen": {m: round(float(np.mean([x["heads"][t]["frozen"][m] for x in srec["folds"].values()])), 6)
                           for m in METRICS},
                "paired": paired(per, ratio)}
        per = {f: {m: float(np.mean([x["heads"][t]["diff"][m] for t in SOURCES[src]])) for m in METRICS}
               for f, x in srec["folds"].items()}
        srec["paired_source_mean"] = paired(per, ratio)
        res["sources"][src] = srec
        res["summary"][src] = {"folds": sorted(srec["folds"]),
                               "auroc_diff": srec["paired_source_mean"].get("auroc")}
    out = a.out or os.path.join(a.feats_dir, f"e4_heldout_probe_text_{a.model_tag}{sd}.json")
    save_json(res, out)


if __name__ == "__main__":
    main()
