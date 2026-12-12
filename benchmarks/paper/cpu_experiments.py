"""CPU experiments for the paper, refit from E0 bundles (no GPU).

    python benchmarks/paper/cpu_experiments.py e8 BUNDLE [--resplits 0 1 2 3 4]
    python benchmarks/paper/cpu_experiments.py e2 BUNDLE          # text only
    python benchmarks/paper/cpu_experiments.py e6 BUNDLE
    python benchmarks/paper/cpu_experiments.py e7 BUNDLE [BUNDLE ...]

E8  repeated splits: the full protocol (per-head layer + pooling chosen on val, Platt on
    calib, F1 threshold, test once) on fresh splits with the same proportions, against
    TF-IDF (text), a CLIP probe (vision) and calibrated zero-shot.
E2  learning curves: train subsampled to 16 ... 512 labels and all, 5 seeds; each head at
    the layer and pooling it chose with all labels; vs TF-IDF; zero-shot needs no labels.
E6  layer selection vs validation size: val subsampled stepwise, 5 seeds; how often the
    chosen option is saturated (val AUROC 1.0) and what the choice costs on test against
    a fixed full-depth head.
E7  calibration: ECE vs calib size; Platt vs temperature vs isotonic vs none; damped vs
    the earlier undamped Platt fit on every zero-shot score set.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from common import evaluate_variants, scores_report  # noqa: E402
from common_paper import LC_SEEDS, LC_SIZES, Bundle, save_json, subsample  # noqa: E402

import probehead as ph  # noqa: E402
from probehead.calibrate import Platt, choose_threshold  # noqa: E402
from probehead.metrics import auroc, ece  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.path.join(HERE, "..", "results", "paper")


def tag_of(path):
    return os.path.basename(path).replace("bundle_", "").replace(".npz", "")


def task_ids(data, task, split):
    ids = data.split_ids(split)
    y = data.labels(task, ids)
    return [i for i, v in zip(ids, y) if v >= 0], y[y >= 0]


def calibrated(z_ca, y_ca, z_te, y_te):
    pl = Platt.fit(z_ca, y_ca)
    return scores_report(y_te, pl(z_te), choose_threshold(pl(z_ca), y_ca, "f1"))


def tfidf_scores(texts_by_id, tr, ytr, va, yva, others):
    """TF-IDF + LR (C on val); returns decision scores for each id list in ``others``."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    for min_df in (2, 1):
        try:
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, sublinear_tf=True, max_features=100_000)
            Xtr = vec.fit_transform([texts_by_id[i] for i in tr])
            break
        except ValueError:          # tiny train sets: no term in two documents
            continue
    Xva = vec.transform([texts_by_id[i] for i in va])
    best = max((auroc(yva, LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr).decision_function(Xva)), C)
               for C in (0.1, 1.0, 10.0, 100.0))
    m = LogisticRegression(C=best[1], max_iter=3000).fit(Xtr, ytr)
    return [m.decision_function(vec.transform([texts_by_id[i] for i in ids])) for ids in others]


def zero_shot_row(b, data, task):
    pos = {i: n for n, i in enumerate(b.ids)}
    (ca, yca), (te, yte) = task_ids(data, task, "calib"), task_ids(data, task, "test")
    z = b.zs[task]
    return calibrated(z[[pos[i] for i in ca]], yca, z[[pos[i] for i in te]], yte)


def top1(b, data, probs_by_task, ids):
    """Top-1 over the one-vs-rest class heads (vision)."""
    cls = [t for t in b.tasks if t.startswith("is_")]
    P = np.stack([probs_by_task[t] for t in cls], 1)
    lab = np.array([data.record(i)["label"] for i in ids])
    return float((P.argmax(1) == lab).mean())


def mean_of(rows, key):
    return round(float(np.mean([r[key] for r in rows.values()])), 4)


# ---------------------------------------------------------------- E8
def e8(path, resplits):
    b, tag = Bundle(path), tag_of(path)
    feats = b.features()
    out_path = os.path.join(OUT, f"e8_{tag}.json")
    res = {"bundle": tag, "model": b.meta["model"], "resplits": {}}
    if os.path.exists(out_path):        # add splits to an earlier run instead of overwriting it
        import json
        res["resplits"] = json.load(open(out_path))["resplits"]
    for r in resplits:
        t0 = time.time()
        data = b.dataset(r)
        ev = evaluate_variants(feats, data, b.tasks)
        heads = {"probehead_auto": ev["heads"]["probehead_auto"],
                 "full_last+mean": ev["heads"]["full_last+mean"]}
        test_ids = data.split_ids("test")
        if b.text is not None:
            txt = dict(zip(b.ids, b.text))
            heads["tfidf_lr"] = {}
            for t in b.tasks:
                (tr, ytr), (va, yva), (ca, yca), (te, yte) = (task_ids(data, t, s) for s in
                                                              ("train", "val", "calib", "test"))
                zca, zte = tfidf_scores(txt, tr, ytr, va, yva, [ca, te])
                heads["tfidf_lr"][t] = calibrated(zca, yca, zte, yte)
        if "clip_l14" in b.extra:
            view = ph.FeatureView(b.extra["clip_l14"].astype(np.float32), b.ids, 0, "clip")
            bank = ph.HeadBank(view, data)
            for t in b.tasks:
                bank.add(t)
            bank.fit()
            heads["clip_l14_probe"] = bank.evaluate("test", n_boot=200).rows
            clip_p = bank.predict(ph.FeatureView(view.rows(test_ids), test_ids, 0, "clip"))
        if b.zs:
            heads["zero_shot"] = {t: zero_shot_row(b, data, t) for t in b.tasks}
        summary = {m: {"auroc": mean_of(h, "auroc"), "f1": mean_of(h, "f1"), "ece": mean_of(h, "ece")}
                   for m, h in heads.items()}
        if b.label is not None:
            summary["probehead_auto"]["top1"] = top1(b, data, ev["probs"]["probehead_auto"], test_ids)
            summary["full_last+mean"]["top1"] = top1(b, data, ev["probs"]["full_last+mean"], test_ids)
            if "clip_l14" in b.extra:
                summary["clip_l14_probe"]["top1"] = top1(b, data, {t: clip_p[t]["p"] for t in b.tasks}, test_ids)
            if b.zs:
                pos = {i: n for n, i in enumerate(b.ids)}
                zp = {}
                for t in b.tasks:
                    ca, yca = task_ids(data, t, "calib")
                    pl = Platt.fit(b.zs[t][[pos[i] for i in ca]], yca)
                    zp[t] = pl(b.zs[t][[pos[i] for i in test_ids]])
                summary["zero_shot"]["top1"] = top1(b, data, zp, test_ids)
        res["resplits"][str(r)] = {"splits": data.counts(), "summary": summary, "heads": heads,
                                   "choices": {t: {k: v for k, v in c.items() if k != "rows"}
                                               for t, c in ev["choices"].items()},
                                   "seconds": round(time.time() - t0, 1)}
        print(f"E8 {tag} r{r}: " + "  ".join(f"{m} {s}" for m, s in summary.items()), flush=True)
        save_json(res, out_path)
    rs = [res["resplits"][k] for k in sorted(res["resplits"], key=int)]
    res["across_splits"] = {m: {k: {"mean": round(float(np.mean([x["summary"][m][k] for x in rs])), 4),
                                    "sd": round(float(np.std([x["summary"][m][k] for x in rs], ddof=1)), 4)
                                    if len(rs) > 1 else 0.0,
                                    "min": min(x["summary"][m][k] for x in rs),
                                    "max": max(x["summary"][m][k] for x in rs)}
                                for k in rs[0]["summary"][m]}
                            for m in rs[0]["summary"]}
    save_json(res, out_path)


# ---------------------------------------------------------------- E2
def e2(path, tasks=None):
    b, tag = Bundle(path), tag_of(path)
    if tasks:
        b.tasks = [t for t in b.tasks if t in tasks]
    if b.text is None:
        raise SystemExit("E2 is for text bundles")
    data0 = b.dataset(0)
    feats = b.features()
    txt = dict(zip(b.ids, b.text))
    # each head's layer/pooling as chosen with all labels (protocol run on split 0)
    ev = evaluate_variants(feats, data0, b.tasks)
    choice = {t: (c["layer"], c["pooling"]) for t, c in ev["choices"].items()}
    res = {"bundle": tag, "model": b.meta["model"], "choice": choice, "sizes": list(LC_SIZES) + ["all"],
           "zero_shot": {t: zero_shot_row(b, data0, t) for t in b.tasks}, "curve": {}}
    out_path = os.path.join(OUT, f"e2_{tag}.json")
    for t in b.tasks:
        tr, ytr = task_ids(data0, t, "train")
        (va, yva), (ca, yca), (te, yte) = (task_ids(data0, t, s) for s in ("val", "calib", "test"))
        for n in list(LC_SIZES) + ["all"]:
            seeds = LC_SEEDS if n != "all" else (0,)
            for seed in seeds:
                pick = set(tr if n == "all" else subsample(tr, ytr, n, seed))
                sp = [("train" if i in pick else "") if s == "train" else s for i, s in zip(b.ids, b.splits(0))]
                d = b.dataset(splits=sp)
                layer, pooling = choice[t]
                bank = ph.HeadBank(feats, d).add(t, layer=layer, pooling=pooling)
                bank.fit()
                row_p = bank.evaluate("test", n_boot=1).rows[t]
                zca, zte = tfidf_scores(txt, sorted(pick), np.array([ytr[tr.index(i)] for i in sorted(pick)]),
                                        va, yva, [ca, te])
                row_t = calibrated(zca, yca, zte, yte)
                cell = res["curve"].setdefault(t, {}).setdefault(str(n), {})
                cell[str(seed)] = {"probehead": {k: row_p[k] for k in ("auroc", "f1", "ece")},
                                   "tfidf_lr": {k: row_t[k] for k in ("auroc", "f1", "ece")}}
            mp, mt = (np.mean([v[k]["auroc"] for v in cell.values()]) for k in ("probehead", "tfidf_lr"))
            print(f"E2 {tag} {t:16s} n={n!s:>4}: probehead {mp:.3f}  tfidf {mt:.3f}", flush=True)
        save_json(res, out_path)
    # averages over heads per size
    res["mean_auroc"] = {str(n): {m: round(float(np.mean([np.mean([v[m]["auroc"] for v in
                                                                   res["curve"][t][str(n)].values()])
                                                          for t in b.tasks])), 4)
                                  for m in ("probehead", "tfidf_lr")}
                         for n in res["sizes"]}
    res["mean_auroc_zero_shot"] = round(float(np.mean([r["auroc"] for r in res["zero_shot"].values()])), 4)
    save_json(res, out_path)


# ---------------------------------------------------------------- E6
def e6(path, fracs=(1.0, 0.5, 0.25, 0.125, 0.0625), seeds=(0, 1, 2)):
    b, tag = Bundle(path), tag_of(path)
    if b.text is not None:              # text val is large (1,197); 3 sizes x 2 seeds keep it to ~1 h on 2 CPUs
        fracs, seeds = (1.0, 0.25, 0.0625), (0, 1)
    feats = b.features()
    L = max(feats.available_layers)
    base = b.splits(0)
    val_ids = [i for i, s in zip(b.ids, base) if s == "val"]
    res = {"bundle": tag, "model": b.meta["model"], "val_records_total": len(val_ids), "runs": []}
    out_path = os.path.join(OUT, f"e6_{tag}.json")
    for frac in fracs:
        for seed in (seeds if frac < 1 else (0,)):
            rng = np.random.default_rng(seed)
            keep = set(np.array(val_ids)[rng.permutation(len(val_ids))[:max(1, round(frac * len(val_ids)))]])
            sp = ["" if (s == "val" and i not in keep) else s for i, s in zip(b.ids, base)]
            d = b.dataset(splits=sp)
            bank = ph.HeadBank(feats, d)
            ok = []
            for t in b.tasks:
                va, yva = task_ids(d, t, "val")
                if len(set(yva.tolist())) < 2:
                    continue                     # this val sample has no positive for the head
                ok.append(t)
                bank.add(f"auto/{t}", task=t, layer="auto", pooling="auto")
                bank.add(f"full/{t}", task=t, layer=L, pooling="last+mean")
            bank.fit(select_n_boot=300)
            rows = bank.evaluate("test", n_boot=1).rows
            heads = {}
            for t in ok:
                fh = bank.heads[f"auto/{t}"]
                heads[t] = {"layer": fh.layer, "pooling": fh.pooling,
                            "val_auroc": fh.info["selection"]["val_auroc"], "n_val": fh.info["n_val"],
                            "n_val_pos": int(task_ids(d, t, "val")[1].sum()),
                            "test_auroc_auto": rows[f"auto/{t}"]["auroc"],
                            "test_auroc_full": rows[f"full/{t}"]["auroc"]}
            run = {"frac": frac, "seed": seed, "n_val": len(keep), "heads": heads,
                   "saturated_share": round(float(np.mean([h["val_auroc"] >= 0.9995 for h in heads.values()])), 3),
                   "mean_test_auroc_auto": round(float(np.mean([h["test_auroc_auto"] for h in heads.values()])), 4),
                   "mean_test_auroc_full": round(float(np.mean([h["test_auroc_full"] for h in heads.values()])), 4)}
            if b.label is not None and len(ok) == len([t for t in b.tasks]):
                test_ids = d.split_ids("test")
                p = bank.predict(feats.subset(test_ids, bank.layers))
                run["top1_auto"] = top1(b, d, {t: p[f"auto/{t}"]["p"] for t in b.tasks}, test_ids)
                run["top1_full"] = top1(b, d, {t: p[f"full/{t}"]["p"] for t in b.tasks}, test_ids)
            res["runs"].append(run)
            print(f"E6 {tag} frac={frac} seed={seed} n_val={len(keep)} saturated={run['saturated_share']} "
                  f"auto {run['mean_test_auroc_auto']} full {run['mean_test_auroc_full']} "
                  f"top1 {run.get('top1_auto')} / {run.get('top1_full')}", flush=True)
            save_json(res, out_path)


# ---------------------------------------------------------------- E7
def _sig_naive(x):
    with np.errstate(over="ignore"):
        return 1 / (1 + np.exp(-x))


def platt_undamped(z, y):
    """The earlier Platt fit (undamped Newton from a=1, c=0), kept to measure the failure."""
    z, y = np.asarray(z, float), np.asarray(y)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    t = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
    s = z.std()
    x = (z - z.mean()) / s
    a, c = 1.0, 0.0
    with np.errstate(all="ignore"):
        for _ in range(100):
            p = _sig_naive(a * x + c)
            g = np.array([np.sum((p - t) * x), np.sum(p - t)])
            w = p * (1 - p) + 1e-12
            H = np.array([[np.sum(w * x * x), np.sum(w * x)], [np.sum(w * x), np.sum(w)]])
            step = np.linalg.solve(H + 1e-9 * np.eye(2), g)
            a, c = a - step[0], c - step[1]
            if np.abs(step).max() < 1e-10:
                break
    if not a > 0:
        a, c = 1e-6, float(np.log(t.mean() / (1 - t.mean())))
    A, C = a / s, c - a * z.mean() / s
    return lambda q: _sig_naive(A * np.asarray(q, float) + C), float(A)


def temperature(z, y):
    """Temperature scaling for a binary logit: p = sigmoid(z / T), T fit by NLL."""
    from scipy.optimize import minimize_scalar
    z, y = np.asarray(z, float), np.asarray(y)

    def nll(logT):
        p = np.clip(1 / (1 + np.exp(-np.clip(z / np.exp(logT), -50, 50))), 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    T = np.exp(minimize_scalar(nll, bounds=(-6, 6), method="bounded").x)
    return lambda q: 1 / (1 + np.exp(-np.clip(np.asarray(q, float) / T, -50, 50)))


def isotonic(z, y):
    from sklearn.isotonic import IsotonicRegression
    m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(z, y)
    return m.predict


def e7(paths, sizes=(25, 50, 100, 200, 400), seeds=LC_SEEDS):
    res = {"bundles": [], "calib_size": {}, "methods": {}, "platt_fit": []}
    for path in paths:
        b, tag = Bundle(path), tag_of(path)
        res["bundles"].append(tag)
        feats = b.features()
        data = b.dataset(0)
        pos = {i: n for n, i in enumerate(b.ids)}
        ev = evaluate_variants(feats, data, b.tasks) if path == paths[0] else None
        for t in b.tasks:
            (ca, yca), (te, yte) = task_ids(data, t, "calib"), task_ids(data, t, "test")
            sources = {}
            if ev is not None:                   # probe logits from the head the protocol chose
                fh = ev["bank"].heads[f"probehead_auto/{t}"]
                f = feats.pooled(fh.pooling).at(fh.layer)
                sources["probe"] = (fh.head.logit(f.rows(ca)), fh.head.logit(f.rows(te)))
            if t in b.zs:
                sources["zero_shot"] = (b.zs[t][[pos[i] for i in ca]], b.zs[t][[pos[i] for i in te]])
            for src, (zca, zte) in sources.items():
                key = f"{tag}/{src}/{t}"
                if True:
                    m = {"none": ece(yte, 1 / (1 + np.exp(-np.clip(zte, -50, 50))))}
                    for name, fit in (("platt", lambda z, y: Platt.fit(z, y)), ("temperature", temperature),
                                      ("isotonic", isotonic)):
                        m[name] = ece(yte, fit(zca, yca)(zte))
                    res["methods"][key] = {k: round(float(v), 4) for k, v in m.items()}
                    # damped (current) vs undamped (earlier) Platt
                    pl = Platt.fit(zca, yca)
                    old, old_a = platt_undamped(zca, yca)
                    p_new, p_old = pl(zte), old(zte)
                    res["platt_fit"].append({
                        "key": key, "auroc_scores": round(auroc(yte, zte), 4),
                        "auroc_damped": round(auroc(yte, p_new), 4), "auroc_undamped": round(auroc(yte, p_old), 4),
                        "slope_damped": pl.a, "slope_undamped": old_a,
                        "ece_damped": round(ece(yte, p_new), 4), "ece_undamped": round(ece(yte, p_old), 4)})
                if path == paths[0]:              # calib-size curves on the first bundle only
                    for n in list(sizes) + ["all"]:
                        cell = {}
                        for seed in (seeds if n != "all" else (0,)):
                            if n != "all" and n >= len(yca):
                                continue
                            idx = (np.arange(len(yca)) if n == "all" else
                                   np.array([int(i) for i in subsample([str(i) for i in range(len(yca))], yca, n, seed)]))
                            cell[str(seed)] = {
                                "platt": round(float(ece(yte, Platt.fit(zca[idx], yca[idx])(zte))), 4),
                                "temperature": round(float(ece(yte, temperature(zca[idx], yca[idx])(zte))), 4),
                                "isotonic": round(float(ece(yte, isotonic(zca[idx], yca[idx])(zte))), 4)}
                        if cell:
                            res["calib_size"].setdefault(key, {})[str(n)] = cell
            print(f"E7 {tag} {t} done", flush=True)
    fails = [r for r in res["platt_fit"] if r["auroc_undamped"] < r["auroc_scores"] - 0.01]
    res["summary"] = {"score_sets": len(res["platt_fit"]), "undamped_failures": len(fails),
                      "failed_keys": [r["key"] for r in fails],
                      "damped_failures": sum(r["auroc_damped"] < r["auroc_scores"] - 1e-9 for r in res["platt_fit"])}
    for src in ("probe", "zero_shot"):
        ks = [k for k in res["methods"] if f"/{src}/" in k]
        if ks:
            res["summary"][f"mean_ece_{src}"] = {m: round(float(np.mean([res["methods"][k][m] for k in ks])), 4)
                                                 for m in ("none", "platt", "temperature", "isotonic")}
    sz = {}
    for k, cells in res["calib_size"].items():
        src = k.split("/")[1]
        for n, cell in cells.items():
            for m in ("platt", "temperature", "isotonic"):
                sz.setdefault(src, {}).setdefault(n, {}).setdefault(m, []).append(
                    np.mean([v[m] for v in cell.values()]))
    res["summary"]["mean_ece_by_calib_size"] = {s: {n: {m: round(float(np.mean(v)), 4) for m, v in d.items()}
                                                    for n, d in nd.items()} for s, nd in sz.items()}
    save_json(res, os.path.join(OUT, f"e7_{tag_of(paths[0])}.json"))
    print(res["summary"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["e8", "e2", "e6", "e7"])
    ap.add_argument("bundles", nargs="+")
    ap.add_argument("--resplits", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default=None)
    ap.add_argument("--tasks", nargs="*", default=None)
    a = ap.parse_args()
    if a.out:
        OUT = a.out
    if a.exp == "e8":
        for p in a.bundles:
            e8(p, a.resplits)
    elif a.exp == "e2":
        for p in a.bundles:
            e2(p, a.tasks)
    elif a.exp == "e6":
        for p in a.bundles:
            e6(p)
    else:
        e7(a.bundles)
