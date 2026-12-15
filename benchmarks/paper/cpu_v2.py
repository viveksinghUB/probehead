"""Paper analyses v2 (CPU): disjoint test folds, tuned baselines, honest label budgets.

    python benchmarks/paper/cpu_v2.py folds  BUNDLE [--embed EMBED.npz]
    python benchmarks/paper/cpu_v2.py budget BUNDLE [--embed EMBED.npz]

folds : 5 disjoint test folds (near-duplicate groups kept together). Per fold: probe with
        layer and pooling chosen on val, probe fixed at full depth (last+mean), TF-IDF (word
        1-2-grams) and tuned TF-IDF (word + char n-grams, class weights), a frozen
        sentence-embedding model + the same head (if --embed), the CLIP probe (vision), and
        calibrated zero-shot. Same Platt calibration and F1 threshold for all. Per head:
        AUROC, PR-AUC, F1, ECE, Brier, log-loss; plus each text head's firing rate on the
        other sources' test records, whose labels for that head are unknown (cross-source;
        not a false-positive rate). Also per fold: role digests of the split, the selector's
        candidate rows, Platt status counts, and warning counts by method.
        Results carry a fingerprint (bundle, embeddings, groups, library, grid); resuming
        into a file with a different fingerprint is refused (--fresh starts a new file).
budget: label-efficiency with every label counted. A budget B of labelled records per head
        is split 60/20/20 into train/val/calib; layer and pooling are chosen on that val,
        calibration on that calib; tested on fold 0's test set; 5 draws per budget. The
        60/20/20 split is a target: whole groups are assigned in order, so roles can be off by
        a group; each draw's actual role counts and every rejected draw's reason are saved.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import warnings
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from common import scores_report  # noqa: E402
from common_paper import LC_SEEDS, Bundle, file_sha256, save_json, split_digests  # noqa: E402

import probehead as ph  # noqa: E402
from probehead.calibrate import Platt, choose_threshold  # noqa: E402
from probehead.metrics import auroc  # noqa: E402

# Warnings are counted per method (and saved with the results), not printed or dropped.
WARN: Counter = Counter()
CTX = ["-"]


def _count_warning(message, category, *_a, **_k):
    msg = re.sub(r"'[^']*'|\d+(\.\d+)?", "#", str(message))[:80]
    WARN[f"{CTX[0]}|{category.__name__}|{msg}"] += 1


warnings.showwarning = _count_warning
warnings.simplefilter("always")


def take_warnings() -> dict:
    out = dict(WARN)
    WARN.clear()
    return out


OUT = os.path.join(HERE, "..", "results", "paper")
METRICS = ("auroc", "pr_auc", "f1", "ece", "brier", "log_loss")
BUDGETS = (48, 96, 192, 384, 768)


PLATT: dict[str, Counter] = {}


def take_platt() -> dict:
    out = {m: dict(c) for m, c in PLATT.items() if c}
    PLATT.clear()
    return out


def ctx(method):
    CTX[0] = method
    PLATT.setdefault(method, Counter())


def tag_of(path):
    return os.path.basename(path).replace("bundle_", "").replace(".npz", "")


def ids_of(sp, ids, y, split):
    return [i for i, s, v in zip(ids, sp, y) if s == split and v >= 0]


def report(yc, zc, yt, zt):
    pl = Platt.fit(zc, yc)
    PLATT[CTX[0]][pl.status] += 1
    tau = choose_threshold(pl(zc), yc, "f1")
    return pl, tau, scores_report(yt, pl(zt), tau)


# ----------------------------------------------------------------- TF-IDF
def tfidf_fit(texts_tr, ytr, texts_va, yva, tuned):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion
    kw = {"sublinear_tf": True, "max_features": 200_000}
    for min_df in (2, 1):
        try:
            if tuned:
                vec = FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, **kw)),
                                    ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=min_df, **kw))])
            else:
                vec = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, **kw)
            X = vec.fit_transform(texts_tr)
            break
        except ValueError:
            continue
    Xv = vec.transform(texts_va)
    grid = [(C, cw) for C in ((0.1, 1, 10, 100, 1000) if tuned else (0.1, 1.0, 10.0, 100.0))
            for cw in ((None, "balanced") if tuned else (None,))]

    def fit(C, cw):
        return LogisticRegression(C=C, class_weight=cw, max_iter=3000).fit(X, ytr)
    best = max(((auroc(yva, fit(C, cw).decision_function(Xv)) if len(set(yva)) > 1 else 0.5, C, cw)
                for C, cw in grid), key=lambda r: r[0])
    m = fit(best[1], best[2])
    return lambda texts: m.decision_function(vec.transform(texts))


# ----------------------------------------------------------------- one evaluation
def evaluate_split(b, sp, tasks, feats, *, embed=None, clip=None, other_fpr=True, select_n_boot=300):
    """All methods on one split assignment; returns {method: {task: row}} and cross-source firing rates."""
    data = b.dataset(splits=sp)
    ctx("probe")
    L = max(feats.available_layers)
    bank = ph.HeadBank(feats, data)
    for t in tasks:
        bank.add(f"auto/{t}", task=t, layer="auto", pooling="auto")
        bank.add(f"full/{t}", task=t, layer=L, pooling="last+mean")
    bank.fit(select_n_boot=select_n_boot)
    test_all = [i for i, s in zip(b.ids, sp) if s == "test"]
    P = bank.predict(feats.subset(test_all, bank.layers))
    pos = {i: n for n, i in enumerate(test_all)}
    out = {"probe_auto": {}, "probe_full": {}}
    fpr = {"probe_auto": {}, "probe_full": {}}
    choices = {}
    for t in tasks:
        te = ids_of(sp, b.ids, b.y[t], "test")
        y = data.labels(t, te)
        for m, key in (("probe_auto", "auto"), ("probe_full", "full")):
            fh = bank.heads[f"{key}/{t}"]
            p = P[f"{key}/{t}"]["p"][[pos[i] for i in te]]
            out[m][t] = scores_report(y, p, fh.threshold)
            PLATT.setdefault(m, Counter())[fh.info.get("calibration_status", "ok")] += 1
            if other_fpr:
                oth = [pos[i] for i in test_all if data.labels(t, [i])[0] < 0]
                if oth:
                    fpr[m][t] = round(float(P[f"{key}/{t}"]["decision"][oth].mean()), 4)
        fh = bank.heads[f"auto/{t}"]
        sel = fh.info["selection"]
        choices[t] = {"layer": fh.layer, "pooling": fh.pooling, "val_auroc": sel["val_auroc"], "C": fh.info.get("C"),
                      "n_val": fh.info.get("n_val"),
                      "trace": {p: [{k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in r.items()}
                                    for r in rows] for p, rows in (sel.get("layer_rows") or {}).items()}}
    yfull = {t: dict(zip(b.ids, b.y[t])) for t in tasks}
    if b.text is not None:
        txt = dict(zip(b.ids, b.text))
        for name, tuned in (("tfidf", False), ("tfidf_tuned", True)):
            ctx(name)
            out[name], fpr[name] = {}, {}
            for t in tasks:
                s_ = {s: ids_of(sp, b.ids, b.y[t], s) for s in ("train", "val", "calib", "test")}
                f = tfidf_fit([txt[i] for i in s_["train"]], data.labels(t, s_["train"]),
                              [txt[i] for i in s_["val"]], data.labels(t, s_["val"]), tuned)
                pl, tau, row = report(data.labels(t, s_["calib"]), f([txt[i] for i in s_["calib"]]),
                                      data.labels(t, s_["test"]), f([txt[i] for i in s_["test"]]))
                out[name][t] = row
                oth = [i for i in test_all if yfull[t][i] < 0]
                if other_fpr and oth:
                    fpr[name][t] = round(float((pl(f([txt[i] for i in oth])) >= tau).mean()), 4)
    for name, X in (("embed", embed), ("clip", clip)):
        if X is None:
            continue
        ctx(name)
        view = ph.FeatureView(np.asarray(X, np.float32), b.ids, 1, name)
        eb = ph.HeadBank(view, data)
        for t in tasks:
            eb.add(t)
        eb.fit()
        Pe = eb.predict(ph.FeatureView(view.rows(test_all), test_all, 1, name))
        out[name], fpr[name] = {}, {}
        for t in tasks:
            te = ids_of(sp, b.ids, b.y[t], "test")
            out[name][t] = scores_report(data.labels(t, te), Pe[t]["p"][[pos[i] for i in te]], eb.heads[t].threshold)
            PLATT[name][eb.heads[t].info.get("calibration_status", "ok")] += 1
            oth = [pos[i] for i in test_all if yfull[t][i] < 0]
            if other_fpr and oth:
                fpr[name][t] = round(float(Pe[t]["decision"][oth].mean()), 4)
    if b.zs:
        ctx("zero_shot")
        out["zero_shot"] = {}
        for t in tasks:
            if t not in b.zs:
                continue
            z = dict(zip(b.ids, b.zs[t]))
            c_, t_ = ids_of(sp, b.ids, b.y[t], "calib"), ids_of(sp, b.ids, b.y[t], "test")
            _, _, out["zero_shot"][t] = report(data.labels(t, c_), np.array([z[i] for i in c_]),
                                               data.labels(t, t_), np.array([z[i] for i in t_]))
    top1 = {}
    if b.label is not None:
        lab = {i: int(v) for i, v in zip(b.ids, b.label)}
        cls = [t for t in tasks if t.startswith("is_")]
        y1 = np.array([lab[i] for i in test_all])
        top1["probe_auto"] = float((np.stack([P[f"auto/{t}"]["p"] for t in cls], 1).argmax(1) == y1).mean())
        top1["probe_full"] = float((np.stack([P[f"full/{t}"]["p"] for t in cls], 1).argmax(1) == y1).mean())
    return out, fpr, choices, top1


def library_info():
    import subprocess
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    return {"probehead": ph.__version__, "commit": commit}


def summarize(rows):
    return {m: {k: round(float(np.mean([r[k] for r in h.values() if r.get(k) is not None])), 4) for k in METRICS}
            for m, h in rows.items() if h}


def fingerprint(b, path, embed_path, **config):
    """What a result depends on. Resuming into a file with another fingerprint is refused."""
    return {"bundle_sha256": file_sha256(path), "embed_sha256": file_sha256(embed_path) if embed_path else None,
            "groups": b.group_source, "probehead": ph.__version__, "tasks": list(b.tasks), **config}


def resume(out_path, fp, fresh):
    """The stored result to continue, or None. A different fingerprint is an error unless ``fresh``."""
    if fresh or not os.path.exists(out_path):
        return None
    old = json.load(open(out_path))
    if old.get("fingerprint") != fp:
        raise SystemExit(f"{out_path} was computed with a different configuration "
                         f"(stored fingerprint {old.get('fingerprint')}, now {fp}). "
                         f"Pass --fresh to start a new file, or --out to write elsewhere.")
    return old


# ----------------------------------------------------------------- commands
def cmd_folds(path, embed_path=None, folds=(0, 1, 2, 3, 4), fresh=False):
    b, tag = Bundle(path), tag_of(path)
    feats = b.features()
    embed = clip = None
    if embed_path:
        z = np.load(embed_path)
        pos = {i: n for n, i in enumerate(z["ids"].tolist())}
        embed = z["X"][[pos[i] for i in b.ids]]
    if "clip_l14" in b.extra:
        clip = b.extra["clip_l14"]
    out_path = os.path.join(OUT, f"folds_{tag}.json")
    fp = fingerprint(b, path, embed_path, select_n_boot=300, clip="clip_l14" in b.extra)
    res = {"bundle": tag, "model": b.meta["model"], "library": library_info(), "fingerprint": fp, "folds": {}}
    old = resume(out_path, fp, fresh)
    if old:                                           # resume: keep folds already computed
        res["folds"] = old["folds"]
    for f in folds:
        if str(f) in res["folds"]:
            continue
        t0 = time.time()
        sp = b.fold(f)
        take_warnings(), take_platt()
        rows, fpr, choices, top1 = evaluate_split(b, sp, b.tasks, feats, embed=embed, clip=clip)
        res["folds"][str(f)] = {"heads": rows, "summary": summarize(rows), "cross_source_firing_rate": fpr,
                                "choices": choices, "top1": top1, "seconds": round(time.time() - t0, 1),
                                "split_counts": {s: sp.count(s) for s in ("train", "val", "calib", "test")},
                                "split_digests": split_digests(b.ids, sp), "platt_status": take_platt(),
                                "warnings": take_warnings(), "commit": library_info()["commit"]}
        print(f"folds {tag} f{f}: " + "  ".join(f"{m} {s['auroc']:.3f}" for m, s in res["folds"][str(f)]["summary"].items())
              + (f"  top1 {top1}" if top1 else "") + f" ({time.time() - t0:.0f}s)", flush=True)
        save_json(res, out_path)


def cmd_budget(path, embed_path=None, budgets=BUDGETS, seeds=LC_SEEDS, tasks=None, fresh=False, fold=0):
    b, tag = Bundle(path), tag_of(path)
    if tasks:
        b.tasks = [t for t in b.tasks if t in tasks]
    feats = b.features()
    embed = None
    if embed_path:
        z = np.load(embed_path)
        pos = {i: n for n, i in enumerate(z["ids"].tolist())}
        embed = z["X"][[pos[i] for i in b.ids]]
    base = b.fold(fold)
    out_path = os.path.join(OUT, f"budget_{tag}.json" if fold == 0 else f"budget_{tag}_f{fold}.json")
    split = "about 60/20/20 train/val/calib by record count, whole near-duplicate groups"
    fp = fingerprint(b, path, embed_path, budgets=list(budgets), seeds=list(seeds), fold=fold, split=split,
                     select_n_boot=200)
    res = {"bundle": tag, "model": b.meta["model"], "library": library_info(), "fingerprint": fp,
           "budgets": list(budgets), "fold": fold, "split": split, "test_digest": split_digests(b.ids, base)["test"],
           "curve": {}, "draws": {}}
    rng_all = {}
    gof = dict(zip(b.ids, b.group))
    old = resume(out_path, fp, fresh)
    if old:                                           # resume: keep labels already computed
        res["curve"], res["draws"] = old["curve"], old.get("draws", {})
    for t in b.tasks:
        if t in res["curve"]:
            continue
        pool = [i for i, s, v in zip(b.ids, base, b.y[t]) if s != "test" and v >= 0]
        y = dict(zip(b.ids, b.y[t]))
        members = {}                                  # near-duplicate groups stay in one role
        for i in pool:
            members.setdefault(gof[i], []).append(i)
        gkeys = list(members)
        for B in budgets:
            if B > len(pool):
                continue
            for seed in seeds:
                rng = rng_all.setdefault((t, B, seed), np.random.default_rng(1000 * seed + B))
                n_tr, n_va = round(0.6 * B), round(0.2 * B)
                pick, role = [], {}
                for gi in rng.permutation(len(gkeys)):        # whole groups, in random order
                    g = members[gkeys[gi]]
                    if len(pick) + len(g) > B:
                        continue
                    r = "train" if len(pick) < n_tr else "val" if len(pick) < n_tr + n_va else "calib"
                    for i in g:
                        role[i] = r
                    pick += g
                    if len(pick) == B:
                        break
                counts = {r: sum(role[i] == r for i in pick) for r in ("train", "val", "calib")}
                draw = res["draws"].setdefault(t, {}).setdefault(str(B), {})
                draw[str(seed)] = {"counts": counts, "positives": {r: sum(y[i] == 1 for i in pick if role[i] == r)
                                                                   for r in ("train", "val", "calib")}}
                if len(pick) != B:
                    draw[str(seed)]["rejected"] = f"only {len(pick)} records fit in whole groups"
                    continue
                ok = all(len({y[i] for i in pick if role[i] == r}) == 2 for r in ("train", "val", "calib"))
                if not ok:
                    draw[str(seed)]["rejected"] = "a role lacks one class"
                    continue
                sp = [("test" if s == "test" else role.get(i, "")) for i, s in zip(b.ids, base)]
                take_warnings(), take_platt()
                rows, _, choices, _ = evaluate_split(b, sp, [t], feats, embed=embed, other_fpr=False,
                                                     select_n_boot=200)
                draw[str(seed)].update({"choice": {k: choices[t][k] for k in ("layer", "pooling", "val_auroc")},
                                        "platt_status": take_platt(), "warnings": take_warnings()})
                cell = res["curve"].setdefault(t, {}).setdefault(str(B), {})
                cell[str(seed)] = {m: {k: r[t][k] for k in ("auroc", "ece", "f1", "brier", "log_loss")}
                                   for m, r in rows.items() if t in r}
            if str(B) in res["curve"].get(t, {}):
                c = res["curve"][t][str(B)]
                print(f"budget {tag} {t:16s} B={B:4d}: " + "  ".join(
                    f"{m} {np.mean([v[m]['auroc'] for v in c.values() if m in v]):.3f}" for m in next(iter(c.values()))),
                    flush=True)
        save_json(res, out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["folds", "budget"])
    ap.add_argument("bundle")
    ap.add_argument("--embed", default=None)
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default=None)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--fresh", action="store_true", help="ignore an existing result file instead of resuming it")
    ap.add_argument("--budget-folds", type=int, nargs="*", default=[0], help="budget: test fold(s) to draw against")
    a = ap.parse_args()
    if a.out:
        OUT = a.out
    if a.cmd == "folds":
        cmd_folds(a.bundle, a.embed, a.folds, fresh=a.fresh)
    else:
        for f in a.budget_folds:
            cmd_budget(a.bundle, a.embed, tasks=a.tasks, fresh=a.fresh, fold=f)
