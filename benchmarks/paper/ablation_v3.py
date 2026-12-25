"""Round-6 analyses on cached features (CPU): what the selection, calibration and depth results depend on.

    python benchmarks/paper/ablation_v3.py factorial BUNDLE [--out DIR]   # five folds
    python benchmarks/paper/ablation_v3.py depthcap  BUNDLE [--out DIR]   # five folds, text
    python benchmarks/paper/ablation_v3.py depthrules BUNDLE [--out DIR]  # five folds, text
    python benchmarks/paper/ablation_v3.py addcost   BUNDLE --embed EMBED.npz [--out DIR]
    python benchmarks/paper/ablation_v3.py budget    BUNDLE [--out DIR]   # five folds, text
    python benchmarks/paper/ablation_v3.py budgetcalib BUNDLE [--out DIR]  # five folds, text
    python benchmarks/paper/ablation_v3.py zscalib BUNDLE [--out DIR]  # five folds, text with zero-shot scores
    python benchmarks/paper/ablation_v3.py budgetcontrols BUNDLE [--out DIR]  # five folds, text
    python benchmarks/paper/ablation_v3.py crossfit  BUNDLE [--out DIR]   # five folds, text
    python benchmarks/paper/ablation_v3.py ties      BUNDLE [--out DIR]   # five folds, after factorial

factorial : per fold, heads with fixed or selected layer crossed with fixed or selected pooling
            (full/last+mean is the paper's fixed probe, auto/auto its selected probe), the
            shallowest layer with the answer token, full depth with the answer token, and a
            plain argmax selector (highest val AUROC over every layer and pooling, no bootstrap
            and no shallow preference). For the fixed and selected probes, test calibration of
            the raw head probabilities, Platt, temperature scaling and isotonic regression,
            each fitted on calib. Also the selector's candidate rows per head.
depthcap  : one depth cap for the whole bank: fixed last+mean heads at each extracted layer;
            the cap is chosen on val (the shallowest cap whose mean val AUROC is within 0.005 of
            full depth) and its test AUROC and measured forward-pass cost are reported.
depthrules: the depthcap heads, stored per head (val and test AUROC at each layer), and the layer the
            bootstrap selector takes for each head with last+mean pooling. From these the summary compares
            one shared layer with a per-head choice that uses the same pooling, tolerance and point estimate.
addcost   : wall time and peak memory to fit 1 and 10 new heads on cached features (fold 0):
            fixed probe, selected probe, bge-large + head, tuned TF-IDF; plus feature-cache sizes.
budget    : the four fixed/selected layer x pooling arms on the label-budget draws of ``cpu_v2.py budget``.
budgetcalib: the Fixed probe on the same label-budget draws with its raw probabilities, Platt scaling,
            temperature scaling and isotonic regression, each fitted on the draw's calib share, and the calib
            base rate as a constant prediction: is the poor calibration at small budgets due to Platt scaling?
            Read-outs fixed before the run: test ECE and log-loss at 48 labels; Brier, 96 and 192 labels as support.
zscalib   : calibrated zero-shot prompting on the label-budget draws, with Platt scaling fitted on the draw's calib
            share (as in the budget curves) and on all its records, which zero-shot prompting does not need for
            anything else. Added after an outside review and after seeing the two new datasets' budget results.
budgetcontrols: two controls on the label-budget draws, added after two outside reviews and after all other
            small-budget results; the questions were written down before the run.
            (1) Does searching hurt at 48 labels, or only a rule that prefers shallow layers? Two selectors take the
            highest val AUROC (to 1e-4) over every layer and pooling and differ only on ties: ``deep`` prefers the
            deepest layer and then last+mean (so the Fixed probe wins every tie it is part of), ``shallow`` the
            shallowest layer and then last. Read-out: mean test AUROC against the Fixed and Chosen probes at 48 labels.
            (2) What does the Fixed probe gain when it, like ``zscalib``, uses the whole budget? ``crossfit`` keeps the
            C chosen on val, gets out-of-fold logits for all records of the draw (up to five stratified, grouped
            folds), fits Platt scaling on them and refits the head on all records. Read-out: test AUROC, ECE,
            Brier and log-loss at 48 labels against zero-shot prompting calibrated on all records.
crossfit  : the cross-fitted Fixed probe of ``budgetcontrols`` again (``pooled``) and with each fold's scores centred
            on the mean score of its own fitting records before Platt scaling (``centred``). Added after the
            ``budgetcontrols`` result: at 48 labels the pooled out-of-fold scores of strongly regularised heads mix
            fold-specific intercepts, which lowers their own out-of-fold AUROC and flattens the Platt map.
ties      : two selectors that differ only in the depth they prefer on ties: the highest val AUROC
            (to 1e-4, from the stored factorial trace), then the shallowest or the deepest layer, then
            the pooling in the order last, mean, last+mean.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from common import scores_report  # noqa: E402
from common_paper import LC_SEEDS, Bundle, budget_draw, file_sha256, save_json, split_digests  # noqa: E402
from cpu_v2 import ids_of, library_info, tag_of, tfidf_fit  # noqa: E402

import probehead as ph  # noqa: E402
from probehead.bank import _slice  # noqa: E402
from probehead.calibrate import Platt  # noqa: E402
from probehead.metrics import auroc  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "paper")
FOLDS = (0, 1, 2, 3, 4)


def arms(L, Lmin):
    return {"full_lastmean": (L, "last+mean"), "full_auto": (L, "auto"), "auto_lastmean": ("auto", "last+mean"),
            "auto_auto": ("auto", "auto"), "min_last": (Lmin, "last"), "full_last": (L, "last")}


def _sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def temperature(zc, yc):
    """p = sigmoid(z / T), T fitted by log-loss on calib (no shift)."""
    from scipy.optimize import minimize_scalar

    def nll(logt):
        p = np.clip(_sig(zc / np.exp(logt)), 1e-12, 1 - 1e-12)
        return -np.mean(yc * np.log(p) + (1 - yc) * np.log(1 - p))
    t = float(np.exp(minimize_scalar(nll, bounds=(-6, 6), method="bounded").x))
    return lambda z: _sig(z / t)


def isotonic(zc, yc):
    from sklearn.isotonic import IsotonicRegression
    m = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(zc, yc)
    return lambda z: m.predict(z)


def calib_maps(fh, feats, data, task, sp, ids):
    """Test metrics of the raw head probabilities and of three maps fitted on calib."""
    ca, te = ids_of(sp, ids, data.labels(task, ids), "calib"), ids_of(sp, ids, data.labels(task, ids), "test")
    zc = np.asarray(fh.head.logit(_slice(feats, fh.layer, fh.pooling, ca)), float)
    zt = np.asarray(fh.head.logit(_slice(feats, fh.layer, fh.pooling, te)), float)
    yc, yt = data.labels(task, ca), data.labels(task, te)
    maps = {"none": _sig, "platt": Platt.fit(zc, yc), "temperature": temperature(zc, yc), "isotonic": isotonic(zc, yc)}
    out = {}
    for name, f in maps.items():
        r = scores_report(yt, np.clip(f(zt), 0, 1))
        out[name] = {k: r[k] for k in ("auroc", "ece", "brier", "log_loss")}
    return out


def argmax_choice(trace):
    """Highest val AUROC over every (layer, pooling) row; ties go to the deeper layer."""
    best = max(((r["auroc"], r["layer"], p) for p, rows in trace.items() for r in rows))
    return best[1], best[2]


def cmd_factorial(path, folds=FOLDS):
    b, tag = Bundle(path), tag_of(path)
    feats = b.features()
    L, Lmin = max(feats.available_layers), min(feats.available_layers)
    out_path = os.path.join(OUT, f"ablation_{tag}.json")
    res = {"bundle": tag, "model": b.meta["model"], "library": library_info(), "arms": arms(L, Lmin), "folds": {}}
    for f in folds:
        t0 = time.time()
        sp = b.fold(f)
        data = b.dataset(splits=sp)
        bank = ph.HeadBank(feats, data)
        for arm, (layer, pooling) in arms(L, Lmin).items():
            for t in b.tasks:
                bank.add(f"{arm}/{t}", task=t, layer=layer, pooling=pooling)
        bank.fit(select_n_boot=300)
        trace, argmax = {}, {}
        for t in b.tasks:
            tr = bank.heads[f"auto_auto/{t}"].info["selection"]["layer_rows"]
            trace[t] = {p: [{k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]
                        for p, rows in tr.items()}
            argmax[t] = argmax_choice(tr)
        bank2 = ph.HeadBank(feats, data)
        for t in b.tasks:
            bank2.add(f"argmax/{t}", task=t, layer=argmax[t][0], pooling=argmax[t][1])
        bank2.fit()
        test_all = [i for i, s in zip(b.ids, sp) if s == "test"]
        pos = {i: n for n, i in enumerate(test_all)}
        P = {**bank.predict(feats.subset(test_all, bank.layers)), **bank2.predict(feats.subset(test_all, bank2.layers))}
        heads = {**bank.heads, **bank2.heads}
        rows, choices = {}, {}
        for name, fh in heads.items():
            arm, t = name.split("/", 1)
            te = ids_of(sp, b.ids, b.y[t], "test")
            rows.setdefault(arm, {})[t] = scores_report(data.labels(t, te), P[name]["p"][[pos[i] for i in te]],
                                                        fh.threshold)
            choices.setdefault(arm, {})[t] = {"layer": fh.layer, "pooling": fh.pooling}
        top1 = {}
        if b.label is not None:
            cls = [t for t in b.tasks if t.startswith("is_")]
            y1 = np.array([int(b.label[b.ids.index(i)]) for i in test_all])
            for arm in rows:
                top1[arm] = float((np.stack([P[f"{arm}/{t}"]["p"] for t in cls], 1).argmax(1) == y1).mean())
        cal = {arm: {t: calib_maps(heads[f"{arm}/{t}"], feats, data, t, sp, b.ids) for t in b.tasks}
               for arm in ("full_lastmean", "auto_auto")}
        res["folds"][str(f)] = {"heads": rows, "choices": choices, "trace": trace, "top1": top1, "calibration": cal,
                                "split_digests": split_digests(b.ids, sp), "seconds": round(time.time() - t0, 1)}
        print(f"factorial {tag} f{f}: " + "  ".join(
            f"{a} {np.mean([r['auroc'] for r in h.values()]):.4f}/{np.mean([r['f1'] for r in h.values()]):.3f}"
            for a, h in rows.items()) + f" ({time.time() - t0:.0f}s)", flush=True)
        save_json(res, out_path)


def cmd_budget(path, folds=FOLDS, budgets=(48, 96, 192), seeds=LC_SEEDS):
    b, tag = Bundle(path), tag_of(path)
    feats = b.features()
    L = max(feats.available_layers)
    use = {a: x for a, x in arms(L, L).items() if a in ("full_lastmean", "full_auto", "auto_lastmean", "auto_auto")}
    out_path = os.path.join(OUT, f"budgetablation_{tag}.json")
    res = {"bundle": tag, "library": library_info(), "arms": use, "budgets": list(budgets), "seeds": list(seeds),
           "select_n_boot": 200, "folds": {}}
    for f in folds:
        t0, base, curve = time.time(), b.fold(f), {}
        for t in b.tasks:
            for B in budgets:
                for seed in seeds:
                    role, rec = budget_draw(b.ids, b.group, base, b.y[t], B, seed)
                    if "rejected" in rec:
                        continue
                    sp = [("test" if s == "test" else role.get(i, "")) for i, s in zip(b.ids, base)]
                    data = b.dataset(splits=sp)
                    bank = ph.HeadBank(feats, data)
                    for arm, (layer, pooling) in use.items():
                        bank.add(arm, task=t, layer=layer, pooling=pooling)
                    bank.fit(select_n_boot=200)
                    te = ids_of(sp, b.ids, b.y[t], "test")
                    P = bank.predict(feats.subset(te, bank.layers))
                    row = {}
                    for arm, fh in bank.heads.items():
                        r = scores_report(data.labels(t, te), P[arm]["p"], fh.threshold)
                        row[arm] = {**{k: r[k] for k in ("auroc", "f1", "ece")}, "layer": fh.layer, "pooling": fh.pooling}
                    curve.setdefault(t, {}).setdefault(str(B), {})[str(seed)] = row
        res["folds"][str(f)] = curve
        print(f"budget ablation {tag} f{f} ({time.time() - t0:.0f}s)", flush=True)
        save_json(res, out_path)


def cmd_budgetcalib(path, folds=FOLDS, budgets=(48, 96, 192), seeds=LC_SEEDS):
    b, tag = Bundle(path), tag_of(path)
    feats = b.features(layers=[max(b.layers)])
    L = max(feats.available_layers)
    out_path = os.path.join(OUT, f"budgetcalib_{tag}.json")
    res = {"bundle": tag, "library": library_info(), "probe": {"layer": L, "pooling": "last+mean"},
           "budgets": list(budgets), "seeds": list(seeds), "folds": {}}
    for f in folds:
        t0, base, curve = time.time(), b.fold(f), {}
        for t in b.tasks:
            for B in budgets:
                for seed in seeds:
                    role, rec = budget_draw(b.ids, b.group, base, b.y[t], B, seed)
                    if "rejected" in rec:
                        continue
                    sp = [("test" if s == "test" else role.get(i, "")) for i, s in zip(b.ids, base)]
                    data = b.dataset(splits=sp)
                    bank = ph.HeadBank(feats, data)
                    bank.add("h", task=t, layer=L, pooling="last+mean")
                    bank.fit()
                    row = calib_maps(bank.heads["h"], feats, data, t, sp, b.ids)
                    yc = data.labels(t, ids_of(sp, b.ids, b.y[t], "calib"))
                    yt = data.labels(t, ids_of(sp, b.ids, b.y[t], "test"))
                    r = scores_report(yt, np.full(len(yt), float(np.mean(yc))))
                    row["base_rate"] = {k: r[k] for k in ("auroc", "ece", "brier", "log_loss")}
                    curve.setdefault(t, {}).setdefault(str(B), {})[str(seed)] = row
        res["folds"][str(f)] = curve
        print(f"budget calibration {tag} f{f} ({time.time() - t0:.0f}s)", flush=True)
        save_json(res, out_path)


def cmd_zscalib(path, folds=FOLDS, budgets=(48, 96, 192), seeds=LC_SEEDS):
    b, tag = Bundle(path), tag_of(path)
    out_path = os.path.join(OUT, f"zscalib_{tag}.json")
    res = {"bundle": tag, "library": library_info(), "budgets": list(budgets), "seeds": list(seeds), "folds": {}}
    at = {i: n for n, i in enumerate(b.ids)}
    for f in folds:
        base, curve = b.fold(f), {}
        test = np.array([s == "test" for s in base])
        for t in [t for t in b.tasks if t in b.zs]:
            z, y = np.asarray(b.zs[t], float), np.asarray(b.y[t])
            te = test & (y >= 0)
            for B in budgets:
                for seed in seeds:
                    role, rec = budget_draw(b.ids, b.group, base, b.y[t], B, seed)
                    row = {"probe_usable": "rejected" not in rec}
                    for arm, use in (("calib", ("calib",)), ("all", ("train", "val", "calib"))):
                        i = [at[k] for k, r in role.items() if r in use]
                        row[f"{arm}_usable"] = len(role) == B and len(set(y[i])) == 2
                        if row[f"{arm}_usable"]:
                            r = scores_report(y[te], Platt.fit(z[i], y[i])(z[te]))
                            row[arm] = {"n": len(i), **{k: r[k] for k in ("auroc", "ece", "brier", "log_loss")}}
                    curve.setdefault(t, {}).setdefault(str(B), {})[str(seed)] = row
        res["folds"][str(f)] = curve
        print(f"zero-shot calibration {tag} f{f}", flush=True)
        save_json(res, out_path)


def crossfit(X, y, groups, C, seed, centre=False):
    """Fixed probe on a whole draw: (head fitted on all records, Platt map fitted on their out-of-fold logits).

    ``centre``: subtract from each fold's logits the mean logit of the records that fold's head was fitted on. The map
    then expects the final head's logits minus their mean over the draw, returned as a third value.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    k = min(5, int(np.bincount(y, minlength=2).min()))
    z = np.full(len(y), np.nan)
    for tr, ho in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X, y, groups):
        if len(set(y[tr])) < 2:
            return None
        h = ph.LogisticHead(Cs=(C,)).fit(X[tr], y[tr])
        z[ho] = h.logit(X[ho]) - (h.logit(X[tr]).mean() if centre else 0)
    if not np.isfinite(z).all():
        raise ValueError("cross-fitting left a record without an out-of-fold score")
    head = ph.LogisticHead(Cs=(C,)).fit(X, y)
    return head, Platt.fit(z, y), float(head.logit(X).mean()) if centre else 0.0, float(auroc(y, z))


def cmd_budgetcontrols(path, folds=FOLDS, budgets=(48, 192), seeds=LC_SEEDS):
    b, tag = Bundle(path), tag_of(path)
    feats = b.features()
    layers, qs = sorted(feats.available_layers), ("auroc", "f1", "ece", "brier", "log_loss")
    order = {"deep": lambda k, p: (k, ("last", "mean", "last+mean").index(p)),
             "shallow": lambda k, p: (-k, ("last+mean", "mean", "last").index(p))}
    group = dict(zip(b.ids, b.group))
    out_path = os.path.join(OUT, f"budgetcontrols_{tag}.json")
    res = {"bundle": tag, "library": library_info(), "budgets": list(budgets), "seeds": list(seeds), "folds": {}}
    for f in folds:
        t0, base, curve = time.time(), b.fold(f), {}
        for t in b.tasks:
            for B in budgets:
                for seed in seeds:
                    role, rec = budget_draw(b.ids, b.group, base, b.y[t], B, seed)
                    if "rejected" in rec:
                        continue
                    sp = [("test" if s == "test" else role.get(i, "")) for i, s in zip(b.ids, base)]
                    data = b.dataset(splits=sp)
                    va, te = (ids_of(sp, b.ids, b.y[t], s) for s in ("val", "test"))
                    yv, yt = data.labels(t, va), data.labels(t, te)
                    bank = ph.HeadBank(feats, data)
                    for k in layers:
                        for p in ("last", "mean", "last+mean"):
                            bank.add(f"{k}/{p}", task=t, layer=k, pooling=p)
                    bank.fit()
                    val = {(h.layer, h.pooling): round(float(auroc(yv, h.head.logit(_slice(feats, h.layer, h.pooling, va)))), 4)
                           for h in bank.heads.values()}
                    top, fixed = max(val.values()), (layers[-1], "last+mean")
                    tied = [c for c, v in val.items() if v == top]
                    pick = {"fixed": fixed, **{a: max(tied, key=lambda c, o=o: o(*c)) for a, o in order.items()}}
                    row = {"n_tied": len(tied), "fixed_ties_best": fixed in tied}
                    for a, (k, p) in pick.items():
                        h = bank.heads[f"{k}/{p}"]
                        r = scores_report(yt, h.platt(h.head.logit(_slice(feats, k, p, te))), h.threshold)
                        row[a] = {**{q: r[q] for q in qs}, "layer": k, "pooling": p}
                    use = [i for i in b.ids if i in role]
                    cf = crossfit(np.asarray(_slice(feats, *fixed, use), float), np.asarray(data.labels(t, use)),
                                  [group[i] for i in use], bank.heads[f"{fixed[0]}/{fixed[1]}"].head.C, seed)
                    if cf:
                        r = scores_report(yt, cf[1](cf[0].logit(_slice(feats, *fixed, te))))
                        row["crossfit"] = {"n": len(use), **{q: r[q] for q in qs if q != "f1"}}
                    curve.setdefault(t, {}).setdefault(str(B), {})[str(seed)] = row
        res["folds"][str(f)] = curve
        print(f"budget controls {tag} f{f} ({time.time() - t0:.0f}s)", flush=True)
        save_json(res, out_path)


def cmd_crossfit(path, folds=FOLDS, budgets=(48, 192), seeds=LC_SEEDS):
    b, tag = Bundle(path), tag_of(path)
    feats = b.features(layers=[max(b.layers)])
    L, group = max(feats.available_layers), dict(zip(b.ids, b.group))
    out_path = os.path.join(OUT, f"crossfit_{tag}.json")
    res = {"bundle": tag, "library": library_info(), "budgets": list(budgets), "seeds": list(seeds), "folds": {}}
    for f in folds:
        t0, base, curve = time.time(), b.fold(f), {}
        for t in b.tasks:
            for B in budgets:
                for seed in seeds:
                    role, rec = budget_draw(b.ids, b.group, base, b.y[t], B, seed)
                    if "rejected" in rec:
                        continue
                    sp = [("test" if s == "test" else role.get(i, "")) for i, s in zip(b.ids, base)]
                    data = b.dataset(splits=sp)
                    bank = ph.HeadBank(feats, data)
                    bank.add("h", task=t, layer=L, pooling="last+mean")
                    bank.fit()
                    C, use, te = bank.heads["h"].head.C, [i for i in b.ids if i in role], ids_of(sp, b.ids, b.y[t], "test")
                    X, Xt = (np.asarray(_slice(feats, L, "last+mean", i), float) for i in (use, te))
                    row = {"C": C}
                    for arm in ("pooled", "centred"):
                        cf = crossfit(X, np.asarray(data.labels(t, use)), [group[i] for i in use], C, seed, arm == "centred")
                        if cf:
                            r = scores_report(data.labels(t, te), cf[1](cf[0].logit(Xt) - cf[2]))
                            row[arm] = {**{q: r[q] for q in ("auroc", "ece", "brier", "log_loss")}, "oof_auroc": round(cf[3], 4)}
                    curve.setdefault(t, {}).setdefault(str(B), {})[str(seed)] = row
        res["folds"][str(f)] = curve
        print(f"cross-fit {tag} f{f} ({time.time() - t0:.0f}s)", flush=True)
        save_json(res, out_path)


POOL_ORDER = ("last", "mean", "last+mean")


def tie_choice(trace, deepest: bool):
    """Highest val AUROC (stored to 1e-4), then the deepest or shallowest layer, then the pooling order."""
    best = max((r["auroc"], r["layer"] if deepest else -r["layer"], -POOL_ORDER.index(p))
               for p, rows in trace.items() for r in rows)
    return abs(best[1]), POOL_ORDER[-best[2]]


def cmd_ties(path, folds=FOLDS):
    b, tag = Bundle(path), tag_of(path)
    feats = b.features()
    here = os.path.join(OUT, f"ablation_{tag}.json")        # this run's factorial if there is one, else the stored one
    here = here if os.path.exists(here) else os.path.join(HERE, "..", "results", "paper", f"ablation_{tag}.json")
    stored = json.load(open(here))
    out_path = os.path.join(OUT, f"ties_{tag}.json")
    res = {"bundle": tag, "library": library_info(), "factorial_sha256": file_sha256(here), "folds": {}}
    for f in folds:
        sp, old = b.fold(f), stored["folds"][str(f)]
        if split_digests(b.ids, sp) != old["split_digests"]:
            raise SystemExit(f"fold {f}: the splits differ from the stored factorial run")
        data = b.dataset(splits=sp)
        bank = ph.HeadBank(feats, data)
        for arm, deepest in (("ties_shallowest", False), ("ties_deepest", True)):
            for t in b.tasks:
                layer, pooling = tie_choice(old["trace"][t], deepest)
                bank.add(f"{arm}/{t}", task=t, layer=layer, pooling=pooling)
        bank.fit()
        test_all = [i for i, s in zip(b.ids, sp) if s == "test"]
        pos = {i: n for n, i in enumerate(test_all)}
        P = bank.predict(feats.subset(test_all, bank.layers))
        rows, choices = {}, {}
        for name, fh in bank.heads.items():
            arm, t = name.split("/", 1)
            te = ids_of(sp, b.ids, b.y[t], "test")
            r = scores_report(data.labels(t, te), P[name]["p"][[pos[i] for i in te]], fh.threshold)
            rows.setdefault(arm, {})[t] = {k: r[k] for k in ("auroc", "f1", "ece")}
            choices.setdefault(arm, {})[t] = {"layer": fh.layer, "pooling": fh.pooling}
        res["folds"][str(f)] = {"heads": rows, "choices": choices}
        print(f"ties {tag} f{f}: " + "  ".join(f"{a} {np.mean([r['f1'] for r in h.values()]):.4f}" for a, h in rows.items()),
              flush=True)
        save_json(res, out_path)


def cmd_depthcap(path, folds=FOLDS):
    b, tag = Bundle(path), tag_of(path)
    feats = b.features()
    layers = sorted(feats.available_layers)
    out_path = os.path.join(OUT, f"depthcap_{tag}.json")
    res = {"bundle": tag, "library": library_info(), "layers": layers, "rule": "shallowest cap with mean val "
           "AUROC >= full depth's - 0.005", "folds": {}}
    for f in folds:
        sp = b.fold(f)
        data = b.dataset(splits=sp)
        bank = ph.HeadBank(feats, data)
        for k in layers:
            for t in b.tasks:
                bank.add(f"{k}/{t}", task=t, layer=k, pooling="last+mean")
        bank.fit()
        test_all = [i for i, s in zip(b.ids, sp) if s == "test"]
        pos = {i: n for n, i in enumerate(test_all)}
        P = bank.predict(feats.subset(test_all, bank.layers))
        per = {}
        for k in layers:
            val, test = [], []
            for t in b.tasks:
                fh = bank.heads[f"{k}/{t}"]
                va, te = ids_of(sp, b.ids, b.y[t], "val"), ids_of(sp, b.ids, b.y[t], "test")
                val.append(auroc(data.labels(t, va), fh.head.logit(_slice(feats, k, "last+mean", va))))
                test.append(auroc(data.labels(t, te), P[f"{k}/{t}"]["p"][[pos[i] for i in te]]))
            per[str(k)] = {"val_auroc": round(float(np.mean(val)), 6), "test_auroc": round(float(np.mean(test)), 6)}
        full = per[str(layers[-1])]["val_auroc"]
        cap = min(k for k in layers if per[str(k)]["val_auroc"] >= full - 0.005)
        res["folds"][str(f)] = {"by_cap": per, "chosen_cap": cap}
        print(f"depthcap {tag} f{f}: chosen {cap}; " + "  ".join(f"{k}:{v['test_auroc']:.4f}" for k, v in per.items()),
              flush=True)
        save_json(res, out_path)


def cmd_depthrules(path, folds=FOLDS):
    b, tag = Bundle(path), tag_of(path)
    feats = b.features()
    layers = sorted(feats.available_layers)
    out_path = os.path.join(OUT, f"depthrules_{tag}.json")
    res = {"bundle": tag, "library": library_info(), "layers": layers, "pooling": "last+mean", "tolerance": 0.005,
           "folds": {}}
    for f in folds:
        sp = b.fold(f)
        data = b.dataset(splits=sp)
        bank = ph.HeadBank(feats, data)
        for t in b.tasks:
            for k in layers:
                bank.add(f"{k}/{t}", task=t, layer=k, pooling="last+mean")
            bank.add(f"auto/{t}", task=t, layer="auto", pooling="last+mean")
        bank.fit(select_n_boot=300)
        test_all = [i for i, s in zip(b.ids, sp) if s == "test"]
        pos = {i: n for n, i in enumerate(test_all)}
        P = bank.predict(feats.subset(test_all, bank.layers))
        heads = {}
        for t in b.tasks:
            va, te = ids_of(sp, b.ids, b.y[t], "val"), ids_of(sp, b.ids, b.y[t], "test")
            row = {"val_auroc": {}, "test_auroc": {}, "layer_only": bank.heads[f"auto/{t}"].layer,
                   "test_positives": int(np.sum(data.labels(t, te)))}
            for k in layers:
                z = bank.heads[f"{k}/{t}"].head.logit(_slice(feats, k, "last+mean", va))
                row["val_auroc"][str(k)] = round(float(auroc(data.labels(t, va), z)), 6)
                row["test_auroc"][str(k)] = round(float(auroc(data.labels(t, te), P[f"{k}/{t}"]["p"][[pos[i] for i in te]])), 6)
            heads[t] = row
        res["folds"][str(f)] = {"heads": heads}
        print(f"depthrules {tag} f{f}: layer-only depths {sorted(h['layer_only'] for h in heads.values())}", flush=True)
        save_json(res, out_path)


def _peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def cmd_addcost(path, embed_path):
    b, tag = Bundle(path), tag_of(path)
    feats = b.features()
    L = max(feats.available_layers)
    sp = b.fold(0)
    data = b.dataset(splits=sp)
    z = np.load(embed_path)
    posz = {i: n for n, i in enumerate(z["ids"].tolist())}
    E = np.asarray(z["X"][[posz[i] for i in b.ids]], np.float32)
    view = ph.FeatureView(E, b.ids, 1, "bge")
    txt = dict(zip(b.ids, b.text))
    res = {"bundle": tag, "library": library_info(), "cpu_count": os.cpu_count(),
           "cache_bytes": {"probe_all_layers_fp16": int(sum(v.nbytes for v in b.layers.values())),
                           "probe_one_layer_fp16": int(b.layers[L].nbytes), "bge_fp32": int(E.nbytes)},
           "records": len(b.ids), "fit": {}}
    for n in (1, 10):
        tasks = (b.tasks * 2)[:n]
        for name in ("probe_full", "probe_auto", "bge", "tfidf_tuned"):
            t0 = time.process_time()
            w0 = time.time()
            if name == "bge":
                bank = ph.HeadBank(view, data)
                for i, t in enumerate(tasks):
                    bank.add(f"h{i}", task=t)
                bank.fit()
            elif name == "tfidf_tuned":
                for t in tasks:
                    s_ = {s: ids_of(sp, b.ids, b.y[t], s) for s in ("train", "val", "calib")}
                    f = tfidf_fit([txt[i] for i in s_["train"]], data.labels(t, s_["train"]),
                                  [txt[i] for i in s_["val"]], data.labels(t, s_["val"]), True)
                    Platt.fit(f([txt[i] for i in s_["calib"]]), data.labels(t, s_["calib"]))
            else:
                bank = ph.HeadBank(feats, data)
                for i, t in enumerate(tasks):
                    if name == "probe_full":
                        bank.add(f"h{i}", task=t, layer=L, pooling="last+mean")
                    else:
                        bank.add(f"h{i}", task=t, layer="auto", pooling="auto")
                bank.fit(select_n_boot=300)
            res["fit"].setdefault(name, {})[str(n)] = {"wall_s": round(time.time() - w0, 2),
                                                       "cpu_s": round(time.process_time() - t0, 2),
                                                       "peak_rss_mb_so_far": round(_peak_mb(), 1)}
            print(f"addcost {name} {n} heads: {res['fit'][name][str(n)]}", flush=True)
    save_json(res, os.path.join(OUT, f"addcost_{tag}.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["factorial", "depthcap", "depthrules", "addcost", "budget", "budgetcalib", "zscalib",
                                    "budgetcontrols", "crossfit", "ties"])
    ap.add_argument("bundle")
    ap.add_argument("--embed", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--folds", type=int, nargs="*", default=list(FOLDS))
    a = ap.parse_args()
    if a.out:
        OUT = a.out
    if a.cmd == "factorial":
        cmd_factorial(a.bundle, a.folds)
    elif a.cmd == "depthcap":
        cmd_depthcap(a.bundle, a.folds)
    elif a.cmd == "depthrules":
        cmd_depthrules(a.bundle, a.folds)
    elif a.cmd == "budget":
        cmd_budget(a.bundle, a.folds)
    elif a.cmd == "budgetcalib":
        cmd_budgetcalib(a.bundle, a.folds)
    elif a.cmd == "zscalib":
        cmd_zscalib(a.bundle, a.folds)
    elif a.cmd == "budgetcontrols":
        cmd_budgetcontrols(a.bundle, a.folds)
    elif a.cmd == "crossfit":
        cmd_crossfit(a.bundle, a.folds)
    elif a.cmd == "ties":
        cmd_ties(a.bundle, a.folds)
    else:
        cmd_addcost(a.bundle, a.embed)
