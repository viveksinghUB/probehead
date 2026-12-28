"""Round-6 analyses on cached features (CPU): what the selection, calibration and depth results depend on.

    python benchmarks/paper/ablation_v3.py factorial BUNDLE [--out DIR]   # five folds
    python benchmarks/paper/ablation_v3.py depthcap  BUNDLE [--out DIR]   # five folds, text
    python benchmarks/paper/ablation_v3.py depthrules BUNDLE [--out DIR]  # five folds, text
    python benchmarks/paper/ablation_v3.py depthnoise BUNDLE [--out DIR]  # five folds in one run, text
    python benchmarks/paper/ablation_v3.py depthquality BUNDLE [--out DIR]  # five folds, text
    python benchmarks/paper/ablation_v3.py addcost   BUNDLE --embed EMBED.npz [--out DIR]
    python benchmarks/paper/ablation_v3.py budget    BUNDLE [--out DIR]   # five folds, text
    python benchmarks/paper/ablation_v3.py budgetcalib BUNDLE [--out DIR]  # five folds, text
    python benchmarks/paper/ablation_v3.py zscalib BUNDLE [--out DIR]  # five folds, text with zero-shot scores
    python benchmarks/paper/ablation_v3.py budgetcontrols BUNDLE [--out DIR]  # five folds, text
    python benchmarks/paper/ablation_v3.py crossfit  BUNDLE [--out DIR]   # five folds, text
    python benchmarks/paper/ablation_v3.py budget48  BUNDLE --embed EMBED.npz [--out DIR]   # five folds, text
    python benchmarks/paper/ablation_v3.py fixedlayer BUNDLE [--out DIR]  # five folds, text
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
depthnoise: how much of the depth rules' behaviour is evaluation noise? Added after a further outside review; written
            here before the run. The ``depthrules`` heads stay as fitted. Val and test records are resampled in whole
            near-duplicate groups (1,000 times, the same resample for every head and layer), and each head's AUROC
            difference to full depth is centred on its observed value, so that no layer truly differs from full depth.
            Read-outs: (1) how often each one-layer rule (tolerance 0.005 on every head, or on the mean) would then let
            the bank stop below full depth; (2) how many labels would lose more than 0.005 and 0.01 test AUROC,
            averaged over folds, at the layers the mean rule chose. Rules: the losses under the mean rule are called
            larger than noise only if the observed number of labels is above the 95th percentile of (2); the paper
            says that noise alone can keep a bank at full depth if (1) is below one half for the every-head rule.
            The heads are not refitted, so training variability is not covered.
            Bank-level risk, added after a further review: a user deploys one whole bank, so the summary counts the
            banks (one per dataset and fold, 15 in all) in which at least one label loses more than 0.01 test AUROC
            against full depth (0.005 and 0.02 as support), for both one-layer rules and each fixed layer. The observed
            counts were known when this was written; the noise level was not. ``null_bank_loses`` is the share of the
            centred test resamples in which a bank stopped at a layer has such a label. Rule: a count is called larger
            than noise only if it is above the 95th percentile of the null count (the banks' chances convolved).
depthquality: does stopping early keep probability quality and F1, or only the ranking? Added after a further review;
            written here before the run. The ``depthcap`` heads at every layer, each with its own Platt map and F1
            threshold fitted on calib at that layer: test AUROC, F1, Brier score, log-loss and ECE per head, and the
            last three also for the head's raw probabilities. Read-outs: Brier score and F1 at the layers of the two
            one-layer rules and at layers 25 and 29 on every fold, against full depth, with the corrected interval over
            folds. Rules: a difference is called a loss (or gain) only if its interval excludes zero; otherwise the
            paper says that none was found, not that quality is preserved. Log-loss and ECE are support.
granite   : not a command. ``budget`` and ``fixedlayer`` (``--budgets 48``), ``budget48`` and ``depthrules`` on the main
            benchmark with Granite 3.3 2B and 8B: do the 48-label and shared-depth findings hold on another model
            family? Added after a further review; written here before the runs, when only the five-fold full-supervision
            results of these models were known. Same folds, draws and nine labels as for Qwen3-4B. Rules, per model:
            (1) a lead of the Fixed probe at 48 labels over the Chosen probe, or over bge-large, holds if it averages at
            least 0.01 AUROC and is positive in all five folds (the rule of the new-data test); (2) the tie finding holds
            if, with the pooling order held equal, sending ties to the deepest layer recovers more than half of the AUROC
            that sending them to the shallowest loses against the Fixed probe, under both pooling orders; (3) the depth
            finding holds if the limit on the mean stops the bank at a shallower layer, averaged over folds, than the
            limit on every head. (3) is close to built in, so the size of the gap is reported, as a share of layers and
            not of time, with the labels that lose more than 0.01 test AUROC. Everything else is descriptive. A finding
            that fails on either model is reported as not holding there.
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
budget48  : four follow-ups at 48 labels, added after a further round of outside reviews; read-outs and rules were
            written here before the run. Averages: draws, labels, folds.
            (1) ``ties``: the control above changed the pooling preference along with the depth preference. Here the
            depth preference on ties (shallowest, middle, deepest) is crossed with two pooling orders (``last``
            first, as in our rule, or ``last+mean`` first), and ``random`` is the mean over all tied candidates.
            Rule: "most of the loss comes from preferring shallow layers" stands only if, with the pooling order held
            equal, going deep recovers more than half of the shallow selector's loss against the Fixed probe under
            both orders, on the main benchmark and on the new datasets. Otherwise the claim is withdrawn.
            (2) ``bge_cf``: the embeddings get the centred cross-fitting the Fixed probe got. Rule: the probe's lead
            survives if its mean is ahead in at least four of five folds on both benchmarks.
            ``constant``: the base rate of all 48 records, to show how much ECE alone rewards a good base rate.
            (3) ``*_nested``: C chosen inside each training part of the cross-fitting and by cross-validation over the
            draw for the final head, so that no out-of-fold score comes from a head whose C saw that record.
            (4) ``strat_*``: on every attempted draw, a class-aware 60/20/20 split of the same records in whole groups
            (two folds of a stratified grouped five-fold split are val and calib). Reported: the share of attempted
            draws each procedure can use, scores on the draws that all can use, and scores on all attempted draws
            when an unusable draw falls back to the draw's base rate (AUROC 0.5).
fixedlayer: is full depth the right fixed layer when labels are few? Added after an outside review; written here before
            the run. On the label-budget draws at 48 and 192 labels, last+mean heads at every extracted layer, each
            trained, tuned and calibrated exactly like the Fixed probe (the head at the last layer). ``cv`` picks the
            layer instead: the highest AUROC of centred out-of-fold logits over the draw's train and val records (best
            C per layer, to 1e-4), ties to the deepest layer; its head is then the one fitted at that layer.
            Averages: draws, labels, folds. Rules: a fixed layer is called better than full depth at a budget only if
            its mean AUROC is higher on the main benchmark and on the new datasets, and in at least four of five folds
            on both; worse by the same rule; otherwise the paper says that it is not separated from full depth. The
            same rule compares ``cv`` with full depth. All layers are reported; a layer picked from these results is
            post hoc and is not recommended as if it had been fixed in advance.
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
from probehead.heads import DEFAULT_CS  # noqa: E402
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


def cv_logits(X, y, groups, C, seed):
    """Centred out-of-fold logits of one C (None when a training part lacks a class)."""
    from sklearn.model_selection import StratifiedGroupKFold
    k, z = min(5, int(np.bincount(y, minlength=2).min())), np.full(len(y), np.nan)
    if k < 2:
        return None
    for tr, ho in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X, y, groups):
        if len(set(y[tr])) < 2:
            return None
        c = C(X[tr], y[tr], groups[tr]) if callable(C) else C
        if c is None:
            return None
        h = ph.LogisticHead(Cs=(c,)).fit(X[tr], y[tr])
        z[ho] = h.logit(X[ho]) - h.logit(X[tr]).mean()
    return z


def cv_C(X, y, groups, seed):
    """C with the highest AUROC of the centred out-of-fold logits (ties: the smallest C); None when it cannot be run."""
    best = None
    for C in sorted(DEFAULT_CS):
        z = cv_logits(X, y, groups, C, seed)
        if z is None:
            return None
        a = round(float(auroc(y, z)), 4)
        if best is None or a > best[0]:
            best = (a, C)
    return best[1]


def whole_budget(X, y, groups, C, seed):
    """Centred cross-fitting on all records; ``C`` is a number, or "nested". Returns (scorer, C) or None."""
    pick = (lambda a, b, g: cv_C(a, b, g, seed)) if C == "nested" else C
    z = cv_logits(X, y, groups, pick, seed)
    final = pick(X, y, groups) if callable(pick) else pick
    if z is None or final is None:
        return None
    h, m = ph.LogisticHead(Cs=(final,)).fit(X, y), Platt.fit(z, y)
    mean = float(h.logit(X).mean())
    return (lambda Xt: m(h.logit(Xt) - mean)), final


def three_way(X, y, role):
    """Head on train with C chosen on val, Platt on calib. ``role`` is an array of role names."""
    tr, va, ca = (role == r for r in ("train", "val", "calib"))
    h = ph.LogisticHead().fit(X[tr], y[tr], X[va], y[va])
    m = Platt.fit(h.logit(X[ca]), y[ca])
    return (lambda Xt: m(h.logit(Xt))), h.C


def stratified_roles(y, groups, seed):
    """Class-aware 60/20/20 roles in whole groups, or None when a role would lack a class."""
    from sklearn.model_selection import StratifiedGroupKFold
    if np.bincount(y, minlength=2).min() < 3:
        return None
    role = np.full(len(y), "train", dtype=object)
    parts = StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros((len(y), 1)), y, groups)
    # the two parts with the most even classes hold val and calib: rare labels need not reach every part
    held = sorted((ho for _, ho in parts), key=lambda ho: -np.bincount(y[ho], minlength=2).min())[:2]
    for name, ho in zip(("val", "calib"), held):
        role[ho] = name
    return role if all(len(set(y[role == r])) == 2 for r in ("train", "val", "calib")) else None


def cmd_budget48(path, embed_path, folds=FOLDS, B=48, seeds=LC_SEEDS):
    b, tag, qs = Bundle(path), tag_of(path), ("auroc", "ece", "brier", "log_loss")
    feats = b.features()
    layers, pools, group = sorted(feats.available_layers), ("last", "mean", "last+mean"), np.asarray(b.group)
    L, at = layers[-1], {i: n for n, i in enumerate(b.ids)}
    with np.load(embed_path, allow_pickle=False) as z:
        pos = {i: n for n, i in enumerate(z["ids"].tolist())}
        rep = {"bge": np.asarray(z["X"][[pos[i] for i in b.ids]], float)}
    rep["fixed"] = np.asarray(_slice(feats, L, "last+mean", b.ids), float)
    depth = {"shallow": lambda k: k, "middle": lambda k: abs(k - layers[len(layers) // 2]), "deep": lambda k: -k}
    order = {"last_first": pools, "lastmean_first": pools[::-1]}
    out_path = os.path.join(OUT, f"budget48_{tag}.json")
    res = {"bundle": tag, "library": library_info(), "budget": B, "seeds": list(seeds), "layers": layers,
           "embed_sha256": file_sha256(embed_path), "folds": {}}
    for f in folds:
        t0, base, curve = time.time(), b.fold(f), {}
        test = np.array([s == "test" for s in base])
        for t in b.tasks:
            y_all = np.asarray(b.y[t])
            te = np.flatnonzero(test & (y_all >= 0))
            for seed in seeds:
                role, rec = budget_draw(b.ids, b.group, base, b.y[t], B, seed)
                use = np.array(sorted(at[i] for i in role))
                y, g, r3 = y_all[use], group[use], np.array([role[b.ids[i]] for i in use], dtype=object)
                valid, both = "rejected" not in rec, len(use) == B and len(set(y)) == 2
                row = {"valid": valid, "n": len(use), "positives": int(y.sum()), "arms": {}}

                def put(name, p, row=row, yt=y_all[te], **kw):
                    r = scores_report(yt, p)
                    row["arms"][name] = {**{q: r[q] for q in qs}, **kw}
                if both:
                    put("constant", np.full(len(te), float(y.mean())))
                    roles = stratified_roles(y, g, seed)
                    for m, X in rep.items():
                        if valid:
                            s, C = three_way(X[use], y, r3)
                            put(m, s(X[te]), C=C)
                            w = whole_budget(X[use], y, g, C, seed)
                            if w:
                                put(f"{m}_cf", w[0](X[te]), C=C)
                        w = whole_budget(X[use], y, g, "nested", seed)
                        if w:
                            put(f"{m}_nested", w[0](X[te]), C=w[1])
                        if roles is not None:
                            s, C = three_way(X[use], y, roles)
                            put(f"strat_{m}", s(X[te]), C=C)
                if valid:
                    val, score = {}, {}
                    tr, va = use[r3 == "train"], use[r3 == "val"]
                    for k in layers:
                        for p in pools:
                            Xa = {n: np.asarray(_slice(feats, k, p, [b.ids[i] for i in ix]), float)
                                  for n, ix in (("tr", tr), ("va", va), ("te", te))}
                            h = ph.LogisticHead().fit(Xa["tr"], y_all[tr], Xa["va"], y_all[va])
                            val[k, p] = round(float(auroc(y_all[va], h.logit(Xa["va"]))), 4)
                            score[k, p] = float(auroc(y_all[te], h.logit(Xa["te"])))
                    tied = [c for c, v in val.items() if v == max(val.values())]
                    pick = {f"{a}/{o}": min(tied, key=lambda c, d=d, ps=ps: (d(c[0]), ps.index(c[1])))
                            for a, d in depth.items() for o, ps in order.items()}
                    row["ties"] = {"n_tied": len(tied), "fixed": score[L, "last+mean"], "fixed_ties_best": (L, "last+mean") in tied,
                                   "random": float(np.mean([score[c] for c in tied])),
                                   **{a: {"auroc": score[c], "layer": c[0], "pooling": c[1]} for a, c in pick.items()}}
                curve.setdefault(t, {})[str(seed)] = row
        res["folds"][str(f)] = curve
        print(f"budget 48 {tag} f{f} ({time.time() - t0:.0f}s)", flush=True)
        save_json(res, out_path)


def cv_layer(feats, layers, ids, y, groups, seed):
    """Layer with the best cross-validated AUROC (last+mean; ties to the deepest), or None when it cannot be run."""
    best = None
    for k in sorted(layers, reverse=True):
        X = np.asarray(_slice(feats, k, "last+mean", ids), float)
        zs = [cv_logits(X, y, groups, C, seed) for C in DEFAULT_CS]
        if any(z is None for z in zs):
            return None
        a = max(round(float(auroc(y, z)), 4) for z in zs)
        if best is None or a > best[0]:
            best = (a, k)
    return best[1]


def cmd_fixedlayer(path, folds=FOLDS, budgets=(48, 192), seeds=LC_SEEDS):
    b, tag, qs = Bundle(path), tag_of(path), ("auroc", "ece", "brier", "log_loss")
    feats = b.features()
    layers, group, at = sorted(feats.available_layers), np.asarray(b.group), {i: n for n, i in enumerate(b.ids)}
    out_path = os.path.join(OUT, f"fixedlayer_{tag}.json")
    res = {"bundle": tag, "library": library_info(), "budgets": list(budgets), "seeds": list(seeds), "layers": layers,
           "folds": {}}
    for f in folds:
        t0, base, curve = time.time(), b.fold(f), {}
        test = np.array([s == "test" for s in base])
        for t in b.tasks:
            y = np.asarray(b.y[t])
            te = np.flatnonzero(test & (y >= 0))
            for B in budgets:
                for seed in seeds:
                    role, rec = budget_draw(b.ids, b.group, base, b.y[t], B, seed)
                    if "rejected" in rec:
                        continue
                    use = np.array(sorted(at[i] for i in role))
                    r3 = np.array([role[b.ids[i]] for i in use], dtype=object)
                    row = {}
                    for k in layers:
                        X = {n: np.asarray(_slice(feats, k, "last+mean", [b.ids[i] for i in ix]), float)
                             for n, ix in (("use", use), ("te", te))}
                        s, C = three_way(X["use"], y[use], r3)
                        r = scores_report(y[te], s(X["te"]))
                        row[str(k)] = {**{q: r[q] for q in qs}, "C": C}
                    fit = use[r3 != "calib"]
                    row["cv_layer"] = cv_layer(feats, layers, [b.ids[i] for i in fit], y[fit], group[fit], seed)
                    curve.setdefault(t, {}).setdefault(str(B), {})[str(seed)] = row
        res["folds"][str(f)] = curve
        print(f"fixed layer {tag} f{f} ({time.time() - t0:.0f}s)", flush=True)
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


def cmd_depthquality(path, folds=FOLDS):
    b, tag = Bundle(path), tag_of(path)
    feats = b.features()
    layers = sorted(feats.available_layers)
    res = {"bundle": tag, "library": library_info(), "layers": layers, "pooling": "last+mean", "folds": {}}
    for f in folds:
        sp = b.fold(f)
        data = b.dataset(splits=sp)
        bank = ph.HeadBank(feats, data)
        for t in b.tasks:
            for k in layers:
                bank.add(f"{k}/{t}", task=t, layer=k, pooling="last+mean")
        bank.fit(select_n_boot=0)
        test_all = [i for i, s in zip(b.ids, sp) if s == "test"]
        pos = {i: n for n, i in enumerate(test_all)}
        P = bank.predict(feats.subset(test_all, bank.layers))
        heads = {}
        for t in b.tasks:
            te = ids_of(sp, b.ids, b.y[t], "test")
            y, heads[t] = data.labels(t, te), {}
            for k in layers:
                fh = bank.heads[f"{k}/{t}"]
                cal = scores_report(y, P[f"{k}/{t}"]["p"][[pos[i] for i in te]], fh.threshold)
                raw = scores_report(y, _sig(np.asarray(fh.head.logit(_slice(feats, k, "last+mean", te)), float)))
                heads[t][str(k)] = {**{m: round(float(cal[m]), 6) for m in ("auroc", "f1", "ece", "brier", "log_loss")},
                                    "raw": {m: round(float(raw[m]), 6) for m in ("ece", "brier", "log_loss")}}
        res["folds"][str(f)] = {"heads": heads}
        print(f"depthquality {tag} f{f}: brier " + "  ".join(
            f"{k}:{np.mean([h[str(k)]['brier'] for h in heads.values()]):.4f}" for k in layers), flush=True)
        save_json(res, os.path.join(OUT, f"depthquality_{tag}.json"))


def boot_auroc(y, z, W):
    """AUROC of scores ``z`` under each row of the record weights ``W``; nan where a class has no weight."""
    order = np.argsort(z, kind="stable")
    z, y, W = np.asarray(z)[order], np.asarray(y)[order], W[:, order]
    first = np.r_[0, np.flatnonzero(np.diff(z)) + 1]                   # equal scores count one half
    pos, neg = (np.add.reduceat(W * (y == c), first, axis=1).astype(float) for c in (1, 0))
    below = np.cumsum(neg, axis=1) - neg
    with np.errstate(invalid="ignore", divide="ignore"):
        return (pos * (below + neg / 2)).sum(1) / (pos.sum(1) * neg.sum(1))


def cmd_depthnoise(path, folds=FOLDS, n_boot=1000, tol=0.005):
    b, tag = Bundle(path), tag_of(path)
    feats = b.features()
    layers = sorted(feats.available_layers)
    full, groups = layers[-1], np.array([str(g) for g in b.group])
    ids = np.array(b.ids)
    null_test, seen_test, picks, res = [], [], [], {}
    for f in folds:
        sp = np.array(b.fold(f))
        data = b.dataset(splits=list(sp))
        bank = ph.HeadBank(feats, data)
        for t in b.tasks:
            for k in layers:
                bank.add(f"{k}/{t}", task=t, layer=k, pooling="last+mean")
        bank.fit(select_n_boot=0)
        boot, seen = {}, {}
        for part in ("val", "test"):
            rows = np.flatnonzero(sp == part)
            u, inv = np.unique(groups[rows], return_inverse=True)
            rng = np.random.default_rng((f, part == "test"))
            W = np.stack([np.bincount(rng.integers(len(u), size=len(u)), minlength=len(u)) for _ in range(n_boot)])[:, inv]
            where = {i: n for n, i in enumerate(ids[rows])}
            A = np.empty((n_boot, len(b.tasks), len(layers)))
            S = np.empty(A.shape[1:])
            for j, t in enumerate(b.tasks):
                r = ids_of(list(sp), b.ids, b.y[t], part)
                y, w = data.labels(t, r), W[:, [where[i] for i in r]]
                for m, k in enumerate(layers):
                    z = bank.heads[f"{k}/{t}"].head.logit(_slice(feats, k, "last+mean", r))
                    A[:, j, m], S[j, m] = boot_auroc(y, z, w), auroc(y, z)
            seen[part] = S - S[:, -1:]
            boot[part] = A - A[:, :, -1:] - seen[part]                  # centred: no true difference
        ok = ~np.isnan(boot["val"]).any((1, 2)) & ~np.isnan(boot["test"]).any((1, 2))
        v = boot["val"][ok]
        every, mean = v.min(1) >= -tol, v.mean(1) >= -tol               # resamples x layers
        m = int(np.flatnonzero(seen["val"].mean(0) >= -tol)[0])         # the published mean rule
        picks.append(layers[m])
        worst = boot["test"][ok].min(1)                                 # resamples x layers: the bank's worst label
        null_test.append(boot["test"][ok][:, :, m])
        seen_test.append(seen["test"][:, m])
        res[str(f)] = {"resamples": int(ok.sum()), "val_records": int((sp == "val").sum()), "mean_rule_layer": layers[m],
                       "null_pass": {name: {str(k): round(float(x[:, i].mean()), 4) for i, k in enumerate(layers[:-1])}
                                     for name, x in (("every_head", every), ("mean", mean))},
                       "null_stops_early": {name: round(float(x[:, :-1].any(1).mean()), 4)
                                            for name, x in (("every_head", every), ("mean", mean))},
                       "null_bank_loses": {str(x): {str(k): round(float((worst[:, i] < -x).mean()), 4)
                                                    for i, k in enumerate(layers[:-1])} for x in (0.005, 0.01, 0.02)},
                       "val_noise_sd": {t: round(float(v[:, j, m].std()), 5) for j, t in enumerate(b.tasks)}}
        print(f"depthnoise {tag} f{f}: {res[str(f)]['null_stops_early']}", flush=True)
    n = min(len(x) for x in null_test)
    null, obs = np.mean([x[:n] for x in null_test], axis=0), np.mean(seen_test, axis=0)
    lost = {}
    for x in (0.005, 0.01):
        c = (null < -x).sum(1)
        lost[str(x)] = {"observed": int((obs < -x).sum()), "null_mean": round(float(c.mean()), 3),
                        "null_counts": np.bincount(c, minlength=len(b.tasks) + 1).tolist()}
    save_json({"bundle": tag, "library": library_info(), "layers": layers, "full": full, "tolerance": tol, "n_boot": n_boot,
               "tasks": list(b.tasks), "folds": res, "labels_losing_at_mean_rule_layer": lost},
              os.path.join(OUT, f"depthnoise_{tag}.json"))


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
    ap.add_argument("cmd", choices=["factorial", "depthcap", "depthrules", "depthnoise", "depthquality", "addcost", "budget", "budgetcalib", "zscalib",
                                    "budgetcontrols", "crossfit", "budget48", "fixedlayer", "ties"])
    ap.add_argument("bundle")
    ap.add_argument("--embed", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--folds", type=int, nargs="*", default=list(FOLDS))
    ap.add_argument("--budgets", type=int, nargs="*", default=None, help="budget and fixedlayer: label budgets to run")
    a = ap.parse_args()
    if a.out:
        OUT = a.out
    if a.cmd == "factorial":
        cmd_factorial(a.bundle, a.folds)
    elif a.cmd == "depthcap":
        cmd_depthcap(a.bundle, a.folds)
    elif a.cmd == "depthrules":
        cmd_depthrules(a.bundle, a.folds)
    elif a.cmd == "depthnoise":
        cmd_depthnoise(a.bundle, a.folds)
    elif a.cmd == "depthquality":
        cmd_depthquality(a.bundle, a.folds)
    elif a.cmd == "budget":
        cmd_budget(a.bundle, a.folds, **({"budgets": tuple(a.budgets)} if a.budgets else {}))
    elif a.cmd == "budgetcalib":
        cmd_budgetcalib(a.bundle, a.folds)
    elif a.cmd == "zscalib":
        cmd_zscalib(a.bundle, a.folds)
    elif a.cmd == "budgetcontrols":
        cmd_budgetcontrols(a.bundle, a.folds)
    elif a.cmd == "crossfit":
        cmd_crossfit(a.bundle, a.folds)
    elif a.cmd == "budget48":
        cmd_budget48(a.bundle, a.embed, a.folds)
    elif a.cmd == "fixedlayer":
        cmd_fixedlayer(a.bundle, a.folds, **({"budgets": tuple(a.budgets)} if a.budgets else {}))
    elif a.cmd == "ties":
        cmd_ties(a.bundle, a.folds)
    else:
        cmd_addcost(a.bundle, a.embed)
