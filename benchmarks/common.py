"""Shared helpers for the benchmarks (splits, metrics, timing, baselines, results)."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time

import numpy as np

import probehead as ph
from probehead.calibrate import Platt, choose_threshold
from probehead.metrics import auroc, bootstrap_ci, ece, pr_auc, precision_recall_f1

SPLITS = (("train", 0.60), ("val", 0.13), ("calib", 0.13), ("test", 0.14))
T4_DOLLARS_PER_HOUR = 0.35   # GCP on-demand T4 list price, used for $ per 1M items


def split_of(key: str, seed: str = "probehead") -> str:
    """Deterministic split from a hash of the record key (stable across runs)."""
    u = int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for name, frac in SPLITS:
        acc += frac
        if u < acc:
            return name
    return "test"


def scores_report(y, p, tau=None) -> dict:
    """Threshold-free metrics plus precision/recall/F1 at ``tau`` (if given)."""
    y, p = np.asarray(y), np.asarray(p, float)
    a, lo, hi = bootstrap_ci(y, p, auroc, n=500)
    out = {"n": int(len(y)), "base_rate": round(float(y.mean()), 4), "auroc": round(a, 4),
           "auroc_ci": [round(lo, 4), round(hi, 4)], "pr_auc": round(pr_auc(y, p), 4),
           "ece": round(ece(y, p), 4)}
    if tau is not None:
        P, R, F = precision_recall_f1(y, p >= tau)
        out.update(threshold=round(float(tau), 4), precision=round(P, 4), recall=round(R, 4), f1=round(F, 4))
    return out


def calibrated_baseline(s_val_or_none, z_calib, y_calib, z_test, y_test, rule="f1") -> dict:
    """Same calibration + threshold recipe as probehead, for any baseline's raw scores."""
    pl = Platt.fit(z_calib, y_calib)
    tau = choose_threshold(pl(z_calib), y_calib, rule)
    return scores_report(y_test, pl(z_test), tau)


def tfidf_baseline(data: ph.Dataset, task: str, text_col: str = "input") -> dict:
    """Word 1–2-gram TF-IDF + logistic regression (C chosen on val), probehead's calibration."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    def xy(split):
        ids = data.split_ids(split)
        y = data.labels(task, ids)
        keep = [i for i, v in zip(ids, y) if v >= 0]
        return [str(data.record(i)[text_col]) for i in keep], y[y >= 0]

    (tr, ytr), (va, yva), (ca, yca), (te, yte) = (xy(s) for s in ("train", "val", "calib", "test"))
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100_000)
    Xtr = vec.fit_transform(tr)
    Xva, Xca, Xte = vec.transform(va), vec.transform(ca), vec.transform(te)
    best = max((auroc(yva, LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr).decision_function(Xva)), C)
               for C in (0.1, 1.0, 10.0, 100.0))
    m = LogisticRegression(C=best[1], max_iter=3000).fit(Xtr, ytr)
    return calibrated_baseline(None, m.decision_function(Xca), yca, m.decision_function(Xte), yte)


def feature_baseline(X_by_id: dict, data: ph.Dataset, task: str) -> dict:
    """Any fixed embedding (mean-pool probe, CLIP, ...) through probehead's own head recipe."""
    ids = list(X_by_id)
    X = np.stack([X_by_id[i] for i in ids]).astype(np.float32)
    view = ph.FeatureView(X, ids, layer=0, backbone_key="baseline")
    bank = ph.HeadBank(view, data).add(task)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bank.fit()
    return bank.evaluate("test", n_boot=500).rows[task]


def throughput(bb: ph.Backbone, data: ph.Dataset, layer: int, ids, batch_size: int) -> dict:
    """Items/second for extraction at ``layer`` (early exit stops the forward there)."""
    import torch
    bb.extract(data, layers=[layer], ids=ids[:batch_size], batch_size=batch_size, progress=False)  # warm-up
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.time()
    bb.extract(data, layers=[layer], ids=ids, batch_size=batch_size, progress=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.time() - t
    ips = len(ids) / dt
    return {"layer": layer, "items": len(ids), "seconds": round(dt, 2), "items_per_s": round(ips, 2),
            "ms_per_item": round(1000 / ips, 2),
            "usd_per_1M_items_T4": round(1e6 / ips / 3600 * T4_DOLLARS_PER_HOUR, 2)}


def env_info() -> dict:
    import torch
    import transformers
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "probehead": ph.__version__}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def save(results: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("saved", path)


POOL_NAMES = {"last": "decision token", "mean": "mean-pool", "last+mean": "decision token + mean-pool"}


def pooled_views(feats: ph.Features) -> dict[str, ph.Features]:
    """Split ``last+mean`` features into the three pooling variants (same rows, same layers)."""
    D = next(iter(feats.layers.values())).shape[1] // 2
    def part(a, b, tag):
        return ph.Features(feats.ids, {k: v[:, a:b] for k, v in feats.layers.items()},
                           f"{feats.backbone_key}:{tag}", feats.num_layers)
    return {"last": part(0, D, "last"), "mean": part(D, 2 * D, "mean"), "last+mean": feats}


def _bank_eval(view: ph.Features, data: ph.Dataset, task: str, layer: int, test_ids):
    import warnings
    bank = ph.HeadBank(view, data, layer=layer).add(task)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bank.fit()
    row = bank.evaluate("test", n_boot=500).rows[task]
    p = bank.predict(view.subset(test_ids, [layer]).at(layer))[task]["p"]
    return row, p, bank


def evaluate_variants(feats: ph.Features, data: ph.Dataset, tasks: list[str]) -> dict:
    """Per head: choose pooling + layer on VALIDATION only, then evaluate on test once.

    Returns heads[method][task] rows, choices[task], test probabilities per method,
    and the fitted auto-selected banks (for export).
    """
    views = pooled_views(feats)
    L = max(feats.available_layers)
    test_ids = data.split_ids("test")
    heads = {"probehead_auto": {}, **{f"full_{p}": {} for p in views}}
    probs = {m: {} for m in heads}
    choices, banks = {}, {}
    for task in tasks:
        best = None
        for pname, view in views.items():
            c = ph.select_layer(view, data, task, n_boot=300)
            val = next(r["auroc"] for r in c.rows if r["layer"] == c.layer)
            cand = (round(val, 4), -c.layer, pname, c)
            best = cand if best is None or cand[:2] > best[:2] else best
            row, p, _ = _bank_eval(view, data, task, L, test_ids)
            heads[f"full_{pname}"][task], probs[f"full_{pname}"][task] = row, p
        val, _, pname, c = best
        choices[task] = {"pooling": pname, "layer": c.layer, "val_auroc": val, "rows": c.rows}
        row, p, bank = _bank_eval(views[pname], data, task, c.layer, test_ids)
        heads["probehead_auto"][task], probs["probehead_auto"][task], banks[task] = row, p, bank
        print(f"{task:16s} -> {pname:10s} layer {c.layer:3d}  val {val:.3f}  test {row['auroc']:.3f}")
    return {"heads": heads, "choices": choices, "probs": probs, "banks": banks}
