"""Shared helpers for the benchmarks (splits, metrics, timing, baselines, results)."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time

import numpy as np

import probehead as ph
from probehead.calibrate import Platt, choose_threshold  # noqa: F401
from probehead.features import POOLINGS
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
           "ece": round(ece(y, p), 4), "brier": round(float(np.mean((p - y) ** 2)), 4),
           "log_loss": round(float(-np.mean(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1)))), 4)}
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
    view = ph.FeatureView(X, ids, layer=1, backbone_key="baseline")  # external features: the layer is only a label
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
    n_gpu = gpus_used(bb)
    return {"layer": layer, "items": len(ids), "seconds": round(dt, 2), "items_per_s": round(ips, 2),
            "ms_per_item": round(1000 / ips, 2), "gpus": n_gpu,
            "usd_per_1M_items_T4": round(1e6 / ips / 3600 * T4_DOLLARS_PER_HOUR * n_gpu, 2)}


def gpus_used(bb: ph.Backbone) -> int:
    """GPUs the model is spread over (device_map="auto" can use several); cost counts all of them."""
    model = getattr(bb._impl, "model", None)
    devs = {str(v) for v in (getattr(model, "hf_device_map", None) or {}).values()} - {"cpu", "disk"}
    return max(1, len(devs))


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


def evaluate_variants(feats: ph.Features, data: ph.Dataset, tasks: list[str]) -> dict:
    """Per head: choose pooling + layer on VALIDATION only, then evaluate on test once.

    Uses the library's own per-head selection (``layer="auto", pooling="auto"``), so the
    numbers in the README come from exactly what users get. Baselines: each pooling at
    full depth. Returns heads[method][task] rows, choices[task], test probabilities per
    method, and the fitted bank (for export).
    """
    import warnings
    L = max(feats.available_layers)
    bank = ph.HeadBank(feats, data)
    for task in tasks:
        bank.add(f"probehead_auto/{task}", task=task, layer="auto", pooling="auto")
        for p in POOLINGS:
            bank.add(f"full_{p}/{task}", task=task, layer=L, pooling=p)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bank.fit(select_n_boot=300)
        rows = bank.evaluate("test", n_boot=500).rows
    out = bank.predict(feats.subset(data.split_ids("test"), bank.layers))
    heads, probs, choices = {}, {}, {}
    for name, row in rows.items():
        method, task = name.split("/", 1)
        heads.setdefault(method, {})[task] = row
        probs.setdefault(method, {})[task] = out[name]["p"]
    for task in tasks:
        fh = bank.heads[f"probehead_auto/{task}"]
        sel = fh.info["selection"]
        choices[task] = {"pooling": fh.pooling, "layer": fh.layer, "val_auroc": sel["val_auroc"],
                         "rows": (sel["layer_rows"] or {}).get(fh.pooling)}
        print(f"{task:16s} -> {fh.pooling:10s} layer {fh.layer:3d}  val {sel['val_auroc']:.3f}  "
              f"test {heads['probehead_auto'][task]['auroc']:.3f}")
    return {"heads": heads, "choices": choices, "probs": probs, "bank": bank}


POOL_NAMES = {"last": "decision token", "mean": "mean-pool", "last+mean": "decision token + mean-pool"}


def zero_shot_eval(model: str, impl, num_layers: int, data: ph.Dataset, questions: dict[str, str], *,
                   modality=None, dtype="fp16", device="cuda", frames=8, batch_size=16) -> dict:
    """Zero-shot baseline with the SAME recipe as every other method.

    P(YES) from the model's own logits on calib and test; Platt + F1 threshold fit on
    calib; report on test. The raw P(YES) at τ = 0.5 is kept as ``raw`` for reference.
    Also runs ``verify_readout`` once (the readout-vs-generation identity).
    """
    cal, raw, probs = {}, {}, {}
    readout = None
    for task, q in questions.items():
        zbb = ph.Backbone(model, ph.Prompt(question=q + " Answer YES or NO.", answer_opener='{"answer": "'),
                          modality=modality, dtype=dtype, device=device, frames=frames, model_adapter=impl)
        zbb._loaded, zbb.full_layers = True, num_layers
        ids = {s: [i for i in data.split_ids(s) if data.labels(task, [i])[0] >= 0] for s in ("calib", "test")}
        z = {s: zbb.zero_shot(data, "YES", "NO", ids=ids[s], batch_size=batch_size, logit=True).astype(np.float64)
             for s in ids}                                    # exact logit gap: no saturation ties
        p = {s: 1 / (1 + np.exp(-z[s])) for s in ids}
        y = {s: data.labels(task, ids[s]) for s in ids}
        pl = Platt.fit(z["calib"], y["calib"])
        tau = choose_threshold(pl(z["calib"]), y["calib"], "f1")
        cal[task] = scores_report(y["test"], pl(z["test"]), tau)
        raw[task] = scores_report(y["test"], p["test"], tau=0.5)
        probs[task] = pl(z["test"])
        if readout is None:
            readout = zbb.verify_readout(data, "YES", "NO", n=16, ids=ids["test"], batch_size=batch_size)
        print(f"{task:16s} zero-shot AUROC {cal[task]['auroc']:.3f}  ECE raw {raw[task]['ece']:.3f} -> "
              f"calibrated {cal[task]['ece']:.3f}")
    return {"calibrated": cal, "raw": raw, "probs": probs, "readout_check": readout}
