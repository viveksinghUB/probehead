"""HeadBank: many cheap heads on one forward pass, fit the probehead way.

For each head:  train -> fit weights (val chooses settings: C, and optionally layer/pooling)
                calib -> Platt calibration + threshold
                test  -> evaluate, ideally once

Heads may read different layers and poolings of the same extraction: extract once with
``pooling="last+mean"`` at the layers you need, and every head takes its own slice.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import hmac as _hmac
import io
import json
import math
import operator
import os
import pickle
import re
import stat
import time
import uuid
import warnings
from dataclasses import dataclass, field

import numpy as np

from .calibrate import Platt, choose_threshold, normalize_rule
from .data import Dataset
from .features import POOLINGS, Features, FeatureView
from .heads import Head, LogisticHead
from .ids import BackboneMismatch, check_same, is_commit, short_hash
from .metrics import auroc, bootstrap_ci, check_count, ece, pr_auc, precision_recall_f1
from .prompt import Prompt
from .select import fit_head, head_scores

BORDERLINE = 0.02
AUTO = "auto"


@dataclass
class HeadSpec:
    name: str
    task: str
    head: Head
    threshold_rule: object = "f1"
    layer: int | str | None = None        # int, "auto", or None (bank default)
    pooling: str | None = None            # "last" / "mean" / "last+mean", "auto", or None (as extracted)


@dataclass
class FittedHead:
    name: str
    task: str
    head: Head
    platt: Platt
    threshold: float
    threshold_rule: object
    info: dict = field(default_factory=dict)
    layer: int | None = None
    pooling: str = "last"

    def proba(self, X):
        return self.platt(self.head.logit(X))


def _as_layer(layer, what: str):
    """None, "auto", or a plain int (numpy ints allowed; bools rejected)."""
    if layer is None or layer == AUTO:
        return layer
    if isinstance(layer, (bool, np.bool_)):
        raise TypeError(f"{what}: layer must be an int, 'auto' or None, not {layer!r}")
    try:
        return int(operator.index(layer))
    except TypeError:
        raise TypeError(f"{what}: layer must be an int, 'auto' or None, not {layer!r}") from None


def _as_features(features) -> Features:
    if isinstance(features, Features):
        if all(type(k) is int for k in features.layers):
            return features
        return Features(features.ids, {int(k): v for k, v in features.layers.items()},
                        features.backbone_key, int(features.num_layers), features.pooling,
                        features.source_pooling)
    if isinstance(features, FeatureView):
        layer = int(features.layer)
        depth = getattr(features, "num_layers", None)
        depth = layer if depth is None else int(depth)       # a directly built view may not know its depth
        return Features(features.ids, {layer: features.X}, features.backbone_key, depth, features.pooling,
                        getattr(features, "source_pooling", None))
    raise TypeError("features must be a Features or FeatureView")


def _slice(features, layer: int, pooling: str, ids=None) -> np.ndarray:
    """Rows of ``features`` at (layer, pooling), checked; all rows if ids is None."""
    f = _as_features(features)
    if layer not in f.layers:
        raise ValueError(f"A head reads layer {layer}, but these features have {f.available_layers}. "
                         f"Extract with layers={sorted({layer, *f.available_layers})}.")
    view = f.pooled(pooling).at(layer)
    return view.X if ids is None else view.rows(ids)


def _policy(out: dict) -> dict:
    """Bank-level summary. ``soft_or`` = 1 - prod(1 - p_i) assumes the heads are independent:
    a quick "anything wrong?" score, not a calibrated probability that any head is positive."""
    margins = np.stack([v["margin"] for v in out.values()], 1)
    p = np.clip(np.stack([v["p"] for v in out.values()], 1), 0, 1)
    with np.errstate(divide="ignore"):                  # p == 1 gives log(0) = -inf, soft_or = 1
        soft_or = -np.expm1(np.log1p(-p).sum(1))     # 1 - prod(1 - p), precise for tiny p
    names = list(out)
    fired = margins >= 0
    return {"any_fired": fired.any(1),
            "top_reason": np.array([names[i] if f.any() else None
                                    for i, f in zip(margins.argmax(1), fired)], dtype=object),
            "soft_or": soft_or}


def _check_band(band) -> float:
    if (isinstance(band, (bool, np.bool_)) or not isinstance(band, (int, float, np.integer, np.floating))
            or not math.isfinite(band) or band < 0):
        raise ValueError(f"band must be a finite number >= 0; got {band!r}.")
    return float(band)


def _finite_scores(name: str, z, p, ids) -> None:
    """Raise, naming the head and the first offending rows, if a logit or probability is not finite."""
    bad = np.flatnonzero(~(np.isfinite(z) & np.isfinite(p)))
    if len(bad):
        rows = [ids[i] if ids is not None else int(i) for i in bad[:5]]
        raise ValueError(f"Head '{name}': {len(bad)} of {len(z)} scores are NaN or infinite (first rows: "
                         f"{rows}). Check the features for NaN/inf, or the head for overflow.")


def _finite_inputs(name: str, X, ids) -> None:
    """Raise, naming the head and the first offending rows, if an input feature is NaN or infinite."""
    try:
        A = np.asarray(X)
        if A.dtype.kind not in "fc" or np.isfinite(A).all():
            return
    except TypeError:
        return
    bad = np.flatnonzero(~np.isfinite(A).reshape(len(A), -1).all(1)) if A.ndim else []
    rows = [ids[i] if ids is not None else int(i) for i in bad[:5]]
    raise ValueError(f"Head '{name}': {len(bad)} of {len(A)} input rows contain NaN or infinite features "
                     f"(first rows: {rows}). Fix or drop them before predicting.")


def _predict(heads: dict[str, FittedHead], get_X, band: float) -> dict:
    band = _check_band(band)
    ids = getattr(get_X, "ids", None)
    out = {}
    checked: dict[int, object] = {}                     # matrices already verified finite in this call
    for n, fh in heads.items():
        X = get_X(fh)
        if id(X) not in checked:
            _finite_inputs(n, X, ids)
            checked[id(X)] = X          # keeps X alive so its id is not reused
        z = head_scores(fh.head, X)
        p = fh.platt(z)
        _finite_scores(n, z, p, ids)
        out[n] = {"p": p, "decision": p >= fh.threshold, "margin": p - fh.threshold,
                  "borderline": np.abs(p - fh.threshold) < band, "threshold": fh.threshold,
                  "layer": fh.layer, "pooling": fh.pooling}
    if out:
        out["_policy"] = _policy(out)
    return out


def _resolve_input(features, heads: dict[str, FittedHead], backbone_key: str, source_pooling: str,
                   unsafe: bool, what: str, owner: str = "HeadBank"):
    """Return get_X(head) for prediction, enforcing the backbone/pooling checks."""
    if not heads:
        raise RuntimeError(f"This {owner} has no fitted heads; add heads and call fit() first.")
    if isinstance(features, (Features, FeatureView)):
        check_same(backbone_key, features.backbone_key, what)
        f = _as_features(features)
        ok = (f.pooling == source_pooling or f.pooling == "last+mean"
              or all(fh.pooling == f.pooling for fh in heads.values()))
        if not ok:
            need = sorted({fh.pooling for fh in heads.values()})
            raise ValueError(f"{what} has heads reading pooling {need}; got pooling='{f.pooling}' features. "
                             f"Extract with pooling='last+mean'.")
        def get_X(fh):
            return _slice(f, fh.layer, fh.pooling)
        get_X.ids = f.ids
        return get_X
    if not unsafe:
        var = owner.lower().replace("headbank", "bank")
        raise TypeError(f"{owner}.predict needs Features or a FeatureView so the backbone, layer and pooling "
                        f"can be checked, e.g. {var}.predict(bb.extract(data, layers={var}.layers)). "
                        f"Pass unsafe=True to score a raw array (single layer/pooling only).")
    X = np.asarray(features)
    if len({(fh.layer, fh.pooling) for fh in heads.values()}) > 1:
        raise ValueError("Heads read different layers/poolings; a raw array can't serve them. Pass Features.")
    return lambda fh: X


class HeadBank:
    """Heads on one extraction.

    ``layer``: the default layer for heads (required unless every head picks its own,
    or the features hold a single layer). Heads take ``layer=<int>`` or ``layer="auto"``
    (cheapest layer no worse than the deepest, by paired bootstrap on val) and
    ``pooling="last"|"mean"|"last+mean"|"auto"`` (auto needs ``last+mean`` features;
    chosen by val AUROC at the chosen layer, rounded to 4 decimals; ties go to the cheaper layer).
    """

    def __init__(self, features, data: Dataset, layer: int | None = None):
        self.features = _as_features(features)
        self.data = data
        layer = _as_layer(layer, "HeadBank")
        if layer == AUTO:
            raise ValueError("HeadBank(layer=...) takes an int; use add(..., layer='auto') per head.")
        if layer is None and len(self.features.layers) == 1:
            layer = int(next(iter(self.features.layers)))
        if layer is not None and layer not in self.features.layers:
            raise ValueError(f"layer {layer} not in the features ({self.features.available_layers}).")
        self.default_layer = layer
        self.specs: dict[str, HeadSpec] = {}
        self.heads: dict[str, FittedHead] = {}
        self._opened: dict[str, int] = {}

    @property
    def backbone_key(self) -> str:
        return self.features.backbone_key

    @property
    def source_pooling(self) -> str:
        return self.features.source_pooling

    @property
    def view(self) -> FeatureView:          # backwards compatible: the default layer's view
        if self.default_layer is None:
            raise AttributeError("This head bank has no default layer; use bank.features.at(layer).")
        return self.features.pooled(self.features.pooling).at(self.default_layer)

    # ------------------------------------------------------------ build
    def add(self, name: str, task: str | None = None, head: Head | None = None, threshold="f1", *,
            layer: int | str | None = None, pooling: str | None = None) -> HeadBank:
        """Add a head. ``task`` = label column (defaults to ``name``). The head object is
        copied, so one instance can be passed to several ``add`` calls safely. Adding an existing
        name replaces its spec and drops its fitted head (refit to serve it again)."""
        if not isinstance(name, str) or not name:
            raise ValueError(f"Head name must be a non-empty string, not {name!r}.")
        if name == "_policy":
            raise ValueError("'_policy' is reserved for the bank summary in predict(); pick another name.")
        layer = _as_layer(layer, f"Head '{name}'")
        if pooling not in (None, AUTO, *POOLINGS):
            raise ValueError(f"pooling must be one of {POOLINGS}, 'auto' or None")
        if layer is None and self.default_layer is None:
            raise ValueError(f"Head '{name}': pass layer=<int> or 'auto' (or give HeadBank a default layer).")
        if isinstance(layer, int) and layer not in self.features.layers:
            raise ValueError(f"Head '{name}': layer {layer} not in {self.features.available_layers}.")
        spec = HeadSpec(name, task or name, copy.deepcopy(head) if head is not None else LogisticHead(),
                        normalize_rule(threshold), layer, pooling)    # built first: a failure changes nothing
        if name in self.specs:
            warnings.warn(f"Head '{name}' already exists; this replaces its spec and drops its fitted head.",
                          stacklevel=2)
        self.specs[name] = spec
        self.heads.pop(name, None)
        return self

    def _ids_y(self, split, task):
        ids = self.data.split_ids(split)
        y = self.data.labels(task, ids)
        keep = [i for i, v in zip(ids, y) if v >= 0]
        return keep, y[y >= 0]

    def _xy(self, split, task, layer, pooling):
        ids, y = self._ids_y(split, task)
        return _slice(self.features, layer, pooling, ids), y

    def _choose(self, s: HeadSpec, select_n_boot: int) -> tuple[int, str, dict, Head | None]:
        from .select import select_layer

        src = self.features.pooling
        if s.pooling == AUTO:
            if src != "last+mean":
                raise ValueError(f"Head '{s.name}': pooling='auto' needs features extracted with "
                                 f"pooling='last+mean' (these are '{src}').")
            poolings = list(POOLINGS)
        else:
            poolings = [s.pooling or src]
        best, rows, fitted = None, {}, {}
        for p in poolings:
            got = fitted[p] = {}
            f = self.features.pooled(p)
            factory = lambda: copy.deepcopy(s.head)  # noqa: E731  (same head type the caller asked for)
            if s.layer == AUTO:
                c = select_layer(f, self.data, s.task, n_boot=select_n_boot, head_factory=factory,
                                 _fitted=got)
                layer, val = c.layer, next(r["auroc"] for r in c.rows if r["layer"] == c.layer)
                rows[p] = c.rows
            else:
                layer = s.layer if s.layer is not None else self.default_layer
                val = _val_auroc(f, self.data, s.task, layer, factory, got)
            cand = (round(val, 4), -int(layer), p, int(layer))   # equal to 4 decimals counts as a tie
            if best is None or cand[:2] > best[:2]:
                best = cand
        _, _, p, layer = best
        # The winning candidate was fit on train with C chosen on val, exactly as the final fit
        # would do it: keep that instance instead of fitting a second, possibly different, copy.
        return layer, p, {"selection": {"val_auroc": best[0], "candidates": poolings,
                                        "layer_rows": rows or None}}, fitted[p].get(layer)

    def fit(self, names: list[str] | None = None, *, select_n_boot: int = 1000) -> HeadBank:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*L-BFGS-B.*deprecated.*")
            return self._fit(names, select_n_boot)

    def _fit(self, names, select_n_boot):
        """All or nothing: every requested head is fit before any is replaced."""
        names = list(self.specs) if names is None else [names] if isinstance(names, str) else list(names)
        unknown = [n for n in names if n not in self.specs]
        names = list(dict.fromkeys(names))
        self.data.validate()
        if unknown:
            raise ValueError(f"Unknown heads {unknown}; added heads are {list(self.specs)}.")
        for n in names:                      # before any selection or fitting
            s = self.specs[n]
            for split in ("train", "val", "calib"):
                _, y = self._ids_y(split, s.task)
                npos = int((y == 1).sum())
                if npos == 0 or npos == len(y):
                    raise ValueError(f"Head '{n}': split '{split}' needs both classes for task '{s.task}'; "
                                     f"it has {npos} positive and {len(y) - npos} negative labelled rows.")
        fitted = {}
        for n in names:
            s = self.specs[n]
            cand = None
            if s.layer == AUTO or s.pooling == AUTO:
                layer, pooling, sel, cand = self._choose(s, select_n_boot)
            else:
                layer = s.layer if s.layer is not None else self.default_layer
                pooling, sel = s.pooling or self.features.pooling, {}
            Xtr, ytr = self._xy("train", s.task, layer, pooling)
            Xva, yva = self._xy("val", s.task, layer, pooling)
            Xca, yca = self._xy("calib", s.task, layer, pooling)
            if cand is not None:
                head = cand                       # the selection's winning fit (train, C chosen on val)
            else:
                # never mutate the spec's (or the caller's) object
                head = fit_head(copy.deepcopy(s.head), Xtr, ytr, Xva, yva)
            zca = head_scores(head, Xca)
            platt = Platt.fit(zca, yca)
            tau = choose_threshold(platt(zca), yca, s.threshold_rule)
            info = {**(head.info() if hasattr(head, "info") else {}), **sel,
                    "n_train": int(len(ytr)), "n_val": int(len(yva)),
                    "n_calib": int(len(yca)), "calibration_status": platt.status,
                    "train_base_rate": round(float(ytr.mean()), 4),
                    "calib_base_rate": round(float(yca.mean()), 4)}
            rt, rc = float(ytr.mean()), float(yca.mean())
            if abs(rt - rc) > 0.1 or (max(rt, rc) < 0.2 and max(rt, rc) > 2 * min(rt, rc)):
                warnings.warn(f"Head '{n}': base rate differs between train ({int(ytr.sum())}/{len(ytr)} = "
                              f"{rt:.3f}) and calib ({int(yca.sum())}/{len(yca)} = {rc:.3f}). "
                              f"Calibration and the threshold reflect the calib sample and may not "
                              f"transfer; check where the labels came from.", stacklevel=3)
            if info.get("C_at_grid_edge"):
                warnings.warn(f"Head '{n}': best C={info['C']} is at the edge of the grid; widen it.",
                              stacklevel=3)
            fitted[n] = FittedHead(n, s.task, head, platt, tau, copy.deepcopy(s.threshold_rule), info, layer,
                                   pooling)
        self.heads.update(fitted)
        return self

    @property
    def layers(self) -> list[int]:
        """Layers the fitted heads read: extract these (one pass) to serve the bank."""
        return sorted({fh.layer for fh in self.heads.values()})

    # ------------------------------------------------------------ use
    def _require_fitted(self, what: str) -> None:
        """Raise if a spec has no fitted head (added or replaced after the last fit)."""
        missing = [n for n in self.specs if n not in self.heads]
        if self.heads and missing:
            raise ValueError(f"Cannot {what}: heads {missing} have no fitted head (added or replaced since "
                             f"the last fit). Call fit() first.")

    def predict(self, features, band: float = BORDERLINE, *, unsafe: bool = False) -> dict:
        self._require_fitted("predict")
        get_X = _resolve_input(features, self.heads, self.backbone_key, self.source_pooling, unsafe,
                               "This head bank", "HeadBank")
        return _predict(self.heads, get_X, band)

    def evaluate(self, split: str = "test", n_boot: int = 1000, band: float = BORDERLINE) -> Report:
        """Score every fitted head on ``split``. ``band`` sets ``borderline_share`` (|p - threshold| < band).

        AUROC and PR-AUC rank by the head's raw score: calibration keeps that order, but
        probabilities very close to 0 or 1 can round to ties.

        Re-evaluating ``test`` warns from the second successful call on this HeadBank instance (a
        new instance, or another process, starts counting again: keep your own discipline)."""
        if not self.heads:
            raise RuntimeError("This HeadBank has no fitted heads; add heads and call fit() first.")
        self._require_fitted("evaluate")
        band = _check_band(band)
        n_boot = check_count(n_boot, "n_boot")
        self.data.validate()
        rows = {}
        for n, fh in self.heads.items():
            X, y = self._xy(split, fh.task, fh.layer, fh.pooling)
            ids = self._ids_y(split, fh.task)[0]
            if len(y) == 0:
                warnings.warn(f"Head '{n}': no labelled '{split}' rows; skipped.", stacklevel=2)
                continue
            _finite_inputs(n, X, ids)
            z = head_scores(fh.head, X)
            p = fh.platt(z)
            _finite_scores(n, z, p, ids)
            rank = z if fh.platt.a > 0 else p       # a constant calibration has no ranking left
            if len(np.unique(y)) < 2:
                warnings.warn(f"Head '{n}': '{split}' has a single class; AUROC/PR-AUC are undefined.",
                              stacklevel=2)
                a = lo = hi = pr = None
            else:
                a, lo, hi = bootstrap_ci(y, rank, auroc, n=n_boot)
                a, lo, hi, pr = round(a, 4), round(lo, 4), round(hi, 4), round(pr_auc(y, rank), 4)
            P, R, F = precision_recall_f1(y, p >= fh.threshold)
            rows[n] = {"n": int(len(y)), "base_rate": round(float(y.mean()), 4),
                       "layer": fh.layer, "pooling": fh.pooling,
                       "calibration": fh.info.get("calibration_status", "ok"),
                       "auroc": a, "auroc_ci": (lo, hi),
                       "pr_auc": pr, "ece": round(ece(y, p), 4),
                       "threshold": float(fh.threshold), "precision": round(P, 4),
                       "recall": round(R, 4), "f1": round(F, 4),
                       "borderline_share": round(float((np.abs(p - fh.threshold) < band).mean()), 4)}
        report = Report(split, self.layers, self.backbone_key, rows, band)
        count = self._opened.get(split, 0) + 1
        if split == "test" and count > 1:
            warnings.warn(f"The test split has been evaluated {count} times. "
                          f"Choices made after looking at test make its numbers optimistic.", stacklevel=2)
        self._opened[split] = count             # committed only once the report exists and the warning passed
        return report

    # ------------------------------------------------------------ export
    def export(self, path: str, backbone=None, *, key: bytes | str | None = None) -> str:
        """Write a servable bundle: manifest.json + head weights. Returns the version hash.

        The version hash detects corrupted or edited files. It is not a signature: anyone can
        recompute it. Pass ``key`` (a secret) to add an HMAC that ``Bundle.load(..., key=)``
        verifies, so edits by someone without the key are rejected.

        Pass ``backbone`` to record how to rebuild it for serving (``Bundle.backbone_kwargs``).

        Updating a bundle in place is safe for readers:

        - Head files are named by their content hash (``h-<sha256 prefix>.npz`` or ``.pkl``) and
          written to a temporary file, then renamed, so a file the current manifest names is
          never overwritten with different bytes.
        - ``manifest.json`` is replaced with one atomic rename; that is the single commit point.
          ``Bundle.load`` sees either the complete previous bundle or the complete new one.
        - A crash or error at any step before that rename leaves the previous bundle loadable
          and unchanged (unreferenced new head files may remain; the next export removes them).
        - Two exporters to the same path: the last commit wins, and the result is always one
          exporter's complete bundle. The commit and the removal of unreferenced head files hold
          an exclusive lock on the directory where the platform supports ``flock``.
        - After the commit, head files that no manifest references and that are older than this
          export are removed, but only if the lock was acquired. Where ``flock`` is unavailable
          (or fails, as on some network file systems) no cleanup runs, so unreferenced files may
          accumulate; remove them by hand. Cleanup errors never fail the export.

        Guarantee (conditional): with one writer at a time, or where ``flock`` works, a reader
        gets either the complete previous bundle or the complete new one, or, if the bundle keeps
        changing while it reads, a clear "retry" error from ``Bundle.load``. Unreferenced files
        are only ever removed while the lock is held, so concurrent writers do not delete each
        other's files. Without ``flock`` and with several concurrent writers, each commit is still
        atomic (last wins), but a writer's head file can be missing at commit time and is
        rewritten without a lock, so keep to one writer per directory there.
        """
        start = time.time()
        if not self.heads:
            raise RuntimeError("Nothing to export: this HeadBank has no fitted heads. Call fit() first.")
        self._require_fitted("export")
        if key is not None:
            _sign(key, "")                         # reject an empty key before writing anything
        manifest = {"format": _FORMAT, "backbone_key": self.backbone_key,
                    "source_pooling": self.source_pooling, "layers": self.layers, "heads": {}}
        if backbone is not None:
            check_same(self.backbone_key, backbone.key, "This head bank")
            opts = backbone.adapter_options
            try:
                portable = json.loads(json.dumps(opts)) == opts
            except (TypeError, ValueError):
                portable = False
            if not portable:
                raise ValueError(f"Backbone adapter_options {opts!r} can't be stored in the bundle manifest: "
                                 f"use JSON values only (str, int, float, bool, None, lists and dicts with "
                                 f"string keys), or export without backbone=.")
            resolved = getattr(backbone._impl, "resolved_revision", None) if backbone._impl else None
            if not is_commit(backbone.revision) and not backbone.model.startswith("toy/"):
                how = ("without a pinned revision" if backbone.revision is None
                       else f"with revision={backbone.revision!r}, a branch or tag that can move")
                warnings.warn(
                    f"Exporting a bundle for '{backbone.model}' {how}. The model or its "
                    f"chat template can change on the Hub; pass Backbone(..., revision='<commit>'). "
                    f"The commit used now is recorded as resolved_revision={resolved!r}.", stacklevel=2)
            manifest["backbone"] = {"model": backbone.model, "revision": backbone.revision,
                                    "resolved_revision": resolved,
                                    "adapter_hash": backbone.id.adapter_hash, "pooling": backbone.pooling,
                                    "modality": backbone.modality or AUTO,
                                    "adapter_options": opts,
                                    "custom_model_adapter": bool(backbone._custom_adapter),
                                    "frames": backbone.frames, "dtype": backbone.dtype,
                                    "prompt": backbone.prompt.__dict__}
        path = os.path.normpath(path)
        if os.path.exists(path) and not os.path.isdir(path):
            raise ValueError(f"Export path {path} is a file; give a directory.")
        blobs = {}
        for n, fh in self.heads.items():
            if type(fh.head) is LogisticHead:      # subclasses may override logit(): pickle them
                w, b = np.asarray(fh.head.w, np.float64), np.asarray(fh.head.b, np.float64)
                _check_linear(n, w, b)
                buf = io.BytesIO()
                np.savez(buf, w=w, b=b)
                blob, kind, ext = buf.getvalue(), "logistic", "npz"
            else:
                blob, kind, ext = pickle.dumps(fh.head), "pickle", "pkl"
            sha = hashlib.sha256(blob).hexdigest()
            f = f"h-{sha[:12]}.{ext}"
            blobs[f] = blob
            manifest["heads"][n] = {"task": fh.task, "file": f, "size": len(blob), "sha256": sha,
                                    "kind": kind, "layer": fh.layer, "pooling": fh.pooling,
                                    "platt": {"a": fh.platt.a, "c": fh.platt.c, "status": fh.platt.status},
                                    "threshold": fh.threshold, "threshold_rule": fh.threshold_rule,
                                    "info": fh.info}
        full = _content_digest(manifest, [(h["file"], h["size"], h["sha256"])
                                          for h in manifest["heads"].values()])
        manifest["digest"] = full                  # the full SHA-256 is what Bundle.load checks
        manifest["version"] = full[:12]            # short id for display
        if key is not None:
            manifest["hmac"] = _sign(key, full)
        text = json.dumps(manifest, indent=2, default=str).encode()
        _check_manifest(json.loads(text), path)    # never write a bundle that load() would reject

        os.makedirs(path, exist_ok=True)
        for f, blob in blobs.items():
            _write_atomic(path, f, blob)
        with _dir_lock(path) as locked:
            for f, blob in blobs.items():          # another export's cleanup may have removed one
                if not _has_size(os.path.join(path, f), len(blob)):
                    _write_atomic(path, f, blob)
            previous = _manifest_files(path)
            _write_atomic(path, _MANIFEST, text)   # the commit point
            _fsync_dir(path)
            if locked:                             # without the lock another export may be mid-write
                try:
                    _remove_unreferenced(path, start, previous)
                except Exception:                  # noqa: BLE001  (cleanup never fails a committed export)
                    pass
        return manifest["version"]


_FORMAT = "probehead-bundle/3"
_FORMATS = ("probehead-bundle/1", "probehead-bundle/2", _FORMAT)
_KINDS = ("logistic", "pickle")
_MANIFEST = "manifest.json"
_HEAD_FILE = re.compile(r"^h-[0-9a-f]{12}\.(npz|pkl)$")
_TMP_FILE = re.compile(r"^\..+\.[0-9a-f]{32}\.tmp$")
_TMP_MAX_AGE = 3600.0                  # seconds; younger temp files may belong to a running export


def _write_atomic(directory: str, name: str, data: bytes) -> None:
    """Write ``directory/name`` via a temporary file in the same directory and one rename."""
    tmp = os.path.join(directory, f".{name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "wb") as fp:
            fp.write(data)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, os.path.join(directory, name))
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _fsync_dir(directory: str) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


@contextlib.contextmanager
def _dir_lock(directory: str):
    """Exclusive ``flock`` on the directory itself (no lock file). Yields True if the lock is held,
    False where it is unsupported or could not be taken (the caller then skips lock-only work)."""
    fd = None
    try:
        import fcntl
        fd = os.open(directory, os.O_RDONLY)
        fcntl.flock(fd, fcntl.LOCK_EX)
    except (ImportError, OSError):
        if fd is not None:
            os.close(fd)
        fd = None
    try:
        yield fd is not None
    finally:
        if fd is not None:
            os.close(fd)                           # closing the descriptor releases the lock


def _has_size(path: str, size: int) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_size == size


def _manifest_files(directory: str) -> set[str] | None:
    """Head file names the manifest in ``directory`` references; None if it can't be read or parsed."""
    try:
        with open(os.path.join(directory, _MANIFEST), "rb") as fp:
            heads = json.loads(fp.read()).get("heads")
        return {h["file"] for h in heads.values() if _plain_name(h.get("file"))}
    except FileNotFoundError:
        return set()
    except Exception:                              # noqa: BLE001  (malformed: treat as unknown)
        return None


def _plain_name(f) -> bool:
    return (isinstance(f, str) and bool(f) and f not in (".", "..", _MANIFEST)
            and os.path.basename(f) == f and "\\" not in f and "/" not in f)


def _remove_unreferenced(directory: str, start: float, previous: set[str] | None) -> None:
    """Remove head files no manifest references that are older than ``start`` (best effort).

    Candidates are content-named head files, files the previous manifest named, and stale
    temporary files. If the current manifest can't be parsed, nothing is removed.
    """
    keep = _manifest_files(directory)
    if keep is None:
        return
    previous = {f for f in previous or () if f.endswith((".npz", ".pkl"))}
    now = time.time()
    for f in os.listdir(directory):
        if f in keep or f == _MANIFEST:
            continue
        if _HEAD_FILE.match(f) or f in previous:
            limit = start
        elif _TMP_FILE.match(f):
            limit = now - _TMP_MAX_AGE
        else:
            continue
        full = os.path.join(directory, f)
        try:
            st = os.lstat(full)
            if stat.S_ISREG(st.st_mode) and st.st_mtime < limit:
                os.remove(full)
        except OSError:
            pass


_LOAD_ATTEMPTS = 5
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as fp:
        return fp.read()


def _is_int(x) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def _is_num(x) -> bool:
    return (isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))
            and math.isfinite(x))


def _check_linear(name: str, w, b) -> None:
    if w.ndim != 1 or w.size == 0 or not np.isfinite(w).all():
        raise ValueError(f"Head '{name}': weights must be a non-empty 1-D array of finite numbers; "
                         f"got shape {w.shape}.")
    if np.ndim(b) != 0 or not np.isfinite(b).all():
        raise ValueError(f"Head '{name}': the bias must be one finite number; got shape {np.shape(b)}.")


def _check_manifest(m, where: str) -> None:
    """Reject a manifest that is malformed, has an unknown format or head kind, or has bad numbers."""
    if not isinstance(m, dict):
        raise ValueError(f"Bundle manifest at {where} is not a JSON object.")
    fmt = m.get("format")
    if fmt not in _FORMATS:
        raise ValueError(f"Bundle at {where} has format {fmt!r}; this version reads {list(_FORMATS)}. "
                         f"Upgrade probehead, or export the bundle again.")
    heads = m.get("heads")
    if not heads:
        raise ValueError(f"Bundle at {where} has no heads; export it again from a fitted HeadBank.")
    if not isinstance(heads, dict):
        raise ValueError(f"Bundle at {where}: 'heads' must be an object.")
    if not isinstance(m.get("backbone_key"), str) or not isinstance(m.get("version"), str):
        raise ValueError(f"Bundle at {where}: 'backbone_key' and 'version' must be strings.")
    if fmt == _FORMAT and not (isinstance(m.get("digest"), str) and _HEX64.match(m["digest"])
                               and m["digest"][:12] == m["version"]):
        raise ValueError(f"Bundle at {where} (format 3) needs the full 64-hex 'digest' matching its version.")
    layers = m.get("layers")
    if layers is None:
        layers = [m["layer"]] if "layer" in m else []
    if not isinstance(layers, list) or not all(_is_int(k) for k in layers):
        raise ValueError(f"Bundle at {where}: 'layers' must be a list of integers.")
    for n, h in heads.items():
        if not isinstance(h, dict):
            raise ValueError(f"Head '{n}': manifest entry must be an object.")
        f = h.get("file")
        if not isinstance(f, str) or not _plain_name(f):
            raise ValueError(f"Bundle file name {f!r} must be a plain file name.")
        if h.get("kind") not in _KINDS:
            raise ValueError(f"Head '{n}': unknown head kind {h.get('kind')!r}; "
                             f"known kinds are {list(_KINDS)}.")
        if not isinstance(h.get("task"), str):
            raise ValueError(f"Head '{n}': 'task' must be a string.")
        layer = h.get("layer", m.get("layer"))
        if not _is_int(layer) or layer not in layers:
            raise ValueError(f"Head '{n}': layer {layer!r} is not one of the bundle's layers {layers}.")
        pl = h.get("platt")
        if not isinstance(pl, dict) or not (_is_num(pl.get("a")) and _is_num(pl.get("c"))):
            raise ValueError(f"Head '{n}': Platt parameters must be finite numbers; got {pl!r}.")
        t = h.get("threshold")
        if not _is_num(t) or not 0 <= t <= 1:
            raise ValueError(f"Head '{n}': threshold must be a finite number in [0, 1]; got {t!r}.")
        if fmt == _FORMAT and not (_is_int(h.get("size")) and isinstance(h.get("sha256"), str)
                                   and _HEX64.match(h["sha256"])):
            raise ValueError(f"Head '{n}': format 3 needs 'size' and a 64-hex 'sha256'.")


class _TornRead(ValueError):
    """A read that may have straddled an export: a missing head file or a digest/size mismatch."""


def _read_generation(path: str):
    """Read manifest + head files as one consistent generation. Returns (manifest, blobs, digest).

    Each file is read once and checked on the bytes read. A failure that coincides with the
    manifest having changed (an export replaced the bundle mid-read) restarts from the new manifest.
    """
    mpath = os.path.join(path, _MANIFEST)
    last: Exception | None = None
    for attempt in range(_LOAD_ATTEMPTS):
        if attempt:
            time.sleep(0.05 * attempt)                        # let a concurrent export finish
        raw = _read_bytes(mpath)
        try:
            try:
                m = json.loads(raw)
            except ValueError as e:
                raise ValueError(f"Bundle manifest at {path} is not valid JSON: {e}") from None
            _check_manifest(m, path)
            blobs = {}
            for h in m["heads"].values():
                f = h["file"]
                if f not in blobs:
                    try:
                        blobs[f] = _read_bytes(os.path.join(path, f))
                    except FileNotFoundError:
                        raise _TornRead(f"Bundle at {path}: head file {f} is missing.") from None
            bad = [h["file"] for h in m["heads"].values()
                   if ("size" in h and h["size"] != len(blobs[h["file"]]))
                   or ("sha256" in h and h["sha256"] != hashlib.sha256(blobs[h["file"]]).hexdigest())]
            if m["format"] == "probehead-bundle/1":          # legacy: concatenated files, short hash
                digest = hashlib.sha256()
                for h in m["heads"].values():
                    digest.update(blobs[h["file"]])
                full, ok = None, _bundle_version(m, digest.hexdigest()) == m["version"]
            else:
                full = _content_digest(m, [(h["file"], len(blobs[h["file"]]),
                                            hashlib.sha256(blobs[h["file"]]).hexdigest())
                                           for h in m["heads"].values()])
                ok = full[:12] == m["version"]
                if "digest" in m:                             # format 3 requires it; 2 may have it
                    ok = ok and _hmac.compare_digest(str(m["digest"]), full)
            if bad or not ok:
                raise _TornRead(f"Bundle at {path} does not match its version hash {m['version']}: "
                                f"files were modified or are incomplete.")
            return m, blobs, full
        except ValueError as e:
            last = e
            if _read_bytes(mpath) != raw:                     # replaced while reading
                if attempt + 1 < _LOAD_ATTEMPTS:
                    continue                                  # start over from the new manifest
                raise ValueError(f"Bundle at {path} kept changing while it was being loaded "
                                 f"({_LOAD_ATTEMPTS} attempts); an export is still updating it. "
                                 f"Retry in a moment.") from None
            # Same manifest bytes: a missing file or a digest/size mismatch can still be a replace
            # that went A -> B -> A during the read, so retry before giving up.
            if isinstance(e, _TornRead) and attempt + 1 < _LOAD_ATTEMPTS:
                continue
            raise
    raise last or AssertionError("unreachable")               # pragma: no cover


def _val_auroc(features: Features, data: Dataset, task: str, layer: int, head_cls, sink=None) -> float:
    from .select import _val_scores
    s, y, _ = _val_scores(features.at(layer), data, task, "val", head_cls, sink)
    return auroc(y, s)


def _bundle_version(manifest: dict, file_digest: str) -> str:
    """Hash of the manifest (JSON-normalised, without version/hmac) and all head files."""
    m = json.loads(json.dumps({k: v for k, v in manifest.items() if k not in ("version", "hmac")},
                              default=str))
    return short_hash({"m": m, "w": file_digest})


def _legacy_pooling(manifest: dict) -> str:
    """Format-1 bundles have no pooling field: heads read the whole extracted vector."""
    return (manifest.get("backbone") or {}).get("pooling") or "last"


def _file_entry(path: str, name: str) -> tuple[str, int, str]:
    with open(os.path.join(path, name), "rb") as fp:
        b = fp.read()
    return name, len(b), hashlib.sha256(b).hexdigest()


def _content_digest(manifest: dict, files: list[tuple[str, int, str]]) -> str:
    """Full SHA-256 over the canonical manifest (without version/digest/hmac) and each head file's
    name, length and SHA-256 (length-prefixed, so file boundaries can't shift)."""
    m = json.dumps(json.loads(json.dumps({k: v for k, v in manifest.items()
                                          if k not in ("version", "hmac", "digest")},
                                         default=str)), sort_keys=True).encode()
    h = hashlib.sha256()
    h.update(len(m).to_bytes(8, "big") + m)
    for name, size, hexd in files:
        rec = f"{name}\0{size}\0{hexd}".encode()
        h.update(len(rec).to_bytes(8, "big") + rec)
    return h.hexdigest()


def _sign(key: bytes | str, digest: str) -> str:
    k = key.encode() if isinstance(key, str) else key
    if not k:
        raise ValueError("The HMAC key must not be empty.")
    return _hmac.new(k, digest.encode(), hashlib.sha256).hexdigest()


class _FixedLinear(Head):
    name = "logistic"

    def __init__(self, w, b):
        self.w, self.b = w, float(b)

    def fit(self, *a, **k):
        raise RuntimeError("Loaded heads are read-only; refit with HeadBank.")

    def logit(self, X):
        return np.asarray(X, np.float64) @ self.w + self.b


class Bundle:
    """A loaded, read-only head bank for serving.

    ``bundle.layers`` lists the layers to extract (one forward pass, with the backbone's
    pooling); each head then reads its own layer and pooling.
    """

    def __init__(self, manifest: dict, heads: dict[str, FittedHead]):
        self.manifest, self.heads = manifest, heads
        self.backbone_key = manifest["backbone_key"]
        self.source_pooling = manifest.get("source_pooling") or _legacy_pooling(manifest)
        layers = manifest.get("layers") or ([manifest["layer"]] if "layer" in manifest else [])
        self.layers = [int(k) for k in layers]
        self.version = manifest["version"]

    @property
    def layer(self) -> int:                  # backwards compatible for single-layer bundles
        if len(self.layers) != 1:
            raise AttributeError(f"This bundle reads several layers: {self.layers}")
        return self.layers[0]

    def backbone_kwargs(self, adapter=None) -> dict:
        """Keyword arguments that rebuild the exported backbone: ``ph.Backbone(**bundle.backbone_kwargs())``.

        Needs a bundle exported with ``backbone=``. A bundle made with a LoRA adapter records only the
        adapter's hash: pass the adapter itself, ``bundle.backbone_kwargs(adapter=ph.load_adapter(path))``;
        its hash must equal the recorded one. Passing an adapter for a bundle without one is an error.
        Bundles exported by probehead 0.2.x did not record ``modality`` and ``adapter_options``; for them
        the call succeeds only if the default settings reproduce the recorded backbone key, otherwise
        rebuild the backbone by hand or export again. Check the rebuilt backbone with
        ``bundle.check_backbone(bb)``, which compares the full backbone key.
        """
        b = self.manifest.get("backbone")
        if not b:
            raise ValueError("This bundle has no backbone section; export it with "
                             "bank.export(path, backbone=bb) to record how to rebuild the backbone.")
        if b.get("custom_model_adapter"):
            raise ValueError("This bundle was exported with a custom model adapter object, which can't be "
                             "rebuilt from the manifest; construct the Backbone yourself with "
                             "model_adapter=... and check it with bundle.check_backbone(bb).")
        want = b.get("adapter_hash")
        if want:
            if adapter is None:
                raise ValueError(f"This bundle was exported with a LoRA adapter (hash {want}), which is not "
                                 f"stored in it. Pass it: bundle.backbone_kwargs(adapter=ph.load_adapter("
                                 f"path_to_adapter)).")
            if getattr(adapter, "hash", None) != want:
                raise ValueError(f"The adapter passed has hash {getattr(adapter, 'hash', None)!r}, but this "
                                 f"bundle was fit with adapter {want!r}. Load the adapter it was trained "
                                 f"with.")
        elif adapter is not None:
            raise ValueError("This bundle was exported without a LoRA adapter; don't pass adapter=.")
        modality = b.get("modality")
        kwargs = {"model": b["model"], "prompt": Prompt(**b["prompt"]),
                  "modality": None if modality in (None, AUTO) else modality,
                  "frames": b.get("frames", 6), "pooling": b.get("pooling") or "last",
                  "dtype": b.get("dtype", "bf16"), "revision": b.get("revision"),
                  "adapter_options": copy.deepcopy(b.get("adapter_options") or {})}
        if want:
            kwargs["adapter"] = adapter
        missing = [k for k in ("modality", "adapter_options") if k not in b]
        if missing:
            from .backbone import Backbone
            if Backbone(**kwargs).key != self.backbone_key:
                raise ValueError(f"This bundle's manifest did not record {missing} (exported by an older "
                                 f"probehead), and the default settings do not reproduce its backbone key. "
                                 f"Rebuild the Backbone by hand with the original settings and check it with "
                                 f"bundle.check_backbone(bb), or export the bundle again.")
        return kwargs

    def check_backbone(self, backbone) -> None:
        """Raise ``BackboneMismatch`` unless ``backbone.key`` is the key the bundle was fit on.

        A bundle exported from a backbone whose ``revision`` is not a commit (None, a branch or a tag)
        records the commit it resolved to. That commit is not part of the key, so it is checked here
        separately: once ``backbone`` is loaded, a different resolved commit raises
        ``BackboneMismatch``; before it is loaded the commit is unknown, so a ``UserWarning`` asks
        you to check again after loading.
        """
        check_same(self.backbone_key, backbone.key, f"Bundle {self.version}")
        b = self.manifest.get("backbone") or {}
        recorded = b.get("resolved_revision")
        if recorded and not is_commit(b.get("revision")):
            impl = getattr(backbone, "_impl", None)
            if not getattr(backbone, "_loaded", False) or impl is None:
                warnings.warn(f"Bundle {self.version} was fit on commit {recorded!r} of an unpinned model; "
                              f"this backbone is not loaded yet, so its commit is unchecked. Call "
                              f"check_backbone again after loading, or pin revision={recorded!r}.",
                              stacklevel=2)
                return
            got = getattr(impl, "resolved_revision", None)
            if got is None:
                warnings.warn(f"Bundle {self.version} was fit on commit {recorded!r}, but this backbone "
                              f"does not report which commit it loaded.", stacklevel=2)
            elif got != recorded:
                raise BackboneMismatch(f"Bundle {self.version} was fit on commit {recorded!r} of an "
                                       f"unpinned model, but this backbone loaded commit {got!r}. Pin "
                                       f"revision={recorded!r} to load the same weights.")

    @classmethod
    def load(cls, path: str, allow_pickle: bool = False, *, key: bytes | str | None = None) -> Bundle:
        """Load a bundle and check its files against the version hash (catches corruption and
        accidental edits). With ``key``, also verify the HMAC written by ``export(..., key=)``,
        which rejects edits by anyone without the key. Pickled custom heads can run code when
        loaded, so they need ``allow_pickle=True`` (trusted bundles only).

        The manifest is read once and every head file once; hashes are checked on those bytes and
        the weights are parsed from the same bytes. If an export replaces the bundle while it is
        being read, loading restarts from the new manifest. The result is one complete bundle; if the
        bundle changes repeatedly during the read, loading raises an error asking you to retry.
        Format 3 requires the full digest; formats 1 and 2 are still accepted.
        """
        m, blobs, full = _read_generation(path)
        if key is not None:
            if full is None or "hmac" not in m or not _hmac.compare_digest(str(m["hmac"]), _sign(key, full)):
                raise ValueError(f"Bundle at {path} failed HMAC verification: not signed with this key, "
                                 f"or edited after signing.")
        elif "hmac" in m:
            warnings.warn("This bundle is signed; pass key=... to Bundle.load to verify it.", stacklevel=2)
        heads = {}
        for n, h in m["heads"].items():
            blob = blobs[h["file"]]
            if h["kind"] == "logistic":
                try:
                    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
                        w, b = np.asarray(z["w"], np.float64), np.asarray(z["b"], np.float64)
                except Exception as e:                    # noqa: BLE001
                    raise ValueError(f"Head '{n}': weight file {h['file']} is not a valid weight archive "
                                     f"({type(e).__name__}: {e}).") from None
                _check_linear(n, w, b)
                head = _FixedLinear(w, float(b))
            else:
                if not allow_pickle:
                    raise ValueError(f"Head '{n}' is pickled (a custom head). Unpickling can run code: "
                                     f"pass allow_pickle=True only for bundles you trust.")
                head = pickle.loads(blob)
            layer = h.get("layer", m.get("layer"))
            heads[n] = FittedHead(n, h["task"], head, Platt(float(h["platt"]["a"]), float(h["platt"]["c"]),
                                        str(h["platt"].get("status", "ok"))),
                                  float(h["threshold"]), h.get("threshold_rule"), h.get("info") or {},
                                  int(layer),
                                  h.get("pooling") or m.get("source_pooling") or _legacy_pooling(m))
        return cls(m, heads)

    def predict(self, features, band: float = BORDERLINE, *, unsafe: bool = False) -> dict:
        get_X = _resolve_input(features, self.heads, self.backbone_key, self.source_pooling, unsafe,
                               f"Bundle {self.version}", "Bundle")
        return _predict(self.heads, get_X, band)


@dataclass
class Report:
    split: str
    layers: list[int]
    backbone_key: str
    rows: dict
    band: float = BORDERLINE                 # |p - threshold| < band counts as borderline

    @property
    def layer(self):                         # backwards compatible
        return self.layers[0] if len(self.layers) == 1 else self.layers

    def __str__(self):
        cols = ["n", "base_rate", "layer", "pooling", "auroc", "auroc_ci", "pr_auc", "ece", "threshold",
                "precision", "recall", "f1", "borderline_share"]
        width = {"auroc_ci": 18, "pooling": 10}
        head = f"{self.split} · layers {self.layers} · backbone {self.backbone_key}\n"
        lines = ["head".ljust(14) + " ".join(c.rjust(width.get(c, 10)) for c in cols)]
        for n, r in self.rows.items():
            cells = []
            for c in cols:
                v = r.get(c)
                if c == "auroc_ci":
                    s = "–" if v[0] is None else f"{v[0]:.3f}–{v[1]:.3f}"
                elif v is None:
                    s = "–"
                elif isinstance(v, (int, str)):
                    s = f"{v}"
                else:
                    s = f"{v:.3f}"
                cells.append(s.rjust(width.get(c, 10)))
            lines.append(n.ljust(14) + " ".join(cells))
        return head + "\n".join(lines)

    def to_dict(self):
        return {"split": self.split, "layers": self.layers, "backbone_key": self.backbone_key,
                "band": self.band, "heads": self.rows}
