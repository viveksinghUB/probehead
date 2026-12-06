"""HeadBank: many cheap heads on one forward pass, fit the probehead way.

For each head:  train -> fit weights (val chooses settings: C, and optionally layer/pooling)
                calib -> Platt calibration + threshold
                test  -> evaluate, ideally once

Heads may read different layers and poolings of the same extraction: extract once with
``pooling="last+mean"`` at the layers you need, and every head takes its own slice.
"""
from __future__ import annotations

import copy
import hashlib
import hmac as _hmac
import json
import operator
import os
import pickle
import re
import warnings
from dataclasses import dataclass, field

import numpy as np

from .calibrate import Platt, choose_threshold
from .data import Dataset
from .features import POOLINGS, Features, FeatureView
from .heads import Head, LogisticHead
from .ids import check_same, short_hash
from .metrics import auroc, bootstrap_ci, ece, pr_auc, precision_recall_f1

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
        return features
    if isinstance(features, FeatureView):
        return Features(features.ids, {features.layer: features.X}, features.backbone_key,
                        features.layer, features.pooling)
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
    margins = np.stack([v["margin"] for v in out.values()], 1)
    names = list(out)
    fired = margins >= 0
    return {"any_fired": fired.any(1),
            "top_reason": np.array([names[i] if f.any() else None
                                    for i, f in zip(margins.argmax(1), fired)], dtype=object),
            "soft_or": 1 - np.prod(1 - np.stack([v["p"] for v in out.values()], 1), 1)}


def _predict(heads: dict[str, FittedHead], get_X, band: float) -> dict:
    out = {}
    for n, fh in heads.items():
        p = fh.proba(get_X(fh))
        out[n] = {"p": p, "decision": p >= fh.threshold, "margin": p - fh.threshold,
                  "borderline": np.abs(p - fh.threshold) < band, "threshold": fh.threshold,
                  "layer": fh.layer, "pooling": fh.pooling}
    if out:
        out["_policy"] = _policy(out)
    return out


def _resolve_input(features, heads: dict[str, FittedHead], backbone_key: str, source_pooling: str,
                   unsafe: bool, what: str):
    """Return get_X(head) for prediction, enforcing the backbone/pooling checks."""
    if isinstance(features, (Features, FeatureView)):
        check_same(backbone_key, features.backbone_key, what)
        f = _as_features(features)
        ok = (f.pooling == source_pooling or f.pooling == "last+mean"
              or all(fh.pooling == f.pooling for fh in heads.values()))
        if not ok:
            need = sorted({fh.pooling for fh in heads.values()})
            raise ValueError(f"{what} has heads reading pooling {need}; got pooling='{f.pooling}' features. "
                             f"Extract with pooling='last+mean'.")
        return lambda fh: _slice(f, fh.layer, fh.pooling)
    if not unsafe:
        raise TypeError(f"{what}.predict needs Features or a FeatureView so the backbone, layer and pooling "
                        f"can be checked. Pass unsafe=True to score a raw array (single layer/pooling only).")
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
    chosen by val AUROC at the chosen layer, ties to the cheaper layer).
    """

    def __init__(self, features, data: Dataset, layer: int | None = None):
        self.features = _as_features(features)
        self.data = data
        layer = _as_layer(layer, "HeadBank")
        if layer == AUTO:
            raise ValueError("HeadBank(layer=...) takes an int; use add(..., layer='auto') per head.")
        if layer is None and len(self.features.layers) == 1:
            layer = next(iter(self.features.layers))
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
        return self.features.pooling

    @property
    def view(self) -> FeatureView:          # backwards compatible: the default layer's view
        if self.default_layer is None:
            raise AttributeError("This head bank has no default layer; use bank.features.at(layer).")
        return self.features.pooled(self.features.pooling).at(self.default_layer)

    # ------------------------------------------------------------ build
    def add(self, name: str, task: str | None = None, head: Head | None = None, threshold="f1", *,
            layer: int | str | None = None, pooling: str | None = None) -> HeadBank:
        """Add a head. ``task`` = label column (defaults to ``name``). The head object is
        copied, so one instance can be passed to several ``add`` calls safely."""
        layer = _as_layer(layer, f"Head '{name}'")
        if pooling not in (None, AUTO, *POOLINGS):
            raise ValueError(f"pooling must be one of {POOLINGS}, 'auto' or None")
        if layer is None and self.default_layer is None:
            raise ValueError(f"Head '{name}': pass layer=<int> or 'auto' (or give HeadBank a default layer).")
        if isinstance(layer, int) and layer not in self.features.layers:
            raise ValueError(f"Head '{name}': layer {layer} not in {self.features.available_layers}.")
        self.specs[name] = HeadSpec(name, task or name, copy.deepcopy(head) if head else LogisticHead(),
                                    threshold, layer, pooling)
        return self

    def _ids_y(self, split, task):
        ids = self.data.split_ids(split)
        y = self.data.labels(task, ids)
        keep = [i for i, v in zip(ids, y) if v >= 0]
        return keep, y[y >= 0]

    def _xy(self, split, task, layer, pooling):
        ids, y = self._ids_y(split, task)
        return _slice(self.features, layer, pooling, ids), y

    def _choose(self, s: HeadSpec, select_n_boot: int) -> tuple[int, str, dict]:
        from .select import select_layer

        src = self.features.pooling
        if s.pooling == AUTO:
            if src != "last+mean":
                raise ValueError(f"Head '{s.name}': pooling='auto' needs features extracted with "
                                 f"pooling='last+mean' (these are '{src}').")
            poolings = list(POOLINGS)
        else:
            poolings = [s.pooling or src]
        best, rows = None, {}
        for p in poolings:
            f = self.features.pooled(p)
            factory = lambda: copy.deepcopy(s.head)  # noqa: E731  (same head type the caller asked for)
            if s.layer == AUTO:
                c = select_layer(f, self.data, s.task, n_boot=select_n_boot, head_factory=factory)
                layer, val = c.layer, next(r["auroc"] for r in c.rows if r["layer"] == c.layer)
                rows[p] = c.rows
            else:
                layer = s.layer if s.layer is not None else self.default_layer
                val = _val_auroc(f, self.data, s.task, layer, factory)
            cand = (round(val, 4), -layer, p, layer)
            if best is None or cand[:2] > best[:2]:
                best = cand
        _, _, p, layer = best
        return layer, p, {"selection": {"val_auroc": best[0], "candidates": poolings,
                                        "layer_rows": rows or None}}

    def fit(self, names: list[str] | None = None, *, select_n_boot: int = 1000) -> HeadBank:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*L-BFGS-B.*deprecated.*")
            return self._fit(names, select_n_boot)

    def _fit(self, names, select_n_boot):
        for n in names or list(self.specs):
            s = self.specs[n]
            if s.layer == AUTO or s.pooling == AUTO:
                layer, pooling, sel = self._choose(s, select_n_boot)
            else:
                layer = s.layer if s.layer is not None else self.default_layer
                pooling, sel = s.pooling or self.features.pooling, {}
            Xtr, ytr = self._xy("train", s.task, layer, pooling)
            Xva, yva = self._xy("val", s.task, layer, pooling)
            Xca, yca = self._xy("calib", s.task, layer, pooling)
            for split, y in (("train", ytr), ("val", yva), ("calib", yca)):
                if len(np.unique(y)) < 2:
                    raise ValueError(f"Head '{n}': split '{split}' needs both classes for '{s.task}'.")
            head = copy.deepcopy(s.head)          # never mutate the spec's (or the caller's) object
            head.fit(Xtr, ytr, Xva if len(yva) else None, yva if len(yva) else None)
            platt = Platt.fit(head.logit(Xca), yca)
            tau = choose_threshold(platt(head.logit(Xca)), yca, s.threshold_rule)
            info = {**head.info(), **sel, "n_train": int(len(ytr)), "n_val": int(len(yva)),
                    "n_calib": int(len(yca)), "train_base_rate": round(float(ytr.mean()), 4),
                    "calib_base_rate": round(float(yca.mean()), 4)}
            if abs(info["train_base_rate"] - info["calib_base_rate"]) > 0.1:
                warnings.warn(f"Head '{n}': base rate differs between train "
                              f"({info['train_base_rate']}) and calib ({info['calib_base_rate']}). "
                              f"Platt will absorb the shift, but check where the labels came from.",
                              stacklevel=3)
            if info.get("C_at_grid_edge"):
                warnings.warn(f"Head '{n}': best C={info['C']} is at the edge of the grid; widen it.",
                              stacklevel=3)
            self.heads[n] = FittedHead(n, s.task, head, platt, tau, s.threshold_rule, info, layer, pooling)
        return self

    @property
    def layers(self) -> list[int]:
        """Layers the fitted heads read: extract these (one pass) to serve the bank."""
        return sorted({fh.layer for fh in self.heads.values()})

    # ------------------------------------------------------------ use
    def predict(self, features, band: float = BORDERLINE, *, unsafe: bool = False) -> dict:
        get_X = _resolve_input(features, self.heads, self.backbone_key, self.source_pooling, unsafe,
                               "This head bank")
        return _predict(self.heads, get_X, band)

    def evaluate(self, split: str = "test", n_boot: int = 1000) -> Report:
        self._opened[split] = self._opened.get(split, 0) + 1
        if split == "test" and self._opened[split] > 1:
            warnings.warn(f"The test split has been evaluated {self._opened[split]} times. "
                          f"Choices made after looking at test make its numbers optimistic.", stacklevel=2)
        rows = {}
        for n, fh in self.heads.items():
            X, y = self._xy(split, fh.task, fh.layer, fh.pooling)
            if len(y) == 0:
                warnings.warn(f"Head '{n}': no labelled '{split}' rows; skipped.", stacklevel=2)
                continue
            p = fh.platt(fh.head.logit(X))
            if len(np.unique(y)) < 2:
                warnings.warn(f"Head '{n}': '{split}' has a single class; AUROC/PR-AUC are undefined.",
                              stacklevel=2)
                a = lo = hi = pr = None
            else:
                a, lo, hi = bootstrap_ci(y, p, auroc, n=n_boot)
                a, lo, hi, pr = round(a, 4), round(lo, 4), round(hi, 4), round(pr_auc(y, p), 4)
            P, R, F = precision_recall_f1(y, p >= fh.threshold)
            rows[n] = {"n": int(len(y)), "base_rate": round(float(y.mean()), 4),
                       "layer": fh.layer, "pooling": fh.pooling,
                       "auroc": a, "auroc_ci": (lo, hi),
                       "pr_auc": pr, "ece": round(ece(y, p), 4),
                       "threshold": round(fh.threshold, 4), "precision": round(P, 4),
                       "recall": round(R, 4), "f1": round(F, 4),
                       "borderline_share": round(float((np.abs(p - fh.threshold) < BORDERLINE).mean()), 4)}
        return Report(split, self.layers, self.backbone_key, rows)

    # ------------------------------------------------------------ export
    def export(self, path: str, backbone=None, *, key: bytes | str | None = None) -> str:
        """Write a servable bundle: manifest.json + head weights. Returns the version hash.

        The version hash detects corrupted or edited files. It is not a signature: anyone can
        recompute it. Pass ``key`` (a secret) to add an HMAC that ``Bundle.load(..., key=)``
        verifies, so edits by someone without the key are rejected.
        """
        os.makedirs(path, exist_ok=True)
        heads_meta, files = {}, []
        for idx, (n, fh) in enumerate(self.heads.items()):
            stem = f"{idx:03d}_{re.sub(r'[^A-Za-z0-9_.-]+', '_', n)[:60]}"   # safe for any head name
            if isinstance(fh.head, LogisticHead):
                f = f"{stem}.npz"
                np.savez(os.path.join(path, f), w=fh.head.w, b=np.array(fh.head.b))
                kind = "logistic"
            else:
                f = f"{stem}.pkl"
                with open(os.path.join(path, f), "wb") as fp:
                    pickle.dump(fh.head, fp)
                kind = "pickle"
            files.append(_file_entry(path, f))
            heads_meta[n] = {"task": fh.task, "file": f, "kind": kind, "layer": fh.layer,
                             "pooling": fh.pooling, "platt": {"a": fh.platt.a, "c": fh.platt.c},
                             "threshold": fh.threshold, "threshold_rule": fh.threshold_rule,
                             "info": fh.info}
        manifest = {"format": "probehead-bundle/2", "backbone_key": self.backbone_key,
                    "source_pooling": self.source_pooling, "layers": self.layers, "heads": heads_meta}
        if backbone is not None:
            check_same(self.backbone_key, backbone.key, "This head bank")
            resolved = getattr(backbone._impl, "resolved_revision", None) if backbone._impl else None
            if backbone.revision is None and not backbone.model.startswith("toy/"):
                warnings.warn(
                    f"Exporting a bundle for '{backbone.model}' without a pinned revision. The model or its "
                    f"chat template can change on the Hub; pass Backbone(..., revision='<commit>'). "
                    f"The commit used now is recorded as resolved_revision={resolved!r}.", stacklevel=2)
            manifest["backbone"] = {"model": backbone.model, "revision": backbone.revision,
                                    "resolved_revision": resolved,
                                    "adapter_hash": backbone.id.adapter_hash, "pooling": backbone.pooling,
                                    "frames": backbone.frames, "dtype": backbone.dtype,
                                    "prompt": backbone.prompt.__dict__}
        full = _content_digest(manifest, files)
        manifest["version"] = full[:12]          # short id for display; the full digest is what's checked
        if key is not None:
            manifest["hmac"] = _sign(key, full)
        with open(os.path.join(path, "manifest.json"), "w") as fp:
            json.dump(manifest, fp, indent=2, default=str)
        return manifest["version"]


def _val_auroc(features: Features, data: Dataset, task: str, layer: int, head_cls) -> float:
    from .select import _val_scores
    s, y, _ = _val_scores(features.at(layer), data, task, "val", head_cls)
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
    """Full SHA-256 over the canonical manifest (without version/hmac) and each head file's
    name, length and SHA-256 (length-prefixed, so file boundaries can't shift)."""
    m = json.dumps(json.loads(json.dumps({k: v for k, v in manifest.items() if k not in ("version", "hmac")},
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
        self.layers = [int(k) for k in (manifest.get("layers") or [manifest["layer"]])]
        self.version = manifest["version"]

    @property
    def layer(self) -> int:                  # backwards compatible for single-layer bundles
        if len(self.layers) != 1:
            raise AttributeError(f"This bundle reads several layers: {self.layers}")
        return self.layers[0]

    @classmethod
    def load(cls, path: str, allow_pickle: bool = False, *, key: bytes | str | None = None) -> Bundle:
        """Load a bundle and check its files against the version hash (catches corruption and
        accidental edits). With ``key``, also verify the HMAC written by ``export(..., key=)``,
        which rejects edits by anyone without the key. Pickled custom heads can run code when
        loaded, so they need ``allow_pickle=True`` (trusted bundles only).
        """
        with open(os.path.join(path, "manifest.json")) as fp:
            m = json.load(fp)
        for h in m["heads"].values():
            f = h["file"]
            if not f or f in (".", "..") or os.path.basename(f) != f or "\\" in f:
                raise ValueError(f"Bundle file name {f!r} must be a plain file name.")
        if m.get("format") == "probehead-bundle/1":          # legacy: concatenated files, short hash
            digest = hashlib.sha256()
            for h in m["heads"].values():
                with open(os.path.join(path, h["file"]), "rb") as fp:
                    digest.update(fp.read())
            full, ok = None, _bundle_version(m, digest.hexdigest()) == m["version"]
        else:
            full = _content_digest(m, [_file_entry(path, h["file"]) for h in m["heads"].values()])
            ok = full[:12] == m["version"]
        if not ok:
            raise ValueError(f"Bundle at {path} does not match its version hash {m['version']}: "
                             f"files were modified or are incomplete.")
        if key is not None:
            if full is None or "hmac" not in m or not _hmac.compare_digest(m["hmac"], _sign(key, full)):
                raise ValueError(f"Bundle at {path} failed HMAC verification: not signed with this key, "
                                 f"or edited after signing.")
        elif "hmac" in m:
            warnings.warn("This bundle is signed; pass key=... to Bundle.load to verify it.", stacklevel=2)
        heads = {}
        for n, h in m["heads"].items():
            fpth = os.path.join(path, h["file"])
            if h["kind"] == "logistic":
                with np.load(fpth, allow_pickle=False) as z:
                    head = _FixedLinear(z["w"], z["b"])
            else:
                if not allow_pickle:
                    raise ValueError(f"Head '{n}' is pickled (a custom head). Unpickling can run code: "
                                     f"pass allow_pickle=True only for bundles you trust.")
                with open(fpth, "rb") as fp:
                    head = pickle.load(fp)
            heads[n] = FittedHead(n, h["task"], head, Platt(**h["platt"]), h["threshold"],
                                  h["threshold_rule"], h["info"], int(h.get("layer", m.get("layer"))),
                                  h.get("pooling") or m.get("source_pooling") or _legacy_pooling(m))
        return cls(m, heads)

    def predict(self, features, band: float = BORDERLINE, *, unsafe: bool = False) -> dict:
        get_X = _resolve_input(features, self.heads, self.backbone_key, self.source_pooling, unsafe,
                               f"Bundle {self.version}")
        return _predict(self.heads, get_X, band)


@dataclass
class Report:
    split: str
    layers: list[int]
    backbone_key: str
    rows: dict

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
                "heads": self.rows}
