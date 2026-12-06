"""HeadBank: many cheap heads on one feature vector, fit the probehead way.

For each head:  train -> fit weights (val chooses settings)
                calib -> Platt calibration + threshold
                test  -> evaluate, ideally once
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import warnings
from dataclasses import dataclass, field

import numpy as np

from .calibrate import Platt, choose_threshold
from .data import Dataset
from .features import Features, FeatureView
from .heads import Head, LogisticHead
from .ids import check_same, short_hash
from .metrics import auroc, bootstrap_ci, ece, pr_auc, precision_recall_f1

BORDERLINE = 0.02


@dataclass
class HeadSpec:
    name: str
    task: str
    head: Head
    threshold_rule: object = "f1"


@dataclass
class FittedHead:
    name: str
    task: str
    head: Head
    platt: Platt
    threshold: float
    threshold_rule: object
    info: dict = field(default_factory=dict)

    def proba(self, X):
        return self.platt(self.head.logit(X))


def _as_view(features, layer):
    if isinstance(features, FeatureView):
        return features
    if isinstance(features, Features):
        if layer is None:
            raise ValueError("Pass layer=... (e.g. from select_layer) when giving a Features object.")
        return features.at(layer)
    raise TypeError("features must be a Features or FeatureView")


def _predict(heads: dict[str, FittedHead], X: np.ndarray, band: float) -> dict:
    out = {}
    for n, fh in heads.items():
        p = fh.proba(X)
        out[n] = {"p": p, "decision": p >= fh.threshold, "margin": p - fh.threshold,
                  "borderline": np.abs(p - fh.threshold) < band, "threshold": fh.threshold}
    if out:
        margins = np.stack([v["margin"] for v in out.values()], 1)
        names = list(out)
        fired = margins >= 0
        out["_policy"] = {
            "any_fired": fired.any(1),
            "top_reason": np.array([names[i] if f.any() else None
                                    for i, f in zip(margins.argmax(1), fired)], dtype=object),
            "soft_or": 1 - np.prod(1 - np.stack([v["p"] for n, v in out.items()], 1), 1),
        }
    return out


class HeadBank:
    def __init__(self, features, data: Dataset, layer: int | None = None):
        self.view = _as_view(features, layer)
        self.data = data
        self.specs: dict[str, HeadSpec] = {}
        self.heads: dict[str, FittedHead] = {}
        self._opened: dict[str, int] = {}

    @property
    def backbone_key(self) -> str:
        return self.view.backbone_key

    # ------------------------------------------------------------ build
    def add(self, name: str, task: str | None = None, head: Head | None = None,
            threshold="f1") -> HeadBank:
        """Add a head. ``task`` = label column (defaults to ``name``)."""
        self.specs[name] = HeadSpec(name, task or name, head or LogisticHead(), threshold)
        return self

    def _xy(self, split, task):
        ids = self.data.split_ids(split)
        y = self.data.labels(task, ids)
        keep = [i for i, v in zip(ids, y) if v >= 0]
        return self.view.rows(keep), y[y >= 0]

    def fit(self, names: list[str] | None = None) -> HeadBank:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*L-BFGS-B.*deprecated.*")
            return self._fit(names)

    def _fit(self, names):
        for n in names or list(self.specs):
            s = self.specs[n]
            Xtr, ytr = self._xy("train", s.task)
            Xva, yva = self._xy("val", s.task)
            Xca, yca = self._xy("calib", s.task)
            for split, y in (("train", ytr), ("val", yva), ("calib", yca)):
                if len(np.unique(y)) < 2:
                    raise ValueError(f"Head '{n}': split '{split}' needs both classes for '{s.task}'.")
            s.head.fit(Xtr, ytr, Xva if len(yva) else None, yva if len(yva) else None)
            platt = Platt.fit(s.head.logit(Xca), yca)
            tau = choose_threshold(platt(s.head.logit(Xca)), yca, s.threshold_rule)
            info = {**s.head.info(), "n_train": int(len(ytr)), "n_val": int(len(yva)),
                    "n_calib": int(len(yca)), "train_base_rate": round(float(ytr.mean()), 4),
                    "calib_base_rate": round(float(yca.mean()), 4)}
            if abs(info["train_base_rate"] - info["calib_base_rate"]) > 0.1:
                warnings.warn(f"Head '{n}': base rate differs between train "
                              f"({info['train_base_rate']}) and calib ({info['calib_base_rate']}). "
                              f"Platt will absorb the shift, but check where the labels came from.",
                              stacklevel=2)
            if info.get("C_at_grid_edge"):
                warnings.warn(f"Head '{n}': best C={info['C']} is at the edge of the grid; widen it.",
                              stacklevel=2)
            self.heads[n] = FittedHead(n, s.task, s.head, platt, tau, s.threshold_rule, info)
        return self

    # ------------------------------------------------------------ use
    def predict(self, features: FeatureView | np.ndarray, band: float = BORDERLINE) -> dict:
        X = self._check_X(features)
        return _predict(self.heads, X, band)

    def _check_X(self, features):
        if isinstance(features, FeatureView):
            check_same(self.backbone_key, features.backbone_key, "This head bank")
            if features.layer != self.view.layer:
                raise ValueError(f"Heads read layer {self.view.layer}, features are layer {features.layer}.")
            return features.X
        return np.asarray(features)

    def evaluate(self, split: str = "test", n_boot: int = 1000) -> Report:
        self._opened[split] = self._opened.get(split, 0) + 1
        if split == "test" and self._opened[split] > 1:
            warnings.warn(f"The test split has been evaluated {self._opened[split]} times. "
                          f"Choices made after looking at test make its numbers optimistic.", stacklevel=2)
        rows = {}
        for n, fh in self.heads.items():
            X, y = self._xy(split, fh.task)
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
                       "auroc": a, "auroc_ci": (lo, hi),
                       "pr_auc": pr, "ece": round(ece(y, p), 4),
                       "threshold": round(fh.threshold, 4), "precision": round(P, 4),
                       "recall": round(R, 4), "f1": round(F, 4),
                       "borderline_share": round(float((np.abs(p - fh.threshold) < BORDERLINE).mean()), 4)}
        return Report(split, self.view.layer, self.backbone_key, rows)

    # ------------------------------------------------------------ export
    def export(self, path: str, backbone=None) -> str:
        """Write a servable bundle: manifest.json + head weights. Returns the version hash."""
        os.makedirs(path, exist_ok=True)
        heads_meta, digest = {}, hashlib.sha256()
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
            with open(os.path.join(path, f), "rb") as fp:
                digest.update(fp.read())
            heads_meta[n] = {"task": fh.task, "file": f, "kind": kind,
                             "platt": {"a": fh.platt.a, "c": fh.platt.c},
                             "threshold": fh.threshold, "threshold_rule": fh.threshold_rule,
                             "info": fh.info}
        manifest = {"format": "probehead-bundle/1", "backbone_key": self.backbone_key,
                    "layer": self.view.layer, "heads": heads_meta}
        if backbone is not None:
            check_same(self.backbone_key, backbone.key, "This head bank")
            resolved = getattr(backbone._impl, "resolved_revision", None) if backbone._impl else None
            if backbone.revision is None and not backbone.model.startswith("toy/"):
                warnings.warn(
                    f"Exporting a bundle for '{backbone.model}' without a pinned revision. The model or its "
                    f"chat template can change on the Hub; pass Backbone(..., revision='<commit>'). "
                    f"The commit "
                    f"used now is recorded as resolved_revision={resolved!r}.", stacklevel=2)
            manifest["backbone"] = {"model": backbone.model, "revision": backbone.revision,
                                    "resolved_revision": resolved,
                                    "adapter_hash": backbone.id.adapter_hash,
                                    "frames": backbone.frames, "dtype": backbone.dtype,
                                    "prompt": backbone.prompt.__dict__}
        manifest["version"] = _bundle_version(manifest, digest.hexdigest())
        with open(os.path.join(path, "manifest.json"), "w") as fp:
            json.dump(manifest, fp, indent=2, default=str)
        return manifest["version"]


def _bundle_version(manifest: dict, file_digest: str) -> str:
    """Hash of the manifest (JSON-normalised, without its version) and all head files."""
    m = json.loads(json.dumps({k: v for k, v in manifest.items() if k != "version"}, default=str))
    return short_hash({"m": m, "w": file_digest})


class _FixedLinear(Head):
    name = "logistic"

    def __init__(self, w, b):
        self.w, self.b = w, float(b)

    def fit(self, *a, **k):
        raise RuntimeError("Loaded heads are read-only; refit with HeadBank.")

    def logit(self, X):
        return np.asarray(X, np.float64) @ self.w + self.b


class Bundle:
    """A loaded, read-only head bank for serving."""

    def __init__(self, manifest: dict, heads: dict[str, FittedHead]):
        self.manifest, self.heads = manifest, heads
        self.backbone_key, self.layer = manifest["backbone_key"], manifest["layer"]
        self.version = manifest["version"]

    @classmethod
    def load(cls, path: str, allow_pickle: bool = False) -> Bundle:
        """Load a bundle. Files are checked against the manifest's version hash.

        Linear heads are plain arrays. Custom heads are pickled, and unpickling can run
        arbitrary code, so they load only with ``allow_pickle=True`` (trusted bundles only).
        """
        with open(os.path.join(path, "manifest.json")) as fp:
            m = json.load(fp)
        digest = hashlib.sha256()
        for h in m["heads"].values():
            if os.path.basename(h["file"]) != h["file"]:
                raise ValueError(f"Bundle file name {h['file']!r} must not contain a path.")
            with open(os.path.join(path, h["file"]), "rb") as fp:
                digest.update(fp.read())
        if _bundle_version(m, digest.hexdigest()) != m["version"]:
            raise ValueError(f"Bundle at {path} does not match its version hash {m['version']}: "
                             f"files were modified or are incomplete.")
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
                                  h["threshold_rule"], h["info"])
        return cls(m, heads)

    def predict(self, features: FeatureView, band: float = BORDERLINE) -> dict:
        if not isinstance(features, FeatureView):
            raise TypeError("Bundle.predict needs a FeatureView so the backbone can be checked.")
        check_same(self.backbone_key, features.backbone_key, f"Bundle {self.version}")
        if features.layer != self.layer:
            raise ValueError(f"Bundle reads layer {self.layer}, features are layer {features.layer}.")
        return _predict(self.heads, features.X, band)


@dataclass
class Report:
    split: str
    layer: int
    backbone_key: str
    rows: dict

    def __str__(self):
        cols = ["n", "base_rate", "auroc", "auroc_ci", "pr_auc", "ece", "threshold",
                "precision", "recall", "f1", "borderline_share"]
        head = f"{self.split} · layer {self.layer} · backbone {self.backbone_key}\n"
        lines = ["head".ljust(14) + " ".join(c.rjust(10 if c != "auroc_ci" else 18) for c in cols)]
        for n, r in self.rows.items():
            cells = []
            for c in cols:
                v = r[c]
                if c == "auroc_ci":
                    s = "–" if v[0] is None else f"{v[0]:.3f}–{v[1]:.3f}"
                elif v is None:
                    s = "–"
                else:
                    s = f"{v}" if isinstance(v, int) else f"{v:.3f}"
                cells.append(s.rjust(10 if c != "auroc_ci" else 18))
            lines.append(n.ljust(14) + " ".join(cells))
        return head + "\n".join(lines)

    def to_dict(self):
        return {"split": self.split, "layer": self.layer, "backbone_key": self.backbone_key,
                "heads": self.rows}
