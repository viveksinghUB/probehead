"""Cached hidden states, keyed by backbone.

``Features`` holds, for each requested layer, one vector per record: the hidden
state of the last prompt token after that many decoder layers. Because the
decoder is causal, layer k's vector is exactly what a k-layer model would
produce, so one pass gives every candidate cut depth.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass

import numpy as np

from .ids import check_same


@dataclass
class FeatureView:
    """Features at one layer: the input to heads."""
    X: np.ndarray            # (n, d), float32
    ids: list[str]
    layer: int
    backbone_key: str

    def rows(self, ids: list[str]) -> np.ndarray:
        pos = {i: n for n, i in enumerate(self.ids)}
        missing = [i for i in ids if i not in pos]
        if missing:
            raise KeyError(f"{len(missing)} ids have no features, e.g. {missing[:3]}")
        return self.X[[pos[i] for i in ids]]


@dataclass
class Features:
    ids: list[str]
    layers: dict[int, np.ndarray]   # layer -> (n, d)
    backbone_key: str
    num_layers: int                 # total decoder layers in the full model

    def at(self, layer: int) -> FeatureView:
        if layer not in self.layers:
            raise KeyError(f"Layer {layer} not extracted; have {sorted(self.layers)}")
        return FeatureView(self.layers[layer], self.ids, layer, self.backbone_key)

    @property
    def available_layers(self) -> list[int]:
        return sorted(self.layers)

    # ---------- cache (thin wrappers over FeatureCache) ----------
    def save(self, cache_dir: str) -> str:
        c = FeatureCache(cache_dir, self.backbone_key, self.num_layers)
        for k, X in self.layers.items():
            c.write(k, self.ids, X)
        return c.dir

    @classmethod
    def load(cls, cache_dir: str, backbone_key: str, layers: list[int] | None = None) -> Features | None:
        """All cached rows present in every requested layer (default: all cached layers)."""
        c = FeatureCache(cache_dir, backbone_key)
        if not c.exists():
            return None
        layers = layers or c.layers()
        if not layers or any(k not in c.layers() for k in layers):
            return None
        common = set.intersection(*(set(c.ids(k)) for k in layers))
        ids = [i for i in c.ids(layers[0]) if i in common]
        return c.get(ids, layers)

    def subset(self, ids: list[str], layers: list[int]) -> Features:
        pos = {i: n for n, i in enumerate(self.ids)}
        idx = [pos[i] for i in ids]
        return Features(list(ids), {k: self.layers[k][idx] for k in layers},
                        self.backbone_key, self.num_layers)


class FeatureCache:
    """On-disk cache: one file per layer (``L{k}.npz`` holding ``ids`` and ``X``).

    Writes merge with what is already there (a union of rows; new rows win), and
    every file is written to a temp file and atomically renamed, so an interrupted
    save never leaves a truncated cache.
    """

    def __init__(self, cache_dir: str, backbone_key: str, num_layers: int | None = None):
        self.dir = os.path.join(cache_dir, backbone_key)
        self.key = backbone_key
        self._num_layers = num_layers
        self._loaded: dict[int, tuple[list[str], np.ndarray]] = {}

    # ---- metadata
    def exists(self) -> bool:
        return os.path.exists(os.path.join(self.dir, "meta.json"))

    def _meta(self) -> dict:
        with open(os.path.join(self.dir, "meta.json")) as f:
            meta = json.load(f)
        check_same(self.key, meta["backbone_key"], "Feature cache")
        return meta

    @property
    def num_layers(self) -> int:
        return self._num_layers or self._meta()["num_layers"]

    def layers(self) -> list[int]:
        if not os.path.isdir(self.dir):
            return []
        return sorted(int(f[1:-4]) for f in os.listdir(self.dir) if f.startswith("L") and f.endswith(".npz"))

    # ---- rows
    def _read(self, k: int) -> tuple[list[str], np.ndarray]:
        if k not in self._loaded:
            path = os.path.join(self.dir, f"L{k}.npz")
            if not os.path.exists(path):
                self._loaded[k] = ([], np.zeros((0, 0), np.float32))
            else:
                with np.load(path, allow_pickle=False) as z:
                    self._loaded[k] = ([str(i) for i in z["ids"]], z["X"])
        return self._loaded[k]

    def ids(self, k: int) -> list[str]:
        return self._read(k)[0]

    def missing(self, ids: list[str], layers: list[int]) -> list[str]:
        """Ids lacking a row in at least one of ``layers`` (input order kept)."""
        have = [set(self.ids(k)) for k in layers]
        return [i for i in ids if not all(i in h for h in have)]

    def get(self, ids: list[str], layers: list[int]) -> Features:
        out = {}
        for k in layers:
            kid, X = self._read(k)
            pos = {i: n for n, i in enumerate(kid)}
            out[k] = X[[pos[i] for i in ids]]
        return Features(list(ids), out, self.key, self.num_layers)

    def write(self, k: int, ids: list[str], X: np.ndarray) -> None:
        os.makedirs(self.dir, exist_ok=True)
        if not self.exists():
            _atomic_write(os.path.join(self.dir, "meta.json"),
                          lambda f: f.write(json.dumps({"backbone_key": self.key,
                                                        "num_layers": self.num_layers}).encode()))
        old_ids, old_X = self._read(k)
        new_pos = {i: n for n, i in enumerate(ids)}
        keep = [n for n, i in enumerate(old_ids) if i not in new_pos]      # new rows win
        all_ids = [old_ids[n] for n in keep] + list(ids)
        all_X = np.concatenate([old_X[keep], X]) if keep else np.asarray(X, np.float32)
        _atomic_write(os.path.join(self.dir, f"L{k}.npz"),
                      lambda f: np.savez(f, ids=np.array(all_ids, dtype=str), X=all_X.astype(np.float32)))
        self._loaded[k] = (all_ids, all_X.astype(np.float32))


def _atomic_write(path: str, write) -> None:
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
