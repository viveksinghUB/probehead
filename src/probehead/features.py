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
import time
import uuid
from dataclasses import dataclass

import numpy as np

from .ids import check_same

POOLINGS = ("last", "mean", "last+mean")


@dataclass
class FeatureView:
    """Features at one layer (and one pooling): the input to heads."""
    X: np.ndarray            # (n, d), float32
    ids: list[str]
    layer: int
    backbone_key: str
    pooling: str = "last"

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
    pooling: str = "last"           # how these vectors were pooled ("last", "mean", "last+mean")

    def at(self, layer: int) -> FeatureView:
        if layer not in self.layers:
            raise KeyError(f"Layer {layer} not extracted; have {sorted(self.layers)}")
        return FeatureView(self.layers[layer], self.ids, layer, self.backbone_key, self.pooling)

    def pooled(self, pooling: str) -> Features:
        """The same rows with another pooling. A ``last+mean`` read contains all three:
        ``last`` is its first half, ``mean`` its second half (no new forward pass)."""
        if pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}")
        if pooling == self.pooling:
            return self
        if self.pooling != "last+mean":
            raise ValueError(f"These features were extracted with pooling='{self.pooling}'; "
                             f"extract with pooling='last+mean' to get '{pooling}' too.")
        d = next(iter(self.layers.values())).shape[1] // 2
        sl = slice(0, d) if pooling == "last" else slice(d, 2 * d)
        return Features(self.ids, {k: v[:, sl] for k, v in self.layers.items()},
                        self.backbone_key, self.num_layers, pooling)

    @property
    def available_layers(self) -> list[int]:
        return sorted(self.layers)

    # ---------- cache (thin wrappers over FeatureCache) ----------
    def save(self, cache_dir: str, data, *, include_text: bool = True) -> str:
        """Write to a cache that ``extract(cache=...)`` reuses. Rows are keyed by content,
        so ``data`` must be the Dataset these features came from (``include_text`` as in the Prompt)."""
        c = FeatureCache(cache_dir, self.backbone_key, self.num_layers, self.pooling)
        keys = [data.content_key(i, include_text) for i in self.ids]
        for k, X in self.layers.items():
            c.write(k, keys, X)
        return c.dir

    @classmethod
    def load(cls, cache_dir: str, backbone, data, layers: list[int] | None = None) -> Features | None:
        """Cached features for the records of ``data`` (as ``backbone`` would extract them) that
        are present in every requested layer (default: all cached layers). Ids are ``data``'s ids;
        records whose content changed since caching are left out."""
        c = FeatureCache(cache_dir, backbone.key)
        if not c.exists():
            return None
        layers = layers or c.layers()
        if not layers or any(k not in c.layers() for k in layers):
            return None
        keys = {i: data.content_key(i, backbone.prompt.include_text) for i in data.ids}
        have = set(keys.values()) - set(c.missing(list(keys.values()), layers))
        ids = [i for i in data.ids if keys[i] in have]
        if not ids:
            return None
        got = c.get([keys[i] for i in ids], layers)
        return Features(ids, got.layers, got.backbone_key, got.num_layers, got.pooling)

    def subset(self, ids: list[str], layers: list[int]) -> Features:
        pos = {i: n for n, i in enumerate(self.ids)}
        idx = [pos[i] for i in ids]
        return Features(list(ids), {k: self.layers[k][idx] for k in layers},
                        self.backbone_key, self.num_layers, self.pooling)


class FeatureCache:
    """On-disk cache of features, one set of append-only shard files per layer.

    Each ``write`` adds a new uniquely named shard (``L{k}.{time}-{rand}.npz``) through a
    temp file + atomic rename, so an interrupted save never corrupts the cache, two
    processes writing to the same directory never overwrite each other, and checkpoint
    I/O grows linearly with the data. Reading merges all shards (later rows win).
    ``compact`` merges a layer's shards into one file under a lock; ``extract`` calls it only
    once a layer has more than ``COMPACT_AT`` shards, so small incremental runs stay cheap.
    """

    COMPACT_AT = 16

    def __init__(self, cache_dir: str, backbone_key: str, num_layers: int | None = None,
                 pooling: str | None = None):
        self.dir = os.path.join(cache_dir, backbone_key)
        self.key = backbone_key
        self._num_layers = num_layers
        self._pooling = pooling
        self._loaded: dict[int, tuple[tuple, list[str], np.ndarray]] = {}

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

    @property
    def pooling(self) -> str:
        if self._pooling:
            return self._pooling
        return self._meta().get("pooling", "last") if self.exists() else "last"

    def _shards(self, k: int) -> list[str]:
        if not os.path.isdir(self.dir):
            return []
        return sorted(f for f in os.listdir(self.dir) if f.startswith(f"L{k}.") and f.endswith(".npz"))

    def layers(self) -> list[int]:
        if not os.path.isdir(self.dir):
            return []
        return sorted({int(f[1:].split(".")[0]) for f in os.listdir(self.dir)
                       if f.startswith("L") and f.endswith(".npz")})

    # ---- rows
    def _read(self, k: int) -> tuple[list[str], np.ndarray]:
        shards = tuple(self._shards(k))
        if k in self._loaded and self._loaded[k][0] == shards:
            return self._loaded[k][1], self._loaded[k][2]
        pos: dict[str, tuple[int, int]] = {}       # id -> (shard index, row); later shards win
        arrays = []
        for si, name in enumerate(shards):
            try:
                with np.load(os.path.join(self.dir, name), allow_pickle=False) as z:
                    sid, X = [str(i) for i in z["ids"]], z["X"]
            except FileNotFoundError:            # compacted away by another process meanwhile
                return self._read(k)
            arrays.append(X)
            for r, i in enumerate(sid):
                pos[i] = (si, r)
        ids = list(pos)
        X = (np.stack([arrays[si][r] for si, r in pos.values()]).astype(np.float32) if ids
             else np.zeros((0, 0), np.float32))
        self._loaded[k] = (shards, ids, X)
        return ids, X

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
        return Features(list(ids), out, self.key, self.num_layers, self.pooling)

    def write(self, k: int, ids: list[str], X: np.ndarray) -> None:
        """Append rows for layer ``k`` as a new shard (never rewrites existing data)."""
        os.makedirs(self.dir, exist_ok=True)
        if not self.exists():
            _atomic_write(os.path.join(self.dir, "meta.json"),
                          lambda f: f.write(json.dumps({
                              "backbone_key": self.key, "num_layers": self.num_layers,
                              "pooling": self.pooling}).encode()))
        name = f"L{k}.{time.time_ns():020d}-{uuid.uuid4().hex[:8]}.npz"
        _atomic_write(os.path.join(self.dir, name),
                      lambda f: np.savez(f, ids=np.array(list(ids), dtype=str), X=np.asarray(X, np.float32)))

    def compact(self, k: int, *, min_shards: int = 2) -> None:
        """Merge layer ``k``'s shards into one (safe with concurrent writers) when it has at
        least ``min_shards`` of them. Rewrites the layer: O(cache size)."""
        with _DirLock(self.dir):
            shards = self._shards(k)
            if len(shards) < max(2, min_shards):
                return
            ids, X = self._read(k)
            name = f"L{k}.{time.time_ns():020d}-{uuid.uuid4().hex[:8]}.npz"
            _atomic_write(os.path.join(self.dir, name),
                          lambda f: np.savez(f, ids=np.array(ids, dtype=str), X=X))
            for old in shards:                   # only the shards that were merged
                os.remove(os.path.join(self.dir, old))


class _DirLock:
    """Advisory lock on ``<dir>/.lock`` (no-op where fcntl is unavailable)."""

    def __init__(self, d: str):
        self.path = os.path.join(d, ".lock")

    def __enter__(self):
        try:
            import fcntl
        except ImportError:  # pragma: no cover  (Windows)
            self.f = None
            return self
        self.f = open(self.path, "a")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *a):
        if self.f is not None:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_UN)
            self.f.close()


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
