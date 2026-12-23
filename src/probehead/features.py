"""Cached hidden states, keyed by backbone.

``Features`` holds, for each requested layer, one vector per record: the hidden
state of the last prompt token after that many decoder layers. Because the
decoder is causal, layer k's vector is exactly what a k-layer model would
produce, so one pass gives every candidate cut depth.
"""
from __future__ import annotations

import json
import operator
import os
import tempfile
import time
import uuid
import zipfile
from dataclasses import dataclass

import numpy as np

from .ids import BackboneMismatch, check_same

POOLINGS = ("last", "mean", "last+mean")


@dataclass
class FeatureView:
    """Features at one layer (and one pooling): the input to heads."""
    X: np.ndarray            # (n, d), float32
    ids: list[str]
    layer: int
    backbone_key: str
    pooling: str = "last"
    source_pooling: str | None = None    # pooling of the extraction these rows came from
    num_layers: int | None = None        # decoder layers in the full model (None if unknown)

    def __post_init__(self):
        self.layer = check_layer(self.layer)
        _validate_layers({self.layer: self.X}, self.ids, self.pooling, "FeatureView")
        if self.source_pooling is None:
            self.source_pooling = self.pooling
        if self.source_pooling not in POOLINGS:
            raise ValueError(f"source_pooling must be one of {POOLINGS}, got {self.source_pooling!r}")
        if self.num_layers is not None:
            self.num_layers = check_layer(self.num_layers)
            if self.layer > self.num_layers:
                raise ValueError(f"FeatureView holds layer {self.layer} but num_layers={self.num_layers}.")

    def rows(self, ids: list[str]) -> np.ndarray:
        pos = _positions(self.ids)
        missing = [i for i in ids if i not in pos]
        if missing:
            raise KeyError(f"{len(missing)} ids have no features, e.g. {missing[:3]}")
        return self.X[[pos[i] for i in ids]]


@dataclass
class Features:
    """Per-layer feature matrices for a list of ids.

    Shapes, pooling and layer keys are validated on construction, but values are not scanned for
    NaN/inf (that would cost a pass over every array). Reads from a ``FeatureCache`` are checked
    for finite values, and ``extract`` rejects non-finite model output.
    """
    ids: list[str]
    layers: dict[int, np.ndarray]   # layer -> (n, d)
    backbone_key: str
    num_layers: int                 # total decoder layers in the full model
    pooling: str = "last"           # how these vectors were pooled ("last", "mean", "last+mean")
    source_pooling: str | None = None   # pooling of the extraction they came from (default: pooling)

    def __post_init__(self):
        _validate_layers(self.layers, self.ids, self.pooling, "Features")
        normal = {check_layer(k): v for k, v in self.layers.items()}   # numpy ints -> int
        if len(normal) != len(self.layers):
            raise ValueError("Layer keys collide after conversion to int.")
        self.layers = normal
        self.num_layers = check_layer(self.num_layers)
        if normal and max(normal) > self.num_layers:
            raise ValueError(f"Features hold layer {max(normal)} but num_layers={self.num_layers}.")
        if self.source_pooling is None:
            self.source_pooling = self.pooling
        if self.source_pooling not in POOLINGS:
            raise ValueError(f"source_pooling must be one of {POOLINGS}, got {self.source_pooling!r}")

    def at(self, layer: int) -> FeatureView:
        layer = check_layer(layer)
        if layer not in self.layers:
            raise KeyError(f"Layer {layer} not extracted; have {sorted(self.layers)}")
        return FeatureView(self.layers[layer], self.ids, layer, self.backbone_key, self.pooling,
                           self.source_pooling, self.num_layers)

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
        out = {}
        for k, v in self.layers.items():         # split each layer by its own width
            if v.shape[1] % 2:
                raise ValueError(f"Layer {k} has odd width {v.shape[1]}; a 'last+mean' vector is two "
                                 f"equal halves. These features were not pooled 'last+mean'.")
            d = v.shape[1] // 2
            out[k] = v[:, :d] if pooling == "last" else v[:, d:]
        return Features(self.ids, out, self.backbone_key, self.num_layers, pooling, self.source_pooling)

    @property
    def available_layers(self) -> list[int]:
        return sorted(self.layers)

    # ---------- cache (thin wrappers over FeatureCache) ----------
    def save(self, cache_dir: str, data, *, include_text: bool = True) -> str:
        """Write to a cache that ``extract(cache=...)`` reuses. Rows are keyed by content,
        so ``data`` must be the Dataset these features came from (``include_text`` as in the Prompt)."""
        if self.pooling != self.source_pooling:
            raise ValueError(
                f"These are a pooling='{self.pooling}' view of a '{self.source_pooling}' extraction; "
                f"saving them would mix widths into that extraction's cache. Save the original "
                f"Features instead (views are free to recompute with .pooled()).")
        c = FeatureCache(cache_dir, self.backbone_key, self.num_layers, self.pooling)
        keys = [data.content_key(i, include_text) for i in self.ids]
        for k, X in self.layers.items():
            c.write(k, keys, X)
        return c.dir

    @classmethod
    def load(cls, cache_dir: str, backbone, data, layers: list[int] | None = None) -> Features | None:
        """Cached features for the records of ``data`` (as ``backbone`` would extract them) that
        are present in every requested layer (default: all cached layers). Ids are ``data``'s ids;
        records whose content changed since caching are left out.

        The cache is checked against the backbone's pooling (and its depth and hidden size when the
        model is already loaded), so a mislabelled or mixed cache raises instead of loading.
        Rows read here are checked for finite values."""
        depth = getattr(backbone, "full_layers", None)
        c = FeatureCache(cache_dir, backbone.key, depth if isinstance(depth, int) and depth > 0 else None,
                         backbone.pooling)
        if not c.exists():
            return None
        if layers is not None and not len(layers):
            raise ValueError("layers is empty; pass None for all cached layers or at least one layer.")
        layers = c.layers() if layers is None else [check_layer(k) for k in layers]
        if not layers or any(k not in c.layers() for k in layers):
            return None
        hidden = getattr(getattr(backbone, "_impl", None), "hidden_size", None)
        c.check(layers, hidden if isinstance(hidden, int) and hidden > 0 else None)
        keys = {i: data.content_key(i, backbone.prompt.include_text) for i in data.ids}
        have = set(keys.values()) - set(c.missing(list(keys.values()), layers))
        ids = [i for i in data.ids if keys[i] in have]
        if not ids:
            return None
        got = c.get([keys[i] for i in ids], layers)
        return Features(ids, got.layers, got.backbone_key, got.num_layers, got.pooling)

    def subset(self, ids: list[str], layers: list[int]) -> Features:
        layers = [check_layer(k) for k in layers]
        absent = [k for k in layers if k not in self.layers]
        if absent:
            raise KeyError(f"Layers {absent} not extracted; have {self.available_layers}")
        pos = _positions(self.ids)
        idx = [pos[i] for i in ids]
        return Features(list(ids), {k: self.layers[k][idx] for k in layers},
                        self.backbone_key, self.num_layers, self.pooling, self.source_pooling)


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
                 pooling: str | None = None, revision: str | None = None):
        self.dir = os.path.join(cache_dir, backbone_key)
        self.key = backbone_key
        self._num_layers = num_layers
        self._pooling = pooling
        self._revision = revision          # the commit the model resolved to, when it is known
        self._loaded: dict[int, tuple[tuple, list[str], np.ndarray]] = {}

    # ---- metadata
    def exists(self) -> bool:
        return os.path.exists(os.path.join(self.dir, "meta.json"))

    def _meta(self) -> dict:
        with open(os.path.join(self.dir, "meta.json")) as f:
            meta = json.load(f)
        check_same(self.key, meta["backbone_key"], "Feature cache")
        have = meta.get("pooling", "last")
        if have not in POOLINGS:
            raise ValueError(f"Feature cache at {self.dir} has invalid pooling {have!r} in meta.json.")
        if self._pooling and self._pooling != have:
            raise ValueError(f"This cache holds pooling='{have}' features, not '{self._pooling}'. "
                             f"Use a fresh cache_dir for a new extraction with the requested pooling, "
                             f"or save the original extraction and derive the pooling in memory "
                             f"(Features.pooled(...)).")
        n = meta.get("num_layers")
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError(f"Feature cache at {self.dir} has invalid num_layers {n!r} in meta.json.")
        if self._num_layers and self._num_layers != n:
            raise ValueError(f"This cache was built for a {n}-layer model, not {self._num_layers}.")
        commit = meta.get("resolved_revision")
        if commit and self._revision and commit != self._revision:
            raise BackboneMismatch(f"This cache holds features from model commit {commit!r}, but the model "
                                   f"now loaded is commit {self._revision!r}. Pin revision={commit!r}, or "
                                   f"use a fresh cache_dir.")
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
        if len({a.shape[1] for a in arrays if a.ndim == 2 and len(a)}) > 1:
            raise ValueError(f"Cache layer {k} holds shards of different widths; it is corrupt. "
                             f"Use a fresh cache_dir.")
        ids = list(pos)
        X = (np.stack([arrays[si][r] for si, r in pos.values()]).astype(np.float32) if ids
             else np.zeros((0, 0), np.float32))
        if X.size and not np.isfinite(X).all():
            bad = int((~np.isfinite(X).all(1)).sum())
            raise ValueError(f"Feature cache {self.dir} layer {k} holds non-finite values in {bad} "
                             f"row(s); it is corrupt. Delete the cache or use a fresh cache_dir.")
        self._loaded[k] = (shards, ids, X)
        return ids, X

    def _widths(self, k: int) -> set[int]:
        """Feature widths of layer ``k``'s non-empty shards, from their headers only."""
        out = set()
        for name in self._shards(k):
            try:
                with zipfile.ZipFile(os.path.join(self.dir, name)) as z, z.open("X.npy") as f:
                    version = np.lib.format.read_magic(f)
                    read = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                            else np.lib.format.read_array_header_2_0)
                    shape = read(f)[0]
            except FileNotFoundError:            # compacted away meanwhile
                continue
            if len(shape) != 2:
                raise ValueError(f"Cache shard {name} is not 2-D (shape {shape}).")
            if shape[0]:
                out.add(int(shape[1]))
        return out

    def check(self, layers: list[int], unit: int | None = None) -> None:
        """Raise ValueError if the cache's metadata or stored widths are inconsistent.

        Checks pooling / num_layers / backbone key against this cache's expectations, that every
        shard of a layer has the same width, that ``last+mean`` widths are even and, when ``unit``
        (the model's hidden size) is given, that widths are a whole multiple of it (twice it for
        ``last+mean``)."""
        if not self.exists():
            return
        pooling = self._meta().get("pooling", "last")
        for k in layers:
            widths = self._widths(k)
            if len(widths) > 1:
                raise ValueError(f"Cache layer {k} holds shards of different widths {sorted(widths)}; "
                                 f"it is corrupt or was written by mixed poolings. Use a fresh cache_dir.")
            for w in widths:
                step = (2 * unit if pooling == "last+mean" else unit) if unit else (
                    2 if pooling == "last+mean" else 1)
                if w % step:
                    raise ValueError(f"Cache layer {k} has width {w}, which does not fit pooling="
                                     f"'{pooling}'" + (f" with hidden size {unit}" if unit else "")
                                     + ". The cache is corrupt or mislabelled; use a fresh cache_dir.")

    def ids(self, k: int) -> list[str]:
        return self._read(k)[0]

    def missing(self, ids: list[str], layers: list[int]) -> list[str]:
        """Ids lacking a row in at least one of ``layers`` (input order kept)."""
        have = [set(self.ids(k)) for k in layers]
        return [i for i in ids if not all(i in h for h in have)]

    def get(self, ids: list[str], layers: list[int]) -> Features:
        """Rows for ``ids`` at ``layers``; raises if a layer holds non-finite values."""
        out = {}
        for k in layers:
            kid, X = self._read(k)
            pos = {i: n for n, i in enumerate(kid)}
            out[k] = X[[pos[i] for i in ids]]
        return Features(list(ids), out, self.key, self.num_layers, self.pooling)

    def write(self, k: int, ids: list[str], X: np.ndarray) -> None:
        """Append rows for layer ``k`` as a new shard (never rewrites existing data).

        Refuses rows whose pooling or width differs from what the cache already holds (e.g. a
        ``Features.pooled("last")`` view of a ``last+mean`` extraction), so a derived view can
        never be mixed into the original extraction's cache."""
        X = np.asarray(X)
        if X.ndim != 2 or len(X) != len(ids):
            raise ValueError(f"write() needs X of shape (len(ids), d); got {X.shape} for {len(ids)} ids.")
        if self._pooling is not None and self._pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}")
        if X.dtype.kind not in "fiu":
            raise TypeError(f"Layer {k}: features must be a real numeric array; got dtype {X.dtype}. "
                            f"Nothing was written.")
        with np.errstate(over="ignore", invalid="ignore"):
            X = X.astype(np.float32)         # what is stored; finiteness is judged after this conversion
        if not np.isfinite(X).all():
            bad = np.where(~np.isfinite(X).all(1))[0]
            raise FloatingPointError(f"Layer {k}: refusing to write non-finite features (NaN, inf, or "
                                     f"values too large for float32) in rows {[ids[j] for j in bad[:5]]}; "
                                     f"nothing was written.")
        if self.exists():
            self._meta()                     # validates key, pooling and num_layers before any write
        if self.pooling == "last+mean" and X.shape[1] % 2:
            raise ValueError(f"Layer {k}: width {X.shape[1]} is odd, but 'last+mean' vectors are two "
                             f"equal halves; nothing was written to {self.dir}.")
        os.makedirs(self.dir, exist_ok=True)
        with _DirLock(self.dir):             # meta init, width check and publish are one step
            if self.exists():
                self._meta()
            else:
                _atomic_write(os.path.join(self.dir, "meta.json"),
                              lambda f: f.write(json.dumps({
                                  "backbone_key": self.key, "num_layers": self.num_layers,
                                  "pooling": self.pooling,
                                  **({"resolved_revision": self._revision} if self._revision else {}),
                              }).encode()))
            widths = self._widths(k)
            if widths and widths != {X.shape[1]}:
                raise ValueError(f"Layer {k} in this cache has width {sorted(widths)}; refusing to write "
                                 f"width {X.shape[1]}. Use a different cache_dir.")
            name = f"L{k}.{time.time_ns():020d}-{uuid.uuid4().hex[:8]}.npz"
            _atomic_write(os.path.join(self.dir, name),
                          lambda f: np.savez(f, ids=np.array(list(ids), dtype=str),
                                             X=np.asarray(X, np.float32)))

    def compact(self, k: int, *, min_shards: int = 2) -> None:
        """Merge layer ``k``'s shards into one (safe with concurrent writers) when it has at
        least ``min_shards`` of them. Rewrites the layer: O(cache size). Does nothing where the
        directory can't be locked (no ``fcntl``): merging without a lock could drop newer rows."""
        with _DirLock(self.dir) as lock:
            if not lock.held:
                return
            shards = self._shards(k)
            if len(shards) < max(2, min_shards):
                return
            ids, X = self._read(k)
            name = f"L{k}.{time.time_ns():020d}-{uuid.uuid4().hex[:8]}.npz"
            _atomic_write(os.path.join(self.dir, name),
                          lambda f: np.savez(f, ids=np.array(ids, dtype=str), X=X))
            for old in shards:                   # only the shards that were merged
                os.remove(os.path.join(self.dir, old))


def check_layer(k) -> int:
    """A layer number: a positive integer (Python or numpy), never a bool."""
    if isinstance(k, (bool, np.bool_)):
        raise TypeError(f"Layer numbers must be integers, got {k!r}.")
    try:
        k = operator.index(k)
    except TypeError:
        raise TypeError(f"Layer numbers must be integers, got {k!r}.") from None
    if k < 1:
        raise ValueError(f"Layer numbers must be positive, got {k}.")
    return k


def _validate_layers(layers: dict, ids, pooling: str, what: str) -> None:
    if pooling not in POOLINGS:
        raise ValueError(f"pooling must be one of {POOLINGS}, got {pooling!r}")
    _positions(ids)                          # duplicate ids would make rows ambiguous
    for k, X in layers.items():
        check_layer(k)
        if not isinstance(X, np.ndarray) or X.ndim != 2:
            raise ValueError(f"{what}: layer {k} must be a 2-D array, got "
                             f"{getattr(X, 'shape', type(X).__name__)}.")
        if X.shape[0] != len(ids):
            raise ValueError(f"{what}: layer {k} has {X.shape[0]} rows for {len(ids)} ids.")
        if X.shape[1] == 0 and len(ids):
            raise ValueError(f"{what}: layer {k} has zero width.")
        if pooling == "last+mean" and X.shape[1] % 2:
            raise ValueError(f"{what}: layer {k} has odd width {X.shape[1]}; 'last+mean' vectors are "
                             f"two equal halves.")


def _positions(ids) -> dict[str, int]:
    pos = {i: n for n, i in enumerate(ids)}
    if len(pos) != len(ids):
        seen, dup = set(), []
        for i in ids:
            if i in seen:
                dup.append(i)
            seen.add(i)
        raise ValueError(f"{len(ids) - len(pos)} duplicate ids in features, e.g. {dup[:3]}; "
                         f"ids must be unique.")
    return pos


class _DirLock:
    """Advisory lock on ``<dir>/.lock`` (no-op where fcntl is unavailable)."""

    held = False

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
        self.held = True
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
