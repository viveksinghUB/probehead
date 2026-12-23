"""Labelled records (text, images, video, ...) with four splits, each with one job.

- ``train``: fit head weights
- ``val``:   choose settings (layer, regularization C)
- ``calib``: fit Platt calibration and pick thresholds
- ``test``:  report once

Splits must not share a group (e.g. the same media asset reposted), otherwise
scores are inflated. ``Dataset`` checks this when it is built.
"""
from __future__ import annotations

import csv
import hashlib
import os
import pickle
from collections.abc import Iterable
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np

SPLITS = ("train", "val", "calib", "test")


class LeakageError(ValueError):
    """Raised when the same group appears in more than one split."""


@dataclass
class Dataset:
    records: list[dict[str, Any]]
    id_col: str = "id"
    input_col: str = "input"
    text_col: str | None = "text"
    split_col: str = "split"
    group_col: str | None = None
    _index: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        """Check ids, split names and group leakage, and rebuild the id index.

        Runs on construction and again whenever heads are fit, selected, compared or evaluated and
        before ``adapt``, so records edited after loading are checked too."""
        missing = [n for n, r in enumerate(self.records) if _is_missing(r[self.id_col])]
        if missing:
            raise ValueError(f"Missing values in id column '{self.id_col}' (first rows: {missing[:5]}).")
        ids = [str(r[self.id_col]) for r in self.records]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate values in id column '{self.id_col}'.")
        self._index = {i: n for n, i in enumerate(ids)}
        # NaN / "" / None split = not in any split (serving data)
        bad = {s for s in (r.get(self.split_col) for r in self.records) if not _is_missing(s)} - set(SPLITS)
        if bad:
            raise ValueError(f"Unknown split names {bad}; use {SPLITS} (or leave empty for serving data).")
        if self.group_col:
            self.check_leakage()

    # ---------- construction ----------
    @classmethod
    def from_records(cls, records: Iterable[dict], **kw) -> Dataset:
        return cls(list(records), **kw)

    @classmethod
    def from_csv(cls, path: str, **kw) -> Dataset:
        with open(path, newline="", encoding="utf-8-sig") as f:      # also reads files without a BOM
            return cls(list(csv.DictReader(f)), **kw)

    # ---------- access ----------
    @property
    def ids(self) -> list[str]:
        return [str(r[self.id_col]) for r in self.records]

    def split_ids(self, split: str) -> list[str]:
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; use one of {SPLITS}.")
        return [str(r[self.id_col]) for r in self.records
                if not _is_missing(r.get(self.split_col)) and r[self.split_col] == split]

    def labels(self, task: str, ids: list[str]) -> np.ndarray:
        """Binary labels for ``task`` in the order of ``ids``. Missing labels -> -1.

        Accepted: True/False, any number or numeric string exactly equal to 0 or 1, and (in any
        case) "true"/"false", "yes"/"no", "y"/"n", "t"/"f". Missing: absent key, None, NaN, NA, and
        the strings "", "nan", "na", "<na>", "none", "null". Anything else raises (heads are binary).
        """
        out = []
        for i in ids:
            out.append(_parse_label(self.record(i).get(task), task, i))
        return np.asarray(out, dtype=int)

    def content_key(self, id_: str, include_text: bool = True) -> str:
        """``id#hash`` of what the model will read for this record: the input (image/video
        bytes, text, or file path + size + mtime) and, if used, the side text. Cache rows are
        keyed by this, so editing a record or switching ``text_col`` does not reuse stale features.
        Files are not read: one replaced by different content with the same size *and* modification
        time is not noticed (use a fresh cache then)."""
        r = self.record(id_)
        h = hashlib.blake2b(digest_size=12)
        parts = [r.get(self.input_col)]
        if self.text_col and include_text:
            parts.append(r.get(self.text_col))
        if all(_plain_value(v) for v in parts):      # the encoding of 0.3.3 and earlier: caches stay valid
            _hash_value(h, parts[0])
            h.update(b"|text|")
            for v in parts[1:]:
                _hash_value(h, v)
        else:                                        # values that encoding could confuse: length-prefixed
            h.update(b"framed:")
            for v in parts:
                h.update(_framed(v))
        return f"{id_}#{h.hexdigest()}"

    def record(self, id_: str) -> dict:
        id_ = str(id_)
        n = self._index.get(id_)
        if n is None or n >= len(self.records) or str(self.records[n][self.id_col]) != id_:
            self.validate()                          # records were reordered, added or removed
            n = self._index[id_]
        return self.records[n]

    def counts(self) -> dict[str, int]:
        return {s: len(self.split_ids(s)) for s in SPLITS}

    # ---------- checks ----------
    def check_leakage(self) -> None:
        seen: dict[Any, str] = {}
        for r in self.records:
            g, s = r.get(self.group_col), r.get(self.split_col)
            if _is_missing(s):
                continue
            if _is_missing(g):
                raise ValueError(f"Record {r.get(self.id_col)!r} in split '{s}' has no '{self.group_col}'.")
            g = str(g)                               # like ids: 123 and "123" are the same group
            if g in seen and seen[g] != s:
                raise LeakageError(
                    f"Group '{g}' appears in both '{seen[g]}' and '{s}'. "
                    f"Split by '{self.group_col}' so reposts can't straddle splits."
                )
            seen.setdefault(g, s)


_TRUE = {"true", "yes", "y", "t"}
_FALSE = {"false", "no", "n", "f"}


def _is_missing(v) -> bool:
    if v is None or (isinstance(v, str) and v.strip() == ""):
        return True
    if type(v).__name__ in ("NAType", "NaTType"):        # pandas NA / NaT, without importing pandas
        return True
    return isinstance(v, (float, np.floating)) and bool(np.isnan(v))


def _parse_label(v, task, rid) -> int:
    if _is_missing(v):
        return -1
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, str):
        t = v.strip().lower()
        if t in _TRUE:
            return 1
        if t in _FALSE:
            return 0
        if t in ("nan", "na", "<na>", "none", "null"):
            return -1
        try:
            d = Decimal(t)                           # exact: "1e-1000" is not 0
        except InvalidOperation:
            d = None
        if d is not None and d.is_finite() and d in (0, 1):
            return int(d)
    elif isinstance(v, (int, float, np.integer, np.floating)) and v in (0, 1):
        return int(v)
    raise ValueError(f"Label {v!r} for task '{task}' (record {rid}) is not binary. Heads are yes/no: "
                     f"encode a multi-class label as one 0/1 column per class.")


def _plain_value(v) -> bool:
    """Values whose ``_hash_value`` encoding can't be confused with another record's."""
    if _is_missing(v):
        return True
    if isinstance(v, str):
        return "|text|" not in v
    if isinstance(v, np.ndarray):
        return v.dtype != object and v.dtype.names is None
    return hasattr(v, "tobytes") and hasattr(v, "mode") and hasattr(v, "size") and v.mode not in ("P", "PA")


def _framed(v) -> bytes:
    """An unambiguous encoding: containers are counted and every item is length-prefixed."""
    if isinstance(v, np.ndarray) and v.dtype == object:
        kind, items = f"nd{v.shape}", v.ravel().tolist()
    elif isinstance(v, (list, tuple)):
        kind, items = "seq", list(v)
    elif isinstance(v, dict):
        kind, items = "map", [x for k in sorted(v, key=repr) for x in (k, v[k])]
    elif hasattr(v, "convert") and getattr(v, "mode", None) in ("P", "PA"):
        kind, items = "palette", [v.convert("RGBA")]       # the colours, not only the palette indices
    else:
        out: list[bytes] = []
        _hash_value(_Collect(out), v)
        kind, items = "value", None
        body = b"".join(out)
    if items is not None:
        body = b"".join(_framed(x) for x in items)
        kind += str(len(items))
    head = kind.encode()
    return len(head).to_bytes(8, "big") + head + len(body).to_bytes(8, "big") + body


class _Collect:
    """Stands in for a hash object and keeps the bytes instead."""

    def __init__(self, out: list[bytes]):
        self.update = out.append


def _hash_value(h, v) -> None:
    """Feed a record value into a hash: arrays/images by bytes, files by path + size + mtime."""
    if v is None or _is_missing(v):
        h.update(b"<none>")
    elif isinstance(v, np.ndarray):
        h.update(f"nd{v.dtype}{v.shape}".encode())
        h.update(np.ascontiguousarray(v).tobytes())
    elif isinstance(v, (str, os.PathLike)):
        v = os.fspath(v)
        if len(v) < 4096 and os.path.isfile(v):
            st = os.stat(v)
            h.update(f"file:{os.path.abspath(v)}:{st.st_size}:{st.st_mtime_ns}".encode())
        else:
            h.update(b"str:" + v.encode("utf-8", "surrogatepass"))
    elif isinstance(v, (list, tuple)):
        h.update(f"seq{len(v)}".encode())
        for x in v:
            _hash_value(h, x)
    elif hasattr(v, "tobytes") and hasattr(v, "mode") and hasattr(v, "size"):   # PIL image
        h.update(f"img{v.mode}{v.size}".encode())
        h.update(v.tobytes())
    elif hasattr(v, "__array__") or type(v).__module__.split(".")[0] in ("torch", "pandas"):
        a = np.asarray(v.detach().cpu() if hasattr(v, "detach") else v)     # tensors, Series, ...
        h.update(f"nd{a.dtype}{a.shape}".encode())
        h.update(np.ascontiguousarray(a).tobytes() if a.dtype != object else pickle.dumps(a.tolist()))
    elif isinstance(v, (bool, int, float, complex, bytes)):
        h.update(f"{type(v).__name__}:".encode() + (v if isinstance(v, bytes) else repr(v).encode()))
    elif isinstance(v, dict):
        h.update(f"map{len(v)}".encode())
        for k in sorted(v, key=repr):
            _hash_value(h, k)
            _hash_value(h, v[k])
    else:
        try:                                     # exact content, never a truncated repr
            h.update(b"pkl:" + pickle.dumps(v, protocol=4))
        except Exception as e:
            raise TypeError(f"Can't fingerprint a record value of type {type(v).__name__} for the "
                            f"feature cache; use arrays, paths, text or PIL images, or pass cache=None."
                            ) from e
