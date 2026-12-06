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
from collections.abc import Iterable
from dataclasses import dataclass, field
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
        ids = [str(r[self.id_col]) for r in self.records]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate values in id column '{self.id_col}'.")
        self._index = {i: n for n, i in enumerate(ids)}
        bad = {r.get(self.split_col) for r in self.records} - set(SPLITS) - {None, ""}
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
        with open(path, newline="") as f:
            return cls(list(csv.DictReader(f)), **kw)

    # ---------- access ----------
    @property
    def ids(self) -> list[str]:
        return [str(r[self.id_col]) for r in self.records]

    def split_ids(self, split: str) -> list[str]:
        return [str(r[self.id_col]) for r in self.records if r.get(self.split_col) == split]

    def labels(self, task: str, ids: list[str]) -> np.ndarray:
        """Binary labels for ``task`` in the order of ``ids``. Missing labels -> -1.

        Accepted: 0/1, True/False, "0"/"1", "true"/"false", "yes"/"no". Missing:
        absent key, None, "", NaN. Anything else raises (heads are binary).
        """
        out = []
        for i in ids:
            out.append(_parse_label(self.records[self._index[i]].get(task), task, i))
        return np.asarray(out, dtype=int)

    def record(self, id_: str) -> dict:
        return self.records[self._index[id_]]

    def counts(self) -> dict[str, int]:
        return {s: len(self.split_ids(s)) for s in SPLITS}

    # ---------- checks ----------
    def check_leakage(self) -> None:
        seen: dict[Any, str] = {}
        for r in self.records:
            g, s = r.get(self.group_col), r.get(self.split_col)
            if s in (None, ""):
                continue
            if g is None:
                raise ValueError(f"Record {r.get(self.id_col)!r} in split '{s}' has no '{self.group_col}'.")
            if g in seen and seen[g] != s:
                raise LeakageError(
                    f"Group '{g}' appears in both '{seen[g]}' and '{s}'. "
                    f"Split by '{self.group_col}' so reposts can't straddle splits."
                )
            seen.setdefault(g, s)


_TRUE = {"1", "1.0", "true", "yes", "y", "t"}
_FALSE = {"0", "0.0", "false", "no", "n", "f"}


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
            f = float(t)
        except ValueError:
            f = None
        if f in (0.0, 1.0):
            return int(f)
    elif isinstance(v, (int, float, np.integer, np.floating)) and float(v) in (0.0, 1.0):
        return int(v)
    raise ValueError(f"Label {v!r} for task '{task}' (record {rid}) is not binary. Heads are yes/no: "
                     f"encode a multi-class label as one 0/1 column per class.")
