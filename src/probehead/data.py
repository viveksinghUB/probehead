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
        bad = {r[self.split_col] for r in self.records} - set(SPLITS)
        if bad:
            raise ValueError(f"Unknown split names {bad}; use {SPLITS}.")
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
        return [str(r[self.id_col]) for r in self.records if r[self.split_col] == split]

    def labels(self, task: str, ids: list[str]) -> np.ndarray:
        """Binary labels for ``task`` in the order of ``ids``. Missing labels -> -1."""
        out = []
        for i in ids:
            v = self.records[self._index[i]].get(task, "")
            out.append(-1 if v in ("", None) else int(float(v)))
        return np.asarray(out)

    def record(self, id_: str) -> dict:
        return self.records[self._index[id_]]

    def counts(self) -> dict[str, int]:
        return {s: len(self.split_ids(s)) for s in SPLITS}

    # ---------- checks ----------
    def check_leakage(self) -> None:
        seen: dict[Any, str] = {}
        for r in self.records:
            g, s = r[self.group_col], r[self.split_col]
            if g in seen and seen[g] != s:
                raise LeakageError(
                    f"Group '{g}' appears in both '{seen[g]}' and '{s}'. "
                    f"Split by '{self.group_col}' so reposts can't straddle splits."
                )
            seen.setdefault(g, s)
