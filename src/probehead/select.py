"""Choosing the cut depth, and comparing backbones, with paired bootstrap.

Rule (set before looking at results): a layer passes if the lower end of the
paired 95% interval of AUROC(layer) - AUROC(reference) is >= -margin. The
cheapest passing layer wins.
"""
from __future__ import annotations

import numbers
import warnings
from dataclasses import dataclass

import numpy as np

from .data import Dataset
from .features import Features, FeatureView
from .heads import LogisticHead
from .metrics import auroc, paired_bootstrap


def _val_scores(view: FeatureView, data: Dataset, task: str, split: str, head_factory, sink=None):
    """Fit on train (the head chooses C on val), then score ``split``. Returns (scores, labels, ids)
    for the scored rows. The head's C is always chosen on val; ``split`` only selects which rows are
    scored, so scoring ``test`` or ``calib`` does not influence the fit."""
    def xy(s):
        ids = data.split_ids(s)
        y = data.labels(task, ids)
        keep = [i for i, v in zip(ids, y) if v >= 0]
        return view.rows(keep), y[y >= 0], keep
    Xtr, ytr, _ = xy("train")
    Xva, yva, ids_va = xy("val")
    head = head_factory().fit(Xtr, ytr, Xva if len(yva) else None, yva if len(yva) else None)
    if sink is not None:
        sink[int(view.layer)] = head              # lets the caller keep the fitted candidate
    Xs, ys, ids = (Xva, yva, ids_va) if split == "val" else xy(split)
    return head.logit(Xs), ys, ids


@dataclass
class LayerChoice:
    layer: int
    reference: int
    num_layers: int
    margin: float
    rows: list[dict]

    @property
    def skipped_share(self) -> float:
        return 1 - self.layer / self.num_layers

    def report(self) -> str:
        lines = [f"Reference: layer {self.reference} of {self.num_layers}. "
                 f"Pass rule: paired 95% lower bound of ΔAUROC ≥ −{self.margin}.",
                 f"{'layer':>6} {'AUROC':>8} {'ΔAUROC':>9} {'95% interval':>20}  result"]
        for r in self.rows:
            res = "reference" if r["layer"] == self.reference else ("pass" if r["passes"] else "fail")
            mark = "  ← chosen" if r["layer"] == self.layer else ""
            lines.append(f"{r['layer']:>6} {r['auroc']:>8.4f} {r['delta']:>+9.4f} "
                         f"{r['lo']:>+9.4f} … {r['hi']:>+8.4f}  {res}{mark}")
        lines.append(f"Chosen layer {self.layer}: skips {self.num_layers - self.layer} of "
                     f"{self.num_layers} decoder layers ({self.skipped_share:.0%}).")
        return "\n".join(lines)

    def __str__(self):
        return self.report()


def select_layer(features: Features, data: Dataset, task: str, *, margin: float = 0.005,
                 reference: int | None = None, split: str = "val", n_boot: int = 1000,
                 head_factory=LogisticHead, seed: int = 0, allow_held_out: bool = False,
                 _fitted: dict | None = None) -> LayerChoice:
    """Cheapest extracted layer whose val AUROC is no worse than the reference's (paired bootstrap).

    Every head is fit on train with C chosen on val; ``split`` only picks the rows that are scored.
    ``reference`` defaults to the deepest *extracted* layer, which is the full model only if
    ``features.num_layers`` was extracted (a warning says so otherwise). Choosing a layer on
    ``test`` or ``calib`` leaks those labels into a model choice, so it needs ``allow_held_out=True``.
    """
    if split in ("test", "calib") and not allow_held_out:
        raise ValueError(f"select_layer(split='{split}') chooses a layer on held-out labels, which makes "
                         f"'{split}' numbers optimistic. Use split='val', or pass allow_held_out=True.")
    layers = [int(k) for k in features.available_layers]
    if isinstance(margin, (bool, np.bool_)) or not isinstance(margin, numbers.Real) \
            or not np.isfinite(margin) or margin < 0:
        raise ValueError(f"margin must be a finite number >= 0; got {margin!r}.")
    if isinstance(n_boot, (bool, np.bool_)) or not isinstance(n_boot, numbers.Integral) or n_boot < 1:
        raise ValueError(f"n_boot must be a positive integer; got {n_boot!r}.")
    if reference is not None and (isinstance(reference, (bool, np.bool_))
                                  or not isinstance(reference, numbers.Integral)):
        raise ValueError(f"reference must be an integer layer or None; got {reference!r}.")
    ref = max(layers) if reference is None else int(reference)
    if ref not in layers:
        raise ValueError(f"reference layer {ref} was not extracted; have {layers}")
    if reference is None and features.num_layers not in layers:
        warnings.warn(f"Reference is layer {ref}, the deepest extracted, not the full model "
                      f"({features.num_layers} layers). Extract layer {features.num_layers} to compare "
                      f"against full depth.", stacklevel=2)
    s_ref, y, _ = _val_scores(features.at(ref), data, task, split, head_factory, _fitted)
    rows = []
    for k in layers:
        s_k = s_ref if k == ref else _val_scores(features.at(k), data, task, split, head_factory, _fitted)[0]
        mean, lo, hi = (0.0, 0.0, 0.0) if k == ref else paired_bootstrap(y, s_k, s_ref, n=n_boot, seed=seed)
        rows.append({"layer": k, "auroc": auroc(y, s_k), "delta": mean, "lo": lo, "hi": hi,
                     "passes": k == ref or lo >= -margin})
    chosen = min(r["layer"] for r in rows if r["passes"])
    return LayerChoice(int(chosen), ref, int(features.num_layers), margin, rows)


@dataclass
class Comparison:
    names: tuple[str, str]
    auroc: tuple[float, float]
    delta: float
    lo: float
    hi: float
    split: str = "val"

    def __str__(self):
        a, b = self.names
        if self.split in ("val", "train"):
            verdict = (f"selection diagnostic on '{self.split}' (not a held-out test; "
                       f"{'A' if self.lo > 0 else 'B'} ranks higher, interval excludes 0)"
                       if self.lo > 0 or self.hi < 0 else
                       f"selection diagnostic on '{self.split}' (not a held-out test; interval includes 0)")
        else:
            verdict = ("A is better" if self.lo > 0 else "B is better" if self.hi < 0
                       else "no clear difference")
        return (f"{a}: AUROC {self.auroc[0]:.4f} · {b}: {self.auroc[1]:.4f} · "
                f"Δ(A−B) {self.delta:+.4f} [{self.lo:+.4f}, {self.hi:+.4f}] → {verdict}")


def compare(a: FeatureView, b: FeatureView, data: Dataset, task: str, *, names=("A", "B"),
            split: str = "val", n_boot: int = 1000, head_factory=LogisticHead,
            seed: int = 0) -> Comparison:
    """Same head recipe on two feature sets (e.g. frozen base vs base + LoRA),
    scored on the same records with a paired bootstrap. Heads are fit on train with C chosen
    on val; ``split`` only picks the scored rows, so ``split="test"`` is a fair final comparison."""
    sa, y, ids_a = _val_scores(a, data, task, split, head_factory)
    sb, yb, ids_b = _val_scores(b, data, task, split, head_factory)
    if ids_a != ids_b or not np.array_equal(y, yb):
        raise ValueError("compare() needs both feature sets to cover the same labelled records.")
    mean, lo, hi = paired_bootstrap(y, sa, sb, n=n_boot, seed=seed)
    return Comparison(tuple(names), (auroc(y, sa), auroc(y, sb)), mean, lo, hi, split)
