"""Platt calibration and threshold rules. Both are fit on the ``calib`` split."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import precision_recall_f1


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


@dataclass
class Platt:
    """p = sigmoid(a * z + c). ``a`` stretches confidence, ``c`` shifts it."""
    a: float = 1.0
    c: float = 0.0

    @classmethod
    def fit(cls, z, y) -> Platt:
        """Platt (1999) with smoothed targets: positives aim for (N+ + 1)/(N+ + 2),
        negatives for 1/(N- + 2). Without this, perfectly separated calib data drives
        the slope to infinity and every probability saturates at 0 or 1."""
        z, y = np.asarray(z, float), np.asarray(y)
        n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
        t = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
        s = z.std()
        if not s > 0:                          # constant scores carry no ranking information
            import warnings
            warnings.warn("All calib scores are identical; probabilities fall back to the base rate.",
                          stacklevel=2)
            return cls(0.0, float(np.log(t.mean() / (1 - t.mean()))))
        x = (z - z.mean()) / s                      # fit on a well-scaled input
        a, c = 1.0, 0.0
        for _ in range(100):                        # Newton's method on 2 parameters
            p = sigmoid(a * x + c)
            g = np.array([np.sum((p - t) * x), np.sum(p - t)])
            w = p * (1 - p) + 1e-12
            H = np.array([[np.sum(w * x * x), np.sum(w * x)], [np.sum(w * x), np.sum(w)]])
            step = np.linalg.solve(H + 1e-9 * np.eye(2), g)
            a, c = a - step[0], c - step[1]
            if np.abs(step).max() < 1e-10:
                break
        if not a > 0:
            # Calibration must never reverse a head's ranking. A non-positive slope means the
            # calib split shows no positive relation between score and label: fall back to the
            # (smoothed) base rate while keeping the original order with a vanishing slope.
            import warnings
            warnings.warn("Platt found no positive relation between scores and labels on the calib split; "
                          "probabilities fall back to the base rate (ranking kept). Check the head or "
                          "use a larger calib split.", stacklevel=2)
            a, c = 1e-6, float(np.log(t.mean() / (1 - t.mean())))
        return cls(float(a / s), float(c - a * z.mean() / s))

    def __call__(self, z):
        return sigmoid(self.a * np.asarray(z, float) + self.c)


def choose_threshold(p, y, rule="f1") -> float:
    """Turn a rule into a threshold on calibrated probabilities.

    rule: "f1" | "balanced_accuracy" | {"precision": x} | {"recall": x} | float
    """
    p, y = np.asarray(p, float), np.asarray(y)
    if isinstance(rule, (int, float)) and not isinstance(rule, bool):
        return float(rule)
    cands = np.unique(p)
    if isinstance(rule, dict):
        (kind, target), = rule.items()
        best = None
        for t in cands:  # ascending
            P, R, _ = precision_recall_f1(y, p >= t)
            if kind == "precision" and P >= target:
                return float(t)  # lowest threshold reaching the precision floor = most recall
            if kind == "recall" and R >= target:
                best = float(t)  # keep raising while recall still holds
        if best is None:
            raise ValueError(f"No threshold reaches {kind} >= {target} on the calib split.")
        return best
    scores = []
    for t in cands:
        d = p >= t
        if rule == "f1":
            s = precision_recall_f1(y, d)[2]
        elif rule == "balanced_accuracy":
            tpr = (d & (y == 1)).sum() / max(1, (y == 1).sum())
            tnr = (~d & (y == 0)).sum() / max(1, (y == 0).sum())
            s = (tpr + tnr) / 2
        else:
            raise ValueError(f"Unknown threshold rule {rule!r}")
        scores.append(s)
    scores = np.asarray(scores)
    first = int(np.argmax(scores >= scores.max() - 1e-12))
    # Ties: every threshold in (cands[first-1], cands[first]] gives the same split on
    # calib. Take the middle of that gap so new data on either side isn't cut off.
    return float(cands[first] if first == 0 else (cands[first - 1] + cands[first]) / 2)
