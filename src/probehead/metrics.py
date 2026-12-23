"""Metrics, calibration error and bootstrap intervals."""
from __future__ import annotations

import math
import numbers

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def auroc(y, s) -> float:
    return float(roc_auc_score(y, s))


def pr_auc(y, s) -> float:
    return float(average_precision_score(y, s))


def _aligned(what: str, y, *scores):
    """Labels in {0, 1} and score arrays as 1-D arrays of one length; raises otherwise."""
    y = np.asarray(y)
    scores = [np.asarray(s) for s in scores]
    if y.ndim != 1 or any(s.shape != y.shape for s in scores):
        raise ValueError(f"{what} needs 1-D arrays of the same length; got shapes "
                         f"{[y.shape, *(s.shape for s in scores)]}.")
    if not len(y):
        raise ValueError(f"{what} needs at least one row.")
    if not np.isin(y, (0, 1)).all():
        raise ValueError(f"{what} needs labels in {{0, 1}}; got {np.unique(y)[:5].tolist()}.")
    return (y, *scores)


def check_count(n, name: str) -> int:
    """A positive integer (Python or numpy), never a bool."""
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, numbers.Integral) or n < 1:
        raise ValueError(f"{name} must be a positive integer; got {n!r}.")
    return int(n)


def _check_alpha(alpha) -> None:
    if (isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, numbers.Real)
            or not math.isfinite(alpha) or not 0 < alpha < 1):
        raise ValueError(f"alpha must be a number strictly between 0 and 1; got {alpha!r}.")


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    bins = check_count(bins, "bins")
    y, p = _aligned("ece", y, p)
    y, p = y.astype(float), p.astype(float)
    if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):
        raise ValueError("ece needs finite probabilities in [0, 1].")
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def precision_recall_f1(y, decision):
    y, d = _aligned("precision_recall_f1", y, decision)
    if not np.isin(d, (0, 1)).all():
        raise ValueError("precision_recall_f1 needs boolean (or 0/1) decisions, not scores.")
    d = d.astype(bool)
    tp = int((d & (y == 1)).sum())
    fp = int((d & (y == 0)).sum())
    fn = int((~d & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _resample_ok(y, idx):
    yy = y[idx]
    return yy.min() != yy.max()


def _check_two_classes(y, what: str) -> None:
    if len(np.unique(y)) < 2:
        raise ValueError(f"{what} needs both classes, but all {len(y)} labels are {np.unique(y).tolist()}.")


def _resamples(y, n, seed):
    """Yield n bootstrap index arrays that contain both classes (bounded attempts)."""
    rng = np.random.default_rng(seed)
    got, tries = 0, 0
    while got < n:
        tries += 1
        if tries > 50 * n + 1000:
            raise RuntimeError("Bootstrap could not draw resamples with both classes; the minority "
                               "class is too rare for a stable interval.")
        idx = rng.integers(0, len(y), len(y))
        if _resample_ok(y, idx):
            got += 1
            yield idx


def bootstrap_ci(y, s, metric=auroc, n: int = 1000, seed: int = 0, alpha: float = 0.05):
    """(point, low, high) for ``metric`` by resampling rows with replacement."""
    n = check_count(n, "n_boot")
    _check_alpha(alpha)
    y, s = _aligned("bootstrap_ci", y, s)
    _check_two_classes(y, "bootstrap_ci")
    vals = [metric(y[idx], s[idx]) for idx in _resamples(y, n, seed)]
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return metric(y, s), float(lo), float(hi)


def paired_bootstrap(y, s_a, s_b, metric=auroc, n: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Distribution of metric(A) - metric(B) on the same resamples.

    Returns (mean_delta, low, high), where mean_delta is the mean over the resamples, not the
    observed difference metric(y, s_a) - metric(y, s_b). Pairing cancels the noise both models share
    from easy and hard examples.
    """
    n = check_count(n, "n_boot")
    _check_alpha(alpha)
    y, s_a, s_b = _aligned("paired_bootstrap", y, s_a, s_b)
    _check_two_classes(y, "paired_bootstrap")
    d = [metric(y[idx], s_a[idx]) - metric(y[idx], s_b[idx]) for idx in _resamples(y, n, seed)]
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return float(np.mean(d)), float(lo), float(hi)
