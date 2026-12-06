"""Metrics, calibration error and bootstrap intervals."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def auroc(y, s) -> float:
    return float(roc_auc_score(y, s))


def pr_auc(y, s) -> float:
    return float(average_precision_score(y, s))


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def precision_recall_f1(y, decision):
    y, d = np.asarray(y), np.asarray(decision).astype(bool)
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
    y, s = np.asarray(y), np.asarray(s)
    _check_two_classes(y, "bootstrap_ci")
    vals = [metric(y[idx], s[idx]) for idx in _resamples(y, n, seed)]
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return metric(y, s), float(lo), float(hi)


def paired_bootstrap(y, s_a, s_b, metric=auroc, n: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Distribution of metric(A) - metric(B) on the same resamples.

    Returns (mean_delta, low, high). Pairing cancels the noise both models share
    from easy and hard examples.
    """
    y, s_a, s_b = map(np.asarray, (y, s_a, s_b))
    _check_two_classes(y, "paired_bootstrap")
    d = [metric(y[idx], s_a[idx]) - metric(y[idx], s_b[idx]) for idx in _resamples(y, n, seed)]
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return float(np.mean(d)), float(lo), float(hi)
