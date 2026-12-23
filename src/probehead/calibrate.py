"""Platt calibration and threshold rules. Both are fit on the ``calib`` split."""
from __future__ import annotations

import numbers
from dataclasses import dataclass, field

import numpy as np


def sigmoid(z):
    """Numerically stable logistic function (no overflow for large |z|)."""
    z = np.asarray(z, float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _smoothed_nll(a, c, x, t):
    """Cross-entropy of sigmoid(a*x + c) against soft targets t (stable)."""
    u = a * x + c
    return float(np.sum(np.logaddexp(0.0, u) - t * u))


@dataclass
class Platt:
    """p = sigmoid(a * z + c). ``a`` stretches confidence, ``c`` shifts it."""
    a: float = 1.0
    c: float = 0.0
    # "ok", "constant_scores", "no_positive_relation" or "precision_loss"; not part of equality
    status: str = field(default="ok", compare=False)

    @classmethod
    def fit(cls, z, y) -> Platt:
        """Platt (1999) with smoothed targets: positives aim for (N+ + 1)/(N+ + 2),
        negatives for 1/(N- + 2). Without this, perfectly separated calib data drives
        the slope to infinity and every probability saturates at 0 or 1."""
        z, y = _check_binary(z, y, "Platt.fit")
        n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
        if not n_pos or not n_neg:
            raise ValueError(f"Platt.fit needs both classes; got {n_pos} positive and {n_neg} negative "
                             f"labels.")
        t = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
        z_in = z
        prev = float(y.mean())
        base_c = float(np.log(prev / (1 - prev)))      # intercept that reproduces the class prevalence
        lo_, hi_ = float(z.min()), float(z.max())
        if hi_ == lo_:                             # constant scores carry no ranking information
            import warnings
            warnings.warn("All calib scores are identical; probabilities fall back to the calib base rate.",
                          stacklevel=2)
            return cls(0.0, base_c, "constant_scores")
        with np.errstate(all="ignore"):
            shift = 0.5 * lo_ + 0.5 * hi_          # midrange: cannot overflow, unlike a sum
            z = z - shift
            scale = float(np.max(np.abs(z)))
            if not (np.isfinite(shift) and np.isfinite(scale) and scale > 0):
                raise ValueError("Platt.fit: the scores are too large to centre and scale in float64; "
                                 "check the head and features.")
            z = z / scale                          # |z| <= 1: mean/std stay finite; folded back below
            zm, s = float(z.mean()), float(z.std())
        if not (np.isfinite(zm) and np.isfinite(s)):
            raise ValueError("Platt.fit: could not normalise the scores (non-finite statistics); "
                             "check the head and features.")
        if not s > 0:                              # distinct scores that collapse after scaling
            import warnings
            warnings.warn("Calib scores are too tightly clustered to calibrate; probabilities fall back "
                          "to the calib base rate (constant).", stacklevel=2)
            return cls(0.0, base_c, "constant_scores")
        x = (z - zm) / s                      # fit on a well-scaled input
        # Damped Newton from the base-rate model (a=0): every accepted step lowers the
        # (convex) loss, so the fit can never overshoot into saturated, useless values.
        a, c = 0.0, float(np.log(t.mean() / (1 - t.mean())))
        loss = _smoothed_nll(a, c, x, t)
        for _ in range(200):
            p = sigmoid(a * x + c)
            g = np.array([np.sum((p - t) * x), np.sum(p - t)])
            w = p * (1 - p) + 1e-12
            H = np.array([[np.sum(w * x * x), np.sum(w * x)], [np.sum(w * x), np.sum(w)]])
            step = np.linalg.solve(H + 1e-9 * np.eye(2), g)
            lr = 1.0
            while lr > 1e-8:
                na, nc = a - lr * step[0], c - lr * step[1]
                nl = _smoothed_nll(na, nc, x, t)
                if nl <= loss:
                    break
                lr /= 2
            else:
                break                                # no improving step: converged
            converged = abs(loss - nl) < 1e-12 * max(1.0, abs(loss))
            a, c, loss = na, nc, nl
            if converged or np.abs(lr * step).max() < 1e-10:
                break
        no_relation = False
        if not a > 0:
            # Calibration must never reverse a head's ranking. A non-positive slope means the
            # calib split shows no positive relation between score and label: fall back to the
            # calib base rate while keeping the original order with a vanishing slope.
            import warnings
            warnings.warn("Platt found no positive relation between scores and labels on the calib split; "
                          "probabilities fall back to the calib base rate (ranking kept). Check the head or "
                          "use a larger calib split.", stacklevel=2)
            a, c = 1e-6, base_c
            no_relation = True
        out_a = float(a / s / (scale or 1.0))
        out_c = float(c - a * zm / s) - out_a * shift
        if not (np.isfinite(out_a) and np.isfinite(out_c)):
            raise ValueError("Platt.fit produced non-finite parameters; the scores are too large or too "
                             "tightly clustered to calibrate. Check the head and features.")
        with np.errstate(all="ignore"):
            drift = float(np.max(np.abs(sigmoid(out_a * z_in + out_c) - sigmoid(a * x + c))))
        if not drift <= 1e-6:
            import warnings
            warnings.warn(f"Platt calibration lost precision when folded back to the raw scores "
                          f"(probabilities differ by up to {drift:.2g}): the scores have a large "
                          f"offset relative to their spread. Subtract a constant from the head's "
                          f"scores, or standardise features.",
                          RuntimeWarning, stacklevel=2)
        return cls(out_a, out_c, "no_positive_relation" if no_relation
                   else "precision_loss" if not drift <= 1e-6 else "ok")

    def __call__(self, z):
        return sigmoid(self.a * np.asarray(z, float) + self.c)


def _check_binary(p, y, what: str, pname: str = "scores"):
    p, y = np.asarray(p, float), np.asarray(y)
    if p.ndim != 1 or y.ndim != 1 or len(p) != len(y):
        raise ValueError(f"{what} needs 1-D {pname} and labels of the same length; got shapes {p.shape} "
                         f"and {y.shape}.")
    if not len(p):
        raise ValueError(f"{what} needs at least one row; the calib split is empty.")
    if not np.isfinite(p).all():
        raise ValueError(f"{what}: {int((~np.isfinite(p)).sum())} {pname} are NaN or infinite; "
                         f"check the head and features.")
    if not np.isin(y, (0, 1)).all():
        raise ValueError(f"{what} needs labels in {{0, 1}}; got {np.unique(y)[:5].tolist()}. Drop unlabelled "
                         f"rows (-1) first.")
    return p, y.astype(int)


def _check_probabilities(p) -> None:
    if (p < 0).any() or (p > 1).any():
        raise ValueError(f"choose_threshold needs probabilities in [0, 1]; got range "
                         f"[{p.min():.4g}, {p.max():.4g}]. Pass calibrated probabilities, not logits.")


def normalize_rule(rule):
    """The rule with numpy numbers turned into Python floats, so bundles store numbers, not strings."""
    def num(v):
        ok = isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))
        return float(v) if ok else v
    return {k: num(v) for k, v in rule.items()} if isinstance(rule, dict) else num(rule)


def choose_threshold(p, y, rule="f1") -> float:
    """Turn a rule into a threshold on calibrated probabilities.

    rule: "f1" | "balanced_accuracy" | {"precision": x} | {"recall": x} | float in [0, 1]
    """
    fixed = isinstance(rule, numbers.Real) and not isinstance(rule, (bool, np.bool_))
    if fixed and not (np.isfinite(rule) and 0 <= rule <= 1):
        raise ValueError(f"A fixed threshold must be a probability in [0, 1]; got {rule!r}.")
    if fixed:
        p, y = _check_binary(p, y, "choose_threshold", "probabilities")
        _check_probabilities(p)
        return float(rule)
    if isinstance(rule, dict):
        if len(rule) != 1 or next(iter(rule)) not in ("precision", "recall"):
            raise ValueError(f"A dict threshold rule is {{'precision': x}} or {{'recall': x}}; got {rule!r}.")
        (kind, target), = rule.items()
        if (not isinstance(target, numbers.Real) or isinstance(target, (bool, np.bool_))
                or not (np.isfinite(target) and 0 < target <= 1)):
            raise ValueError(f"The {kind} target must be a number in (0, 1]; got {target!r}.")
    elif rule not in ("f1", "balanced_accuracy"):
        raise ValueError(f"Unknown threshold rule {rule!r}; use 'f1', 'balanced_accuracy', "
                         f"{{'precision': x}}, {{'recall': x}} or a number in [0, 1].")
    p, y = _check_binary(p, y, "choose_threshold", "probabilities")
    _check_probabilities(p)
    # One sort + cumulative counts: for each candidate t (ascending), how many positives and
    # negatives have p >= t. O(n log n) instead of one pass over the data per candidate.
    order = np.argsort(p, kind="stable")
    ps, ys = p[order], y[order]
    cands = np.unique(p)
    below = np.searchsorted(ps, cands, side="left")
    cpos = np.concatenate([[0], np.cumsum(ys == 1)])
    cneg = np.concatenate([[0], np.cumsum(ys == 0)])
    n_pos, n_neg = int(cpos[-1]), int(cneg[-1])
    if not n_pos or (not n_neg and rule == "balanced_accuracy"):
        raise ValueError(f"The threshold rule {rule!r} needs "
                         f"{'both classes' if rule == 'balanced_accuracy' else 'positive labels'}; "
                         f"got {n_pos} positive and {n_neg} negative.")
    tp, fp = n_pos - cpos[below], n_neg - cneg[below]
    fn = n_pos - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
        R = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
    if isinstance(rule, dict):
        hit = np.flatnonzero(P >= target if kind == "precision" else R >= target)
        if not len(hit):
            raise ValueError(f"No threshold reaches {kind} >= {target} on the calib split.")
        # precision: lowest threshold reaching the floor (most recall); recall: highest that holds
        return float(cands[hit[0] if kind == "precision" else hit[-1]])
    if rule == "f1":
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = np.where(P + R > 0, 2 * P * R / np.where(P + R > 0, P + R, 1), 0.0)
    else:
        tn = n_neg - fp
        scores = (tp / n_pos + tn / n_neg) / 2
    first = int(np.argmax(scores >= scores.max() - 1e-12))
    # Ties: every threshold in (cands[first-1], cands[first]] gives the same split on
    # calib. Take the middle of that gap so new data on either side isn't cut off.
    if first == 0:
        return float(cands[0])
    lo, hi = float(cands[first - 1]), float(cands[first])
    mid = (lo + hi) / 2
    return mid if mid > lo else hi              # adjacent floats: the midpoint would admit lo
