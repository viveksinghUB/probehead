"""Heads: small models on top of a frozen feature vector.

Any head works if it implements ``fit`` and ``logit`` (a raw score where larger
means more positive); ``info`` is optional, and ``fit`` may return the head or None. The bank
then calibrates, thresholds and evaluates every head the same way, so built-in and custom heads
are compared on equal terms.
"""
from __future__ import annotations

import inspect
from abc import ABC, abstractmethod

import numpy as np
from sklearn.linear_model import LogisticRegression

from .metrics import auroc

# scikit-learn >= 1.10 deprecates C in favour of alpha = 1 / C (same fit); use whichever is current.
_HAS_ALPHA = "alpha" in inspect.signature(LogisticRegression).parameters

DEFAULT_CS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


class Head(ABC):
    name = "head"

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, X_val=None, y_val=None) -> Head:
        """Fit on train; may use (X_val, y_val) to choose its own settings."""

    @abstractmethod
    def logit(self, X: np.ndarray) -> np.ndarray:
        """Raw score per row (any real number)."""

    def info(self) -> dict:
        return {}


class LogisticHead(Head):
    """Standardize -> L2 logistic regression, C chosen on validation AUROC.

    After fitting, standardization is folded into the weights
    (w' = w / sigma, b' = b - sum(w * mu / sigma)), so serving is one dot product.
    """
    name = "logistic"

    def __init__(self, Cs=DEFAULT_CS, max_iter: int = 2000, class_weight=None):
        Cs = tuple(Cs)
        if not Cs or not all(isinstance(c, (int, float, np.integer, np.floating)) and not isinstance(c, bool)
                             and np.isfinite(c) and c > 0 for c in Cs):
            raise ValueError(f"Cs must be a non-empty collection of positive finite numbers; got {Cs!r}.")
        self.Cs, self.max_iter, self.class_weight = Cs, max_iter, class_weight
        self.C = None
        self.w = self.b = None
        self.val_auroc = {}

    def _fit_one(self, Xs, y, C, warm=None):
        m = warm if warm is not None else LogisticRegression(
            max_iter=self.max_iter, tol=1e-4, warm_start=True, class_weight=self.class_weight)
        m.set_params(**({"alpha": 1.0 / C} if _HAS_ALPHA else {"C": C}))
        return m.fit(Xs, y)

    def fit(self, X, y, X_val=None, y_val=None):
        X, y = np.asarray(X, np.float64), np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
            raise ValueError(f"LogisticHead.fit needs X of shape (n, d) and y of shape (n,); got {X.shape} "
                             f"and {y.shape}.")
        if not np.isin(y, (0, 1)).all():
            raise ValueError(f"LogisticHead needs binary labels in {{0, 1}}; "
                             f"got {np.unique(y)[:5].tolist()}.")
        if X_val is not None:
            X_val, y_val = np.asarray(X_val, np.float64), np.asarray(y_val)
            if X_val.ndim != 2 or X_val.shape[1] != X.shape[1]:
                raise ValueError(f"X_val has shape {X_val.shape}; it needs {X.shape[1]} columns like X "
                                 f"(same layer and pooling).")
            if y_val.ndim != 1 or len(y_val) != len(X_val) or not np.isin(y_val, (0, 1)).all():
                raise ValueError("y_val must be 1-D binary labels in {0, 1}, one per row of X_val.")
        if X_val is not None and len(self.Cs) > 1 and len(np.unique(y_val)) < 2:
            raise ValueError("LogisticHead chooses C by validation AUROC, which needs both classes in y_val. "
                             "Use a larger val split, or a single C: LogisticHead(Cs=(0.01,)).")
        if not np.isfinite(X).all():
            raise ValueError("LogisticHead.fit: X contains NaN or infinite values.")
        # Scale each column by its largest magnitude first, so mean and std cannot overflow for huge
        # (finite) features; the scale is folded back into the weights below.
        mag = np.abs(X).max(0) if len(X) else np.ones(X.shape[1])
        mag[~(mag > 0)] = 1.0
        Xn = X / mag
        mu, sd = Xn.mean(0), Xn.std(0)
        # Near-constant columns (absolute std below 1e-8, as before 0.3.1) are left unscaled in the
        # original units: dividing by 1/mag undoes the magnitude scaling for them alone.
        const = sd * mag < 1e-8
        sd[const] = 1.0 / mag[const]
        Xs = (Xn - mu) / sd
        val_auroc = {}                                   # local: nothing from an earlier fit leaks in
        if X_val is not None and len(self.Cs) > 1:
            Xv = (np.asarray(X_val, np.float64) / mag - mu) / sd
            m, coefs = None, {}
            for C in sorted(self.Cs):  # warm-start along the path: small C converges fast
                m = self._fit_one(Xs, y, C, m)
                val_auroc[C] = auroc(y_val, m.decision_function(Xv))
                coefs[C] = (m.coef_[0].copy(), float(m.intercept_[0]))
            C = max(val_auroc, key=val_auroc.get)
            w, b0 = coefs[C]
        else:
            C = self.Cs[len(self.Cs) // 2] if len(self.Cs) > 1 else self.Cs[0]
            m = self._fit_one(Xs, y, C)
            w, b0 = m.coef_[0], float(m.intercept_[0])
        w_out, b_out = (w / sd / mag).astype(np.float64), float(b0 - np.sum(w * mu / sd))
        if not (np.isfinite(w_out).all() and np.isfinite(b_out)):
            raise ValueError("LogisticHead.fit produced non-finite weights: the features span too wide a "
                             "range of magnitudes. Rescale the features.")
        self.C, self.val_auroc, self.w, self.b = C, val_auroc, w_out, b_out  # commit together
        return self

    def logit(self, X):
        return np.asarray(X, np.float64) @ self.w + self.b

    def info(self):
        # At an edge only if a wider grid could help: not when every C scores the same.
        best_at_edge = (len(self.Cs) > 1 and self.C in (min(self.Cs), max(self.Cs))
                        and len(set(self.val_auroc.values())) > 1)
        return {"C": self.C, "C_at_grid_edge": best_at_edge,
                "val_auroc_by_C": {str(k): round(v, 4) for k, v in self.val_auroc.items()}}


class SklearnHead(Head):
    """Wrap a binary scikit-learn classifier with ``decision_function`` or ``predict_proba`` as a head."""
    name = "sklearn"

    def __init__(self, estimator):
        self.est = estimator

    def fit(self, X, y, X_val=None, y_val=None):
        self.est.fit(X, y)
        if not (hasattr(self.est, "decision_function") or hasattr(self.est, "predict_proba")):
            raise TypeError(f"{type(self.est).__name__} has neither decision_function nor predict_proba, so "
                            f"it gives no continuous score to calibrate.")
        return self

    def logit(self, X):
        if hasattr(self.est, "decision_function"):
            z = np.asarray(self.est.decision_function(X), float)
            return z[:, 0] if z.ndim == 2 and z.shape[1] == 1 else z
        p = np.clip(self.est.predict_proba(X)[:, 1], 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p))

    def info(self):
        return {"estimator": type(self.est).__name__}
