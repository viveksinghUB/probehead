"""Heads: small models on top of a frozen feature vector.

Any head works if it implements ``fit`` and ``logit`` (a raw score where larger
means more positive). The bank then calibrates, thresholds and evaluates every
head the same way, so built-in and custom heads are compared on equal terms.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from sklearn.linear_model import LogisticRegression

from .metrics import auroc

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
        self.Cs, self.max_iter, self.class_weight = tuple(Cs), max_iter, class_weight
        self.C = None
        self.w = self.b = None
        self.val_auroc = {}

    def _fit_one(self, Xs, y, C, warm=None):
        m = warm if warm is not None else LogisticRegression(
            max_iter=self.max_iter, tol=1e-4, warm_start=True, class_weight=self.class_weight)
        m.set_params(C=C)
        return m.fit(Xs, y)

    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, np.float64)
        mu, sd = X.mean(0), X.std(0)
        sd[sd < 1e-8] = 1.0
        Xs = (X - mu) / sd
        if X_val is not None and len(self.Cs) > 1:
            Xv = (np.asarray(X_val, np.float64) - mu) / sd
            m, coefs = None, {}
            for C in sorted(self.Cs):  # warm-start along the path: small C converges fast
                m = self._fit_one(Xs, y, C, m)
                self.val_auroc[C] = auroc(y_val, m.decision_function(Xv))
                coefs[C] = (m.coef_[0].copy(), float(m.intercept_[0]))
            self.C = max(self.val_auroc, key=self.val_auroc.get)
        else:
            self.C = self.Cs[len(self.Cs) // 2] if len(self.Cs) > 1 else self.Cs[0]
        if X_val is not None and len(self.Cs) > 1:
            w, b0 = coefs[self.C]
        else:
            m = self._fit_one(Xs, y, self.C)
            w, b0 = m.coef_[0], float(m.intercept_[0])
        self.w = (w / sd).astype(np.float64)
        self.b = float(b0 - np.sum(w * mu / sd))
        return self

    def logit(self, X):
        return np.asarray(X, np.float64) @ self.w + self.b

    def info(self):
        best_at_edge = self.C in (min(self.Cs), max(self.Cs)) and len(self.Cs) > 1
        return {"C": self.C, "C_at_grid_edge": best_at_edge,
                "val_auroc_by_C": {str(k): round(v, 4) for k, v in self.val_auroc.items()}}


class SklearnHead(Head):
    """Wrap any scikit-learn classifier (MLP, gradient boosting, ...) as a head."""
    name = "sklearn"

    def __init__(self, estimator):
        self.est = estimator

    def fit(self, X, y, X_val=None, y_val=None):
        self.est.fit(X, y)
        return self

    def logit(self, X):
        if hasattr(self.est, "decision_function"):
            return np.asarray(self.est.decision_function(X), float)
        p = np.clip(self.est.predict_proba(X)[:, 1], 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p))

    def info(self):
        return {"estimator": type(self.est).__name__}
