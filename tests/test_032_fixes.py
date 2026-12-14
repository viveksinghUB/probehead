import inspect
import warnings

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

import probehead as ph
from probehead import heads as heads_mod
from probehead.adapters.toy import make_toy_dataset
from probehead.features import FeatureCache


def test_cache_write_rejects_values_that_overflow_float32(tmp_path):
    c = FeatureCache(str(tmp_path / "c"), "k", 2, "last")
    with pytest.raises(FloatingPointError, match="too large for float32"):
        c.write(1, ["a"], np.array([[1e300, 1.0]]))
    assert not list((tmp_path / "c").glob("L*.npz")) if (tmp_path / "c").exists() else True
    c.write(1, ["a"], np.array([[1.0, 2.0]]))
    assert c.get(["a"], [1]).at(1).X.tolist() == [[1.0, 2.0]]


def test_cache_write_names_unsupported_dtype(tmp_path):
    c = FeatureCache(str(tmp_path / "c"), "k", 2, "last")
    with pytest.raises(TypeError, match="dtype"):
        c.write(1, ["a"], np.array([["x", "y"]]))
    assert not (tmp_path / "c").exists() or not list((tmp_path / "c").glob("L*.npz"))


class _FirstColumn(ph.LogisticHead):
    def fit(self, X, y, X_val=None, y_val=None):
        return self

    def logit(self, X):
        return np.asarray(X)[:, 0]


def test_evaluate_rejects_non_finite_inputs_with_finite_scores():
    data = make_toy_dataset(900)
    bb = ph.Backbone("toy/causal-tiny", ph.Prompt("q?"), dtype="fp32", pooling="last+mean")
    feats = bb.extract(data, layers=[8], progress=False)
    bank = ph.HeadBank(feats, data, layer=8).add("eligible", head=_FirstColumn())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bank.fit(select_n_boot=50)
    X = feats.at(8).X.copy()
    X[:, -1] = np.nan
    bank.features = ph.Features(feats.ids, {8: X}, feats.backbone_key, feats.num_layers,
                                feats.pooling, feats.source_pooling)
    with pytest.raises(ValueError, match="Head 'eligible'.*NaN or infinite features"):
        bank.evaluate("val", n_boot=10)


def _fit_logistic(**kw):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 6))
    y = (X[:, 0] + 0.5 * rng.normal(size=200) > 0).astype(int)
    h = ph.LogisticHead(Cs=(0.01, 1.0), **kw)
    h.fit(X[:150], y[:150], X[150:], y[150:])
    return h, X


def test_logistic_head_raises_no_C_deprecation():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        _fit_logistic()


def test_alpha_and_C_paths_agree(monkeypatch):
    if "alpha" not in inspect.signature(LogisticRegression).parameters:
        pytest.skip("installed scikit-learn has no alpha")
    monkeypatch.setattr(heads_mod, "_HAS_ALPHA", True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, X = _fit_logistic()
        monkeypatch.setattr(heads_mod, "_HAS_ALPHA", False)
        c, _ = _fit_logistic()
    assert a.C == c.C
    np.testing.assert_allclose(a.logit(X), c.logit(X), rtol=1e-6, atol=1e-8)
