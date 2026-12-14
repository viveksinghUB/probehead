"""LogisticHead and Platt give the same results as release 0.2.1 (reference outputs in tests/data)."""
import os
import warnings

import numpy as np

import probehead as ph

REF = np.load(os.path.join(os.path.dirname(__file__), "data", "v021_reference.npz"))


def _cases():
    rng = np.random.default_rng(0)
    n = 600
    base = rng.normal(0, rng.uniform(1, 50, 64), (n, 64))
    y = (base[:, :3].sum(1) + rng.normal(0, 20, n) > 0).astype(int)
    cases = {
        "ordinary": base,
        "massive_dims": np.c_[base, rng.normal(-800, 0.5, (n, 2))],
        "constant_and_1ulp": np.c_[base, np.full(n, 812.0), np.r_[np.full(n - 1, 812.0), 812.0000610]],
        "tiny_scale": np.c_[base, rng.normal(0, 3e-9, (n, 2))],
    }
    return {k: X.astype(np.float32).astype(np.float64) for k, X in cases.items()}, y


def test_platt_matches_release_0_2_1_on_ordinary_scores():
    for k in ("ordinary", "massive_dims", "constant_and_1ulp", "tiny_scale"):
        s, y_val = REF[k + "_valscores"], _cases()[1][400:600]
        np.testing.assert_allclose(ph.Platt.fit(s, y_val)(s), REF[k + "_platt"], rtol=0, atol=1e-9, err_msg=k)


def test_logistic_head_matches_release_0_2_1_including_near_constant_columns():
    cases, y = _cases()
    for k, X in cases.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            h = ph.LogisticHead().fit(X[:400], y[:400], X[400:], y[400:])
        assert h.C == REF[k + "_C"][0], k
        # lbfgs may differ in the last bits across platforms; 1e-6 still catches any change in method
        np.testing.assert_allclose(h.logit(X), REF[k + "_logit"], rtol=0, atol=1e-6, err_msg=k)
