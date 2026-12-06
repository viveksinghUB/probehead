"""The benchmark harness uses the public per-head API and selects like the old code did."""
import os
import sys

import numpy as np
import pytest

import probehead as ph
from probehead.adapters.toy import make_toy_dataset

BENCH = os.path.join(os.path.dirname(__file__), "..", "benchmarks")
if not os.path.exists(os.path.join(BENCH, "common.py")):      # the sdist ships tests, not benchmarks
    pytest.skip("benchmarks/ not present", allow_module_level=True)
sys.path.insert(0, BENCH)
sys.path.insert(0, os.path.dirname(__file__))


def test_evaluate_variants_matches_reference_rule():
    from common import evaluate_variants
    from test_perhead import _reference_choice

    data = make_toy_dataset(900)
    feats = ph.Backbone("toy/causal-tiny", ph.Prompt("q?"), dtype="fp32", pooling="last+mean").extract(
        data, layers=[4, 6, 8], progress=False)
    ev = evaluate_variants(feats, data, ["eligible", "promo"])
    assert set(ev["heads"]) == {"probehead_auto", "full_last", "full_mean", "full_last+mean"}
    for t in ("eligible", "promo"):
        c = ev["choices"][t]
        assert (c["layer"], c["pooling"]) == _reference_choice(feats, data, t, 300)
        n_test = len(data.split_ids("test"))
        assert all(len(ev["probs"][m][t]) == n_test for m in ev["heads"])
        assert np.isfinite(ev["heads"]["probehead_auto"][t]["auroc"])
