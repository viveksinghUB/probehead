import warnings

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier

import probehead as ph
from probehead.adapters.toy import make_toy_dataset

PROMPT = ph.Prompt(question="Is this eligible?")


@pytest.fixture(scope="module")
def data():
    return make_toy_dataset(900)


@pytest.fixture(scope="module")
def bb():
    return ph.Backbone("toy/causal-tiny", PROMPT, dtype="fp32")


@pytest.fixture(scope="module")
def feats(bb, data, tmp_path_factory):
    return bb.extract(data, layers="auto", cache=str(tmp_path_factory.mktemp("cache")), progress=False)


def test_extract_shapes_and_auto_layers(feats, data, bb):
    assert feats.available_layers == ph.auto_layers(8) == [4, 5, 6, 7, 8]
    assert feats.at(8).X.shape == (len(data.ids), 32)
    assert feats.backbone_key == bb.key


def test_cache_reuse(bb, data, tmp_path):
    f1 = bb.extract(data, layers=[4, 8], cache=str(tmp_path), progress=False)
    impl = bb._impl
    calls = []
    orig = impl.readout
    impl.readout = lambda *a, **k: calls.append(1) or orig(*a, **k)
    try:
        f2 = bb.extract(data, layers=[4, 8], cache=str(tmp_path), progress=False)
    finally:
        impl.readout = orig
    assert not calls, "second extract should come entirely from cache"
    np.testing.assert_array_equal(f1.at(8).X, f2.at(8).X)


def test_causal_cut_equals_shallow_model(bb, data):
    """Layer k features from one pass equal a pass that stops at k."""
    recs = [data.record(i) for i in data.ids[:5]]
    impl = bb._impl
    a = impl.readout(recs, PROMPT, frames=6, layers=[4, 8], input_col="input", text_col=None)[4]
    b = impl.readout(recs, PROMPT, frames=6, layers=[4], input_col="input", text_col=None)[4]
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_select_layer(feats, data):
    choice = ph.select_layer(feats, data, "eligible", n_boot=200)
    assert choice.layer in feats.available_layers
    assert "Chosen layer" in choice.report()


def test_bank_fit_evaluate_export_load(feats, data, bb, tmp_path):
    bank = ph.HeadBank(feats, data, layer=6)
    bank.add("eligible")
    bank.add("promo", threshold={"precision": 0.8})
    bank.add("eligible_mlp", task="eligible",
             head=ph.SklearnHead(MLPClassifier((16,), max_iter=500, random_state=0)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bank.fit()
    rep = bank.evaluate("test", n_boot=200)
    assert rep.rows["eligible"]["auroc"] > 0.7, str(rep)
    assert 0 <= rep.rows["eligible"]["ece"] < 0.2
    print("\n" + str(rep))

    version = bank.export(str(tmp_path / "bundle"), backbone=bb)
    bundle = ph.Bundle.load(str(tmp_path / "bundle"), allow_pickle=True)   # has a custom (pickled) head
    assert bundle.version == version
    view = feats.at(6)
    a, b = bank.predict(view), bundle.predict(view)
    for n in ("eligible", "promo", "eligible_mlp"):
        np.testing.assert_allclose(a[n]["p"], b[n]["p"], atol=1e-9)
    assert set(a["_policy"]) == {"any_fired", "top_reason", "soft_or"}


def test_test_split_reopen_warns(feats, data):
    bank = ph.HeadBank(feats, data, layer=8).add("eligible").fit()
    bank.evaluate("test", n_boot=50)
    with pytest.warns(UserWarning, match="evaluated 2 times"):
        bank.evaluate("test", n_boot=50)


def test_backbone_mismatch_is_refused(feats, data, tmp_path):
    bank = ph.HeadBank(feats, data, layer=8).add("eligible").fit()
    bank.export(str(tmp_path / "b"))
    other = ph.Backbone("toy/causal-tiny", ph.Prompt(question="Different question?"), dtype="fp32")
    f_other = other.extract(data, layers=[8], progress=False)
    with pytest.raises(ph.BackboneMismatch):
        bank.predict(f_other.at(8))
    with pytest.raises(ph.BackboneMismatch):
        ph.Bundle.load(str(tmp_path / "b")).predict(f_other.at(8))


def test_adapter_changes_backbone_key(bb, tmp_path):
    d = tmp_path / "adapter"
    d.mkdir()
    (d / "adapter_model.safetensors").write_bytes(b"fake weights")
    ref = ph.load_adapter(str(d))
    bb2 = bb.with_adapter(ref)
    assert bb2.key != bb.key and bb2.id.adapter_hash == ref.hash


def test_adapt_interface(bb, data):
    with pytest.raises(ValueError):
        ph.adapt(bb, data, target="decision+reason")
    with pytest.raises(NotImplementedError):
        ph.adapt(bb, data, target="decision")


def test_compare(feats, data):
    c = ph.compare(feats.at(4), feats.at(8), data, "eligible", names=("L4", "L8"), n_boot=200)
    assert "L4" in str(c)


def test_verify_readout_and_zero_shot(bb, data):
    res = bb.verify_readout(data, "YES", "NO", n=8)
    assert res["passed"] and res["max_abs_diff_with_final_norm"] < 1e-5
    assert res["hidden_state_is"] == "pre-norm"
    p = bb.zero_shot(data, "YES", "NO", ids=data.split_ids("test"))
    assert p.shape == (len(data.split_ids("test")),) and ((p >= 0) & (p <= 1)).all()


def test_leakage_detected():
    recs = [{"id": "1", "input": None, "split": "train", "asset": "x"},
            {"id": "2", "input": None, "split": "test", "asset": "x"}]
    with pytest.raises(ph.LeakageError):
        ph.Dataset.from_records(recs, group_col="asset")


def test_separable_calibration_does_not_saturate():
    """Regression test from the first GPU run: perfectly separable calib data."""
    rng = np.random.default_rng(0)
    z_cal = np.r_[rng.normal(-6, 1, 70), rng.normal(6, 1, 35)]
    y_cal = np.r_[np.zeros(70), np.ones(35)].astype(int)
    pl = ph.Platt.fit(z_cal, y_cal)
    p = pl(z_cal)
    assert 0.9 < p[y_cal == 1].min() < 0.999 and p[y_cal == 0].max() < 0.1
    tau = ph.choose_threshold(p, y_cal, "f1")
    assert p[y_cal == 0].max() < tau < p[y_cal == 1].min()
    # new positives slightly weaker than any calib positive are still caught
    z_new = np.r_[rng.normal(4, 1, 200)]
    assert (pl(z_new) >= tau).mean() > 0.95


def test_threshold_rules():
    p = np.array([0.1, 0.3, 0.6, 0.8, 0.9])
    y = np.array([0, 0, 1, 0, 1])
    assert ph.choose_threshold(p, y, {"precision": 1.0}) == 0.9
    assert ph.choose_threshold(p, y, {"recall": 1.0}) == 0.6
    assert ph.choose_threshold(p, y, 0.42) == 0.42


def test_non_finite_features_raise(data):
    bb = ph.Backbone("toy/causal-tiny", ph.Prompt(question="nan?"), dtype="fp32")
    impl = bb._ensure_loaded()
    orig = impl.readout

    def bad(*a, **k):
        out = orig(*a, **k)
        for v in out.values():
            v[0, 0] = np.nan
        return out

    impl.readout = bad
    with pytest.raises(FloatingPointError, match="fp16 overflow"):
        bb.extract(data, layers=[4], ids=data.ids[:4], progress=False)


def test_interrupted_extract_resumes_from_checkpoint(bb, data, tmp_path):
    impl = bb._impl
    orig, calls = impl.readout, {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 6:
            raise KeyboardInterrupt
        return orig(*a, **k)

    impl.readout = flaky
    with pytest.raises(KeyboardInterrupt):
        bb.extract(data, layers=[8], cache=str(tmp_path), batch_size=4, checkpoint_every=2, progress=False)
    impl.readout = orig
    saved = ph.Features.load(str(tmp_path), bb, data)
    assert saved is not None and len(saved.ids) == 16          # 2 checkpoints x 2 batches x 4
    assert set(saved.ids) <= set(data.ids) and saved.pooling == bb.pooling
    seen = {"n": 0}
    impl.readout = lambda *a, **k: seen.__setitem__("n", seen["n"] + 1) or orig(*a, **k)
    full = bb.extract(data, layers=[8], cache=str(tmp_path), batch_size=4, progress=False)
    impl.readout = orig
    assert seen["n"] == -(-(len(data.ids) - 16) // 4)            # only the missing rows were computed
    fresh = bb.extract(data, layers=[8], batch_size=4, progress=False)
    np.testing.assert_allclose(full.at(8).X, fresh.at(8).X, atol=1e-6)
