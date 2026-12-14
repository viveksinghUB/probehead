"""Regression tests for issues found in the pre-release review (one test per finding)."""
import os
import signal

import numpy as np
import pytest

import probehead as ph
from probehead.adapters.toy import make_toy_dataset
from probehead.metrics import bootstrap_ci, paired_bootstrap

PROMPT = ph.Prompt(question="ok?")


@pytest.fixture(scope="module")
def data():
    return make_toy_dataset(400)


def _bb(**kw):
    return ph.Backbone("toy/causal-tiny", PROMPT, dtype="fp32", **kw)


class _Timeout:
    def __init__(self, s):
        self.s = s

    def __enter__(self):
        signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("hung")))
        signal.alarm(self.s)

    def __exit__(self, *a):
        signal.alarm(0)


# 1. bootstrap must never hang ---------------------------------------------------
def test_bootstrap_single_class_raises_instead_of_hanging():
    y = np.zeros(50, int)
    with _Timeout(5), pytest.raises(ValueError, match="both classes"):
        bootstrap_ci(y, np.random.rand(50))
    with _Timeout(5), pytest.raises(ValueError, match="both classes"):
        paired_bootstrap(y, np.random.rand(50), np.random.rand(50))


def test_bootstrap_extremely_rare_class_is_bounded():
    y = np.zeros(2000, int)
    y[0] = 1
    with _Timeout(20):
        try:
            bootstrap_ci(y, np.random.rand(2000), n=200)
        except RuntimeError as e:          # acceptable: a clear error instead of a hang
            assert "too rare" in str(e)


def test_evaluate_single_class_split_warns_and_returns(data):
    for r in data.records:
        if r["split"] == "test":
            r["promo_single"] = 0
        else:
            r["promo_single"] = r["promo"]
    feats = _bb().extract(data, layers=[8], progress=False)
    bank = ph.HeadBank(feats, data, layer=8).add("promo_single").fit()
    with _Timeout(10), pytest.warns(UserWarning, match="single class"):
        rows = bank.evaluate("test", n_boot=50).rows
    assert rows["promo_single"]["auroc"] is None and rows["promo_single"]["ece"] >= 0
    str(bank.evaluate("test", n_boot=10))   # report prints with missing values


# 2. cache key includes adapter options ---------------------------------------------
def test_adapter_options_change_the_key_and_the_cache(data, tmp_path):
    a = ph.Backbone("toy/causal-tiny", PROMPT, dtype="fp32", adapter_options={"seed": 0})
    b = ph.Backbone("toy/causal-tiny", PROMPT, dtype="fp32", adapter_options={"seed": 1})
    assert a.key != b.key
    fa = a.extract(data, layers=[8], ids=data.ids[:20], cache=str(tmp_path), progress=False)
    fb = b.extract(data, layers=[8], ids=data.ids[:20], cache=str(tmp_path), progress=False)
    assert not np.allclose(fa.at(8).X, fb.at(8).X)


# 3. cache keeps the union of rows and layers ------------------------------------------
def test_cache_union_never_discards_work(data, tmp_path):
    bb = _bb()
    ids = data.ids
    bb.extract(data, layers="auto", ids=ids[:200], cache=str(tmp_path), progress=False)
    bb.extract(data, layers=[5], ids=ids[200:300], cache=str(tmp_path), progress=False)
    c = ph.features.FeatureCache(str(tmp_path), bb.key)
    assert c.layers() == [4, 5, 6, 7, 8]
    assert len(c.ids(5)) == 300 and len(c.ids(8)) == 200
    impl, calls = bb._impl, []
    orig = impl.readout
    impl.readout = lambda *a, **k: calls.append(len(a[0])) or orig(*a, **k)
    f = bb.extract(data, layers=[5, 8], ids=ids[:300], cache=str(tmp_path), batch_size=50, progress=False)
    impl.readout = orig
    assert sum(calls) == 100                      # only the 100 rows missing at layer 8
    fresh = bb.extract(data, layers=[5, 8], ids=ids[:300], progress=False)
    np.testing.assert_allclose(f.at(8).X, fresh.at(8).X, atol=1e-6)
    np.testing.assert_allclose(f.at(5).X, fresh.at(5).X, atol=1e-6)


def test_cache_write_is_atomic(data, tmp_path, monkeypatch):
    bb = _bb()
    bb.extract(data, layers=[8], ids=data.ids[:40], cache=str(tmp_path), progress=False)
    before = bb.extract(data, layers=[8], ids=data.ids[:40], cache=str(tmp_path),
                        progress=False).at(8).X.copy()

    def boom(f, **kw):
        f.write(b"partial")
        raise OSError("disk died mid-write")

    monkeypatch.setattr(ph.features.np, "savez", boom)
    with pytest.raises(OSError):
        bb.extract(data, layers=[8], ids=data.ids[:80], cache=str(tmp_path), progress=False)
    monkeypatch.undo()
    impl, calls = bb._impl, []
    orig = impl.readout
    impl.readout = lambda *a, **k: calls.append(1) or orig(*a, **k)
    after = bb.extract(data, layers=[8], ids=data.ids[:40], cache=str(tmp_path), progress=False).at(8).X
    impl.readout = orig
    assert not calls                              # served entirely from the intact cache
    np.testing.assert_array_equal(before, after)  # old file intact, no temp files left
    assert not [f for f in os.listdir(os.path.join(tmp_path, bb.key)) if f.endswith(".tmp")]


# 4. bundles ------------------------------------------------------------------------
def test_bundle_pickle_needs_opt_in_and_tamper_is_detected(data, tmp_path):
    from sklearn.linear_model import LogisticRegression
    feats = _bb().extract(data, layers=[8], progress=False)
    bank = (ph.HeadBank(feats, data, layer=8)
            .add("eligible/v2", task="eligible")                       # '/' in a head name
            .add("custom", task="promo", head=ph.SklearnHead(LogisticRegression(max_iter=500))))
    bank.fit()
    path = str(tmp_path / "b")
    bank.export(path)
    with pytest.raises(ValueError, match="allow_pickle"):
        ph.Bundle.load(path)
    b = ph.Bundle.load(path, allow_pickle=True)
    np.testing.assert_allclose(b.predict(feats.at(8))["eligible/v2"]["p"],
                               bank.predict(feats.at(8))["eligible/v2"]["p"])
    npz = [f for f in os.listdir(path) if f.endswith(".npz")][0]
    with open(os.path.join(path, npz), "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="version hash"):
        ph.Bundle.load(path, allow_pickle=True)


# 5. labels ---------------------------------------------------------------------------
def test_label_parsing():
    recs = [{"id": str(i), "input": None, "split": "train", "y": v}
            for i, v in enumerate([1, 0, float("nan"), None, "", "yes", "False", True, np.int64(1)])]
    d = ph.Dataset.from_records(recs, text_col=None)
    assert d.labels("y", d.ids).tolist() == [1, 0, -1, -1, -1, 1, 0, 1, 1]
    bad = ph.Dataset.from_records([{"id": "a", "input": None, "split": "train", "y": 2}], text_col=None)
    with pytest.raises(ValueError, match="not binary"):
        bad.labels("y", ["a"])


# 6. serving data needs no split ---------------------------------------------------------
def test_dataset_without_split_for_serving(data, tmp_path):
    feats = _bb().extract(data, layers=[8], progress=False)
    bank = ph.HeadBank(feats, data, layer=8).add("eligible").fit()
    bank.export(str(tmp_path / "b"))
    new = ph.Dataset.from_records([{"id": f"n{i}", "input": data.record(data.ids[i])["input"]}
                                   for i in range(3)], text_col=None)
    out = ph.Bundle.load(str(tmp_path / "b")).predict(_bb().extract(new, layers=[8], progress=False).at(8))
    assert out["eligible"]["p"].shape == (3,)


# 7. misc ---------------------------------------------------------------------------------
def test_select_layer_bad_reference(data):
    feats = _bb().extract(data, layers=[4, 8], progress=False)
    with pytest.raises(ValueError, match="reference layer 6"):
        ph.select_layer(feats, data, "eligible", reference=6, n_boot=20)


def test_missing_text_renders_as_question_only():
    assert PROMPT.render(None) == "ok?" and PROMPT.render(float("nan")) == "ok?"
    from probehead.adapters.hf_text import HFTextAdapter
    assert HFTextAdapter()._clip(None) == "" and HFTextAdapter()._clip(float("nan")) == ""


def test_video_file_sampling_is_streamed_and_even(tmp_path):
    av = pytest.importorskip("av")
    from probehead.adapters.hf_vision import as_media, sample_frames
    path = str(tmp_path / "clip.mp4")
    with av.open(path, "w") as c:
        s = c.add_stream("mpeg4", rate=10)
        s.width, s.height, s.pix_fmt = 32, 32, "yuv420p"
        for i in range(40):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 6, np.uint8), format="rgb24")
            for p in s.encode(frame):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    fr = sample_frames(path, 5)
    assert fr.shape == (5, 32, 32, 3)
    assert fr[0].mean() < fr[-1].mean()          # evenly spaced from start to end
    kind, media = as_media(path, frames=5)
    assert kind == "video" and media.shape[0] == 6  # same even count as array inputs
    kind, media = as_media(np.zeros((40, 32, 32, 3), np.uint8), frames=5)
    assert media.shape[0] == 6


def test_zero_shot_logit_is_exact_and_matches_probability(data):
    bb = _bb()
    ids = data.ids[:20]
    p = bb.zero_shot(data, "YES", "NO", ids=ids)
    z = bb.zero_shot(data, "YES", "NO", ids=ids, logit=True)
    np.testing.assert_allclose(1 / (1 + np.exp(-z.astype(np.float64))), p, atol=1e-6)


def test_platt_never_reverses_ranking():
    rng = np.random.default_rng(1)
    z = rng.normal(size=60)
    y = (z < 0).astype(int)                     # anti-correlated on calib
    with pytest.warns(UserWarning, match="no positive relation"):
        pl = ph.Platt.fit(z, y)
    assert pl.a > 0
    zz = np.linspace(-3, 3, 7)
    p = pl(zz)
    assert np.all(np.diff(p) >= 0) and abs(p.mean() - y.mean()) < 0.05   # order kept, ~base rate


def test_two_cache_writers_never_lose_rows(tmp_path):
    a = ph.features.FeatureCache(str(tmp_path), "k", num_layers=8)
    b = ph.features.FeatureCache(str(tmp_path), "k", num_layers=8)
    assert a.missing(["x", "y"], [8]) == ["x", "y"] and b.missing(["x", "y"], [8]) == ["x", "y"]
    a.write(8, ["x"], np.ones((1, 3)))
    b.write(8, ["y"], np.zeros((1, 3)))             # b never saw a's write
    c = ph.features.FeatureCache(str(tmp_path), "k")
    assert sorted(c.ids(8)) == ["x", "y"]
    a.compact(8)
    assert len(c._shards(8)) == 1 and sorted(c.ids(8)) == ["x", "y"]
    np.testing.assert_array_equal(c.get(["x", "y"], [8]).at(8).X, [[1, 1, 1], [0, 0, 0]])


def test_checkpoint_io_is_append_only(data, tmp_path):
    bb = _bb()
    bb.extract(data, layers=[8], ids=data.ids[:40], cache=str(tmp_path), batch_size=4,
               checkpoint_every=2, progress=False)
    c = ph.features.FeatureCache(str(tmp_path), bb.key)
    assert len(c._shards(8)) == 5 and len(c.ids(8)) == 40   # 4 checkpoints + final flush, appended
    c.compact(8)
    assert len(c._shards(8)) == 1 and len(c.ids(8)) == 40   # explicit compaction merges them


def test_more_missing_label_forms():
    pd = pytest.importorskip("pandas")
    vals = [pd.NA, np.float32("nan"), "1.00", "0.0", "NA", np.bool_(True)]
    recs = [{"id": str(i), "split": "train", "y": v} for i, v in enumerate(vals)]
    d = ph.Dataset.from_records(recs, text_col=None)
    assert d.labels("y", d.ids).tolist() == [-1, -1, 1, 0, -1, 1]


def test_platt_constant_scores_fall_back_to_base_rate():
    with pytest.warns(UserWarning, match="identical"):
        pl = ph.Platt.fit(np.zeros(20), np.array([0] * 15 + [1] * 5))
    # the fallback is the calib split's prevalence (5 of 20), not the smoothed Platt target mean
    assert pl.a == 0 and abs(float(pl(np.array([3.0]))[0]) - 0.25) < 1e-9
    assert pl.status == "constant_scores"


def test_group_missing_on_split_record_is_a_clear_error():
    with pytest.raises(ValueError, match="has no 'asset'"):
        ph.Dataset.from_records([{"id": "1", "split": "train"}], group_col="asset")
    ph.Dataset.from_records([{"id": "1"}], group_col="asset")   # serving rows: fine


def test_cache_recomputes_when_content_or_text_col_changes(tmp_path):
    """Review 3 / F2: same ids, different content or side text -> fresh features, not stale ones."""
    bb = _bb()
    base = make_toy_dataset(60)
    a = bb.extract(base, layers=[8], cache=str(tmp_path), progress=False).at(8).X.copy()
    recs = [dict(r) for r in base.records]
    recs[0]["input"] = recs[0]["input"] + 1.0                       # edit one record under the same id
    edited = ph.Dataset.from_records(recs, text_col=None, group_col="asset")
    impl, calls = bb._impl, []
    orig = impl.readout
    impl.readout = lambda *x, **k: calls.append(len(x[0])) or orig(*x, **k)
    b = bb.extract(edited, layers=[8], cache=str(tmp_path), progress=False).at(8).X
    impl.readout = orig
    assert sum(calls) == 1                                          # only the edited row recomputed
    assert not np.allclose(a[0], b[0]) and np.allclose(a[1:], b[1:])
    with_text = ph.Dataset.from_records([dict(r, caption="buy now") for r in base.records],
                                        text_col="caption", group_col="asset")
    keys_plain = {base.content_key(i) for i in base.ids}
    keys_text = {with_text.content_key(i) for i in with_text.ids}
    assert not keys_plain & keys_text                               # text_col changes every key


def test_nan_split_is_unsplit_and_nan_group_is_an_error():
    nan = float("nan")
    recs = [{"id": "a", "input": "x", "split": nan, "label": 1, "g": "1"},
            {"id": "b", "input": "y", "split": "train", "label": 0, "g": "2"}]
    d = ph.Dataset.from_records(recs, group_col="g")
    assert d.split_ids("train") == ["b"] and recs[0]["split"] is nan     # caller's records untouched
    with pytest.raises(ValueError, match="has no 'g'"):
        ph.Dataset.from_records([{"id": "a", "input": "x", "split": "train", "label": 1, "g": nan},
                                 {"id": "b", "input": "y", "split": "test", "label": 0, "g": "x"}],
                                group_col="g")


def test_with_adapter_keeps_custom_model_adapter():
    from probehead.adapters.toy import ToyAdapter
    from probehead.backbone import AdapterRef
    ad = ToyAdapter()
    bb = ph.Backbone("toy/causal-tiny", ph.Prompt("q?"), dtype="fp32", model_adapter=ad)
    assert bb.num_layers == 8                                       # loads the original
    lora = bb.with_adapter(AdapterRef("/tmp/none", "h1"))
    assert isinstance(lora._impl, ToyAdapter) and lora._impl is not ad
    assert lora.key != bb.key


def test_extract_on_truncated_backbone_defaults_to_serving_layer():
    from probehead.adapters.toy import make_toy_dataset
    bb = ph.Backbone("toy/causal-tiny", ph.Prompt("q?"), dtype="fp32").truncate(4)
    f = bb.extract(make_toy_dataset(8), progress=False)
    assert list(f.layers) == [4]



def test_loaded_adapter_can_be_passed_and_keys_ignore_runtime_state():
    from probehead.adapters.toy import ToyAdapter
    unloaded = ph.Backbone("toy/causal-tiny", ph.Prompt("q?"), dtype="fp32", model_adapter=ToyAdapter())
    impl = unloaded._ensure_loaded()
    impl.lock = __import__("threading").Lock()                    # unpicklable runtime state
    again = ph.Backbone("toy/causal-tiny", ph.Prompt("q?"), dtype="fp32", model_adapter=impl)
    assert again.key == unloaded.key
    assert again._impl is impl                                    # no copy of the weights
    assert ph.Backbone("toy/causal-tiny", ph.Prompt("q?"), dtype="fp32",
                       model_adapter=ToyAdapter(num_layers=6)).key != again.key
    from probehead.backbone import AdapterRef
    assert again.with_adapter(AdapterRef("/tmp/x", "h"))._impl.model is None   # fresh, unloaded


def test_content_key_hashes_tensors_and_series_exactly():
    torch = pytest.importorskip("torch")
    a, b = torch.zeros(6, 2000), torch.zeros(6, 2000)
    b[3, 1500] = 1
    d = ph.Dataset.from_records([{"id": "a", "input": a}, {"id": "b", "input": b}])
    assert d.content_key("a").split("#")[1] != d.content_key("b").split("#")[1]
    pd = pytest.importorskip("pandas")
    s1, s2 = pd.Series(np.zeros(5000)), pd.Series(np.zeros(5000))
    s2[4000] = 1
    d = ph.Dataset.from_records([{"id": "a", "input": s1}, {"id": "b", "input": s2}])
    assert d.content_key("a").split("#")[1] != d.content_key("b").split("#")[1]


def test_features_save_load_roundtrip_uses_dataset_ids(tmp_path):
    from probehead.adapters.toy import make_toy_dataset
    data = make_toy_dataset(40)
    bb = ph.Backbone("toy/causal-tiny", ph.Prompt("q?"), dtype="fp32", pooling="last+mean")
    f = bb.extract(data, layers=[4, 8], progress=False)
    f.save(str(tmp_path), data)
    g = ph.Features.load(str(tmp_path), bb, data)
    assert g.ids == data.ids and g.pooling == "last+mean"
    np.testing.assert_allclose(g.at(8).X, f.at(8).X)
    ph.HeadBank(g, data, layer=8)                                 # usable directly
    calls = {"n": 0}
    impl, orig = bb._impl, bb._impl.readout
    impl.readout = lambda *a, **k: calls.__setitem__("n", calls["n"] + 1) or orig(*a, **k)
    bb.extract(data, layers=[4, 8], cache=str(tmp_path), progress=False)
    assert calls["n"] == 0                                        # extract reuses what save wrote


def test_small_incremental_extracts_do_not_compact(tmp_path):
    import glob

    from probehead.adapters.toy import make_toy_dataset
    data = make_toy_dataset(40)
    bb = ph.Backbone("toy/causal-tiny", ph.Prompt("q?"), dtype="fp32")
    for i in range(0, 40, 8):
        bb.extract(data, layers=[8], cache=str(tmp_path), ids=data.ids[i:i + 8], progress=False)
    assert len(glob.glob(f"{tmp_path}/*/L8.*.npz")) == 5          # appended, not rewritten


def test_platt_does_not_diverge_on_skewed_real_scores():
    """Zero-shot logit gaps for the `obscene` head (Qwen3-4B, Civil Comments calib split):
    most mass near -18 with a long right tail. Undamped Newton diverged to a ~ 4e9 and every
    probability saturated (AUROC 0.5). The damped fit must keep the ranking and stay sane."""
    import os
    import warnings

    from probehead.calibrate import Platt
    from probehead.metrics import auroc
    d = np.load(os.path.join(os.path.dirname(__file__), "data", "obscene_zero_shot_scores.npz"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                           # no overflow, no fallback
        pl = Platt.fit(d["z_calib"], d["y_calib"])
        p = pl(d["z_test"])
    assert 0 < pl.a < 1 and np.isfinite(pl.c)
    assert len(np.unique(p)) == len(np.unique(d["z_test"]))     # ranking kept exactly
    assert abs(auroc(d["y_test"], p) - auroc(d["y_test"], d["z_test"])) < 1e-12
    assert 0.0 < p.min() and p.max() < 1.0


def test_platt_matches_undamped_newton_where_that_converged():
    from probehead.calibrate import Platt
    rng = np.random.default_rng(0)
    y = (rng.random(800) < 0.2).astype(int)
    z = rng.normal(0, 2, 800) + 2.5 * y
    pl = Platt.fit(z, y)
    # the optimum's gradient (smoothed targets) is zero
    n_pos, n_neg = y.sum(), (1 - y).sum()
    t = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
    p = pl(z)
    assert abs(np.sum(p - t)) < 1e-6 and abs(np.sum((p - t) * z)) < 1e-5


def test_headbank_accepts_featureview_without_num_layers():
    """0.3.0 regression: a FeatureView with num_layers=None (the default) crashed HeadBank."""
    import numpy as np

    import probehead as ph
    rng = np.random.default_rng(0)
    n = 200
    ids = [f"r{i}" for i in range(n)]
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, 8)).astype(np.float32) + y[:, None]
    split = ["train", "val", "calib", "test"]
    recs = [{"id": i, "split": split[k % 4], "y": int(v)} for k, (i, v) in enumerate(zip(ids, y))]
    data = ph.Dataset.from_records(recs, text_col=None)
    view = ph.FeatureView(X, ids, 1, "external")
    bank = ph.HeadBank(view, data).add("y")
    bank.fit()
    p = bank.predict(view)["y"]["p"]
    assert p.shape == (n,) and np.all((p > 0) & (p < 1))
