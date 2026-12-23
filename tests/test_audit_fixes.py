"""Regression tests for the whole-library audit (one test per fixed defect)."""
import json
import os
import warnings

import numpy as np
import pytest

import probehead as ph
from probehead import backbone as bmod
from probehead import features as fmod
from probehead.adapters.toy import ToyAdapter, make_toy_dataset
from probehead.metrics import bootstrap_ci, ece, paired_bootstrap, precision_recall_f1


@pytest.fixture(scope="module")
def data():
    return make_toy_dataset(400)


@pytest.fixture(scope="module")
def bb():
    return ph.Backbone("toy/causal-tiny", ph.Prompt("q?"), dtype="fp32", pooling="last+mean")


@pytest.fixture(scope="module")
def feats(bb, data):
    return bb.extract(data, layers=[4, 8], progress=False)


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def _rec(**kw):
    return {"id": "a", "input": "x", "split": "train", "label": 0, **kw}


# ---------------------------------------------------------------- data
def test_reordered_records_keep_their_labels():
    d = ph.Dataset.from_records([_rec(id="a", label=0), _rec(id="b", label=1), _rec(id="c", label=1)])
    d.records.reverse()
    assert d.record("a")["id"] == "a" and d.labels("label", ["a", "b"]).tolist() == [0, 1]
    d.records.append(_rec(id="new", label=1))
    assert d.labels("label", ["new"]).tolist() == [1]
    with pytest.raises(KeyError):
        d.record("absent")


def test_leakage_created_after_loading_is_caught(feats):
    d = make_toy_dataset(400)
    bank = ph.HeadBank(feats, d, layer=8).add("eligible")
    d.records[-1]["asset"] = d.records[0]["asset"]           # a test row joins a train group
    for call in (bank.fit, lambda: ph.select_layer(feats, d, "eligible", n_boot=5),
                 lambda: ph.compare(feats.at(4), feats.at(8), d, "eligible", n_boot=5)):
        with pytest.raises(ph.LeakageError):
            call()


def test_group_ids_are_compared_as_strings():
    with pytest.raises(ph.LeakageError):
        ph.Dataset.from_records([_rec(id="a", g=123), _rec(id="b", g="123", split="test")], group_col="g")


def test_csv_with_a_byte_order_mark(tmp_path):
    p = tmp_path / "excel.csv"
    p.write_text("id,input,split,label\n1,héllo,train,1\n", encoding="utf-8-sig")
    assert ph.Dataset.from_csv(str(p)).ids == ["1"]


def _key(**kw):
    return ph.Dataset.from_records([_rec(**kw)]).content_key("a")


def test_content_keys_do_not_collide():
    assert _key(input="A", text="B|text|str:C") != _key(input="A|text|str:B", text="C")
    assert _key(input=["a", "bstr:c"]) != _key(input=["astr:b", "c"])
    assert _key(input={"a": ["b"]}) != _key(input={"a": "b"})


def test_ordinary_content_keys_are_unchanged():
    """Caches written by 0.3.3 stay valid for text, arrays and RGB images."""
    import hashlib
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    for kw, raw in (({"input": "hello", "text": "side"}, b"str:hello|text|str:side"),
                    ({"input": "hello"}, b"str:hello|text|<none>"),
                    ({"input": x}, b"ndfloat32(2, 3)" + x.tobytes() + b"|text|<none>")):
        assert _key(**kw) == "a#" + hashlib.blake2b(raw, digest_size=12).hexdigest()


def test_object_arrays_and_palettes_are_hashed_by_value():
    a = np.empty(1, dtype=object)
    a[0] = ["first"]
    before = _key(input=a)
    a[0].append("second")
    assert _key(input=a) != before
    Image = pytest.importorskip("PIL.Image")
    ims = [Image.new("P", (1, 1), color=0) for _ in range(2)]
    ims[0].putpalette([255, 0, 0] + [0] * 765)
    ims[1].putpalette([0, 0, 255] + [0] * 765)
    assert _key(input=ims[0]) != _key(input=ims[1])


def test_missing_ids_splits_and_unknown_split_names():
    pd = pytest.importorskip("pandas")
    for bad in (None, float("nan"), "", pd.NA):
        with pytest.raises(ValueError, match="Missing values in id"):
            ph.Dataset.from_records([_rec(id=bad)])
    d = ph.Dataset.from_records([_rec(id=1, split=pd.NA), _rec(id=2)])
    assert d.split_ids("train") == ["2"] and d.record(2)["id"] == 2
    with pytest.raises(ValueError, match="Unknown split"):
        d.split_ids("tset")


@pytest.mark.parametrize("v", ["1.00000000000000001", "1e-1000", 10 ** 400, "inf", 2])
def test_labels_that_only_round_to_binary_are_rejected(v):
    with pytest.raises(ValueError, match="not binary"):
        ph.Dataset.from_records([_rec(label=v)]).labels("label", ["a"])


def test_accepted_labels():
    ok = {1: ["1", "1.0", "01", 1, 1.0, True, "Yes", "t"], 0: ["0", "0.0", 0, False, "no", "F"],
          -1: [None, "", "null", float("nan")]}
    for want, vals in ok.items():
        for v in vals:
            assert ph.Dataset.from_records([_rec(label=v)]).labels("label", ["a"]).tolist() == [want], v


def test_blank_text_renders_like_missing_text():
    pd = pytest.importorskip("pandas")
    for t in (None, " ", "", float("nan"), np.float32("nan"), pd.NA):
        assert ph.Prompt("Q").render(t) == "Q"


# ---------------------------------------------------------------- metrics
def test_metrics_reject_misaligned_or_invalid_input():
    with pytest.raises(ValueError):
        precision_recall_f1(np.array([0, 1]), np.array([[False], [True]]))
    with pytest.raises(ValueError):
        paired_bootstrap(np.array([0, 1]), np.array([.1, .9, 100.]), np.array([.2, .8, -100.]))
    for y, p in (([1, 0], [np.nan, np.nan]), ([1], [-0.5]), ([], [])):
        with pytest.raises(ValueError):
            ece(y, p)
    with pytest.raises(ValueError):
        ece([1, 0], [.2, .8], bins=0)


@pytest.mark.parametrize("n", [0, -1, True, 1.1, float("nan"), float("inf")])
def test_bootstrap_counts_are_validated(n, feats, data):
    y, s = np.array([0, 1, 0, 1]), np.array([.1, .2, .3, .4])
    with pytest.raises(ValueError, match="positive integer"):
        bootstrap_ci(y, s, n=n)
    with pytest.raises(ValueError, match="positive integer"):
        ph.compare(feats.at(4), feats.at(8), data, "eligible", n_boot=n)


@pytest.mark.parametrize("alpha", [0, 1, 1.5, float("nan"), True])
def test_alpha_is_validated(alpha):
    with pytest.raises(ValueError, match="alpha"):
        bootstrap_ci(np.array([0, 1]), np.array([.1, .2]), n=5, alpha=alpha)


def test_reported_delta_is_the_observed_difference(feats, data):
    c = ph.compare(feats.at(4), feats.at(8), data, "eligible", n_boot=3)
    assert c.delta == pytest.approx(c.auroc[0] - c.auroc[1], abs=1e-12)
    ch = ph.select_layer(feats, data, "eligible", n_boot=3)
    ref = next(r for r in ch.rows if r["layer"] == ch.reference)
    for r in ch.rows:
        assert r["delta"] == pytest.approx(r["auroc"] - ref["auroc"], abs=1e-12)


# ---------------------------------------------------------------- calibration, heads, bank
def test_calibration_needs_both_classes_and_keeps_rare_prevalence():
    with pytest.raises(ValueError, match="both classes"):
        ph.Platt.fit([.1, .9], [1, 1])
    with pytest.raises(ValueError, match="both classes"):
        ph.choose_threshold([.1, .9], [1, 1], rule="balanced_accuracy")
    y = np.zeros(2_000_000, dtype=int)
    y[0] = 1
    assert float(_quiet(ph.Platt.fit, np.zeros(len(y)), y)(0.0)) == pytest.approx(5e-7, rel=1e-6)


def test_numpy_threshold_rules_export_as_numbers(feats, data, tmp_path):
    bank = ph.HeadBank(feats, data, layer=8)
    bank.add("eligible", threshold=np.float32(0.5)).add("promo", threshold={"recall": np.float64(0.5)})
    _quiet(bank.fit)
    bank.export(str(tmp_path / "b"))
    heads = json.loads((tmp_path / "b" / "manifest.json").read_text())["heads"]
    assert heads["eligible"]["threshold_rule"] == 0.5 and heads["promo"]["threshold_rule"] == {"recall": 0.5}


def test_no_grid_edge_warning_when_every_C_ties():
    X, y = np.array([[0.], [1.], [0.], [1.]]), np.array([0, 1, 0, 1])
    assert ph.LogisticHead().fit(X, y, X, y).info()["C_at_grid_edge"] is False


def test_single_class_val_is_rejected_when_choosing_C():
    X = np.array([[0.], [1.]])
    with pytest.raises(ValueError, match="both classes in y_val"):
        ph.LogisticHead().fit(X, [0, 1], X, [1, 1])
    ph.LogisticHead(Cs=(1.0,)).fit(X, [0, 1], X, [1, 1])


class _Minimal:
    """Only the documented interface: fit (returning None) and logit."""
    scale = 1.0

    def fit(self, X, y, X_val=None, y_val=None):
        self.w = self.scale * (X[y == 1].mean(0) - X[y == 0].mean(0))

    def logit(self, X):
        return X @ self.w


def test_minimal_custom_heads_work_with_fixed_and_auto_layers(feats, data):
    bank = ph.HeadBank(feats, data).add("eligible", head=_Minimal(), layer=8)
    bank.add("promo", head=_Minimal(), layer="auto", pooling="auto")
    _quiet(bank.fit, select_n_boot=10)
    assert set(_quiet(bank.evaluate, "val", n_boot=10).rows) == {"eligible", "promo"}


def test_auroc_survives_saturated_probabilities(feats, data):
    bank = _quiet(ph.HeadBank(feats, data, layer=8).add("eligible").fit)
    want = _quiet(bank.evaluate, "val", n_boot=10).rows["eligible"]["auroc"]
    fh = bank.heads["eligible"]
    fh.platt = ph.Platt(fh.platt.a, 1000.0)                  # every probability rounds to 1.0
    assert _quiet(bank.evaluate, "val", n_boot=10).rows["eligible"]["auroc"] == want


def test_bank_fit_ignores_repeated_names(feats, data):
    calls = []

    class Counting(_Minimal):
        def fit(self, *a, **k):
            calls.append(1)
            super().fit(*a, **k)
    _quiet(ph.HeadBank(feats, data, layer=8).add("eligible", head=Counting()).fit, ["eligible", "eligible"])
    assert len(calls) == 1


def test_sklearn_head_without_scores_fails_at_fit():
    from sklearn.ensemble import VotingClassifier
    from sklearn.linear_model import LogisticRegression
    est = VotingClassifier([("a", LogisticRegression())], voting="hard")
    with pytest.raises(TypeError, match="no continuous score"):
        ph.SklearnHead(est).fit(np.array([[0.], [1.]]), np.array([0, 1]))


def test_select_layer_input_checks(feats, data):
    with pytest.warns(UserWarning, match="rows it was fit on"):
        ph.select_layer(feats, data, "eligible", split="train", n_boot=5)
    with pytest.raises(ValueError, match="no layers"):
        ph.select_layer(ph.Features(["a"], {}, "k", 8), data, "eligible")
    c = ph.select_layer(feats, data, "eligible", margin=np.uint8(1), n_boot=20)
    assert all(r["passes"] for r in c.rows) and c.layer == 4


# ---------------------------------------------------------------- features and cache
def test_feature_selectors_are_validated(feats, bb, data, tmp_path):
    with pytest.raises(TypeError):
        feats.subset(feats.ids[:2], [True])
    with pytest.raises(KeyError, match="not extracted"):
        feats.subset(feats.ids[:2], [5])
    bb.extract(data, layers=[4], cache=str(tmp_path), progress=False)
    with pytest.raises(ValueError, match="layers is empty"):
        ph.Features.load(str(tmp_path), bb, data, layers=[])
    X = np.zeros((1, 4))
    for kw in ({"source_pooling": "nope"}, {"num_layers": 3}):
        with pytest.raises(ValueError):
            ph.FeatureView(X=X, ids=["a"], layer=10, backbone_key="k", **kw)


def test_compaction_is_skipped_without_a_lock(tmp_path, monkeypatch):
    c = fmod.FeatureCache(str(tmp_path), "k", 8, "last")
    for i in range(3):
        c.write(1, [str(i)], np.ones((1, 4)))

    class NoLock(fmod._DirLock):
        def __enter__(self):
            self.f = None
            return self
    with monkeypatch.context() as m:
        m.setattr(fmod, "_DirLock", NoLock)
        c.compact(1)
        assert len(c._shards(1)) == 3
    c.compact(1)
    assert len(c._shards(1)) == 1


class _Buffered(ToyAdapter):
    """Returns the same float32 buffer for every batch."""
    def readout(self, records, prompt, **kw):
        res = super().readout(records, prompt, **kw)
        if not hasattr(self, "buf"):
            self.buf = {k: v.copy() for k, v in res.items()}
        for k, v in res.items():
            self.buf[k][:] = v
        return self.buf


def test_reused_output_buffers_are_copied(data):
    p = ph.Prompt("q?")
    ids = data.ids[:12]
    want = ph.Backbone("m", p, model_adapter=ToyAdapter()).extract(data, [4], ids=ids, progress=False)
    got = ph.Backbone("m", p, model_adapter=_Buffered()).extract(data, [4], ids=ids, progress=False)
    np.testing.assert_array_equal(got.at(4).X, want.at(4).X)


class _Resolved(ToyAdapter):
    commit = "a" * 40

    def load(self, *a, **k):
        super().load(*a, **k)
        self.resolved_revision = self.commit


class _ResolvedLater(_Resolved):
    commit = "b" * 40


def test_moving_revision_does_not_reuse_the_cache_or_bundle(data, tmp_path, monkeypatch):
    monkeypatch.setattr(bmod, "_REGISTRY", list(bmod._REGISTRY))
    ph.register_adapter(lambda m, _: m == "org/m", lambda **o: _Resolved(**o), name="r")
    old = ph.Backbone("org/m", ph.Prompt("q?"), revision="main")
    f = old.extract(data, [8], cache=str(tmp_path / "c"), progress=False)
    bank = _quiet(ph.HeadBank(f, data).add("eligible").fit)
    with pytest.warns(UserWarning, match="can move"):
        bank.export(str(tmp_path / "b"), backbone=old)
    ph.register_adapter(lambda m, _: m == "org/m", lambda **o: _ResolvedLater(**o), name="r")
    new = ph.Backbone("org/m", ph.Prompt("q?"), revision="main")
    assert new.key == old.key
    with pytest.raises(ph.BackboneMismatch, match="commit"):
        new.extract(data, [8], cache=str(tmp_path / "c"), progress=False)
    with pytest.raises(ph.BackboneMismatch, match="commit"):
        ph.Bundle.load(str(tmp_path / "b")).check_backbone(new)


# ---------------------------------------------------------------- backbone identity
def test_registered_adapters_are_part_of_the_key(monkeypatch):
    monkeypatch.setattr(bmod, "_REGISTRY", list(bmod._REGISTRY))
    def make():
        return ph.Backbone("org/m", ph.Prompt("q?"))
    builtin = make().key
    ph.register_adapter(lambda m, _: m == "org/m", lambda **o: ToyAdapter(**o), name="one")
    one = make()
    ph.register_adapter(lambda m, _: m == "org/m", lambda **o: _Buffered(**o), name="two")
    assert len({builtin, one.key, make().key}) == 3
    assert type(one._ensure_loaded()) is ToyAdapter          # fixed when the Backbone was built


def test_builtin_backbone_key_is_unchanged():
    from probehead.ids import BackboneID
    p = ph.Prompt("q?")
    want = BackboneID("toy/causal-tiny", p.hash, 6, "fp32").key
    assert ph.Backbone("toy/causal-tiny", p, dtype="fp32").key == want


def test_custom_adapter_settings_can_not_change_behind_the_key(data):
    impl = ToyAdapter(seed=1)
    bb = ph.Backbone("m", ph.Prompt("q?"), model_adapter=impl)
    impl.seed = 2
    with pytest.raises(RuntimeError, match="settings"):
        bb.extract(data, [4], progress=False)

    class Hidden(ToyAdapter):
        def __init__(self, scale):
            super().__init__()
            self._scale = scale
    with pytest.warns(UserWarning, match="scale"):
        ph.Backbone("m", ph.Prompt("q?"), model_adapter=Hidden(2))


@pytest.mark.parametrize("frames", [0, -1, True, 2.5, "8"])
def test_frames_must_be_a_positive_integer(frames):
    with pytest.raises(ValueError, match="frames"):
        ph.Backbone("toy/x", ph.Prompt("q?"), frames=frames)


def test_numpy_frames_survive_a_bundle(data, tmp_path):
    bb = ph.Backbone("toy/x", ph.Prompt("q?"), frames=np.int64(4))
    bank = _quiet(ph.HeadBank(bb.extract(data, [8], progress=False), data).add("eligible").fit)
    bank.export(str(tmp_path / "b"), backbone=bb)
    assert ph.Bundle.load(str(tmp_path / "b")).backbone_kwargs()["frames"] == 4


def test_zero_shot_needs_two_different_answers(data):
    with pytest.raises(ValueError, match="same token"):
        ph.Backbone("toy/x", ph.Prompt("q?")).zero_shot(data, "YES", "YES")


def test_toy_model_leaves_the_random_state_alone():
    torch = pytest.importorskip("torch")
    torch.manual_seed(5)
    want = torch.rand(3)
    torch.manual_seed(5)
    ph.Backbone("toy/x", ph.Prompt("q?"))._ensure_loaded()
    assert torch.equal(torch.rand(3), want)


def test_unloaded_backbones_still_pickle():
    import pickle
    bb = ph.Backbone("toy/x", ph.Prompt("q?"), dtype="fp32")
    again = pickle.loads(pickle.dumps(bb))
    assert again.key == bb.key and again.num_layers == 8


def test_float_images_in_the_unit_range_are_rejected():
    pytest.importorskip("PIL")
    pytest.importorskip("torch")
    from probehead.adapters.hf_vision import as_media
    with pytest.raises(ValueError, match="0-255"):
        as_media(np.full((4, 4, 3), 0.5), 6)
    assert as_media(np.full((4, 4, 3), 7, np.uint8), 6)[0] == "image"


# ---------------------------------------------------------------- LoRA
@pytest.fixture
def lora_env():
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    import test_lora_integration as t
    return t


@pytest.mark.parametrize("kw", [{"epochs": 1.5}, {"batch_size": 1.5}, {"grad_accum": True}, {"epochs": 0}])
def test_train_config_integers(lora_env, kw):
    bb, d = lora_env.make()
    with pytest.raises(ValueError, match="positive integer"):
        ph.adapt(bb, d, train=ph.TrainConfig(**kw))
    with pytest.raises(ValueError, match="LoRA r"):
        ph.adapt(bb, d, lora=ph.LoRA(r=True))


def test_missing_reason_is_not_trained_as_text(lora_env, tmp_path):
    bb, _ = lora_env.make()
    recs = [dict(r) for r in lora_env.RECORDS]
    recs[0]["why"] = float("nan")
    with pytest.raises(ValueError, match="no value in reason_col"):
        ph.adapt(bb, ph.Dataset.from_records(recs, text_col=None), target="decision+reason",
                 reason_col="why", lora=lora_env.lora(), train=lora_env.tcfg(tmp_path, "a"))


def test_warm_start_never_overwrites_or_trains_the_base(lora_env, tmp_path):
    bb, d = lora_env.make()
    ref = ph.adapt(bb, d, lora=lora_env.lora(), train=lora_env.tcfg(tmp_path, "a"))
    assert not [p for p in os.listdir(tmp_path) if p.startswith(".")]      # no temporary directory left
    with pytest.raises(ValueError, match="overwrite"):
        ph.adapt(bb, d, train=ph.TrainConfig(warm_start=ref.path, output_dir=ref.path + "/"))
    assert ph.load_adapter(ref.path).hash == ref.hash
    cfg = os.path.join(ref.path, "adapter_config.json")
    saved = json.loads(open(cfg).read())
    with open(cfg, "w") as f:
        json.dump({**saved, "bias": "all"}, f)
    with pytest.raises(ValueError, match="base-model weights"):
        ph.adapt(bb, d, train=ph.TrainConfig(warm_start=ref.path, output_dir=str(tmp_path / "b")))


def test_adapt_accepts_a_full_depth_truncation(lora_env, tmp_path):
    bb, d = lora_env.make()
    bb.truncate(2)
    ph.adapt(bb, d, lora=lora_env.lora(), train=lora_env.tcfg(tmp_path, "a"))


# ---------------------------------------------------------------- built-in adapters
def _video(path, n):
    av = pytest.importorskip("av")
    with av.open(str(path), "w") as c:
        st = c.add_stream("mpeg4", rate=10)
        st.width = st.height = 32
        for i in range(n):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 10, np.uint8), format="rgb24")
            for p in st.encode(frame):
                c.mux(p)
        for p in st.encode():
            c.mux(p)


@pytest.mark.parametrize("claimed", [0, 5, 20, 100])
def test_video_sampling_ignores_a_wrong_stored_frame_count(tmp_path, monkeypatch, claimed):
    av = pytest.importorskip("av")
    from probehead.adapters.hf_vision import sample_frames
    p = tmp_path / "v.mp4"
    _video(p, 20)
    want = sample_frames(str(p), 4)
    assert np.all(np.diff(want.mean((1, 2, 3))) > 30)        # spread over the whole clip
    real = av.open

    class Stream:
        frames = claimed

    class Container:
        def __init__(self, c):
            self.c = c

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.c.close()

        streams = type("S", (), {"video": [Stream]})

        def __getattr__(self, name):
            return getattr(self.c, name)
    monkeypatch.setattr(av, "open", lambda *a, **k: Container(real(*a, **k)))
    np.testing.assert_array_equal(sample_frames(str(p), 4), want)


def test_media_paths_and_empty_videos(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    from probehead.adapters.hf_vision import as_media
    p = tmp_path / "a.png"
    Image.new("RGB", (4, 4)).save(p)
    assert as_media(p, 6)[0] == "image"
    before = _key(input=p)
    Image.new("RGB", (40, 40)).save(p)
    assert _key(input=p) != before                            # a Path is tracked like a str path
    for empty in ([], np.empty((0, 8, 8, 3), np.uint8)):
        with pytest.raises(ValueError, match="empty"):
            as_media(empty, 6)


def test_toy_truncation_bounds_and_system_prompt(data):
    with pytest.raises(ValueError, match="1..8"):
        ph.Backbone("toy/x", ph.Prompt("q?")).truncate(100)
    x = [ph.Backbone("toy/x", ph.Prompt("q?", system=s)).extract(data, [4], ids=data.ids[:2], progress=False)
         .at(4).X for s in ("one", "two")]
    assert not np.allclose(*x)


def test_text_clipping_validates_the_limit_and_keeps_characters_whole():
    pytest.importorskip("torch")
    from probehead.adapters.hf_text import HFTextAdapter
    for bad in (-1, 0, True, 1.5):
        with pytest.raises(ValueError, match="max_input_tokens"):
            HFTextAdapter(max_input_tokens=bad)

    class Bytes:
        def encode(self, t, add_special_tokens=False):
            return list(t.encode())

        def decode(self, ids):
            return bytes(ids).decode("utf-8", "replace")
    a = HFTextAdapter(max_input_tokens=3)
    a.tokenizer = Bytes()
    assert a._clip("ab\u20accd") == "ab" and a._clip("abcdef") == "abc"


def test_generation_checks_wait_for_extraction_hooks():
    import threading
    torch = pytest.importorskip("torch")
    from probehead.adapters import hf_common as hc
    model, ran = torch.nn.Identity(), threading.Event()
    model.forward = lambda **k: ran.set()
    t = threading.Thread(target=hc.generation_forward, args=(model, {}))
    with hc._model_lock(model):
        t.start()
        assert not ran.wait(0.2)
    t.join(5)
    assert ran.is_set()
