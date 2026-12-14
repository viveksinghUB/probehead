"""Regression tests for review fixes in backbone.py, adapt.py and adapters/hf_common.py."""
import json
import math
import warnings

import numpy as np
import pytest
import torch
from torch import nn

import probehead as ph
from probehead.adapt import _accum_weights, _target_text, hash_adapter_dir, load_adapter
from probehead.adapters.hf_common import hooked_readout
from probehead.adapters.toy import make_toy_dataset

PROMPT = ph.Prompt(question="Is this eligible?")


@pytest.fixture(scope="module")
def data():
    return make_toy_dataset(60)


@pytest.fixture()
def bb():
    return ph.Backbone("toy/causal-tiny", PROMPT, dtype="fp32")


# ---------------------------------------------------------------- L7
@pytest.mark.parametrize("label", ["yes", 'say "no"', "naïve ✓", "a\nb"])
@pytest.mark.parametrize("reason", [None, 'he said "fine"', "ünïcode — ✓", "line1\nline2\t\\end"])
def test_target_text_closes_json(label, reason):
    opener = '{"label": "'
    for target in ("decision", "decision+reason"):
        if target == "decision+reason" and reason is None:
            continue
        obj = json.loads(opener + _target_text(label, target, reason))
        assert obj["label"] == label
        if target == "decision+reason":
            assert obj["reason"] == reason


# ---------------------------------------------------------------- L14 (pure parts)
def test_accum_weights_token_average():
    counts = [3, 1, 4, 2, 5]
    w = _accum_weights(counts, 2)
    assert w == pytest.approx([3 / 4, 1 / 4, 4 / 6, 2 / 6, 1.0])
    # weighted sum of per-batch mean losses == token-averaged loss of the group
    losses = [[1.0] * 3, [5.0], [2.0] * 4, [0.5] * 2, [7.0] * 5]
    for g in ((0, 2), (2, 4), (4, 5)):
        accum = sum(np.mean(losses[i]) * w[i] for i in range(*g))
        flat = [x for i in range(*g) for x in losses[i]]
        assert accum == pytest.approx(np.mean(flat))


@pytest.mark.parametrize("lr", [float("nan"), float("inf"), 0.0, -1e-4])
def test_adapt_rejects_bad_lr_before_optional_imports(bb, data, lr):
    with pytest.raises(ValueError, match="lr"):
        ph.adapt(bb, data, train=ph.TrainConfig(lr=lr))


def test_load_adapter_requires_existing_nonempty_dir(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_adapter(str(tmp_path / "nope"))
    (tmp_path / "f.txt").write_text("x")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        hash_adapter_dir(str(tmp_path / "f.txt"))
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="no files"):
        load_adapter(str(empty))
    (empty / "adapter.bin").write_bytes(b"w")
    assert len(load_adapter(str(empty)).hash) == 12


# ---------------------------------------------------------------- L9
def test_empty_ids_and_zero_n_rejected(bb, data):
    with pytest.raises(ValueError, match="ids is empty"):
        bb.verify_readout(data, "YES", "NO", ids=[])
    with pytest.raises(ValueError, match="ids is empty"):
        bb.zero_shot(data, "YES", "NO", ids=[])
    with pytest.raises(ValueError, match="n must be"):
        bb.verify_readout(data, "YES", "NO", n=0)
    assert bb.zero_shot(data, "YES", "NO", ids=None).shape == (len(data.ids),)


def test_verify_readout_no_overflow_warning(bb, data):
    impl = bb._ensure_loaded()
    orig = impl.answer_scores

    def huge(*a, **k):
        s = orig(*a, **k)
        return {**s, "z_head_raw": s["z_head_raw"] * 0 - 1e4}
    impl.answer_scores = huge
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            res = bb.verify_readout(data, "YES", "NO", n=4)
    finally:
        impl.answer_scores = orig
    assert math.isfinite(res["max_abs_diff_without_norm"])


# ---------------------------------------------------------------- L12
@pytest.mark.parametrize("bad", ["rows", "ndim", "width0", "width_change"])
def test_extract_rejects_bad_readout_shapes(bb, data, tmp_path, bad):
    impl = bb._ensure_loaded()
    orig, calls = impl.readout, []

    def readout(records, *a, **k):
        calls.append(1)
        out = orig(records, *a, **k)
        if len(calls) == 2:          # first batch is fine, the second is malformed
            a8 = out[8]
            out[8] = {"rows": a8[:-1], "ndim": a8[:, None, :], "width0": a8[:, :0],
                      "width_change": a8[:, :-1]}[bad]
        return out
    impl.readout = readout
    try:
        with pytest.raises(ValueError, match="layer 8"):
            bb.extract(data, layers=[4, 8], cache=str(tmp_path), batch_size=4, progress=False)
    finally:
        impl.readout = orig
    # exactly the valid first batch reached the cache, at every layer, with the clean values
    from probehead.features import FeatureCache
    clean = ph.Backbone("toy/causal-tiny", PROMPT, dtype="fp32").extract(data, layers=[4, 8], progress=False)
    first = data.ids[:4]
    keys = [data.content_key(i, bb.prompt.include_text) for i in first]
    cache = FeatureCache(str(tmp_path), bb.key, bb.num_layers, bb.pooling)
    for k in (4, 8):
        assert sorted(cache.ids(k)) == sorted(keys)
        np.testing.assert_allclose(cache.get(keys, [k]).layers[k], clean.at(k).rows(first), atol=1e-6)
    # a clean re-run only computes the rows that are not cached
    seen = []

    def counting(records, *a, **k):
        seen.extend(r[data.id_col] for r in records)
        return orig(records, *a, **k)
    impl.readout = counting
    try:
        f = bb.extract(data, layers=[4, 8], cache=str(tmp_path), batch_size=4, progress=False)
    finally:
        impl.readout = orig
    assert sorted(seen) == sorted(data.ids[4:])
    assert f.at(8).X.shape == (len(data.ids), 32)
    np.testing.assert_allclose(f.at(8).X, clean.at(8).X, atol=1e-6)


# ---------------------------------------------------------------- L13
@pytest.mark.parametrize("layers", [[1.5], [True], [4, 8.0], []])
def test_extract_rejects_non_integer_or_empty_layers(bb, data, layers):
    with pytest.raises((TypeError, ValueError)):
        bb.extract(data, layers=layers, progress=False)


def test_extract_accepts_numpy_int_layers(bb, data):
    f = bb.extract(data, layers=[np.int64(4)], ids=data.ids[:3], progress=False)
    assert f.available_layers == [4]


class _Dec(nn.Module):
    def __init__(self, n=3):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(n))


class _LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Dec()

    @torch.no_grad()
    def forward(self, x):
        for layer in self.model.layers:
            x = layer(x)
        return x


def _n_hooks(m):
    return sum(len(layer._forward_hooks) for layer in m.model.layers)


def test_hooked_readout_cleans_up_hooks_when_registration_fails(monkeypatch):
    m = _LM()
    x = torch.randn(2, 5, 4)
    got = hooked_readout(m, lambda: m(x), [1, 3])
    assert set(got) == {1, 3} and got[3].shape == (2, 4) and _n_hooks(m) == 0

    real = nn.Module.register_forward_hook
    n = {"calls": 0}

    def flaky(self, hook, *a, **k):
        n["calls"] += 1
        if n["calls"] == 2:
            raise RuntimeError("boom")
        return real(self, hook, *a, **k)
    monkeypatch.setattr(nn.Module, "register_forward_hook", flaky)
    with pytest.raises(RuntimeError, match="boom"):
        hooked_readout(m, lambda: m(x), [1, 2])
    assert _n_hooks(m) == 0


@pytest.mark.parametrize("layers", [[0], [4], [], [1.5]])
def test_hooked_readout_rejects_bad_layers(layers):
    m = _LM()
    with pytest.raises((TypeError, ValueError)):
        hooked_readout(m, lambda: None, layers)
    assert _n_hooks(m) == 0


# ---------------------------------------------------------------- L16
@pytest.mark.parametrize("attr", ["id", "model", "prompt", "modality", "frames", "pooling", "dtype",
                                  "revision", "adapter"])
def test_identity_attributes_are_read_only(bb, attr):
    key = bb.key
    with pytest.raises(AttributeError, match="new Backbone"):
        setattr(bb, attr, getattr(bb, attr))
    assert bb.key == key


def test_identity_attributes_still_readable_and_truncate_works(data):
    bb = ph.Backbone("toy/causal-tiny", PROMPT, dtype="fp32", pooling="mean", frames=4)
    assert (bb.model, bb.prompt, bb.pooling, bb.frames, bb.dtype) == (
        "toy/causal-tiny", PROMPT, "mean", 4, "fp32")
    key = bb.key
    bb.device = "cpu"                     # not part of the key: still assignable
    bb.truncate(4)
    assert bb.key == key and bb.truncated_at == 4
    assert bb.with_adapter(ph.AdapterRef("x", "abc")).key != key


def test_adapter_options_are_read_only_and_copied():
    bb = ph.Backbone("toy/causal-tiny", ph.Prompt("Classify."), dtype="fp32", adapter_options={"seed": 0})
    key = bb.key
    bb.adapter_options["seed"] = 1          # mutating the returned copy changes nothing
    assert bb.adapter_options == {"seed": 0} and bb.key == key
    with pytest.raises(AttributeError):
        bb.adapter_options = {"seed": 1}


def test_backbone_id_is_read_only_but_readable(bb):
    assert bb.id.key == bb.key
    with pytest.raises(AttributeError, match="new Backbone"):
        bb.id = None


# ---------------------------------------------------------------- feature provenance and validation
def _lm_features(n=6, d=4, pooling="last+mean"):
    ids = [f"r{i}" for i in range(n)]
    w = 2 * d if pooling == "last+mean" else d
    X = np.arange(n * w, dtype=np.float32).reshape(n, w)
    return ids, ph.Features(ids, {1: X}, "bk", 2, pooling)


def test_pooled_views_keep_source_pooling_and_cannot_be_saved(tmp_path, data):
    ids, f = _lm_features()
    assert f.source_pooling == "last+mean" and f.at(1).source_pooling == "last+mean"
    v = f.pooled("last")
    assert v.pooling == "last" and v.source_pooling == "last+mean"
    sub = v.subset(ids[:3], [1])                       # provenance survives subset and views
    assert sub.source_pooling == "last+mean" and sub.at(1).source_pooling == "last+mean"
    with pytest.raises(ValueError, match="view"):
        sub.save(str(tmp_path / "fresh"), data)
    assert not (tmp_path / "fresh").exists()


def test_features_validate_shape_pooling_and_layer_keys():
    ids = ["a", "b"]
    ok = np.zeros((2, 4), np.float32)
    for bad, msg in [({1: np.zeros((3, 4))}, "rows"), ({1: np.zeros(4)}, "2-D"),
                     ({1: np.zeros((2, 0))}, "zero width"), ({0: ok}, "positive"),
                     ({True: ok}, "integers"), ({np.bool_(True): ok}, "integers"),
                     ({1: np.zeros((2, 3))}, "odd width")]:
        with pytest.raises((TypeError, ValueError), match=msg):
            ph.Features(ids, bad, "bk", 2, "last+mean")
    with pytest.raises(ValueError, match="pooling"):
        ph.Features(ids, {1: ok}, "bk", 2, "max")
    with pytest.raises(ValueError, match="odd width"):
        ph.features.FeatureView(np.zeros((2, 3), np.float32), ids, 1, "bk", "last+mean")
    ph.Features([], {1: np.zeros((0, 0), np.float32)}, "bk", 2)     # empty reads still work
    ph.Features(ids, {np.int64(3): ok}, "bk", 4)


def test_hooked_readout_rejects_numpy_bools():
    with pytest.raises(TypeError):
        hooked_readout(_LM(), lambda: None, [np.bool_(True)])


def test_cache_hit_checks_pooling_and_widths(tmp_path, data):
    cache = str(tmp_path)
    b = ph.Backbone("toy/causal-tiny", PROMPT, dtype="fp32", pooling="last+mean")
    f = b.extract(data, layers=[4], cache=cache, progress=False)
    assert f.at(4).X.shape[1] == 64
    # same cache dir read under another pooling: the key differs, so force the same directory
    import json
    import os
    d = os.path.join(cache, b.key)
    meta = json.load(open(os.path.join(d, "meta.json")))
    meta["pooling"] = "last"
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    with pytest.raises(ValueError, match="pooling"):
        b.extract(data, layers=[4], cache=cache, progress=False)


def test_half_width_shards_under_last_mean_meta_are_detected(tmp_path, data):
    from probehead.features import FeatureCache
    b = ph.Backbone("toy/causal-tiny", PROMPT, dtype="fp32", pooling="last+mean")
    c = FeatureCache(str(tmp_path), b.key, 8, "last+mean")
    ids = data.ids
    keys = [data.content_key(i, b.prompt.include_text) for i in ids]
    c.write(4, keys, np.zeros((len(ids), 32), np.float32))       # hidden-size width: half of 64
    with pytest.raises(ValueError, match="width 32"):
        b.extract(data, layers=[4], cache=str(tmp_path), progress=False)


def test_cache_write_refuses_other_pooling_and_layer_count(tmp_path):
    from probehead.features import FeatureCache
    FeatureCache(str(tmp_path), "bk", 4, "last+mean").write(1, ["a"], np.zeros((1, 4), np.float32))
    with pytest.raises(ValueError, match="pooling"):
        FeatureCache(str(tmp_path), "bk", 4, "last").write(1, ["b"], np.zeros((1, 2), np.float32))
    with pytest.raises(ValueError, match="layer model"):
        FeatureCache(str(tmp_path), "bk", 6, "last+mean").write(1, ["b"], np.zeros((1, 4), np.float32))
    with pytest.raises(ValueError, match="width"):
        FeatureCache(str(tmp_path), "bk", 4, "last+mean").write(1, ["b"], np.zeros((1, 6), np.float32))


def test_concurrent_first_writers_with_different_widths(tmp_path):
    import threading

    from probehead.features import FeatureCache
    out, barrier = {}, threading.Barrier(2)

    def go(width):
        c = FeatureCache(str(tmp_path), "bk", 4, "last")
        barrier.wait()
        try:
            for r in range(20):
                c.write(1, [f"{width}-{r}"], np.zeros((1, width), np.float32))
            out[width] = None
        except ValueError as e:
            out[width] = e
    ts = [threading.Thread(target=go, args=(w,)) for w in (3, 5)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sum(isinstance(v, ValueError) for v in out.values()) == 1      # one wins, one fails cleanly
    assert len(FeatureCache(str(tmp_path), "bk", 4, "last")._widths(1)) == 1


# ---------------------------------------------------------------- stale adapter identity
def test_backbone_rechecks_adapter_hash_on_load(tmp_path):
    (tmp_path / "adapter_model.safetensors").write_bytes(b"one")
    ref = load_adapter(str(tmp_path))
    (tmp_path / "adapter_model.safetensors").write_bytes(b"two")
    b = ph.Backbone("toy/causal-tiny", PROMPT, dtype="fp32", adapter=ref)
    with pytest.raises(ValueError, match="changed since"):
        b._ensure_loaded()


# ---------------------------------------------------------------- pre-release review: features side
def test_odd_last_mean_width_never_reaches_the_cache(tmp_path, data):
    from probehead.features import FeatureCache
    b = ph.Backbone("toy/causal-tiny", PROMPT, dtype="fp32", pooling="last+mean")
    impl = b._ensure_loaded()
    orig = impl.readout

    def odd(records, *a, **k):
        return {kk: v[:, :-1] for kk, v in orig(records, *a, **k).items()}   # width 63, every batch
    impl.readout = odd
    with pytest.raises(ValueError, match="width 63"):
        b.extract(data, layers=[4], cache=str(tmp_path), batch_size=2, progress=False)
    d = tmp_path / b.key
    assert not d.exists() or not [f for f in d.iterdir() if f.name != ".lock"]   # no meta, no shard
    impl.readout = orig                                           # fixed adapter: clean rerun works
    f = b.extract(data, layers=[4], cache=str(tmp_path), batch_size=2, progress=False)
    assert f.at(4).X.shape == (len(data.ids), 64)
    assert FeatureCache(str(tmp_path), b.key).exists()


def test_cache_write_rejects_odd_last_mean_before_publishing(tmp_path):
    from probehead.features import FeatureCache
    c = FeatureCache(str(tmp_path), "bk", 4, "last+mean")
    with pytest.raises(ValueError, match="odd"):
        c.write(1, ["a"], np.zeros((1, 5), np.float32))
    assert not (tmp_path / "bk").exists()


def test_features_load_checks_the_cache_against_the_backbone(tmp_path, data):
    import json
    b = ph.Backbone("toy/causal-tiny", PROMPT, dtype="fp32", pooling="last+mean")
    b.extract(data, layers=[4], cache=str(tmp_path), progress=False)
    got = ph.Features.load(str(tmp_path), b, data)
    assert got.pooling == "last+mean" and got.at(4).X.shape[1] == 64
    meta_path = tmp_path / b.key / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["pooling"] = "last"                                     # mislabelled cache
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="pooling"):
        ph.Features.load(str(tmp_path), b, data)


def test_cached_reads_reject_non_finite_rows(tmp_path):
    from probehead.features import FeatureCache
    c = FeatureCache(str(tmp_path), "bk", 4, "last")
    X = np.ones((2, 3), np.float32)
    X[1, 0] = np.nan
    c.write(2, ["a", "b"], np.ones((2, 3), np.float32))
    shard = next(tmp_path.rglob("L2.*.npz"))
    np.savez(shard, ids=np.array(["a", "b"]), X=X)       # a poisoned shard from outside
    with pytest.raises(ValueError, match=r"bk.*layer 2|layer 2"):
        FeatureCache(str(tmp_path), "bk", 4, "last").get(["a"], [2])


def test_layer_keys_are_python_ints_and_views_carry_depth():
    ids = ["a", "b"]
    f = ph.Features(ids, {np.int64(3): np.zeros((2, 4), np.float32)}, "bk", 6)
    assert all(type(k) is int for k in f.layers)
    v = f.at(np.int64(3))
    assert type(v.layer) is int and v.num_layers == 6
    assert ph.features.FeatureView(np.zeros((2, 4), np.float32), ids, np.int64(2), "bk").layer == 2
    assert ph.features.FeatureView(np.zeros((2, 4), np.float32), ids, 2, "bk").num_layers is None


def test_pooling_mismatch_message_points_at_valid_remedies(tmp_path):
    from probehead.features import FeatureCache
    FeatureCache(str(tmp_path), "bk", 4, "last+mean").write(1, ["a"], np.zeros((1, 4), np.float32))
    with pytest.raises(ValueError, match="fresh cache_dir.*in memory"):
        FeatureCache(str(tmp_path), "bk", 4, "last").write(1, ["b"], np.zeros((1, 2), np.float32))


def test_cold_start_loads_once_across_threads():
    import threading
    import time

    from probehead.adapters.toy import ToyAdapter
    calls = []

    class Slow(ToyAdapter):
        def load(self, *a, **k):
            calls.append(1)
            time.sleep(0.2)
            super().load(*a, **k)
    b = ph.Backbone("toy", ph.Prompt("q"), model_adapter=Slow())
    out = []
    ts = [threading.Thread(target=lambda: out.append(b.num_layers)) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(calls) == 1 and len(set(out)) == 1


def test_backbone_and_model_survive_deepcopy_and_pickle_after_extraction(bb, data):
    import copy
    import pickle
    bb.extract(data, layers=[1], progress=False)
    copy.deepcopy(bb)
    pickle.dumps(bb)


def test_hooked_readout_lock_is_not_stored_on_the_model_and_deepcopy_works():
    import copy

    from probehead.adapters.hf_common import _model_lock
    m = nn.Linear(2, 2)
    assert _model_lock(m) is _model_lock(m)
    assert "_probehead_lock" not in m.__dict__
    copy.deepcopy(m)


@pytest.mark.parametrize("bs", [0, -1, True, 1.5, "2"])
def test_batch_size_is_validated(bb, data, bs):
    with pytest.raises(ValueError, match="batch_size"):
        bb.extract(data, layers=[1], batch_size=bs, progress=False)


def test_features_reject_num_layers_below_largest_layer():
    with pytest.raises(ValueError, match="num_layers"):
        ph.Features(["a"], {3: np.zeros((1, 2), np.float32)}, "k", 2)


def test_cache_write_rejects_non_finite_rows_before_publishing(tmp_path):
    from probehead.features import FeatureCache
    c = FeatureCache(str(tmp_path / "c"), "k", 2, "last")
    X = np.ones((2, 4), np.float32)
    X[1, 0] = np.nan
    with pytest.raises(FloatingPointError, match="non-finite"):
        c.write(1, ["a", "b"], X)
    assert not (tmp_path / "c").exists() or not list((tmp_path / "c").glob("L*.npz"))
