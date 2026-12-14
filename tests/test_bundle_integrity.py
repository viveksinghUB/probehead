"""Bundle export and load: atomic updates, one consistent generation per read, strict validation."""
import hashlib
import json
import os
import warnings

import numpy as np
import pytest

import probehead as ph
from probehead import bank as bank_mod
from probehead.adapters.toy import make_toy_dataset
from probehead.bank import _content_digest, _file_entry


@pytest.fixture(scope="module")
def data():
    return make_toy_dataset(600)


@pytest.fixture(scope="module")
def bb():
    return ph.Backbone("toy/causal-tiny", ph.Prompt("q?"), dtype="fp32", pooling="last+mean")


@pytest.fixture(scope="module")
def feats(bb, data):
    return bb.extract(data, layers=[4, 6, 8], progress=False)


def _fit(bank):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bank.fit(select_n_boot=20)


@pytest.fixture(scope="module")
def bank_a(feats, data):
    return _fit(ph.HeadBank(feats, data, layer=8).add("eligible").add("promo"))


@pytest.fixture(scope="module")
def bank_b(feats, data):
    return _fit(ph.HeadBank(feats, data, layer=4).add("eligible").add("promo", threshold=0.3))


def _p(bundle_or_bank, feats):
    out = bundle_or_bank.predict(feats)
    return {n: out[n]["p"] for n in out if n != "_policy"}


def _same(x, y):
    assert x.keys() == y.keys()
    for n in x:
        np.testing.assert_array_equal(x[n], y[n])


def _full(out):
    """Everything a served prediction carries, in a comparable form."""
    flat = {}
    for n, v in out.items():
        for k, x in v.items():
            flat[f"{n}.{k}"] = np.asarray(x)
    return flat


def _same_full(x, y):
    assert x.keys() == y.keys()
    for k in x:
        np.testing.assert_array_equal(x[k], y[k], err_msg=k)


def _generation(bank, feats):
    return bank.predict(feats)


def _is_generation(loaded, feats, refs):
    """``loaded`` serves exactly one reference generation (looked up by version), in full."""
    assert loaded.version in refs, f"unknown generation {loaded.version}"
    _same_full(_full(loaded.predict(feats)), _full(refs[loaded.version]))
    ref = refs[loaded.version]
    assert {n: (ref[n]["layer"], ref[n]["pooling"], ref[n]["threshold"]) for n in ref if n != "_policy"} == \
           {n: (h.layer, h.pooling, h.threshold) for n, h in loaded.heads.items()}


@pytest.fixture
def held_lock(monkeypatch):
    """A directory lock that always reports itself held, so cleanup runs on any platform."""
    import contextlib

    @contextlib.contextmanager
    def lock(directory):
        yield True
    monkeypatch.setattr(bank_mod, "_dir_lock", lock)


@pytest.fixture
def no_lock(monkeypatch):
    import contextlib

    @contextlib.contextmanager
    def lock(directory):
        yield False
    monkeypatch.setattr(bank_mod, "_dir_lock", lock)


def _age(path, seconds=3600):
    """Make every file in ``path`` clearly older than any later export, whatever the timestamp resolution."""
    old = __import__("time").time() - seconds
    for f in os.listdir(path):
        os.utime(os.path.join(path, f), (old, old))


@pytest.fixture(scope="module")
def bank_c(feats, data):
    """Same weights and calibration as bank_a; only a threshold differs."""
    return _fit(ph.HeadBank(feats, data, layer=8).add("eligible").add("promo", threshold=0.9))


def _restamp(path):
    """Recompute sizes, hashes and digest after editing a manifest or head file (a valid bundle)."""
    m = json.load(open(f"{path}/manifest.json"))
    for h in m["heads"].values():
        _, size, sha = _file_entry(path, h["file"])
        h["size"], h["sha256"] = size, sha
    m["digest"] = _content_digest(m, [_file_entry(path, h["file"]) for h in m["heads"].values()])
    m["version"] = m["digest"][:12]
    json.dump(m, open(f"{path}/manifest.json", "w"))
    return m


def test_the_two_banks_really_differ(bank_a, bank_b, feats):
    a, b = _p(bank_a, feats), _p(bank_b, feats)
    assert not np.array_equal(a["eligible"], b["eligible"])


def test_head_files_are_content_addressed(bank_a, tmp_path):
    p = str(tmp_path / "b")
    v1 = bank_a.export(p)
    files = sorted(os.listdir(p))
    v2 = bank_a.export(p)                                 # same content: same names, same version
    assert v1 == v2 and sorted(os.listdir(p)) == files
    m = json.load(open(f"{p}/manifest.json"))
    assert m["format"] == "probehead-bundle/3" and len(m["digest"]) == 64
    for h in m["heads"].values():
        assert h["file"] == f"h-{h['sha256'][:12]}.npz"
    assert sorted(os.listdir(p)) == sorted({"manifest.json", *(h["file"] for h in m["heads"].values())})


def test_a_failure_at_any_step_leaves_the_previous_bundle_loadable(bank_a, bank_b, feats, tmp_path,
                                                                   monkeypatch):
    base = str(tmp_path / "ref")
    bank_b.export(base)
    steps = []
    real = os.replace
    monkeypatch.setattr(bank_mod.os, "replace", lambda a, b: (steps.append(b), real(a, b))[1])
    bank_b.export(str(tmp_path / "count"))
    monkeypatch.undo()
    n_steps = len(steps)
    assert n_steps >= 3                                   # two head files and the manifest

    for fail_at in range(1, n_steps + 1):
        p = str(tmp_path / f"b{fail_at}")
        bank_a.export(p)
        expected = _p(bank_a, feats)
        version = ph.Bundle.load(p).version
        calls = []

        def flaky(src, dst, _at=fail_at, _calls=calls):
            _calls.append(dst)
            if len(_calls) == _at:
                raise OSError("disk full")
            return real(src, dst)

        monkeypatch.setattr(bank_mod.os, "replace", flaky)
        with pytest.raises(OSError, match="disk full"):
            bank_b.export(p)
        monkeypatch.undo()
        loaded = ph.Bundle.load(p)
        assert loaded.version == version
        _same(_p(loaded, feats), expected)
        assert not [f for f in os.listdir(p) if f.endswith(".tmp")]


def test_a_successful_export_over_an_existing_bundle_replaces_it(bank_a, bank_b, feats, tmp_path,
                                                                        held_lock):
    p = str(tmp_path / "b")
    bank_a.export(p)
    _age(p)
    v = bank_b.export(p)
    loaded = ph.Bundle.load(p)
    assert loaded.version == v
    _same(_p(loaded, feats), _p(bank_b, feats))
    heads = {h["file"] for h in loaded.manifest["heads"].values()}
    assert set(os.listdir(p)) == {"manifest.json", *heads}      # old generation removed


def test_without_a_lock_old_head_files_stay_and_the_new_bundle_loads(bank_a, bank_b, feats, tmp_path,
                                                                    no_lock):
    p = str(tmp_path / "b")
    bank_a.export(p)
    old = set(os.listdir(p))
    _age(p)
    v = bank_b.export(p)
    loaded = ph.Bundle.load(p)
    assert loaded.version == v
    _same(_p(loaded, feats), _p(bank_b, feats))
    assert old <= set(os.listdir(p))                            # no cleanup without the lock


@pytest.mark.parametrize("second", ["bank_b", "bank_c"])
def test_reader_interleaved_with_an_export_sees_one_generation(bank_a, bank_b, bank_c, feats, tmp_path,
                                                                        monkeypatch, second):
    other = {"bank_b": bank_b, "bank_c": bank_c}[second]      # bank_c differs from bank_a by a threshold only
    ref_dir = str(tmp_path / "ref")
    refs = {bank_a.export(ref_dir): _generation(bank_a, feats)}
    refs[other.export(str(tmp_path / "ref2"))] = _generation(other, feats)
    assert len(refs) == 2
    real = bank_mod._read_bytes
    for after_reads in (1, 2):                            # after the manifest / after the first head file
        p = str(tmp_path / f"b{after_reads}")
        bank_a.export(p)
        state = {"n": 0}

        def racing(path, _s=state, _after=after_reads, _p=p):
            data = real(path)
            _s["n"] += 1
            if _s["n"] == _after:
                monkeypatch.setattr(bank_mod, "_read_bytes", real)
                other.export(_p)                          # a whole export lands mid-read
            return data

        monkeypatch.setattr(bank_mod, "_read_bytes", racing)
        loaded = ph.Bundle.load(p)
        monkeypatch.setattr(bank_mod, "_read_bytes", real)
        _is_generation(loaded, feats, refs)               # one whole generation


def test_interleaved_exporters_leave_one_complete_bundle(bank_a, bank_b, feats, tmp_path, monkeypatch):
    p = str(tmp_path / "b")
    real = os.replace
    state = {"heads": 0, "running": False}

    def racing(src, dst):
        if str(dst).startswith(p) and os.path.basename(dst).startswith("h-") and not state["running"]:
            state["heads"] += 1
            if state["heads"] == 2:                       # exporter A has written one head file
                state["running"] = True
                bank_b.export(p)                          # exporter B runs to completion
        return real(src, dst)

    monkeypatch.setattr(bank_mod.os, "replace", racing)
    bank_a.export(p)
    monkeypatch.setattr(bank_mod.os, "replace", real)
    loaded = ph.Bundle.load(p)
    _same_full(_full(loaded.predict(feats)), _full(bank_a.predict(feats)))   # A committed last, whole
    assert {h["file"] for h in loaded.manifest["heads"].values()} <= set(os.listdir(p))


def test_cleanup_failure_does_not_fail_the_export(bank_a, bank_b, feats, tmp_path, monkeypatch):
    p = str(tmp_path / "b")
    bank_a.export(p)
    real = os.listdir
    monkeypatch.setattr(bank_mod.os, "listdir",
                        lambda d=".": (_ for _ in ()).throw(OSError("denied")) if str(d) == p else real(d))
    v = bank_b.export(p)
    monkeypatch.undo()
    assert ph.Bundle.load(p).version == v


def test_malformed_old_manifest_is_replaced_safely(bank_a, feats, tmp_path):
    p = tmp_path / "b"
    p.mkdir()
    for junk in (b"not json", b'{"heads": 3}', b'{"heads": {"x": {"file": "../../etc/passwd"}}}', b"[]"):
        (p / "manifest.json").write_bytes(junk)
        v = bank_a.export(str(p))
        assert ph.Bundle.load(str(p)).version == v


def test_legacy_format_2_bundle_loads(bank_a, feats, tmp_path):
    p = str(tmp_path / "b")
    bank_a.export(p)
    m = json.load(open(f"{p}/manifest.json"))
    for i, (n, h) in enumerate(m["heads"].items()):       # format 2 named files by index, had no size/sha
        new = f"{i:03d}_{n}.npz"
        os.rename(f"{p}/{h['file']}", f"{p}/{new}")
        h["file"] = new
        h.pop("size"), h.pop("sha256")
    m["format"] = "probehead-bundle/2"
    m.pop("digest")
    m["version"] = _content_digest(m, [_file_entry(p, h["file"]) for h in m["heads"].values()])[:12]
    json.dump(m, open(f"{p}/manifest.json", "w"))
    loaded = ph.Bundle.load(p)
    _same(_p(loaded, feats), _p(bank_a, feats))


def test_format_3_requires_the_full_digest(bank_a, tmp_path):
    p = str(tmp_path / "b")
    bank_a.export(p)
    m = json.load(open(f"{p}/manifest.json"))
    m["digest"] = m["digest"][:12]
    json.dump(m, open(f"{p}/manifest.json", "w"))
    with pytest.raises(ValueError, match="64-hex"):
        ph.Bundle.load(p)


def test_unknown_format_and_head_kind_are_rejected(bank_a, tmp_path):
    p = str(tmp_path / "b")
    bank_a.export(p)
    good = json.load(open(f"{p}/manifest.json"))
    for fmt in ("probehead-bundle/9", None, "other"):
        m = dict(good, format=fmt)
        json.dump(m, open(f"{p}/manifest.json", "w"))
        with pytest.raises(ValueError, match="format"):
            ph.Bundle.load(p)
    m = json.loads(json.dumps(good))
    m["heads"]["eligible"]["kind"] = "torch"
    json.dump(m, open(f"{p}/manifest.json", "w"))
    with pytest.raises(ValueError, match="unknown head kind"):
        ph.Bundle.load(p)


@pytest.mark.parametrize("edit, match", [
    (lambda h: h.update(threshold=1.5), "threshold"),
    (lambda h: h.update(threshold=float("nan")), "threshold"),
    (lambda h: h.update(threshold=-0.1), "threshold"),
    (lambda h: h.update(platt={"a": float("inf"), "c": 0.0}), "Platt"),
    (lambda h: h.update(platt={"a": 1.0}), "Platt"),
    (lambda h: h.update(layer=5), "layer"),
    (lambda h: h.update(layer="8"), "layer"),
])
def test_manifest_numbers_are_validated(bank_a, tmp_path, edit, match):
    p = str(tmp_path / "b")
    bank_a.export(p)
    m = json.load(open(f"{p}/manifest.json"))
    edit(m["heads"]["eligible"])
    json.dump(m, open(f"{p}/manifest.json", "w"))
    with pytest.raises(ValueError, match=match):
        ph.Bundle.load(p)


@pytest.mark.parametrize("arrays, match", [
    ({"w": np.array([[1.0, 2.0]]), "b": np.array(0.0)}, "1-D"),
    ({"w": np.array([1.0, np.nan]), "b": np.array(0.0)}, "finite"),
    ({"w": np.array([1.0, 2.0]), "b": np.array([0.0, 1.0])}, "bias"),
    ({"w": np.array([1.0, 2.0]), "b": np.array(np.inf)}, "bias"),
    ({"w": np.array([], float), "b": np.array(0.0)}, "non-empty"),
    ({"w": np.array([1.0, 2.0])}, "weight archive"),
])
def test_malformed_weights_are_rejected_even_with_valid_hashes(bank_a, tmp_path, arrays, match):
    p = str(tmp_path / "b")
    bank_a.export(p)
    m = json.load(open(f"{p}/manifest.json"))
    f = m["heads"]["eligible"]["file"]
    np.savez(f"{p}/{f}", **arrays)
    _restamp(p)
    with pytest.raises(ValueError, match=match):
        ph.Bundle.load(p)


def test_object_arrays_in_a_weight_file_are_not_unpickled(bank_a, tmp_path):
    p = str(tmp_path / "b")
    bank_a.export(p)
    m = json.load(open(f"{p}/manifest.json"))
    np.savez(f"{p}/{m['heads']['eligible']['file']}", w=np.array([object()], dtype=object), b=np.array(0.0))
    _restamp(p)
    with pytest.raises(ValueError, match="weight archive"):
        ph.Bundle.load(p)


def test_pickled_head_needs_opt_in_and_is_not_read_otherwise(feats, data, tmp_path):
    from sklearn.linear_model import LogisticRegression
    bank = _fit(ph.HeadBank(feats, data, layer=8).add(
        "custom", task="promo", head=ph.SklearnHead(LogisticRegression(max_iter=500))))
    p = str(tmp_path / "b")
    bank.export(p)
    assert any(f.endswith(".pkl") for f in os.listdir(p))
    with pytest.raises(ValueError, match="allow_pickle"):
        ph.Bundle.load(p)
    ph.Bundle.load(p, allow_pickle=True)


def test_a_modified_head_file_is_detected(bank_a, tmp_path):
    p = str(tmp_path / "b")
    bank_a.export(p)
    f = next(f for f in os.listdir(p) if f.startswith("h-"))
    with open(f"{p}/{f}", "ab") as fp:
        fp.write(b"x")
    with pytest.raises(ValueError, match="version hash"):
        ph.Bundle.load(p)
    os.remove(f"{p}/{f}")
    with pytest.raises(ValueError, match="missing"):
        ph.Bundle.load(p)


def test_hmac_accepts_the_right_key_and_rejects_another(bank_a, feats, tmp_path):
    p = str(tmp_path / "b")
    bank_a.export(p, key="k")
    _same(_p(ph.Bundle.load(p, key="k"), feats), _p(bank_a, feats))
    with pytest.raises(ValueError, match="HMAC"):
        ph.Bundle.load(p, key="other")


# ---------------------------------------------------------------- serving reconstruction
def test_backbone_kwargs_rebuild_the_same_backbone(bank_a, bb, tmp_path):
    p = str(tmp_path / "b")
    bank_a.export(p, backbone=bb)
    bundle = ph.Bundle.load(p)
    rebuilt = ph.Backbone(**bundle.backbone_kwargs())
    assert rebuilt.key == bb.key
    bundle.check_backbone(rebuilt)
    other = ph.Backbone("toy/causal-tiny", ph.Prompt("different?"), dtype="fp32", pooling="last+mean")
    with pytest.raises(ph.BackboneMismatch):
        bundle.check_backbone(other)
    assert bundle.manifest["backbone"]["modality"] == "auto"


def test_backbone_kwargs_keep_modality_and_adapter_options(feats, data, tmp_path):
    bb2 = ph.Backbone("toy/causal-tiny", ph.Prompt("q?", system="s", include_text=False), dtype="fp32",
                      pooling="last+mean", modality="text", adapter_options={"seed": 3})
    f2 = bb2.extract(data, layers=[8], progress=False)
    bank = _fit(ph.HeadBank(f2, data, layer=8).add("eligible"))
    p = str(tmp_path / "b")
    bank.export(p, backbone=bb2)
    kw = ph.Bundle.load(p).backbone_kwargs()
    assert kw["modality"] == "text" and kw["adapter_options"] == {"seed": 3}
    assert ph.Backbone(**kw).key == bb2.key


def test_backbone_kwargs_errors(bank_a, bb, tmp_path):
    p = str(tmp_path / "b")
    bank_a.export(p)
    bundle = ph.Bundle.load(p)
    with pytest.raises(ValueError, match="no backbone section"):
        bundle.backbone_kwargs()
    bank_a.export(p, backbone=bb)
    m = ph.Bundle.load(p).manifest
    lora = ph.Bundle(dict(m, backbone=dict(m["backbone"], adapter_hash="abc123")), {})
    with pytest.raises(ValueError, match="load_adapter"):
        lora.backbone_kwargs()


def test_unserialisable_adapter_options_fail_at_export(feats, data, tmp_path):
    bad = ph.Backbone("toy/causal-tiny", ph.Prompt("q?"), dtype="fp32", pooling="last+mean",
                      adapter_options={"seed": np.int64(3)})
    bank = _fit(ph.HeadBank(bad.extract(data, layers=[8], progress=False), data, layer=8).add("eligible"))
    with pytest.raises(ValueError, match="adapter_options"):
        bank.export(str(tmp_path / "b"), backbone=bad)
    assert not os.path.exists(tmp_path / "b")


def test_weights_with_nan_cannot_be_exported(bank_a, tmp_path):
    import copy
    bank = copy.deepcopy(bank_a)
    bank.heads["eligible"].head.w[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        bank.export(str(tmp_path / "b"))
    assert not os.path.exists(tmp_path / "b")


def test_hashing_helper_matches_file_contents(bank_a, tmp_path):
    p = str(tmp_path / "b")
    bank_a.export(p)
    for h in json.load(open(f"{p}/manifest.json"))["heads"].values():
        assert hashlib.sha256(open(f"{p}/{h['file']}", "rb").read()).hexdigest() == h["sha256"]


# ---------------------------------------------------------------- lock, retry, safe loading, legacy, adapters
def test_export_without_a_lock_skips_cleanup(bank_a, bank_b, feats, tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    p = str(tmp_path / "b")
    bank_a.export(p)
    old = set(os.listdir(p))

    def refuse(*a, **k):
        raise OSError("no locks here")
    monkeypatch.setattr(fcntl, "flock", refuse)
    v = bank_b.export(p)                                  # still succeeds
    loaded = ph.Bundle.load(p)
    assert loaded.version == v
    _same(_p(loaded, feats), _p(bank_b, feats))
    assert old - {"manifest.json"} <= set(os.listdir(p))  # the previous generation's files were kept


def test_reader_gives_up_with_a_clear_error_when_the_bundle_keeps_changing(bank_a, tmp_path, monkeypatch):
    p = str(tmp_path / "b")
    bank_a.export(p)
    real = bank_mod._read_bytes
    n = {"i": 0}

    def churn(path):
        data = real(path)
        if path.endswith("manifest.json"):
            n["i"] += 1
            return data + b" " * n["i"]                   # a different manifest on every read
        return data[:-1] + bytes([data[-1] ^ 1])          # and a head file that doesn't match

    monkeypatch.setattr(bank_mod, "_read_bytes", churn)
    with pytest.raises(ValueError, match="kept changing"):
        ph.Bundle.load(p)
    assert n["i"] >= bank_mod._LOAD_ATTEMPTS


def test_load_never_unpickles_without_opt_in_and_uses_allow_pickle_false(bank_a, tmp_path, monkeypatch):
    p = str(tmp_path / "b")
    bank_a.export(p)
    seen = {"np": [], "pickle": 0}
    real_load = np.load

    def spy_np(f, *a, **k):
        seen["np"].append((type(f).__name__, k.get("allow_pickle")))
        return real_load(f, *a, **k)

    def spy_pickle(*a, **k):
        seen["pickle"] += 1
        raise AssertionError("pickle.loads must not be called")

    monkeypatch.setattr(bank_mod.np, "load", spy_np)
    monkeypatch.setattr(bank_mod.pickle, "loads", spy_pickle)
    ph.Bundle.load(p)
    assert seen["np"] and all(t == "BytesIO" and ap is False for t, ap in seen["np"])
    assert seen["pickle"] == 0
    # a pickled head is refused without the opt-in, and still never reaches pickle.loads
    h = ph.SklearnHead(__import__("sklearn.linear_model", fromlist=["x"]).LogisticRegression())
    custom = ph.HeadBank(bank_a.features, bank_a.data, layer=8).add("eligible", head=h)
    _fit(custom)
    q = str(tmp_path / "c")
    custom.export(q)
    with pytest.raises(ValueError, match="allow_pickle"):
        ph.Bundle.load(q)
    assert seen["pickle"] == 0


LEGACY = os.path.join(os.path.dirname(__file__), "data", "legacy_bundle_v021")


def test_bundle_written_by_release_0_2_1_still_loads_and_predicts(tmp_path):
    import shutil
    p = str(tmp_path / "legacy")
    shutil.copytree(LEGACY, p)
    os.remove(os.path.join(p, "expected_p.npy"))
    want = np.load(os.path.join(LEGACY, "expected_p.npy"))
    data = make_toy_dataset(600)
    bb = ph.Backbone("toy/causal-tiny", ph.Prompt("Classify this."), dtype="fp32")
    feats = bb.extract(data, layers=[4, 8], progress=False)
    with pytest.raises(ValueError, match="HMAC"):
        ph.Bundle.load(p, key="wrong")
    bundle = ph.Bundle.load(p, key="k")
    out = bundle.predict(feats)
    np.testing.assert_allclose(np.stack([out["eligible"]["p"], out["promo"]["p"]]), want,  # float32 features
                               atol=1e-4)                       # differ slightly across CPUs
    assert bundle.manifest["format"] == "probehead-bundle/2"
    assert "modality" not in bundle.manifest["backbone"]
    try:                                                  # defaults reproduce the key, or a clear error
        kw = bundle.backbone_kwargs()
    except ValueError as e:
        assert "did not record" in str(e) and "export" in str(e)
    else:
        assert ph.Backbone(**kw).key == bundle.backbone_key


def test_legacy_manifest_without_settings_needs_matching_defaults(bank_a, bb, tmp_path):
    p = str(tmp_path / "b")
    bank_a.export(p, backbone=bb)
    m = ph.Bundle.load(p).manifest
    stripped = {k: v for k, v in m["backbone"].items() if k not in ("modality", "adapter_options")}
    ok = ph.Bundle(dict(m, backbone=stripped), {})
    assert ph.Backbone(**ok.backbone_kwargs()).key == bb.key        # defaults reproduce the key
    odd = ph.Bundle(dict(m, backbone=dict(stripped, frames=3)), {})
    with pytest.raises(ValueError, match="did not record"):
        odd.backbone_kwargs()


class _Ref:
    def __init__(self, hash):
        self.path, self.hash = "/nowhere", hash


def test_backbone_kwargs_with_adapter(bank_a, bb, tmp_path):
    p = str(tmp_path / "b")
    bank_a.export(p, backbone=bb)
    m = ph.Bundle.load(p).manifest
    lora = ph.Bundle(dict(m, backbone=dict(m["backbone"], adapter_hash="abc123")), {})
    with pytest.raises(ValueError, match="adapter=ph.load_adapter"):
        lora.backbone_kwargs()
    with pytest.raises(ValueError, match="hash"):
        lora.backbone_kwargs(adapter=_Ref("other"))
    ref = _Ref("abc123")
    assert lora.backbone_kwargs(adapter=ref)["adapter"] is ref
    plain = ph.Bundle.load(p)
    with pytest.raises(ValueError, match="without a LoRA adapter"):
        plain.backbone_kwargs(adapter=ref)
    assert "adapter" not in plain.backbone_kwargs()
