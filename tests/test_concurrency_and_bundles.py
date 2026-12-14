"""Concurrency (truncate/extract/adapt), calibration status, unpinned revisions and torn bundle reads."""
import json
import threading
import warnings

import numpy as np
import pytest

import probehead as ph
from probehead import bank as bank_mod
from probehead.adapters.toy import make_toy_dataset
from probehead.calibrate import Platt

WAIT = 20


@pytest.fixture(scope="module")
def data():
    return make_toy_dataset(120)


def _toy():
    return ph.Backbone("toy/causal-tiny", ph.Prompt("q?"), dtype="fp32")


# ------------------------------------------------------------------ A. truncate vs. in-flight extraction
def test_A_truncate_waits_for_in_flight_extraction(data):
    bb = _toy()
    bb.extract(data, layers=[8], ids=data.ids[:2], progress=False)       # load
    impl = bb._impl
    real = impl.readout
    started, release = threading.Event(), threading.Event()

    def slow_readout(*a, **k):
        started.set()
        assert release.wait(WAIT)
        return real(*a, **k)
    impl.readout = slow_readout
    result = {}

    def extractor():
        try:
            result["feats"] = bb.extract(data, layers=[8], ids=data.ids[:4], batch_size=2, progress=False)
        except BaseException as e:               # noqa: BLE001
            result["err"] = e

    def truncator():
        bb.truncate(4)
        result["truncated"] = True
    te = threading.Thread(target=extractor)
    te.start()
    assert started.wait(WAIT)
    tt = threading.Thread(target=truncator)
    tt.start()
    tt.join(1.0)
    truncated_while_extracting = not tt.is_alive()     # a correct lock keeps truncate waiting
    release.set()
    te.join(WAIT)
    tt.join(WAIT)
    assert not truncated_while_extracting and "err" not in result, (
        f"truncate() completed while an extraction was in flight={truncated_while_extracting}; "
        f"in-flight extraction outcome: {result.get('err', 'ok')!r}")


@pytest.mark.parametrize("layer", [True, np.bool_(True), 4.0, "4"])
def test_A_truncate_rejects_non_integer_layers(layer):
    bb = _toy()
    with pytest.raises((TypeError, ValueError)):
        bb.truncate(layer)
    assert bb.truncated_at is None, f"truncated_at stored as {bb.truncated_at!r}"


# ------------------------------------------------------------------ B. adapt() racing extract()
def test_B_extract_during_adapt_does_not_poison_frozen_cache(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from test_adapt import _TinyHFTextAdapter as _Base

    class _TinyHFTextAdapter(_Base):
        def load(self, *a, **k):
            super().load(*a, **k)
            self.torch = torch
    recs = [{"id": f"r{i}", "input": w, "split": s, "label": y} for i, (w, s, y) in enumerate(
        [("nice", "train", 1), ("bad", "train", 0), ("good", "train", 1), ("awful", "train", 0),
         ("fine", "val", 1), ("poor", "val", 0)])]
    d = ph.Dataset.from_records(recs, text_col=None)

    def mk():
        return ph.Backbone("tiny/llama", ph.Prompt("Is it positive?", answer_opener='{"label": "'),
                           dtype="fp32", device="cpu", model_adapter=_TinyHFTextAdapter())
    bb = mk()
    torch.manual_seed(0)
    # reference: frozen features (same seeded weights come from the adapter's own random init)
    bb.extract(d, layers=[1], progress=False)
    frozen = np.array(bb.extract(d, layers=[1], progress=False).at(1).X)

    stepped, release = threading.Event(), threading.Event()
    real_step = torch.optim.AdamW.step
    me = threading.get_ident()

    def step(self, *a, **k):
        out = real_step(self, *a, **k)
        if threading.get_ident() != me and not stepped.is_set():
            stepped.set()
            assert release.wait(WAIT)
        return out
    torch.optim.AdamW.step = step
    err = {}

    def run():
        try:
            cfg = ph.TrainConfig(epochs=1, lr=0.5, batch_size=2, output_dir=str(tmp_path / "ad"))
            ph.adapt(bb, d, train=cfg)
        except BaseException as e:           # noqa: BLE001
            err["e"] = e
    t = threading.Thread(target=run)
    try:
        t.start()
        assert stepped.wait(WAIT), err
        out = {}

        def extractor():
            out["mid"] = bb.extract(d, layers=[1], cache=str(tmp_path / "cache"), progress=False)
        te = threading.Thread(target=extractor)
        te.start()
        te.join(1.0)
        extracted_while_adapting = not te.is_alive()      # a correct lock keeps extract waiting
    finally:
        release.set()
        t.join(WAIT)
        torch.optim.AdamW.step = real_step
    te.join(WAIT)
    assert "e" not in err, err
    assert not extracted_while_adapting, "extract() ran while adapt() was modifying the model"
    np.testing.assert_allclose(out["mid"].at(1).X, frozen, atol=1e-6,
                               err_msg="extract() after adapt() must see the restored frozen model")
    # after adapt() restored the model, the cache under the frozen key must hold frozen features
    again = bb.extract(d, layers=[1], cache=str(tmp_path / "cache"), progress=False)
    np.testing.assert_allclose(again.at(1).X, frozen, atol=1e-6,
                               err_msg="adapted-model features were cached under the frozen backbone key")


# ------------------------------------------------------------------ C. calibration status / fallback
def _fallback_cases():
    z_const = np.zeros(10)
    y = np.array([1] + [0] * 9)
    yield "constant", z_const, y
    z = np.linspace(0, 1, 10)                      # one positive with the LOWEST score: slope <= 0
    yield "negative_slope", z, y


@pytest.mark.parametrize("name,z,y", list(_fallback_cases()), ids=lambda v: v if isinstance(v, str) else "")
def test_C_base_rate_fallback_returns_the_base_rate(name, z, y):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pl = Platt.fit(z, y)
    msgs = " ".join(str(x.message) for x in w)
    assert "base rate" in msgs, f"no fallback warning: {msgs!r}"
    p = float(pl(z).mean())
    assert abs(p - y.mean()) < 1e-3, f"constant probability is {p:.4f}, prevalence {y.mean()}"


def test_C_numerically_compromised_fit_is_not_silently_reported_as_calibrated():
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 20)
    z = 1e12 + rng.normal(size=40) + 3 * y
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            pl = Platt.fit(z, y)
        except ValueError:
            return                                   # rejecting is acceptable
    assert any(issubclass(x.category, RuntimeWarning) and "lost precision" in str(x.message) for x in w), \
        "test setup: no precision-loss warning"
    status = [a for a in ("status", "drift", "ok", "converged", "fallback", "info") if hasattr(pl, a)]
    assert status, "Platt returned a plain (a, c) pair with no record of the failed fold-back"


def test_C_bank_records_calibration_status(data):
    bb = _toy()
    f = bb.extract(data, layers=[8], progress=False)
    bank = ph.HeadBank(f, data, layer=8).add("eligible")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bank.fit(select_n_boot=10)
    info = bank.heads["eligible"].info
    assert any("calib" in k and "base_rate" not in k and k != "n_calib" for k in info), \
        f"no calibration status in head info: {sorted(info)}"


# ------------------------------------------------------------------ D. unpinned revision is not enforced
def _unpinned(resolved):
    bb = ph.Backbone("toy/causal-tiny", ph.Prompt("q?"), dtype="fp32")      # revision=None (unpinned)
    bb._ensure_loaded()
    bb._impl.resolved_revision = resolved                                    # what an HF adapter records
    return bb


def test_D_unpinned_bundle_enforces_resolved_revision(data, tmp_path):
    bb = _unpinned("commit-A")
    f = bb.extract(data, layers=[8], progress=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bank = ph.HeadBank(f, data, layer=8).add("eligible").fit(select_n_boot=10)
        bank.export(str(tmp_path / "b"), backbone=bb)
    man = json.load(open(tmp_path / "b" / "manifest.json"))["backbone"]
    assert man["revision"] is None and man["resolved_revision"] == "commit-A"   # recorded...
    bundle = ph.Bundle.load(str(tmp_path / "b"))
    # ...but is it enforced? A backbone that resolved to a different commit must not pass.
    other = _unpinned("commit-B")
    pinned_kw = bundle.backbone_kwargs()["revision"]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            bundle.check_backbone(other)
            passed = True
        except Exception:                          # noqa: BLE001
            passed = False
    assert not passed or w or pinned_kw == "commit-A", \
        "check_backbone accepts a different resolved commit silently; backbone_kwargs() revision=None"


# ------------------------------------------------------------------ E. A -> B -> A during Bundle.load
def test_E_reader_retries_when_manifest_returns_to_the_same_bytes(data, tmp_path, monkeypatch):
    bb = _toy()
    f = bb.extract(data, layers=[8], progress=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bank = ph.HeadBank(f, data, layer=8).add("eligible").fit(select_n_boot=10)
    p = str(tmp_path / "b")
    bank.export(p)
    real = bank_mod._read_bytes
    state = {"vanished": False}

    def read(path):
        if not path.endswith("manifest.json") and not state["vanished"]:
            state["vanished"] = True               # B committed and removed A's head file...
            raise FileNotFoundError(path)          # ...then A was re-published: same manifest bytes
        return real(path)
    monkeypatch.setattr(bank_mod, "_read_bytes", read)
    loaded = ph.Bundle.load(p)                      # a complete A bundle exists, so this must succeed
    assert state["vanished"] and loaded.version == json.load(open(f"{p}/manifest.json"))["version"]
