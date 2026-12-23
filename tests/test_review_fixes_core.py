"""Regression tests for the core fixes in reviews/TRIAGE.md (L1-L23, D5)."""
import json
import os
import warnings

import numpy as np
import pytest

import probehead as ph
from probehead.adapters.toy import make_toy_dataset
from probehead.bank import _policy
from probehead.features import FeatureCache
from probehead.metrics import precision_recall_f1


@pytest.fixture(scope="module")
def data():
    return make_toy_dataset(900)


@pytest.fixture(scope="module")
def bb():
    return ph.Backbone("toy/causal-tiny", ph.Prompt("q?"), dtype="fp32", pooling="last+mean")


@pytest.fixture(scope="module")
def feats(bb, data):
    return bb.extract(data, layers=[4, 6, 8], progress=False)


def _fit(bank, names=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bank.fit(names, select_n_boot=50)


# ---------------------------------------------------------------- L1 / L15 select
class _Recorder(ph.LogisticHead):
    seen = []

    def fit(self, X, y, X_val=None, y_val=None):
        _Recorder.seen.append(None if X_val is None else len(X_val))
        return super().fit(X, y, X_val, y_val)


def test_scoring_split_never_chooses_C(feats, data):
    n_val = int((data.labels("eligible", data.split_ids("val")) >= 0).sum())
    n_test = len(data.split_ids("test"))
    assert n_val != n_test
    _Recorder.seen = []
    ph.compare(feats.at(4), feats.at(8), data, "eligible", split="test", n_boot=20, head_factory=_Recorder)
    assert _Recorder.seen == [n_val, n_val]             # C chosen on val, test only scored


def test_select_layer_refuses_held_out_splits(feats, data):
    for split in ("test", "calib"):
        with pytest.raises(ValueError, match="allow_held_out"):
            ph.select_layer(feats, data, "eligible", split=split, n_boot=20)
    _Recorder.seen = []
    n_val = int((data.labels("eligible", data.split_ids("val")) >= 0).sum())
    c = ph.select_layer(feats, data, "eligible", split="test", n_boot=20, allow_held_out=True,
                        head_factory=_Recorder)
    assert len(_Recorder.seen) == len(feats.available_layers)
    assert c.layer in feats.available_layers and set(_Recorder.seen) == {n_val}


def test_select_layer_warns_when_reference_is_not_full_depth(bb, data, feats):
    shallow = bb.extract(data, layers=[4, 6], progress=False)
    with pytest.warns(UserWarning, match="not the full model"):
        ph.select_layer(shallow, data, "eligible", n_boot=20)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*full model")
        ph.select_layer(feats, data, "eligible", n_boot=20)   # layer 8 of 8 extracted: no warning


# ---------------------------------------------------------------- L2 / L23 features
def test_saving_a_pooled_view_never_touches_the_original_cache(bb, data, tmp_path):
    cache = str(tmp_path / "c")
    full = bb.extract(data, layers=[8], cache=cache, progress=False)
    with pytest.raises(ValueError, match="view"):
        full.pooled("last").save(cache, data, include_text=bb.prompt.include_text)
    # a cache-level write with the wrong pooling or width is refused too
    with pytest.raises(ValueError, match="pooling"):
        FeatureCache(cache, bb.key, 8, "last").write(8, ["x"], np.zeros((1, 32)))
    with pytest.raises(ValueError, match="width"):
        FeatureCache(cache, bb.key, 8, "last+mean").write(8, ["x"], np.zeros((1, 7)))
    again = bb.extract(data, layers=[8], cache=cache, progress=False)
    assert again.at(8).X.shape == full.at(8).X.shape
    np.testing.assert_array_equal(again.at(8).X, full.at(8).X)


def test_duplicate_ids_and_odd_width_are_rejected():
    X = np.zeros((2, 4), np.float32)
    with pytest.raises(ValueError, match="duplicate"):
        ph.Features(["a", "a"], {1: X}, "k", 1)
    with pytest.raises(ValueError, match="duplicate"):
        ph.FeatureView(X, ["a", "a"], 1, "k").rows(["a"])
    with pytest.raises(ValueError, match="odd width"):
        ph.Features(["a", "b"], {1: X, 2: np.zeros((2, 5), np.float32)}, "k", 2, "last+mean")
    # layers of different widths are each split by their own width
    mixed = ph.Features(["a", "b"], {1: np.arange(8.).reshape(2, 4), 2: np.arange(12.).reshape(2, 6)},
                        "k", 2, "last+mean")
    assert mixed.pooled("mean").layers[2].shape == (2, 3)
    np.testing.assert_array_equal(mixed.pooled("mean").layers[1], [[2, 3], [6, 7]])


# ---------------------------------------------------------------- L3 / L4 / L10 export
def test_empty_bank_cannot_export_predict_or_evaluate(feats, data, tmp_path):
    bank = ph.HeadBank(feats, data, layer=8)
    with pytest.raises(RuntimeError, match="fit"):
        bank.export(str(tmp_path / "b"))
    assert not os.path.exists(tmp_path / "b")
    with pytest.raises(RuntimeError, match="no fitted heads"):
        bank.predict(feats)
    with pytest.raises(RuntimeError, match="no fitted heads"):
        bank.evaluate("val")


def test_empty_bundle_load_is_a_clear_error(tmp_path):
    os.makedirs(tmp_path / "b")
    json.dump({"format": "probehead-bundle/2", "backbone_key": "k", "layers": [], "heads": {},
               "version": "x"}, open(tmp_path / "b" / "manifest.json", "w"))
    with pytest.raises(ValueError, match="no heads"):
        ph.Bundle.load(str(tmp_path / "b"))


def test_failed_export_leaves_existing_bundle_intact(feats, data, tmp_path):
    p = str(tmp_path / "b")
    bank = _fit(ph.HeadBank(feats, data, layer=8).add("eligible"))
    version = bank.export(p)
    before = {f: open(os.path.join(p, f), "rb").read() for f in os.listdir(p)}
    other = _fit(ph.HeadBank(feats, data, layer=8).add("eligible", threshold=0.9).add("promo"))
    wrong = ph.Backbone("toy/causal-tiny", ph.Prompt("other?"), dtype="fp32", pooling="last+mean")
    with pytest.raises(ph.BackboneMismatch):
        other.export(p, backbone=wrong)
    with pytest.raises(ValueError, match="empty"):
        other.export(p, key="")
    assert {f: open(os.path.join(p, f), "rb").read() for f in os.listdir(p)} == before
    assert ph.Bundle.load(p).version == version
    assert not [d for d in os.listdir(tmp_path) if ".tmp-" in d]


def test_reexport_replaces_bundle_and_removes_stale_heads(feats, data, tmp_path, monkeypatch):
    import contextlib
    import time

    from probehead import bank as bank_mod

    @contextlib.contextmanager
    def held(directory):                                  # cleanup is lock-only work: pretend it is held
        yield True
    monkeypatch.setattr(bank_mod, "_dir_lock", held)
    p = str(tmp_path / "b")
    _fit(ph.HeadBank(feats, data, layer=8).add("eligible").add("promo")).export(p)
    old = time.time() - 3600                              # clearly older than the next export
    for f in os.listdir(p):
        os.utime(os.path.join(p, f), (old, old))
    v = _fit(ph.HeadBank(feats, data, layer=8).add("promo")).export(p)
    b = ph.Bundle.load(p)
    assert b.version == v and list(b.heads) == ["promo"]
    assert sorted(os.listdir(p)) == sorted(["manifest.json", b.manifest["heads"]["promo"]["file"]])
    assert not [d for d in os.listdir(tmp_path) if ".tmp-" in d]


def test_manifest_stores_and_checks_the_full_digest(feats, data, tmp_path):
    p = str(tmp_path / "b")
    _fit(ph.HeadBank(feats, data, layer=8).add("eligible")).export(p)
    m = json.load(open(f"{p}/manifest.json"))
    assert len(m["digest"]) == 64 and m["version"] == m["digest"][:12]
    m["digest"] = m["digest"][:12] + "0" * 52            # short id still matches, full digest doesn't
    json.dump(m, open(f"{p}/manifest.json", "w"))
    with pytest.raises(ValueError, match="version hash"):
        ph.Bundle.load(p)
    del m["digest"]                                      # format 3 requires the full digest
    json.dump(m, open(f"{p}/manifest.json", "w"))
    with pytest.raises(ValueError, match="full 64-hex"):
        ph.Bundle.load(p)
    m["format"] = "probehead-bundle/2"                   # format 2: the short version is checked
    from probehead.bank import _content_digest, _file_entry
    m["version"] = _content_digest(m, [_file_entry(p, x["file"]) for x in m["heads"].values()])[:12]
    json.dump(m, open(f"{p}/manifest.json", "w"))
    ph.Bundle.load(p)


# ---------------------------------------------------------------- L5 / L6 / L9 fit and add
class _Boom(ph.LogisticHead):
    def fit(self, *a, **k):
        raise RuntimeError("boom")


def test_fit_is_all_or_nothing(feats, data):
    bank = _fit(ph.HeadBank(feats, data, layer=8).add("eligible").add("promo"))
    before = dict(bank.heads)
    bank.specs["promo"].head = _Boom()
    with pytest.raises(RuntimeError, match="boom"):
        _fit(bank)
    assert bank.heads == before and bank.heads["eligible"] is before["eligible"]
    with pytest.raises(ValueError, match="Unknown heads"):
        bank.fit(["eligible", "nope"])
    assert bank.heads == before


def test_fit_empty_names_is_a_noop(feats, data):
    bank = ph.HeadBank(feats, data, layer=8).add("eligible")
    assert _fit(bank, []).heads == {}
    assert list(_fit(bank, "eligible").heads) == ["eligible"]


def test_add_rejects_reserved_and_bad_names_and_drops_stale_heads(feats, data):
    bank = ph.HeadBank(feats, data, layer=8)
    for bad in ("_policy", "", 3, None):
        with pytest.raises(ValueError, match="name|reserved"):
            bank.add(bad, task="eligible")
    _fit(bank.add("eligible"))
    with pytest.warns(UserWarning, match="replaces"):
        bank.add("eligible", threshold=0.5)
    assert "eligible" not in bank.heads                   # stale fitted head is never served
    assert _fit(bank).heads["eligible"].threshold == 0.5


# ---------------------------------------------------------------- L8 subclass export
class _Shifted(ph.LogisticHead):
    def logit(self, X):
        return super().logit(X) + 3.0


def test_logistic_subclass_is_exported_as_pickle(feats, data, tmp_path):
    bank = _fit(ph.HeadBank(feats, data, layer=8).add("eligible", head=_Shifted()))
    p = str(tmp_path / "b")
    bank.export(p)
    assert json.load(open(f"{p}/manifest.json"))["heads"]["eligible"]["kind"] == "pickle"
    b = ph.Bundle.load(p, allow_pickle=True)
    np.testing.assert_allclose(b.predict(feats)["eligible"]["p"], bank.predict(feats)["eligible"]["p"])


# ---------------------------------------------------------------- L11 validation
def test_platt_fit_validates_input():
    for z, y in [([], []), ([0.1, 0.2], [0]), ([[0.1], [0.2]], [0, 1]), ([0.1, np.nan], [0, 1]),
                 ([0.1, 0.2], [0, 2]), ([0.1, np.inf], [0, 1])]:
        with pytest.raises(ValueError):
            ph.Platt.fit(z, y)


def test_choose_threshold_validates_rules_and_input():
    p, y = [0.1, 0.4, 0.6, 0.9], [0, 0, 1, 1]
    for rule in (1.5, -0.1, float("nan"), {"precision": 0}, {"precision": 1.2}, {"recall": float("nan")},
                 {"precision": 0.5, "recall": 0.5}, {"f1": 0.5}, {}, "accuracy", {"recall": "high"}):
        with pytest.raises(ValueError):
            ph.choose_threshold(p, y, rule)
    assert ph.choose_threshold(p, y, 0.3) == 0.3 and ph.choose_threshold(p, y, np.float32(1)) == 1.0
    with pytest.raises(ValueError, match="NaN"):
        ph.choose_threshold([0.1, np.nan], [0, 1])
    with pytest.raises(ValueError):
        ph.choose_threshold([0.1, 0.2], [0, 1, 1])


def test_logistic_head_validates_input():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(40, 4)), np.tile([0, 1], 20)
    with pytest.raises(ValueError, match="columns"):
        ph.LogisticHead().fit(X, y, rng.normal(size=(10, 1)), np.tile([0, 1], 5))
    with pytest.raises(ValueError, match="binary"):
        ph.LogisticHead().fit(X, np.tile([0, 2], 20))
    ph.LogisticHead().fit(X, y, X[:10], y[:10])


# ---------------------------------------------------------------- L21 fast thresholds
def _old_choose_threshold(p, y, rule="f1"):          # verbatim copy of the O(n*k) version
    p, y = np.asarray(p, float), np.asarray(y)
    if isinstance(rule, (int, float)) and not isinstance(rule, bool):
        return float(rule)
    cands = np.unique(p)
    if isinstance(rule, dict):
        (kind, target), = rule.items()
        best = None
        for t in cands:
            P, R, _ = precision_recall_f1(y, p >= t)
            if kind == "precision" and P >= target:
                return float(t)
            if kind == "recall" and R >= target:
                best = float(t)
        if best is None:
            raise ValueError("none")
        return best
    scores = []
    for t in cands:
        d = p >= t
        if rule == "f1":
            s = precision_recall_f1(y, d)[2]
        else:
            tpr = (d & (y == 1)).sum() / max(1, (y == 1).sum())
            tnr = (~d & (y == 0)).sum() / max(1, (y == 0).sum())
            s = (tpr + tnr) / 2
        scores.append(s)
    scores = np.asarray(scores)
    first = int(np.argmax(scores >= scores.max() - 1e-12))
    return float(cands[first] if first == 0 else (cands[first - 1] + cands[first]) / 2)


def test_fast_threshold_matches_the_old_implementation():
    rng = np.random.default_rng(0)
    rules = ["f1", "balanced_accuracy", {"precision": 0.5}, {"precision": 0.8}, {"precision": 1},
             {"recall": 0.3}, {"recall": 0.9}, {"recall": 1.0}]
    for trial in range(300):
        n = int(rng.integers(1, 60))
        y = (rng.random(n) < rng.uniform(0.05, 0.95)).astype(int)
        p = rng.random(n)
        if trial % 2:                                    # heavy ties
            p = np.round(p * rng.integers(1, 6)) / 5
        for rule in rules:
            if not y.any() or (y.all() and rule == "balanced_accuracy"):    # undefined, so it raises
                with pytest.raises(ValueError):
                    ph.choose_threshold(p, y, rule)
                continue
            try:
                want = _old_choose_threshold(p, y, rule)
            except ValueError:
                with pytest.raises(ValueError):
                    ph.choose_threshold(p, y, rule)
                continue
            assert ph.choose_threshold(p, y, rule) == want, (trial, rule)


def test_threshold_midpoint_between_adjacent_floats():
    lo = 0.5
    hi = np.nextafter(lo, 1.0)
    t = ph.choose_threshold([0.1, lo, hi, 0.9], [0, 0, 1, 1])
    assert t == hi                                       # the midpoint would round down to lo


# ---------------------------------------------------------------- L17 / L18 evaluate
def test_evaluate_band_and_unrounded_threshold(feats, data):
    bank = _fit(ph.HeadBank(feats, data, layer=8).add("eligible"))
    narrow = bank.evaluate("val", n_boot=20, band=1e-9).rows["eligible"]
    wide = bank.evaluate("val", n_boot=20, band=1.0).rows["eligible"]
    assert narrow["borderline_share"] == 0.0 and wide["borderline_share"] == 1.0
    assert wide["threshold"] == bank.heads["eligible"].threshold
    assert bank.evaluate("val", n_boot=20).to_dict()["heads"]["eligible"]["threshold"] == \
        bank.heads["eligible"].threshold
    assert f"{bank.heads['eligible'].threshold:.3f}" in str(bank.evaluate("val", n_boot=20))


def test_failed_test_evaluation_is_not_counted(feats, data, monkeypatch):
    bank = _fit(ph.HeadBank(feats, data, layer=8).add("eligible"))
    real = bank._xy
    monkeypatch.setattr(bank, "_xy", lambda *a: (_ for _ in ()).throw(RuntimeError("io")))
    with pytest.raises(RuntimeError):
        bank.evaluate("test", n_boot=20)
    monkeypatch.setattr(bank, "_xy", real)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*evaluated")
        bank.evaluate("test", n_boot=20)                 # first successful call: no warning
    with pytest.warns(UserWarning, match="evaluated 2 times"):
        bank.evaluate("test", n_boot=20)


# ---------------------------------------------------------------- L19 / L20 / D5
def test_soft_or_keeps_tiny_probabilities():
    out = {"a": {"p": np.array([1e-20, 0.5]), "margin": np.array([-0.5, 0.1])},
           "b": {"p": np.array([1e-20, 0.5]), "margin": np.array([-0.5, -0.1])}}
    s = _policy(out)["soft_or"]
    np.testing.assert_allclose(s, [2e-20, 0.75], rtol=1e-12)


def test_base_rate_warning_fires_on_relative_shift(feats, data):
    rng = np.random.default_rng(1)
    rate = {"train": 0.03, "val": 0.1, "calib": 0.12, "test": 0.1}
    recs = []
    for r in data.records:
        r = dict(r)
        r["rare"] = int(rng.random() < rate[r["split"]])
        recs.append(r)
    d2 = ph.Dataset.from_records(recs, text_col=None, group_col="asset")
    with pytest.warns(UserWarning, match=r"base rate differs.*\d+/\d+.*may not transfer"):
        ph.HeadBank(feats, d2, layer=8).add("rare").fit()


def test_raw_array_error_names_the_class(feats, data, tmp_path):
    bank = _fit(ph.HeadBank(feats, data, layer=8).add("eligible"))
    with pytest.raises(TypeError, match=r"^HeadBank\.predict needs.*bank\.predict\(bb\.extract"):
        bank.predict(feats.at(8).X)
    bank.export(str(tmp_path / "b"))
    with pytest.raises(TypeError, match=r"^Bundle\.predict needs.*bundle\.predict\(bb\.extract\(data, "
                                        r"layers=bundle\.layers\)\)"):
        ph.Bundle.load(str(tmp_path / "b")).predict(feats.at(8).X)


# ---------------------------------------------------------------- add(): build before replacing
class _NoCopy(ph.LogisticHead):
    def __deepcopy__(self, memo):
        raise RuntimeError("cannot copy")


def test_add_failure_keeps_the_existing_spec_and_fitted_head(feats, data):
    bank = _fit(ph.HeadBank(feats, data, layer=8).add("eligible"))
    spec, fitted = bank.specs["eligible"], bank.heads["eligible"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError, match="cannot copy"):
            bank.add("eligible", head=_NoCopy())
    assert bank.specs["eligible"] is spec and bank.heads["eligible"] is fitted
    bank.predict(feats)                                  # still serves
    with pytest.warns(UserWarning, match="already exists"):
        bank.add("eligible")                             # a good replacement drops the fitted head
    assert "eligible" not in bank.heads and bank.specs["eligible"] is not spec


def test_add_accepts_a_falsy_head_object(feats, data):
    class _Falsy(ph.LogisticHead):
        def __bool__(self):
            return False
    assert isinstance(ph.HeadBank(feats, data, layer=8).add("eligible", head=_Falsy()).specs["eligible"].head,
                      _Falsy)


# ---------------------------------------------------------------- choose_threshold / Platt / LogisticHead
def test_choose_threshold_validates_input_for_every_rule():
    for rule in ("f1", 0.5, {"recall": 0.5}):
        for p in ([0.1, 1.2], [-0.1, 0.5], [0.1, np.nan]):
            with pytest.raises(ValueError, match="probabilit|NaN"):
                ph.choose_threshold(p, [0, 1], rule)
        with pytest.raises(ValueError, match="same length"):
            ph.choose_threshold([0.1, 0.9], [0, 1, 1], rule)
        with pytest.raises(ValueError, match="at least one row"):
            ph.choose_threshold([], [], rule)
    assert ph.choose_threshold([0.1, 0.9], [0, 1], 0.3) == 0.3


def test_platt_handles_extreme_scores():
    pl = ph.Platt.fit(np.array([-1e200, 1e200]), np.array([0, 1]))
    assert np.isfinite([pl.a, pl.c]).all() and pl.a > 0
    p = pl(np.array([-1e200, 1e200]))
    assert p[0] < 0.5 < p[1]
    z = np.random.default_rng(0).normal(size=300)
    y = (z + np.random.default_rng(1).normal(size=300) > 0).astype(int)
    scaled = ph.Platt.fit(z * 1e6, y)
    base = ph.Platt.fit(z, y)
    np.testing.assert_allclose([scaled.a * 1e6, scaled.c], [base.a, base.c], rtol=1e-6)


def test_logistic_head_refit_is_clean_and_cs_are_validated(feats, data):
    for bad in ((), (0.0, 1.0), (-1.0,), (float("nan"),), (float("inf"),)):
        with pytest.raises(ValueError, match="Cs"):
            ph.LogisticHead(Cs=bad)
    ids = data.split_ids("train")
    X, y = feats.at(8).rows(ids), data.labels("eligible", ids)
    vids = data.split_ids("val")
    Xv, yv = feats.at(8).rows(vids), data.labels("eligible", vids)
    h = ph.LogisticHead(Cs=(1e-3, 1.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h.fit(X, y, Xv, yv)
        assert set(h.val_auroc) == {1e-3, 1.0}
        h.Cs = (0.5, 2.0, 7.0)                           # a refit must not see the earlier grid's results
        h.fit(X, y, Xv, yv)
    assert set(h.val_auroc) == {0.5, 2.0, 7.0} and h.C in h.val_auroc
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h.fit(X, y)                                      # no validation set: no stale metadata
    assert h.val_auroc == {} and h.info()["val_auroc_by_C"] == {}
    before = (h.C, h.w.copy(), h.b)
    with pytest.raises(ValueError):
        h.fit(X, y, Xv[:, :3], yv)
    assert before[0] == h.C and np.array_equal(before[1], h.w) and before[2] == h.b


# ---------------------------------------------------------------- evaluate counts only finished evaluations
def test_evaluation_count_is_committed_after_the_warning(feats, data):
    bank = _fit(ph.HeadBank(feats, data, layer=8).add("eligible"))
    bank.evaluate("test", n_boot=20)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*evaluated")
        with pytest.raises(UserWarning, match="evaluated 2 times"):
            bank.evaluate("test", n_boot=20)             # the warning itself was raised as an error
    assert bank._opened["test"] == 1
    with pytest.warns(UserWarning, match="evaluated 2 times"):
        bank.evaluate("test", n_boot=20)
    assert bank._opened["test"] == 2


# ------------------------------------------------------------ selection: exact rows, comparison label
class _Spy(ph.Head):
    """Scores a row by its first feature and records the rows it was fit on / asked to score."""
    fits: list = []
    scored: list = []

    def fit(self, X, y, X_val=None, y_val=None):
        _Spy.fits.append((np.array(X), None if X_val is None else np.array(X_val)))
        return self

    def logit(self, X):
        _Spy.scored.append(np.array(X))
        return np.asarray(X)[:, 0]


@pytest.fixture()
def flipped():
    """Layer 1 ranks val perfectly and test backwards; layer 2 is uninformative."""
    n = 40
    recs, X1, X2 = [], [], []
    rng = np.random.default_rng(0)
    for split, flip in (("train", False), ("val", False), ("calib", False), ("test", True)):
        for i in range(n):
            y = i % 2
            s = float(i) + 0.5
            recs.append({"id": f"{split}{i}", "input": None, "split": split, "y": y})
            X1.append([(s if y else -s) * (-1 if flip else 1), 0.0])
            X2.append([float(rng.normal()), 1.0])
    d = ph.Dataset.from_records(recs, text_col=None)
    f = ph.Features([r["id"] for r in recs], {1: np.array(X1), 2: np.array(X2)}, "k", 2)
    return d, f


def test_compare_scores_exactly_the_requested_rows(flipped):
    d, f = flipped
    for split in ("val", "test"):
        _Spy.fits, _Spy.scored = [], []
        c = ph.compare(f.at(1), f.at(2), d, "y", split=split, n_boot=20, head_factory=_Spy)
        ids = d.split_ids(split)
        want = [f.at(1).rows(ids), f.at(2).rows(ids)]
        assert len(_Spy.scored) == 2 and len(_Spy.fits) == 2
        for got, w in zip(_Spy.scored, want):
            np.testing.assert_array_equal(got, w)
        for (xtr, xva), lay in zip(_Spy.fits, (1, 2)):   # fit on train, C chosen on val, never on `split`
            np.testing.assert_array_equal(xtr, f.at(lay).rows(d.split_ids("train")))
            np.testing.assert_array_equal(xva, f.at(lay).rows(d.split_ids("val")))
        assert c.split == split
        assert c.auroc[0] == (1.0 if split == "val" else 0.0)    # opposite on val and test


def test_comparison_text_labels_selection_diagnostics(flipped):
    d, f = flipped
    val = str(ph.compare(f.at(1), f.at(2), d, "y", split="val", n_boot=50, head_factory=_Spy))
    assert "selection diagnostic" in val and "is better" not in val
    test = ph.compare(f.at(2), f.at(1), d, "y", split="test", n_boot=50, head_factory=_Spy)
    assert "selection diagnostic" not in str(test) and ("is better" in str(test) or "no clear" in str(test))


def test_select_layer_scores_val_rows_only(flipped):
    d, f = flipped
    _Spy.fits, _Spy.scored = [], []
    ph.select_layer(f, d, "y", n_boot=20, head_factory=_Spy)
    ids = d.split_ids("val")
    assert len(_Spy.scored) == 2 and len(_Spy.fits) == 2
    for got, lay in zip(_Spy.scored, (2, 1)):            # reference (deepest) first, then the others
        np.testing.assert_array_equal(got, f.at(lay).rows(ids))


# ---------------------------------------------------------------- rare labels: the relative-shift branch
def _with_rates(data, train, calib):
    recs = []
    counts = {}
    sizes = {s: len(data.split_ids(s)) for s in ("train", "val", "calib", "test")}
    pos = {"train": round(train * sizes["train"]), "calib": round(calib * sizes["calib"]),
           "val": round(0.1 * sizes["val"]), "test": round(0.1 * sizes["test"])}
    for r in data.records:
        r = dict(r)
        k = counts.get(r["split"], 0)
        counts[r["split"]] = k + 1
        r["rare"] = int(k < pos[r["split"]])
        recs.append(r)
    return ph.Dataset.from_records(recs, text_col=None, group_col="asset"), pos, sizes


def _base_rate_warnings(feats, d):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ph.HeadBank(feats, d, layer=8).add("rare").fit()
    return [str(x.message) for x in w if "base rate differs" in str(x.message)]


def test_relative_branch_fires_when_absolute_gap_is_small(feats, data):
    d, pos, sizes = _with_rates(data, 0.01, 0.08)
    rt, rc = pos["train"] / sizes["train"], pos["calib"] / sizes["calib"]
    assert abs(rt - rc) < 0.1 and max(rt, rc) < 0.2 and max(rt, rc) > 2 * min(rt, rc)   # only branch 2
    msgs = _base_rate_warnings(feats, d)
    assert len(msgs) == 1 and f"{pos['train']}/{sizes['train']}" in msgs[0]


def test_no_base_rate_warning_for_a_modest_rare_shift(feats, data):
    d, pos, sizes = _with_rates(data, 0.05, 0.08)
    rt, rc = pos["train"] / sizes["train"], pos["calib"] / sizes["calib"]
    assert abs(rt - rc) < 0.1 and max(rt, rc) <= 2 * min(rt, rc)
    assert _base_rate_warnings(feats, d) == []


# ---------------------------------------------------------------- non-finite scores, band, preflight, copies
def _tamper(feats, row=3):
    X = {k: v.copy() for k, v in feats.layers.items()}
    for v in X.values():
        v[row, :] = np.nan
    return ph.Features(feats.ids, X, feats.backbone_key, feats.num_layers, feats.pooling,
                       feats.source_pooling)


def test_non_finite_features_raise_naming_head_and_rows(feats, data):
    bank = _fit(ph.HeadBank(feats, data, layer=8).add("eligible"))
    bad = _tamper(feats)
    with pytest.raises(ValueError, match=r"Head 'eligible'.*NaN or infinite.*" + feats.ids[3]):
        bank.predict(bad)
    bank2 = ph.HeadBank(bad, data, layer=8)
    bank2.heads = bank.heads
    with pytest.raises(ValueError, match="Head 'eligible'.*NaN or infinite"):
        bank2.evaluate("train", n_boot=10)


@pytest.mark.parametrize("band", [-0.1, float("nan"), float("inf"), True, "x", None])
def test_band_must_be_finite_and_non_negative(feats, data, band):
    bank = _fit(ph.HeadBank(feats, data, layer=8).add("eligible"))
    with pytest.raises(ValueError, match="band"):
        bank.predict(feats, band=band)
    with pytest.raises(ValueError, match="band"):
        bank.evaluate("val", n_boot=10, band=band)


def test_report_records_band(feats, data):
    bank = _fit(ph.HeadBank(feats, data, layer=8).add("eligible"))
    rep = bank.evaluate("val", n_boot=10, band=0.07)
    assert rep.band == 0.07 and rep.to_dict()["band"] == 0.07


def test_layer_keys_are_plain_ints(feats, data):
    f = ph.Features(feats.ids, {np.int64(k): v for k, v in feats.layers.items()}, feats.backbone_key,
                    feats.num_layers, feats.pooling, feats.source_pooling)
    bank = _fit(ph.HeadBank(f, data, layer=np.int64(8)).add("eligible", layer="auto"))
    assert all(type(k) is int for k in bank.layers) and type(bank.heads["eligible"].layer) is int
    assert type(ph.select_layer(f, data, "eligible", n_boot=10).layer) is int
    assert all(type(k) is int for k in ph.HeadBank(f.at(np.int64(8)), data).features.layers)


def test_feature_view_keeps_source_pooling(feats, data):
    view = feats.at(8)                                   # last+mean view of a last+mean extraction
    bank = ph.HeadBank(view, data)
    assert bank.source_pooling == view.source_pooling
    assert bank.features.num_layers == getattr(view, "num_layers", view.layer)


def test_threshold_rule_is_copied_at_add(feats, data):
    rule = {"precision": 0.8}
    bank = ph.HeadBank(feats, data, layer=8).add("eligible", threshold=rule)
    rule["precision"] = 0.99
    assert bank.specs["eligible"].threshold_rule == {"precision": 0.8}
    _fit(bank)
    assert bank.heads["eligible"].threshold_rule == {"precision": 0.8}
    assert bank.heads["eligible"].threshold_rule is not bank.specs["eligible"].threshold_rule


def test_single_class_split_fails_before_any_selection(feats, data, monkeypatch):
    d2 = _with_label(data, "eligible", "calib", 0)
    called = []
    import probehead.select as sel
    monkeypatch.setattr(sel, "_val_scores", lambda *a, **k: called.append(1))
    bank = ph.HeadBank(feats, d2, layer=8).add("promo", layer="auto").add("eligible", layer="auto")
    with pytest.raises(ValueError, match=r"Head 'eligible'.*split 'calib'.*task 'eligible'.*0 positive"):
        bank.fit(select_n_boot=10)
    assert not called


def _with_label(data, task, split, value):
    import copy
    d2 = copy.copy(data)
    d2.records = [dict(r, **{task: value}) if r[data.split_col] == split else dict(r) for r in data.records]
    d2.__dict__.pop("_cache", None)
    return d2


def test_auto_selection_keeps_the_winning_candidate(feats, data):
    made = []

    class Counting(ph.LogisticHead):
        def fit(self, *a, **k):
            made.append(self)
            return super().fit(*a, **k)

    bank = ph.HeadBank(feats, data).add("eligible", head=Counting(), layer="auto")
    n_before = len(made)
    _fit(bank)
    fitted = bank.heads["eligible"].head
    assert any(fitted is m for m in made[n_before:])
    assert len(made) == len(feats.available_layers)      # one fit per candidate layer, no refit


def test_auto_selection_returns_the_exact_winning_candidate(feats, data):
    class Marked(ph.LogisticHead):
        def fit(self, X, y, X_val=None, y_val=None):
            self.marker = (X.shape[1], float(np.asarray(X).sum()))   # identifies the features it saw
            made.append(self)
            return super().fit(X, y, X_val, y_val)

    made = []
    bank = ph.HeadBank(feats, data).add("eligible", head=Marked(), layer="auto", pooling="auto")
    n_before = len(made)
    _fit(bank)
    fh = bank.heads["eligible"]
    cands = made[n_before:]
    assert len(cands) == len(feats.available_layers) * 3           # one per (layer, pooling), no refit
    assert sum(fh.head is m for m in cands) == 1
    rows = bank.features.pooled(fh.pooling).at(fh.layer).rows(bank.data.split_ids("train"))
    ytr = bank.data.labels("eligible", bank.data.split_ids("train"))
    keep = ytr >= 0
    assert fh.head.marker == (rows[keep].shape[1], float(rows[keep].sum()))


def test_platt_is_translation_invariant():
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.4).astype(int)
    z = rng.normal(size=300) + 2.0 * y
    from probehead.calibrate import Platt
    base = Platt.fit(z, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        shifted = Platt.fit(z + 1e6, y)
    np.testing.assert_allclose(shifted(z + 1e6), base(z), atol=1e-6)


def test_platt_warns_when_folding_loses_precision():
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.4).astype(int)
    z = 2.0 ** 52 + rng.normal(size=300) * 0.5 + y
    from probehead.calibrate import Platt
    with pytest.warns(RuntimeWarning, match="large offset"):
        Platt.fit(z, y)


# ---------------------------------------------------------------- 0.3.1 fixes
def test_directly_built_feature_view_works_in_a_bank(feats, data):
    X = feats.at(8).X
    v = ph.FeatureView(X, list(feats.ids), 8, feats.backbone_key)
    assert getattr(v, "num_layers", None) is None
    bank = _fit(ph.HeadBank(v, data).add("eligible"))
    out = bank.predict(v)
    assert out["eligible"]["p"].shape == (len(feats.ids),)
    assert np.isfinite(out["eligible"]["p"]).all()
    assert bank.evaluate("val", n_boot=10).rows["eligible"]["n"] > 0


def test_bank_source_pooling_follows_a_derived_view(feats, data):
    v = feats.pooled("mean").at(4)
    bank = ph.HeadBank(v, data)
    assert bank.source_pooling == "last+mean"
    assert bank.features.pooling == "mean"


def test_platt_large_same_sign_scores_keep_order_without_overflow():
    z = np.array([1e308, 1.1e308])
    with np.errstate(over="raise", invalid="raise"):
        pl = ph.Platt.fit(z, np.array([0, 1]))
        assert np.isfinite([pl.a, pl.c]).all() and pl.a > 0
        p = pl(z)
    assert p[0] < p[1]


def test_platt_constant_scores_still_fall_back_to_base_rate():
    with pytest.warns(UserWarning, match="identical"):
        pl = ph.Platt.fit(np.full(4, 3.0), np.array([0, 1, 0, 1]))
    assert pl.a == 0.0


def test_replaced_head_must_be_refit_before_predict_evaluate_export(feats, data, tmp_path):
    bank = _fit(ph.HeadBank(feats, data, layer=8).add("eligible").add("promo"))
    with pytest.warns(UserWarning, match="replaces"):
        bank.add("promo", threshold=0.4)
    for call in (lambda: bank.predict(feats), lambda: bank.evaluate("val", n_boot=10),
                 lambda: bank.export(str(tmp_path / "b"))):
        with pytest.raises(ValueError, match=r"\['promo'\].*fit\(\)"):
            call()
    assert not os.path.exists(tmp_path / "b")
    _fit(bank)
    assert set(bank.predict(feats)) == {"eligible", "promo", "_policy"}


class FirstColumn(ph.Head):
    def fit(self, X, y, X_val=None, y_val=None):
        return self

    def logit(self, X):
        return np.asarray(X)[:, 0]


def test_non_finite_feature_with_finite_score_is_rejected(feats, data):
    bank = _fit(ph.HeadBank(feats, data, layer=8).add("eligible", head=FirstColumn()))
    X = feats.at(8).X.copy()
    X[3, -1] = np.nan
    bad = ph.Features(feats.ids, {8: X}, feats.backbone_key, feats.num_layers, feats.pooling,
                      feats.source_pooling)
    with pytest.raises(ValueError, match=r"Head 'eligible'.*NaN or infinite features.*" + feats.ids[3]):
        bank.predict(bad)
    path = str(__import__("tempfile").mkdtemp())
    bank.export(path)
    with pytest.raises(ValueError, match="Head 'eligible'.*NaN or infinite features"):
        ph.Bundle.load(path, allow_pickle=True).predict(bad)


@pytest.mark.parametrize("ref", [True, 4.9, "8", np.float64(8.0)])
def test_select_layer_rejects_bad_reference(feats, data, ref):
    with pytest.raises(ValueError, match="reference"):
        ph.select_layer(feats, data, "eligible", reference=ref, n_boot=10)


def test_select_layer_rejects_reference_not_extracted(feats, data):
    with pytest.raises(ValueError, match="not extracted"):
        ph.select_layer(feats, data, "eligible", reference=5, n_boot=10)


@pytest.mark.parametrize("margin", [float("nan"), float("inf"), -0.1, True, "x", None])
def test_select_layer_rejects_bad_margin(feats, data, margin):
    with pytest.raises(ValueError, match="margin"):
        ph.select_layer(feats, data, "eligible", margin=margin, n_boot=10)


@pytest.mark.parametrize("n_boot", [0, -1, 2.5, True])
def test_select_layer_rejects_bad_n_boot(feats, data, n_boot):
    with pytest.raises(ValueError, match="n_boot"):
        ph.select_layer(feats, data, "eligible", n_boot=n_boot)


def test_logistic_head_survives_features_whose_std_overflows():
    X = np.array([[-1e200], [-1e200], [1e200], [1e200]])
    y = np.array([0, 0, 1, 1])
    with np.errstate(over="raise", invalid="raise"):
        big = ph.LogisticHead(Cs=(1.0,)).fit(X, y)
    small = ph.LogisticHead(Cs=(1.0,)).fit(X / 1e200, y)
    assert big.w[0] != 0 and np.isfinite(big.w).all()
    assert (big.logit(X) > 0).tolist() == [False, False, True, True]
    np.testing.assert_allclose(big.w * 1e200, small.w, rtol=1e-9)
    np.testing.assert_allclose(big.b, small.b, rtol=1e-9, atol=1e-12)


def test_logistic_head_rejects_non_finite_features():
    with pytest.raises(ValueError, match="NaN or infinite"):
        ph.LogisticHead().fit(np.array([[np.nan], [1.0]]), np.array([0, 1]))
