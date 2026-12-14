"""Per-head layer/pooling, head copying, bundle signing (review 3: F1, F3, F5)."""
import json
import warnings

import numpy as np
import pytest

import probehead as ph
from probehead.adapters.toy import make_toy_dataset


@pytest.fixture(scope="module")
def setup():
    data = make_toy_dataset(900)
    bb = ph.Backbone("toy/causal-tiny", ph.Prompt("q?"), dtype="fp32", pooling="last+mean")
    feats = bb.extract(data, layers=[4, 6, 8], progress=False)
    return data, bb, feats


def _fit(bank):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bank.fit(select_n_boot=200)


def test_one_head_object_can_be_reused(setup):
    data, _, feats = setup
    h = ph.LogisticHead()
    shared = _fit(ph.HeadBank(feats, data, layer=8).add("eligible", head=h).add("promo", head=h))
    separate = _fit(ph.HeadBank(feats, data, layer=8).add("eligible").add("promo"))
    assert shared.heads["eligible"].head is not shared.heads["promo"].head
    assert h.w is None                                     # the caller's object is untouched
    np.testing.assert_allclose(shared.heads["eligible"].head.w, separate.heads["eligible"].head.w)


def _reference_choice(feats, data, task, n_boot):
    """The selection rule the benchmarks used (benchmarks/common.evaluate_variants, before
    it moved into the library): per pooling, select_layer on val; best rounded val AUROC,
    ties to the cheaper layer, first pooling in POOLINGS order wins exact ties."""
    best = None
    for p in ("last", "mean", "last+mean"):
        c = ph.select_layer(feats.pooled(p), data, task, n_boot=n_boot)
        val = next(r["auroc"] for r in c.rows if r["layer"] == c.layer)
        cand = (round(val, 4), -c.layer, p, c.layer)
        best = cand if best is None or cand[:2] > best[:2] else best
    return best[3], best[2]


def test_auto_layer_and_pooling_match_the_benchmark_rule(setup):
    data, _, feats = setup
    bank = _fit(ph.HeadBank(feats, data).add("eligible", layer="auto", pooling="auto")
                .add("promo", layer="auto", pooling="auto"))
    for t in ("eligible", "promo"):
        fh = bank.heads[t]
        assert (fh.layer, fh.pooling) == _reference_choice(feats, data, t, 200)


def test_mixed_heads_export_and_serve_from_one_pass(setup, tmp_path):
    data, bb, feats = setup
    bank = _fit(ph.HeadBank(feats, data)
                .add("e_last4", task="eligible", layer=4, pooling="last")
                .add("e_mean8", task="eligible", layer=8, pooling="mean")
                .add("p_auto", task="promo", layer="auto", pooling="auto"))
    assert {bank.heads["e_last4"].layer, bank.heads["e_mean8"].layer} == {4, 8}
    rep = bank.evaluate("test", n_boot=50)
    assert rep.rows["e_mean8"]["pooling"] == "mean" and "layer" in str(rep)
    bank.export(str(tmp_path / "b"), backbone=bb)
    b = ph.Bundle.load(str(tmp_path / "b"))
    assert b.layers == bank.layers and b.source_pooling == "last+mean"
    new = make_toy_dataset(30, seed=5)
    served = bb.extract(new, layers=b.layers, progress=False)          # one pass, all heads
    out_b, out_k = b.predict(served), bank.predict(served)
    for n in bank.heads:
        np.testing.assert_allclose(out_b[n]["p"], out_k[n]["p"])
    # a slice computed by hand equals what the bank used
    d = feats.at(8).X.shape[1] // 2
    fh = bank.heads["e_mean8"]
    np.testing.assert_allclose(bank.predict(feats)["e_mean8"]["p"], fh.proba(feats.at(8).X[:, d:]))


def test_guard_rails_on_inputs(setup):
    data, _, feats = setup
    bank = _fit(ph.HeadBank(feats, data).add("a", task="eligible", layer=4).add("b", task="promo", layer=8))
    with pytest.raises(TypeError, match="unsafe=True"):
        bank.predict(feats.at(8).X)
    with pytest.raises(ValueError, match="different layers"):
        bank.predict(feats.at(8).X, unsafe=True)
    with pytest.raises(ValueError, match="layer 4"):
        bank.predict(feats.subset(feats.ids, [8]))
    last_only = ph.Backbone("toy/causal-tiny", ph.Prompt("q?"), dtype="fp32").extract(
        data, layers=[8], progress=False)
    with pytest.raises(ValueError, match="pooling='last\\+mean'"):
        ph.HeadBank(last_only, data).add("x", task="eligible", pooling="auto").fit()


def test_bundle_hmac(setup, tmp_path):
    data, _, feats = setup
    bank = _fit(ph.HeadBank(feats, data, layer=8).add("eligible"))
    p = str(tmp_path / "b")
    bank.export(p, key="s3cret")
    ph.Bundle.load(p, key="s3cret")
    with pytest.warns(UserWarning, match="signed"):
        ph.Bundle.load(p)
    with pytest.raises(ValueError, match="HMAC"):
        ph.Bundle.load(p, key="wrong")
    # an attacker edits the threshold and re-stamps the (unkeyed) version hash
    from probehead.bank import _content_digest, _file_entry
    m = json.load(open(f"{p}/manifest.json"))
    m["heads"]["eligible"]["threshold"] = 0.99
    m["digest"] = _content_digest(m, [_file_entry(p, x["file"]) for x in m["heads"].values()])
    m["version"] = m["digest"][:12]
    json.dump(m, open(f"{p}/manifest.json", "w"))
    ph.Bundle.load(p)                                   # the checksum alone can't catch this...
    with pytest.raises(ValueError, match="HMAC"):
        ph.Bundle.load(p, key="s3cret")                 # ...the key does


def test_hmac_covers_the_full_digest_and_rejects_empty_keys(setup, tmp_path):
    data, _, feats = setup
    bank = _fit(ph.HeadBank(feats, data, layer=8).add("eligible"))
    with pytest.raises(ValueError, match="empty"):
        bank.export(str(tmp_path / "e"), key="")
    p = str(tmp_path / "b")
    bank.export(p, key=b"k")
    from probehead.bank import _content_digest, _file_entry, _sign
    m = json.load(open(f"{p}/manifest.json"))
    full = _content_digest(m, [_file_entry(p, x["file"]) for x in m["heads"].values()])
    assert len(full) == 64 and m["hmac"] == _sign(b"k", full) and m["version"] == full[:12]


def test_numpy_int_layers_and_bad_layers(setup, tmp_path):
    data, bb, feats = setup
    bank = _fit(ph.HeadBank(feats, data).add("eligible", layer=np.int64(6)))
    bank.export(str(tmp_path / "b"))
    b = ph.Bundle.load(str(tmp_path / "b"))
    assert b.layers == [6] and isinstance(b.heads["eligible"].layer, int)
    b.predict(feats)
    with pytest.raises(TypeError):
        ph.HeadBank(feats, data).add("x", task="eligible", layer=True)
    with pytest.raises(AttributeError, match="no default layer"):
        _ = ph.HeadBank(feats, data).view


def test_bundle_rejects_dot_file_names(setup, tmp_path):
    data, _, feats = setup
    p = str(tmp_path / "b")
    _fit(ph.HeadBank(feats, data, layer=8).add("eligible")).export(p)
    m = json.load(open(f"{p}/manifest.json"))
    m["heads"]["eligible"]["file"] = ".."
    json.dump(m, open(f"{p}/manifest.json", "w"))
    with pytest.raises(ValueError, match="plain file name"):
        ph.Bundle.load(p)


def test_single_pooling_features_serve_heads_that_read_it(setup):
    data, _, feats = setup
    bank = _fit(ph.HeadBank(feats, data).add("a", task="eligible", layer=8, pooling="mean"))
    mean_only = feats.pooled("mean")
    np.testing.assert_allclose(bank.predict(mean_only)["a"]["p"], bank.predict(feats)["a"]["p"])
    with pytest.raises(ValueError, match="pooling"):
        bank.predict(feats.pooled("last"))


def test_format1_bundle_still_loads(setup, tmp_path):
    """A bundle in the earlier format (concatenated-file version hash) loads and predicts."""
    import hashlib

    from probehead.bank import _bundle_version
    data, _, _ = setup
    feats = ph.Backbone("toy/causal-tiny", ph.Prompt("q?"), dtype="fp32").extract(
        data, layers=[8], progress=False)                     # format 1 = single-pooling features
    p = str(tmp_path / "b")
    bank = _fit(ph.HeadBank(feats, data, layer=8).add("eligible"))
    bank.export(p)
    m = json.load(open(f"{p}/manifest.json"))
    for k in ("layers", "source_pooling", "version"):
        m.pop(k)
    m.update(format="probehead-bundle/1", layer=8)
    for h in m["heads"].values():
        h.pop("layer"), h.pop("pooling")
    d = hashlib.sha256()
    for h in m["heads"].values():
        d.update(open(f"{p}/{h['file']}", "rb").read())
    m["version"] = _bundle_version(m, d.hexdigest())
    json.dump(m, open(f"{p}/manifest.json", "w"))
    b = ph.Bundle.load(p)
    assert b.layer == 8
    np.testing.assert_allclose(b.predict(feats.at(8))["eligible"]["p"], bank.predict(feats)["eligible"]["p"])
