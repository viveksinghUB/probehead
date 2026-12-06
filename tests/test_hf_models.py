"""End-to-end checks on tiny random versions of real architectures (CPU, fp32).

Needs network access to the Hugging Face Hub for config/tokenizer files only.
Skipped automatically when transformers or the Hub is unavailable.
"""
import os

import numpy as np
import pytest

transformers = pytest.importorskip("transformers")
import probehead as ph  # noqa: E402

pytestmark = pytest.mark.hf

TEXTS = ["WIN a FREE iPhone now!!! click here", "are we still on for lunch tomorrow?",
         "Limited offer: 50% off all shoes today only", "can you send me the report",
         "URGENT: your account is locked, verify now", "happy birthday! have a great day",
         "Cheap meds online, no prescription", "the meeting moved to 3pm",
         "You have been selected for a cash prize", "thanks, see you soon",
         "Buy one get one free at our store", "I'll call you after work"]


def text_data():
    recs = []
    for i, t in enumerate(TEXTS):
        split = ("train", "val", "calib", "test")[(i // 2) % 4]
        recs.append({"id": f"t{i}", "input": t, "split": split, "spam": int(i % 2 == 0)})
    return ph.Dataset.from_records(recs, text_col=None)


def vision_data():
    rng = np.random.default_rng(0)
    recs = []
    for i in range(8):
        media = (rng.integers(0, 255, (56, 56, 3), dtype=np.uint8) if i % 2 == 0
                 else rng.integers(0, 255, (4, 56, 56, 3), dtype=np.uint8))   # image / video
        recs.append({"id": f"m{i}", "input": media, "caption": f"clip {i}",
                     "split": ("train", "val", "calib", "test")[(i // 2) % 4], "label": i % 2})
    return ph.Dataset.from_records(recs, text_col="caption")


def _tiny(builder):
    import tiny_models
    try:
        return getattr(tiny_models, builder)()
    except ImportError as e:  # architecture not in this transformers version (e.g. Qwen4 on 4.57)
        pytest.skip(f"not available in transformers {transformers.__version__}: {e}")
    except Exception as e:  # no network / hub hiccup; on CI that's a failure, not a skip
        if os.environ.get("CI"):
            raise
        pytest.skip(f"could not build tiny model: {e}")


CASES = [("qwen3_text", "text", text_data), ("qwen4_text", "text", text_data),
         ("qwen25_vl", "vision", vision_data)]


@pytest.fixture(scope="module", params=CASES, ids=[c[0] for c in CASES])
def case(request):
    builder, modality, make = request.param
    path = _tiny(builder)
    prompt = ph.Prompt(question="Should this be flagged? Answer YES or NO.")
    bb = ph.Backbone(path, prompt, modality=modality, dtype="fp32", device="cpu", frames=4)
    return builder, path, modality, prompt, bb, make()


def test_extract_and_batch_consistency(case):
    _, _, _, _, bb, data = case
    L = bb.num_layers
    f4 = bb.extract(data, layers=[1, L], batch_size=4, progress=False)
    f1 = bb.extract(data, layers=[1, L], batch_size=1, progress=False)
    assert f4.at(L).X.shape == (len(data.ids), bb._impl.hidden_size)
    assert np.isfinite(f4.at(L).X).all()
    # left padding + attention mask must make batching irrelevant
    np.testing.assert_allclose(f4.at(L).X, f1.at(L).X, atol=2e-4, rtol=1e-3)


def test_readout_matches_generation(case):
    _, _, _, _, bb, data = case
    res = bb.verify_readout(data, "YES", "NO", n=6, batch_size=3, tol=1e-3)
    assert res["passed"], res


def test_zero_shot_probabilities(case):
    _, _, _, _, bb, data = case
    p = bb.zero_shot(data, "YES", "NO", batch_size=4)
    assert p.shape == (len(data.ids),) and ((p >= 0) & (p <= 1)).all()


def test_truncated_model_reproduces_cached_layer(case):
    builder, path, modality, prompt, bb, data = case
    L = bb.num_layers
    k = max(1, L // 2)
    full = bb.extract(data, layers=[k, L], batch_size=4, progress=False)
    cut = ph.Backbone(path, prompt, modality=modality, dtype="fp32", device="cpu", frames=4).truncate(k)
    assert cut.key == bb.key and cut.num_layers == k
    fk = cut.extract(data, layers=[k], batch_size=4, progress=False)
    np.testing.assert_allclose(fk.at(k).X, full.at(k).X, atol=2e-4, rtol=1e-3)
    with pytest.raises(ValueError):
        cut.extract(data, layers=[L], progress=False)
    with pytest.raises(RuntimeError):
        cut.zero_shot(data, "YES", "NO")


def test_heads_on_real_features(case):
    _, _, _, _, bb, data = case
    task = "spam" if "spam" in data.records[0] else "label"
    feats = bb.extract(data, layers=[bb.num_layers], progress=False)
    bank = ph.HeadBank(feats, data, layer=bb.num_layers).add(task, head=ph.LogisticHead(Cs=(1.0,)))
    bank.fit()
    out = bank.predict(feats.at(bb.num_layers))
    assert out[task]["p"].shape == (len(data.ids),)


@pytest.mark.parametrize("pooling", ["mean", "last+mean"])
def test_pooling_batch_invariant_and_truncation_exact(case, pooling):
    """Mean pooling must ignore padding (batch 1 == batch 4) and survive truncation exactly."""
    builder, path, modality, prompt, bb, data = case
    L = bb.num_layers
    k = max(1, L // 2)
    pb = ph.Backbone(path, prompt, modality=modality, dtype="fp32", device="cpu", frames=4, pooling=pooling)
    assert pb.key != bb.key                                   # pooling is part of the identity
    f4 = pb.extract(data, layers=[k, L], batch_size=4, progress=False)
    f1 = pb.extract(data, layers=[k, L], batch_size=1, progress=False)
    np.testing.assert_allclose(f4.at(L).X, f1.at(L).X, atol=2e-4, rtol=1e-3)
    last = bb.extract(data, layers=[L], batch_size=4, progress=False).at(L).X
    if pooling == "last+mean":
        assert f4.at(L).X.shape[1] == 2 * last.shape[1]
        np.testing.assert_allclose(f4.at(L).X[:, : last.shape[1]], last, atol=2e-4, rtol=1e-3)
    cut = ph.Backbone(path, prompt, modality=modality, dtype="fp32", device="cpu", frames=4,
                      pooling=pooling).truncate(k)
    np.testing.assert_allclose(cut.extract(data, layers=[k], batch_size=4, progress=False).at(k).X,
                               f4.at(k).X, atol=2e-4, rtol=1e-3)


def test_export_records_revision_and_warns_when_unpinned(case, tmp_path):
    _, _, _, _, bb, data = case
    task = "spam" if "spam" in data.records[0] else "label"
    feats = bb.extract(data, layers=[bb.num_layers], progress=False)
    bank = ph.HeadBank(feats, data, layer=bb.num_layers).add(task, head=ph.LogisticHead(Cs=(1.0,))).fit()
    with pytest.warns(UserWarning, match="pinned revision"):
        bank.export(str(tmp_path / "b"), backbone=bb)
    import json
    manifest = json.load(open(tmp_path / "b" / "manifest.json"))
    assert "resolved_revision" in manifest["backbone"]
