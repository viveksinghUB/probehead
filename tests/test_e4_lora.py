"""e4_lora.py (seed, held-out source features) and e4_heldout_probe.py match the recipes they compare with."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "benchmarks", "paper"))
sys.path.insert(0, os.path.join(HERE, "..", "benchmarks"))

pytest.importorskip("sklearn")
pytest.importorskip("scipy")

import common_paper as cp  # noqa: E402
import cpu_v2  # noqa: E402
import e4_heldout_probe as hp  # noqa: E402
import e4_lora as el  # noqa: E402
from test_paper_scripts import _bundle  # noqa: E402

import probehead as ph  # noqa: E402


def test_seed_zero_keeps_the_original_names_and_fold_seeds():
    assert el.out_name("text", "m", [0, 1, 2, 3, 4]) == "e4_lora_text_m.json"
    assert el.out_name("text", "m", [0, 2]) == "e4_lora_text_m_f02.json"
    assert el.out_name("text", "m", [0, 1, 2, 3, 4], seed=1) == "e4_lora_text_m_seed1.json"
    assert el.out_name("text", "m", [3], seed=1, exclude="sms") == "e4_lora_text_m_excl-sms_seed1_f3.json"
    assert [el.run_seed(0, f) for f in range(5)] == [0, 1, 2, 3, 4]
    assert len({el.run_seed(s, f) for s in range(3) for f in range(5)}) == 15


def test_heldout_probe_is_the_fixed_probe_of_cpu_v2(tmp_path):
    """Fitting on the labelled records of one task alone gives cpu_v2's probe_full row for it."""
    b = cp.Bundle(_bundle(tmp_path), strict=False)
    sp = b.fold(0)
    feats = b.features()
    out, *_ = cpu_v2.evaluate_split(b, sp, b.tasks, feats, other_fpr=False)
    keep = [n for n, v in enumerate(b.y["b"]) if v >= 0]
    L = max(feats.available_layers)
    X = b.layers[L][keep].astype(np.float32)
    rows = hp.fixed_probe([b.ids[n] for n in keep], [sp[n] for n in keep], X, {"b": b.y["b"][keep]}, L)
    assert rows["b"][0] == out["probe_full"]["b"]


def test_hidden_features_are_the_extractors_last_mean_read(tmp_path):
    """Fresh adapters (B = 0): the adapted features equal probehead's last+mean read of the frozen model."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from tiny_models import qwen3_text
    from transformers import AutoTokenizer
    path = qwen3_text()
    texts = ["short one", "a somewhat longer text about the weather and the sea", "x " * 40]
    recs = [{"id": f"r{n}", "input": t, "split": "train"} for n, t in enumerate(texts)]
    data = ph.Dataset.from_records(recs)
    prompt = ph.Prompt(question=el.question("text"), answer_opener=el.OPENER)
    bb = ph.Backbone(path, prompt, dtype="fp32", device="cpu", pooling="last+mean",
                     adapter_options={"max_input_tokens": 16})
    L = bb.num_layers
    ref = bb.extract(data, layers=[L], batch_size=2, progress=False).layers[L]
    enc = el.Encoder(AutoTokenizer.from_pretrained(path), el.question("text"), 16)
    torch.manual_seed(0)
    model = el.Model(path, 2, "cpu", 8, 16, 0.0, False)
    got = el.hidden_features(model, enc, [enc(t) for t in texts], 2)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)
