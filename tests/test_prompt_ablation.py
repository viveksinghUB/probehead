"""Prompt ablation: default prompt unchanged, arms as planned, strict averaging and decision rule."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "benchmarks", "paper"), os.path.join(HERE, "..", "benchmarks")]

pytest.importorskip("sklearn")
pytest.importorskip("scipy")

import prompt_ablation as pa  # noqa: E402
from prompt_arms import ARMS, META  # noqa: E402

import probehead as ph  # noqa: E402


def test_classify_arm_is_the_benchmark_prompt():
    default = ph.Prompt(question="Read the following text and classify it.", answer_opener='{"label": "')
    assert ARMS["classify"] == default and ARMS["classify"].hash == default.hash


def test_arms_render_as_planned_and_have_distinct_hashes():
    text = "a {text} with {braces}"
    assert ARMS["none"].render(text) == text
    assert ARMS["oneword"].render(text) == f'This text: "{text}" means in one word:'
    assert ARMS["describe"].render(text).endswith(f"\n\nText:\n{text}")
    assert len({p.hash for p in ARMS.values()}) == len(ARMS) and set(META) <= set(ARMS)


def _bundle(path, X, arm, ids=("a", "b")):
    np.savez(path, ids=np.array(ids), **{"X/2": np.asarray(X, np.float16), "y/t": np.array([0, 1], np.int8)},
             meta=np.array(json.dumps({"kind": "text", "prompt_arm": arm, "extract_seconds": 2.0})))
    return str(path)


def test_average_is_the_mean_and_refuses_other_records(tmp_path):
    a = _bundle(tmp_path / "a.npz", [[1, 2], [3, 4]], "meta-topic")
    b = _bundle(tmp_path / "b.npz", [[3, 4], [5, 6]], "meta-intent")
    pa.average(str(tmp_path / "avg.npz"), [a, b])
    z = np.load(tmp_path / "avg.npz")
    meta = json.loads(str(z["meta"]))
    assert z["X/2"].tolist() == [[2, 3], [4, 5]]
    assert meta["extract_seconds"] == 4.0 and meta["prompt_arm"] == "meta-avg"
    other = _bundle(tmp_path / "c.npz", [[1, 2], [3, 4]], "meta-intent", ids=("a", "c"))
    with pytest.raises(ValueError, match="differ"):
        pa.average(str(tmp_path / "bad.npz"), [a, other])


def _result(shift, seed=0):
    rng = np.random.default_rng(seed)

    def row():
        other = {k: 0.5 + 0.1 * rng.random() for k in ("pr_auc", "f1", "ece")}
        return {"auroc": 0.9 + shift + 0.002 * rng.random(), **other}
    heads = [{m: {t: row() for t in ("x", "y")} for m in ("probe_full", "probe_auto")} for _ in range(5)]
    counts = {"train": 60, "val": 13, "calib": 13, "test": 14}
    return {"records": 10, "extract_seconds": 1.0,
            "folds": {str(f): {"heads": h, "split_counts": counts} for f, h in enumerate(heads)}}


@pytest.mark.parametrize("shift,verdict", [(0.02, "describe helps"), (-0.02, "describe hurts"),
                                           (0.002, "no clear difference")])
def test_report_applies_the_fixed_rule(tmp_path, monkeypatch, shift, verdict):
    monkeypatch.setattr(pa, "OUT", str(tmp_path))
    for name, r in ((f"folds_text_{pa.MODEL}", _result(0)), ("prompt_ablation_text_classify", _result(0)),
                    ("prompt_ablation_text_describe", _result(shift, seed=1))):
        (tmp_path / f"{name}.json").write_text(json.dumps(r))
    res = pa.report("text")
    assert res["sanity"]["pass"] and res["decision"] == verdict
