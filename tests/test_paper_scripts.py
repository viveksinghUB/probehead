"""The paper's analysis scripts fail closed: strict groups, resume fingerprints, strict summaries."""
from __future__ import annotations

import json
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
import summarize_v2 as sv  # noqa: E402

import probehead as ph  # noqa: E402

WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi".split()


def _bundle(tmp_path, kind="synthetic", n=400, name="bundle_syn.npz"):
    rng = np.random.default_rng(0)
    ids = [f"r{i}" for i in range(n)]
    ya = rng.integers(0, 2, n)
    yb = rng.integers(0, 2, n)
    recs = []
    for i in range(n):
        words = list(rng.choice(WORDS, 6)) + (["good"] if ya[i] else ["bad"])
        recs.append({"id": ids[i], "input": " ".join(words), "group": f"g{i // 2}", "source": "s",
                     "split": "train", "a": int(ya[i]), "b": int(yb[i]) if i % 3 else None})
    data = ph.Dataset.from_records(recs, text_col=None)
    d = 8
    sig = (ya * 2 - 1)[:, None]
    layers = {k: (rng.normal(size=(n, 2 * d)) + sig * (0.3 * k)).astype(np.float32) for k in (2, 4)}
    feats = ph.Features(ids, layers, "syn", 4, "last+mean")
    zs = {"a": (ya * 1.5 + rng.normal(size=n)).astype(np.float32)}
    path = str(tmp_path / name)
    cp.export_bundle(path, feats, data, ["a", "b"], model="syn", zero_shot=zs, meta={"kind": kind})
    return path


def test_group_spanning_two_classes_is_refused():
    with pytest.raises(ValueError, match="class"):
        cp.fold_splits(["x", "y"], ["g", "g"], 0, labels=[0, 1])


def test_split_digests_change_with_membership():
    a = cp.split_digests(["1", "2", "3"], ["train", "test", "val"])
    b = cp.split_digests(["1", "2", "3"], ["test", "train", "val"])
    assert a["val"] == b["val"] and a["test"] != b["test"]


def test_required_group_file_missing_or_incomplete(tmp_path):
    path = _bundle(tmp_path, kind="text")       # results/paper/groups_text.json exists but lacks these ids
    with pytest.raises((ValueError, FileNotFoundError)):
        cp.Bundle(path)
    b = cp.Bundle(path, strict=False)
    assert b.group_source == "bundle"


def test_folds_and_budget_record_provenance_and_refuse_mismatched_resume(tmp_path, monkeypatch):
    path = _bundle(tmp_path)
    monkeypatch.setattr(cpu_v2, "OUT", str(tmp_path))
    cpu_v2.cmd_folds(path, folds=(0,))
    res = json.load(open(tmp_path / "folds_syn.json"))
    f0 = res["folds"]["0"]
    assert "cross_source_firing_rate" in f0 and "cross_source_fpr" not in f0
    assert set(f0["split_digests"]) == {"train", "val", "calib", "test"}
    assert res["fingerprint"]["bundle_sha256"] and res["fingerprint"]["groups"] == "bundle"
    assert set(f0["platt_status"]) >= {"probe_auto", "tfidf", "zero_shot"}
    assert isinstance(f0["warnings"], dict)
    assert all("trace" in c for c in f0["choices"].values())
    cpu_v2.cmd_folds(path, folds=(0,))                       # same configuration: resumes
    other = _bundle(tmp_path, n=402, name="bundle_syn2.npz")
    os.replace(other, path)                                  # same name, different bytes
    with pytest.raises(SystemExit, match="different configuration"):
        cpu_v2.cmd_folds(path, folds=(0, 1))
    cpu_v2.cmd_folds(path, folds=(0,), fresh=True)


def test_budget_saves_role_counts_and_rejections(tmp_path, monkeypatch):
    path = _bundle(tmp_path)
    monkeypatch.setattr(cpu_v2, "OUT", str(tmp_path))
    cpu_v2.cmd_budget(path, budgets=(48,), seeds=(0, 1, 2), tasks=["a"])
    res = json.load(open(tmp_path / "budget_syn.json"))
    draws = res["draws"]["a"]["48"]
    assert len(draws) == 3
    for seed, d in draws.items():
        assert sum(d["counts"].values()) <= 48
        if "rejected" not in d:
            assert sum(d["counts"].values()) == 48 and seed in res["curve"]["a"]["48"]
            row = res["curve"]["a"]["48"][seed]["probe_full"]
            assert set(row) >= {"auroc", "ece", "f1", "brier", "log_loss"}


def test_holm():
    p = sv.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert p == {"a": 0.03, "c": 0.06, "b": 0.06}


def _per(folds=sv.FOLDS, tasks=("x", "y")):
    row = {"auroc": 0.9, "pr_auc": 0.8, "f1": 0.7, "ece": 0.02, "brier": 0.1}
    return {f: {t: dict(row) for t in tasks} for f in folds}


def test_strict_summary_refuses_missing_folds_tasks_and_nan():
    sv.check({"probe_auto": _per(), "m": _per()}, "d")
    with pytest.raises(sv.SummaryError, match="folds"):
        sv.check({"probe_auto": _per(), "m": _per(folds=["0", "1", "2", "3"])}, "d")
    with pytest.raises(sv.SummaryError, match="differ"):
        sv.check({"probe_auto": _per(), "m": _per(tasks=("x",))}, "d")
    bad = _per()
    bad["2"]["x"]["auroc"] = float("nan")
    with pytest.raises(sv.SummaryError, match="auroc"):
        sv.check({"probe_auto": _per(), "m": bad}, "d")


def test_ablation_v3_runs_on_a_synthetic_bundle(tmp_path, monkeypatch):
    import ablation_v3 as ab
    path = _bundle(tmp_path)
    monkeypatch.setattr(ab, "OUT", str(tmp_path))
    ab.cmd_factorial(path, folds=(0,))
    res = json.load(open(tmp_path / "ablation_syn.json"))
    f0 = res["folds"]["0"]
    assert set(f0["heads"]) == set(ab.arms(4, 2)) | {"argmax"}
    assert set(f0["calibration"]["full_lastmean"]["a"]) == {"none", "platt", "temperature", "isotonic"}
    ab.cmd_depthcap(path, folds=(0,))
    d = json.load(open(tmp_path / "depthcap_syn.json"))["folds"]["0"]
    assert d["chosen_cap"] in (2, 4) and set(d["by_cap"]) == {"2", "4"}
    ab.cmd_depthrules(path, folds=(0,))                    # the same heads, stored per label
    h = json.load(open(tmp_path / "depthrules_syn.json"))["folds"]["0"]["heads"]
    for k in ("2", "4"):
        for q in ("val_auroc", "test_auroc"):
            assert np.isclose(np.mean([x[q][k] for x in h.values()]), d["by_cap"][k][q], atol=1e-5)
    assert all(x["layer_only"] in (2, 4) for x in h.values())
    y, z = np.array([0, 1, 0, 1, 1]), np.array([.1, .1, .4, .3, .9])   # tied scores, repeated records
    W = np.array([[1, 1, 1, 1, 1], [2, 0, 1, 1, 3]])
    want = [ab.auroc(np.repeat(y, w), np.repeat(z, w)) for w in W]
    assert np.allclose(ab.boot_auroc(y, z, W), want)
    ab.cmd_depthnoise(path, folds=(0,), n_boot=50)
    e = json.load(open(tmp_path / "depthnoise_syn.json"))
    assert e["folds"]["0"]["mean_rule_layer"] == d["chosen_cap"]
    risk = [e["folds"]["0"]["null_bank_loses"][x]["2"] for x in ("0.005", "0.01", "0.02")]
    assert 1 >= risk[0] >= risk[1] >= risk[2] >= 0
    assert sum(e["labels_losing_at_mean_rule_layer"]["0.01"]["null_counts"]) == e["folds"]["0"]["resamples"]
    ab.cmd_depthquality(path, folds=(0,))                  # full depth is the Fixed probe, raw and calibrated
    q = json.load(open(tmp_path / "depthquality_syn.json"))["folds"]["0"]["heads"]
    for t, x in q.items():
        assert np.isclose(x["4"]["auroc"], h[t]["test_auroc"]["4"], atol=1e-5)
        assert np.isclose(x["4"]["f1"], f0["heads"]["full_lastmean"][t]["f1"], atol=1e-5)
        for m, s in (("platt", x["4"]), ("none", x["4"]["raw"])):
            assert np.isclose(s["brier"], f0["calibration"]["full_lastmean"][t][m]["brier"], atol=1e-5)
    emb = tmp_path / "embed.npz"
    b = cp.Bundle(path)
    X = np.random.default_rng(1).normal(size=(len(b.ids), 8)).astype(np.float32)
    np.savez(emb, ids=np.array(b.ids), X=X)
    ab.cmd_addcost(path, str(emb))
    a = json.load(open(tmp_path / "addcost_syn.json"))
    assert set(a["fit"]) == {"probe_full", "probe_auto", "bge", "tfidf_tuned"}
    monkeypatch.setattr(cpu_v2, "OUT", str(tmp_path))      # the budget arms must repeat the probe's own run
    cpu_v2.cmd_budget(path, budgets=(48,), seeds=(0, 1))
    stored = json.load(open(tmp_path / "budget_syn.json"))["curve"]
    ab.cmd_budget(path, folds=(0,), budgets=(48,), seeds=(0, 1))
    new = json.load(open(tmp_path / "budgetablation_syn.json"))["folds"]["0"]
    assert stored and set(new) == set(stored)
    for t in stored:
        assert set(new[t]["48"]) == set(stored[t]["48"])
        for s, r in stored[t]["48"].items():
            for arm, m in (("full_lastmean", "probe_full"), ("auto_auto", "probe_auto")):
                assert new[t]["48"][s][arm]["auroc"] == r[m]["auroc"]
    ab.cmd_budgetcalib(path, folds=(0,), budgets=(48,), seeds=(0, 1))  # its Platt arm: the stored Fixed probe
    cal = json.load(open(tmp_path / "budgetcalib_syn.json"))["folds"]["0"]
    for t in stored:
        for s, r in stored[t]["48"].items():
            for k in ("auroc", "ece", "brier", "log_loss"):
                assert abs(cal[t]["48"][s]["platt"][k] - r["probe_full"][k]) < 2e-4
    ab.cmd_zscalib(path, folds=(0,), budgets=(48,), seeds=(0, 1))  # calib arm = stored zero-shot run
    zsc = json.load(open(tmp_path / "zscalib_syn.json"))["folds"]["0"]
    assert set(zsc) == {"a"}
    for s, r in stored["a"]["48"].items():
        assert zsc["a"]["48"][s]["probe_usable"] and zsc["a"]["48"][s]["all"]["n"] == 48
        for k in ("auroc", "ece", "brier", "log_loss"):
            assert abs(zsc["a"]["48"][s]["calib"][k] - r["zero_shot"][k]) < 2e-4
    ab.cmd_budgetcontrols(path, folds=(0,), budgets=(48,), seeds=(0, 1))  # fixed = stored Fixed probe
    ctl = json.load(open(tmp_path / "budgetcontrols_syn.json"))["folds"]["0"]
    for t, c in stored.items():
        for s, r in c["48"].items():
            x = ctl[t]["48"][s]
            for k in ("auroc", "ece", "brier", "log_loss"):
                assert abs(x["fixed"][k] - r["probe_full"][k]) < 2e-4
            assert x["crossfit"]["n"] == 48 and x["n_tied"] >= 1
            if x["fixed_ties_best"]:
                assert (x["deep"]["layer"], x["deep"]["pooling"]) == (4, "last+mean")
    ab.cmd_crossfit(path, folds=(0,), budgets=(48,), seeds=(0, 1))  # pooled = the crossfit above
    cft = json.load(open(tmp_path / "crossfit_syn.json"))["folds"]["0"]
    for t, c in ctl.items():
        for s, x in c["48"].items():
            y = cft[t]["48"][s]
            assert all(abs(y["pooled"][k] - x["crossfit"][k]) < 2e-4 for k in ("auroc", "ece", "brier"))
            assert abs(y["centred"]["auroc"] - y["pooled"]["auroc"]) < 2e-4  # same final head
    ab.cmd_budget48(path, str(emb), folds=(0,), seeds=(0,))
    b48 = json.load(open(tmp_path / "budget48_syn.json"))["folds"]["0"]
    for t, c in b48.items():
        for s, x in c.items():
            assert x["valid"] == (s in ctl[t]["48"])
            if x["valid"]:  # agrees with the runs above
                old = ctl[t]["48"][s]
                assert all(abs(x["arms"]["fixed"][k] - old["fixed"][k]) < 2e-4 for k in ("auroc", "ece"))
                assert abs(x["arms"]["fixed_cf"]["ece"] - cft[t]["48"][s]["centred"]["ece"]) < 2e-4
                assert x["ties"]["n_tied"] == old["n_tied"]
                assert abs(x["ties"]["deep/lastmean_first"]["auroc"] - old["deep"]["auroc"]) < 2e-4
                assert abs(x["ties"]["shallow/last_first"]["auroc"] - old["shallow"]["auroc"]) < 2e-4
    ab.cmd_fixedlayer(path, folds=(0,), budgets=(48,), seeds=(0,))
    fl = json.load(open(tmp_path / "fixedlayer_syn.json"))
    top = str(max(fl["layers"]))
    for t, c in fl["folds"]["0"].items():
        for s, x in c["48"].items():               # the head at the last layer is the Fixed probe above
            old = b48[t][s]["arms"]["fixed"]
            assert all(abs(x[top][k] - old[k]) < 2e-4 for k in ("auroc", "ece", "brier"))
            assert x["cv_layer"] is None or x["cv_layer"] in fl["layers"]
    y, g = np.array([1] * 6 + [0] * 24), np.array([f"g{i // 2}" for i in range(30)])
    r = ab.stratified_roles(y, g, 0)                        # class-aware roles keep groups whole
    assert all(len(set(r[g == k])) == 1 for k in set(g)) and all(len(set(y[r == q])) == 2 for q in set(r))
    assert ab.stratified_roles(np.array([1, 1] + [0] * 28), g, 0) is None


def test_prefix_tfidf_clips_and_keeps_the_whole_text_arm(tmp_path):
    import prefix_tfidf as pt

    class Tok:                                    # one token per word
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": text.split()}

        def decode(self, ids):
            return " ".join(ids)
    assert pt.clip(["a b c", "a"], Tok(), 2) == (["a b", "a"], 1)
    path = _bundle(tmp_path)
    res = pt.run(path, 10_000, (0,), str(tmp_path), tok=Tok())     # nothing clipped: the two arms agree
    h = res["folds"]["0"]["heads"]
    assert res["records_clipped"] == 0 and h["tfidf_tuned/whole"] == h["tfidf_tuned/first_10000"]


def test_budget_draw_keeps_groups_whole_and_rejects_one_class_roles():
    ids = [f"r{i}" for i in range(400)]
    groups = [f"g{i // 2}" for i in range(400)]
    base = ["test" if i < 100 else "train" for i in range(400)]
    y = [(i // 2) % 2 for i in range(400)]
    role, rec = cp.budget_draw(ids, groups, base, y, 192, 0)
    assert len(role) == 192 and sum(rec["counts"].values()) == 192 and "rejected" not in rec
    assert all(int(i[1:]) >= 100 for i in role)                                   # nothing from the test fold
    assert all(role[f"r{int(i[1:]) ^ 1}"] == r for i, r in role.items())            # groups stay in one role
    assert (role, rec) == cp.budget_draw(ids, groups, base, y, 192, 0)
    assert cp.budget_draw(ids, groups, base, [0] * 400, 48, 0)[1]["rejected"] == "a role lacks one class"


def test_encoder_recipes_check_the_first_epochs():
    import e1_encoder as e
    assert e.eval_epochs(100) == [12, 25, 38, 50, 62, 75, 88, 100]  # original, 48 labels
    assert e.eval_epochs(100, every=10)[:11] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]
    assert e.eval_epochs(20, every=20) == list(range(1, 21))
    assert e.eval_epochs(4) == [1, 2, 3, 4]


def test_identical_results_are_not_significant():
    d = sv.nb_interval([0.0] * 5, 0.36)
    assert (d["mean"], d["lo"], d["hi"], d["p"]) == (0, 0, 0, 1.0)
    with pytest.raises(sv.SummaryError, match="constant"):
        sv.nb_interval([0.25] * 5, 0.36)


def test_strict_summary_refuses_partly_missing_metrics_and_wrong_subsets():
    bad = _per()
    del bad["3"]["y"]["f1"]
    with pytest.raises(sv.SummaryError, match="f1 is missing"):
        sv.check({"probe_auto": _per(), "m": bad}, "d")
    labels = sorted(sv.SUBSETS[("goemotions", "zero_shot")])
    ref = _per(tasks=(*labels, "joy"))
    sv.check({"probe_auto": ref, "zero_shot": _per(tasks=labels)}, "goemotions")
    with pytest.raises(sv.SummaryError, match="declared subset"):
        sv.check({"probe_auto": ref, "zero_shot": _per(tasks=labels[1:])}, "goemotions")


def test_qwen4_summary_refuses_other_splits():
    import copy
    x, q4 = sv.load("folds_text_qwen3-4b-instruct-2507.json"), sv.load("folds_text_qwen4-35b-a3b.json")
    assert sv.qwen4_block(q4, x, "text")["tfidf_scores_identical"] == 110
    bad = copy.deepcopy(q4)
    bad["folds"]["2"]["split_digests"]["test"] = "0"
    with pytest.raises(sv.SummaryError, match="different splits"):
        sv.qwen4_block(bad, x, "text")


def test_tie_rules_differ_only_in_depth():
    import ablation_v3 as ab
    row = lambda k, a: {"layer": k, "auroc": a}  # noqa: E731
    both = [row(14, 1.0), row(28, 1.0)]
    tied = {"last": both, "last+mean": both, "mean": [row(20, 0.9)]}
    assert ab.tie_choice(tied, deepest=False) == (14, "last")
    assert ab.tie_choice(tied, deepest=True) == (28, "last")
    assert ab.tie_choice({"last": [row(14, 0.8)], "mean": [row(20, 0.9)]}, deepest=False) == (20, "mean")


def test_near_dup_group_names_do_not_depend_on_query_order(monkeypatch):
    datasketch = pytest.importorskip("datasketch")
    pytest.importorskip("pandas")
    import e3_data
    base = [f"w{i}" for i in range(60)]
    texts = [" ".join(base), " ".join(base[:30] + ["x"] + base[31:]), " ".join(base[:59] + ["y"]), "other"]
    query, names = datasketch.MinHashLSH.query, []
    for order in (False, True):
        monkeypatch.setattr(datasketch.MinHashLSH, "query",
                            lambda self, m, order=order: sorted(query(self, m), key=int, reverse=order))
        names.append(e3_data.near_dup_groups(texts, ["a", "b", "c", "d"], threshold=0.5, shingle=3))
    assert names[0] == names[1] and len(set(names[0][:3])) == 1


def test_stored_summary_has_the_round_7_checks():
    v = json.load(open(os.path.join(sv.R, "paper_v2_numbers.json")))
    assert set(v["budget_encoder_recipes"]) == {"early", "short"}
    assert set(v["budget_ablation"]["by_budget"]) == {"48", "96", "192"}
    three = {"text", "goemotions", "irony"}
    assert set(v["ties"]) == three | {"video"} and set(v["qwen4"]) == three


def test_timing_sample_matches_the_benchmark_mix():
    import speed
    src = {f"{s}{i}": s for s, n in (("a", 3000), ("b", 1500), ("c", 1500)) for i in range(n)}
    ids = speed.mixed_sample(src, 512, 0)
    n = {s: sum(src[i] == s for i in ids) for s in "abc"}
    assert len(set(ids)) == 512 and n == {"a": 256, "b": 128, "c": 128}
    assert ids != sorted(ids) and ids == speed.mixed_sample(src, 512, 0) != speed.mixed_sample(src, 512, 1)


def test_fold_audit_flags_different_counts_and_digests():
    import audit_encoders as ae
    a = {"x": {"n": 5, "base_rate": 0.4}, "y": {"n": 5, "base_rate": 0.2}}
    assert ae.scores_agree(a, json.loads(json.dumps(a)))
    assert not ae.scores_agree(a, {**a, "y": {"n": 5, "base_rate": 0.3}})
    assert not ae.scores_agree(a, {"x": a["x"]})

    def run(d):
        return {"curve": {"0": {"t": {"48": {"0": {"role_digests": d}}}}}}
    assert ae.recipe_digests_agree(run({"val": "a"}), run({"val": "a"})) == (1, 1)
    assert ae.recipe_digests_agree(run({"val": "a"}), run({"val": "b"})) == (0, 1)


def test_stored_fold_audit_is_clean():
    d = json.load(open(os.path.join(sv.R, "fold_audit.json")))
    assert set(d["datasets"]) == {"text", "goemotions", "ecthr", "irony"}
    for x in d["datasets"].values():
        assert len(x["folds"]) == 5
        for f in x["folds"].values():
            assert f["rebuilt_matches_bundle"] and all(f["rebuilt_matches_bundle"].values())
            assert all(f["stored_scores_agree"].values())
    assert d["small_budget_recipes"] == {"draws": 90, "equal_role_digests": 90}


def test_vision_class_heads_are_in_class_order():
    import vision_multihead as vm
    src = open(vm.__file__).read()
    assert 'f"is_{n}": int(c == k) for k, n in enumerate(CIFAR)' in src
    assert 'f"is_{n}": int(ci == k) for k, n in enumerate(classes)' in src


def test_unused_and_test_labels_do_not_change_a_fitted_head():
    import probehead as ph
    rng = np.random.default_rng(0)
    n = 200
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = (X[:, 0] + rng.normal(size=n) > 0).astype(int)
    role = np.array((["train"] * 4 + ["val", "calib", "test", ""] * 1) * (n // 8) + [""] * (n % 8))[:n]

    def fit(X, y):
        recs = [{"id": str(i), "input": "x", "split": str(role[i]), "t": int(y[i])} for i in range(n)]
        feats = ph.Features([str(i) for i in range(n)], {1: X, 2: X[:, ::-1].copy()}, "k", 2, pooling="last")
        bank = ph.HeadBank(feats, ph.Dataset.from_records(recs, text_col=None))
        bank.add("h", task="t", layer="auto")
        bank.fit(select_n_boot=20)
        h = bank.heads["h"]
        return h.layer, h.threshold, h.proba(X[:5] if h.layer == 1 else X[:5, ::-1])
    out = np.isin(role, ["test", ""])
    X2, y2 = X.copy(), y.copy()
    y2[out] = 1 - y2[out]
    X2[out] = rng.normal(size=(out.sum(), 6))
    a, b = fit(X, y), fit(X2, y2)
    assert a[:2] == b[:2]
    assert not out[:4].any()
    np.testing.assert_allclose(a[2][:4], b[2][:4])


def test_lora_timing_matches_the_probe_timing():
    """speed.py --lora: the probe's token ids, the probe timing's fields, adapters gone after merging."""
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    sys.path.insert(0, HERE)
    import speed
    import tiny_models
    from common import throughput
    path = tiny_models.qwen3_text()
    texts = [" ".join(WORDS[: 3 + i]) * (1 + 40 * (i == 0)) for i in range(5)]     # the first is clipped
    recs = [{"id": f"r{i}", "input": t, "y": i % 2} for i, t in enumerate(texts)]
    data = ph.Dataset.from_records(recs, text_col=None)
    ids = list(data.ids)
    enc = speed.lora_encoder(path, data, ids, max_tokens=16)   # raises if the ids differ from the probe's
    clf = speed.LoRAClassifier(path, 11, "cpu")
    assert clf.lora_layers() == 7 * clf.num_layers
    unmerged = speed.lora_throughput(clf, enc, data, ids, batch_size=2)
    clf.merge()
    assert clf.lora_layers() == 0
    merged = speed.lora_throughput(clf, enc, data, ids, batch_size=2)
    bb = ph.Backbone(path, ph.Prompt(question=speed.QUESTION, answer_opener=speed.OPENER), dtype="fp32",
                     device="cpu", pooling="last+mean", adapter_options={"max_input_tokens": 16})
    probe = throughput(bb, data, bb.num_layers, ids, 2)
    assert set(unmerged) == set(merged) == set(probe)
    assert unmerged["layer"] == merged["layer"] == probe["layer"] == 6 and merged["items"] == 5


def test_lora_budget_schedule_follows_the_encoder_minimum_steps():
    pytest.importorskip("torch")
    import e4_lora_budget as lb
    assert lb.schedule(29, 8) == (50, 4, 200, [25, 50, 75, 100, 125, 150, 175, 200])   # 48 labels
    assert lb.schedule(115, 8)[:3] == (14, 15, 210)                                      # 192 labels
    assert lb.schedule(5000, 8)[:3] == (2, 625, 1250)              # full supervision: e4_lora's two epochs
    assert len(lb.schedule(5000, 8)[3]) == 8


def test_lora_budget_merge_refuses_overlaps_and_other_setups(tmp_path):
    pytest.importorskip("torch")
    import e4_lora_budget as lb
    row = {"auroc": 0.9}
    base = {"model": "Qwen/Qwen3-4B-Instruct-2507", "config": {"bs": 8}, "device": "Tesla T4"}
    a = {**base, "budgets": [48], "curve": {"1": {"x": {"48": {"0": row}}}}}
    b = {**base, "budgets": [192], "curve": {"0": {"x": {"192": {"0": row}}}}}
    for n, x in (("a", a), ("b", b), ("c", {**b, "config": {"bs": 16}}), ("d", a)):
        (tmp_path / f"{n}.json").write_text(json.dumps(x))
    lb.merge([str(tmp_path / "a.json"), str(tmp_path / "b.json")], str(tmp_path))
    m = json.loads((tmp_path / "e4_lora_text_budget_qwen3-4b-instruct-2507.json").read_text())
    assert m["budgets"] == [48, 192] and list(m["curve"]) == ["0", "1"]
    with pytest.raises(SystemExit, match="different"):
        lb.merge([str(tmp_path / "a.json"), str(tmp_path / "c.json")], str(tmp_path))
    with pytest.raises(SystemExit, match="two files"):
        lb.merge([str(tmp_path / "a.json"), str(tmp_path / "d.json")], str(tmp_path))


def test_shared_prefix_scores_equal_whole_prompts():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import serve_v2 as sv
    from transformers import Qwen3Config, Qwen3Model
    torch.manual_seed(0)
    body = Qwen3Model(Qwen3Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                                  head_dim=8, num_attention_heads=4, num_key_value_heads=2)).eval()
    rng = np.random.default_rng(0)
    pre, suf = ([[rng.integers(1, 50, n).tolist() for n in row] for row in rows]
                for rows in (((5, 9, 3),), ((4, 2, 6, 3), (1, 5, 2, 2), (3, 3, 7, 1))))
    pre = pre[0]
    d = torch.randn(32)
    with torch.inference_mode():
        z = sv.shared_prefix_scores(body, pre, suf, d, 0, max_rows=9)                 # 3 labels, then 1
        whole = sv.plain_scores(body, [p + s for p, row in zip(pre, suf) for s in row], d, 0).view(3, 4)
    assert torch.allclose(z, whole, atol=1e-4)
    assert sv.common_prefix([[1, 2, 3, 4], [1, 2, 5]]) == 2 and sv.common_prefix([[1, 2], [1, 2]]) == 1
