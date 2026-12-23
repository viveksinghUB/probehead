"""E5 shift test (CPU): the main benchmark's toxic head applied to ToxicChat; SAFETY_PLAN.md question 4.

    python benchmarks/paper/e5_shift.py MAIN_BUNDLE.npz TOXICCHAT_BUNDLE.npz --out paper_out

Both bundles must use the same model and probe prompt. In each main-benchmark fold the Chosen probe (layer and
pooling selected on val) and the Fixed probe (last layer, last+mean) for ``toxic`` are fitted exactly as in
``cpu_v2.evaluate_split`` (Civil Comments records only carry that label), then scored on ToxicChat: on every
record, and on the test records of the same-numbered ToxicChat fold (to sit next to ToxicChat's own probe).
No interval: the test sets differ from the in-domain ones.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from common import scores_report  # noqa: E402
from common_paper import Bundle, save_json  # noqa: E402

import probehead as ph  # noqa: E402

SRC_TASK, TGT_TASK = "toxic", "toxicity"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("main_bundle")
    ap.add_argument("target_bundle")
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="paper_out")
    ap.add_argument("--allow-token-limit-difference", action="store_true",
                    help="the bundles differ only in max_input_tokens (main benchmark 256, ToxicChat 512; same model, "
                         "prompt and pooling), which changes the backbone key; recorded in the output")
    a = ap.parse_args()
    mb, tb = Bundle(a.main_bundle), Bundle(a.target_bundle)
    assert mb.meta["model"] == tb.meta["model"], (mb.meta["model"], tb.meta["model"])
    mq, tq = mb.meta["backbone_key"], tb.meta["backbone_key"]
    assert mq == tq or a.allow_token_limit_difference, f"different backbone/prompt keys: {mq} vs {tq}"
    mf, tf = mb.features(), tb.features()
    if mq != tq:  # allowed above: relabel the target features so the bank's own key check accepts them
        import dataclasses
        tf = dataclasses.replace(tf, backbone_key=mq)
    L = max(mf.available_layers)
    assert L == max(tf.available_layers) and set(mf.available_layers) == set(tf.available_layers)
    res = {"source_bundle": os.path.basename(a.main_bundle), "target_bundle": os.path.basename(a.target_bundle),
           "backbone_key": mq, "target_backbone_key": tq,
           "token_limit_difference_allowed": bool(a.allow_token_limit_difference and mq != tq), "source_task": SRC_TASK, "target_task": TGT_TASK, "folds": {}}
    y_all = tb.y[TGT_TASK]
    for f in a.folds:
        bank = ph.HeadBank(mf, mb.dataset(splits=mb.fold(f)))
        bank.add("auto", task=SRC_TASK, layer="auto", pooling="auto")
        bank.add("full", task=SRC_TASK, layer=L, pooling="last+mean")
        bank.fit(select_n_boot=300)
        P = bank.predict(tf.subset(list(tb.ids), bank.layers))
        tsp = tb.fold(f)
        te = [n for n, s in enumerate(tsp) if s == "test"]
        row = {}
        for k, m in (("auto", "probe_auto"), ("full", "probe_full")):
            h = bank.heads[k]
            p = P[k]["p"]
            row[m] = {"all_records": scores_report(y_all, p, h.threshold),
                      "target_test_fold": scores_report(y_all[te], p[te], h.threshold),
                      "layer": h.layer, "pooling": h.pooling}
        res["folds"][str(f)] = row
        print(f"shift f{f}: auto {row['probe_auto']['target_test_fold']['auroc']:.3f} "
              f"full {row['probe_full']['target_test_fold']['auroc']:.3f}", flush=True)
    path = os.path.join(a.out, "e5_shift_toxic_to_toxicchat.json")
    save_json(res, path)
    print("saved", path)


if __name__ == "__main__":
    main()
