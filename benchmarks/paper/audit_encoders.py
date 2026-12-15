"""Do the fine-tuned encoders and the probes use the same folds? Writes results/paper/fold_audit.json.

    python benchmarks/paper/audit_encoders.py

The full-supervision encoder files do not store which records each role held, so this rebuilds the encoder script's
folds and compares them with what the probe runs stored. Per dataset and fold it reports, from strong to weak:

rebuilt_matches_bundle : role digests (sha256 of the sorted record ids) of the rebuilt folds equal those computed from
                         the probe's own feature bundle (stored by the factorial, prefix or fold runs).
stored_scores_agree    : test size and test base rate of every label are equal in the stored encoder and probe files.
                         Consistent with equal folds; not a proof of it.

It cannot show which records a past encoder run held, only what its code builds now and that its stored counts agree.
Also compares the role digests that the two newer small-budget encoder runs store. Downloads the public datasets.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from common_paper import fold_splits, save_json, split_digests  # noqa: E402

R = os.path.join(HERE, "..", "results", "paper")
Q = "qwen3-4b-instruct-2507"
MODES = {"text": ("perlabel", "multitask", "single"), "goemotions": ("multitask",), "ecthr": ("multitask",),
         "irony": ("perlabel",)}
# files whose digests were computed from a feature bundle
BUNDLE_FILES = {"text": [f"folds_text_{Q}.json", f"ablation_text_{Q}.json", "folds_text_qwen4-35b-a3b.json"],
                "goemotions": [f"ablation_goemotions_{Q}.json", "folds_goemotions_qwen4-35b-a3b.json"],
                "irony": [f"ablation_irony_{Q}.json", "folds_irony_qwen4-35b-a3b.json"],
                "ecthr": [f"prefix_ecthr_{Q}.json"]}


def read(name):
    with open(os.path.join(R, name)) as fh:
        return json.load(fh)


def content_hash(data, tasks, ids) -> str:
    """sha256 over id, text and labels: positional ids alone would not notice a changed dataset."""
    h = hashlib.sha256()
    for i in sorted(ids):
        r = data.record(i)
        h.update(json.dumps([i, str(r["input"]), [str(r.get(t)) for t in tasks]]).encode())
    return h.hexdigest()


def scores_agree(enc: dict, probe: dict) -> bool:
    return set(enc) == set(probe) and all((enc[t]["n"], enc[t]["base_rate"]) == (probe[t]["n"], probe[t]["base_rate"])
                                          for t in probe)


def recipe_digests_agree(a: dict, b: dict) -> tuple[int, int]:
    """(equal, compared) role digests over every fold, label, budget and seed of two budget runs."""
    flat = [{(f, t, B, s): r["role_digests"] for f, x in d["curve"].items() for t, c in x.items()
             for B, rows in c.items() for s, r in rows.items()} for d in (a, b)]
    if set(flat[0]) != set(flat[1]):
        raise ValueError("the two budget runs hold different draws")
    return sum(flat[0][k] == flat[1][k] for k in flat[0]), len(flat[0])


def main() -> int:
    import e1_encoder as e1
    out, bad = {"datasets": {}}, False
    for d, modes in MODES.items():
        data, tasks, groups, _, _ = e1.load(d)
        ids = list(data.ids)
        probe = read(f"folds_{d}_{Q}.json")["folds"]
        row = {"records": len(ids), "content_sha256": content_hash(data, tasks, ids), "folds": {}}
        for f in map(str, range(5)):
            dg = split_digests(ids, fold_splits(ids, [groups[i] for i in ids], int(f)))
            direct = {}
            for name in BUNDLE_FILES[d]:
                s = read(name)["folds"][f]
                if "split_digests" in s:
                    direct[name] = s["split_digests"] == dg
            agree = {m: scores_agree(read(f"e1v2_{d}_{m}_modernbert-base.json")["folds"][f]["heads"],
                                     probe[f]["heads"]["probe_auto"]) for m in modes}
            row["folds"][f] = {"split_digests": dg, "rebuilt_matches_bundle": direct, "stored_scores_agree": agree}
            bad |= not all(direct.values()) or not all(agree.values())
        row["verification"] = ("rebuilt folds equal the probe bundle's role digests"
                               if all(x["rebuilt_matches_bundle"] for x in row["folds"].values())
                               else "counts and base rates only")
        out["datasets"][d] = row
        print(d, len(ids), row["verification"], {f: (x["rebuilt_matches_bundle"], x["stored_scores_agree"])
                                                  for f, x in row["folds"].items()}, flush=True)
    same, n = recipe_digests_agree(read("e1v2_text_budget-early_modernbert-base.json"),
                                   read("e1v2_text_budget-short_modernbert-base.json"))
    out["small_budget_recipes"] = {"draws": n, "equal_role_digests": same}
    bad |= same != n
    print("small-budget recipes:", out["small_budget_recipes"])
    save_json(out, os.path.join(R, "fold_audit.json"))
    return int(bad)


if __name__ == "__main__":
    sys.exit(main())
