"""Check the five-fold construction of the paper on every feature bundle.

    python benchmarks/paper/audit_folds.py BUNDLE.npz [BUNDLE.npz ...]

For each bundle: the five test sets are disjoint and together cover every record; within each
fold every group (near-duplicates, threads, video groups) sits in exactly one role; and the
split counts equal those stored in results/paper/folds_<bundle>.json. Exits non-zero on failure.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_paper import Bundle  # noqa: E402

R = os.path.join(HERE, "..", "results", "paper")


def tag_of(path: str) -> str:
    return os.path.basename(path).replace("bundle_", "").replace(".npz", "")


def audit(path: str) -> list[str]:
    b, tag = Bundle(path), tag_of(path)
    errors, seen = [], Counter()
    stored = None
    p = os.path.join(R, f"folds_{tag}.json")
    if os.path.exists(p):
        stored = json.load(open(p))["folds"]
    for f in range(5):
        sp = b.fold(f)
        roles: dict[str, set] = {}
        for g, s in zip(b.group, sp):
            roles.setdefault(g, set()).add(s)
        split_groups = sum(len(r) > 1 for r in roles.values())
        if split_groups:
            errors.append(f"fold {f}: {split_groups} groups span more than one role")
        seen.update(i for i, s in zip(b.ids, sp) if s == "test")
        counts = {s: sp.count(s) for s in ("train", "val", "calib", "test")}
        if sum(counts.values()) != len(b.ids):
            errors.append(f"fold {f}: roles do not cover every record")
        if stored is not None and stored[str(f)]["split_counts"] != counts:
            errors.append(f"fold {f}: counts {counts} differ from stored {stored[str(f)]['split_counts']}")
    if set(seen) != set(b.ids):
        errors.append(f"test folds miss {len(set(b.ids) - set(seen))} records")
    if any(n > 1 for n in seen.values()):
        errors.append(f"{sum(n > 1 for n in seen.values())} records are in more than one test fold")
    multi = Counter(b.group)
    print(f"{tag}: {len(b.ids)} records, {sum(n > 1 for n in multi.values())} multi-record groups "
          f"({sum(n for n in multi.values() if n > 1)} records), "
          f"{'OK' if not errors else 'FAILED'}" + ("" if stored is not None else " (no stored folds file)"))
    return errors


if __name__ == "__main__":
    bad = False
    for path in sys.argv[1:]:
        for e in audit(path):
            print("  ", e)
            bad = True
    sys.exit(1 if bad else 0)
