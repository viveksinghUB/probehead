"""Check the five-fold construction of the paper on every feature bundle.

    python benchmarks/paper/audit_folds.py BUNDLE.npz [BUNDLE.npz ...] [--lenient]

For each bundle: the five test sets are disjoint and together cover every record; within each
fold every group (near-duplicates, threads, video groups) sits in exactly one role; the
near-duplicate map is the required one (see common_paper.Bundle, strict); and the split stored
in results/paper/folds_<bundle>.json matches: role digests (sha256 of the sorted ids) where the
results carry them, role counts for results computed before digests were stored. Text bundles
also match the known group structure (248 records in 107 multi-record groups). Strict (default):
a missing results file, or no bundle at all, is a failure. Exits non-zero on failure.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_paper import Bundle, split_digests  # noqa: E402

R = os.path.join(HERE, "..", "results", "paper")


def tag_of(path: str) -> str:
    return os.path.basename(path).replace("bundle_", "").replace(".npz", "")


KNOWN_GROUPS = {"text": (248, 107)}       # (records in multi-record groups, multi-record groups)


def audit(path: str, strict: bool = True) -> list[str]:
    b, tag = Bundle(path, strict=strict), tag_of(path)
    errors, seen = [], Counter()
    stored = None
    p = os.path.join(R, f"folds_{tag}.json")
    if os.path.exists(p):
        stored = json.load(open(p))["folds"]
    elif strict:
        errors.append(f"no stored results {p}")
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
        if stored is not None:
            if str(f) not in stored:
                errors.append(f"fold {f}: missing from stored results")
            elif "split_digests" in stored[str(f)]:
                if stored[str(f)]["split_digests"] != split_digests(b.ids, sp):
                    errors.append(f"fold {f}: role digests differ from stored")
            elif stored[str(f)]["split_counts"] != counts:
                errors.append(f"fold {f}: counts {counts} differ from stored {stored[str(f)]['split_counts']}")
    if set(seen) != set(b.ids):
        errors.append(f"test folds miss {len(set(b.ids) - set(seen))} records")
    if any(n > 1 for n in seen.values()):
        errors.append(f"{sum(n > 1 for n in seen.values())} records are in more than one test fold")
    multi = Counter(b.group)
    known = KNOWN_GROUPS.get(b.meta.get("kind", ""))
    got = (sum(n for n in multi.values() if n > 1), sum(n > 1 for n in multi.values()))
    if known and strict and got != known:
        errors.append(f"group structure {got} differs from the paper's {known}")
    legacy = stored is not None and not all("split_digests" in v for v in stored.values())
    print(f"{tag}: {len(b.ids)} records, {sum(n > 1 for n in multi.values())} multi-record groups "
          f"({sum(n for n in multi.values() if n > 1)} records), "
          f"groups from {b.group_source}, {'OK' if not errors else 'FAILED'}"
          + ("" if stored is not None else " (no stored folds file)")
          + (" (stored results predate digests: counts compared)" if legacy else ""))
    return errors


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--lenient"]
    if not args:
        sys.exit("usage: audit_folds.py BUNDLE.npz [BUNDLE.npz ...] [--lenient]")
    bad = False
    for path in args:
        for e in audit(path, strict="--lenient" not in sys.argv):
            print("  ", e)
            bad = True
    sys.exit(1 if bad else 0)
