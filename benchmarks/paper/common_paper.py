"""Helpers for the paper experiments: self-contained feature bundles and re-splits.

A *bundle* is one ``.npz`` per benchmark run holding everything the CPU experiments need:
record ids, splits, groups, labels, the pooled hidden states at every candidate layer
(``last+mean``, float16), zero-shot logits for every labelled record, and optional extra
embeddings (CLIP). Text records also keep their text (for TF-IDF). With a bundle, every
head can be refit on any split without a GPU.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import probehead as ph  # noqa: E402

SPLITS = (("train", 0.60), ("val", 0.13), ("calib", 0.13), ("test", 0.14))


def hashed_split(key: str, seed: str) -> str:
    u = int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for name, frac in SPLITS:
        acc += frac
        if u < acc:
            return name
    return "test"


def _h(key: str, seed: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def fold_splits(ids, groups, f: int, k: int = 5, labels=None) -> list[str]:
    """Split ``f`` of ``k`` with disjoint test folds.

    Groups (near-duplicates, threads, video groups) never straddle splits. Group g's test
    fold is fixed (so the ``k`` test sets partition the data); the other groups are divided
    into train/val/calib in the proportions 60:13:13. With ``labels`` (class-labelled data)
    both steps are stratified by class, so every split keeps every class.
    """
    rest = [(n, fr / 0.86) for n, fr in SPLITS[:3]]
    gkey, cls_of = {}, {}
    for g, lab in zip(groups, labels if labels is not None else [0] * len(groups)):
        if cls_of.setdefault(g, lab) != lab:       # one assignment per group: a group may not span classes
            raise ValueError(f"group {g!r} has records of class {cls_of[g]!r} and {lab!r}")
        gkey.setdefault(lab, set()).add(g)
    assign = {}
    for _, gs in sorted(gkey.items(), key=lambda kv: str(kv[0])):
        order = sorted(gs, key=lambda g: _h(g, "fold"))
        test = {g for n, g in enumerate(order) if n % k == f}
        others = sorted((g for g in order if g not in test), key=lambda g: _h(g, f"rest{f}"))
        m = len(others)
        cut1 = round(rest[0][1] * m)
        cut2 = cut1 + round(rest[1][1] * m)
        for n, g in enumerate(others):
            assign[g] = "train" if n < cut1 else ("val" if n < cut2 else "calib")
        assign.update({g: "test" for g in test})
    return [assign[g] for g in groups]


def split_digests(ids, sp) -> dict[str, str]:
    """sha256 (first 16 hex) of the sorted record ids in each role: compares splits across methods."""
    out = {}
    for role in ("train", "val", "calib", "test"):
        members = sorted(str(i) for i, s in zip(ids, sp) if s == role)
        out[role] = hashlib.sha256(json.dumps(members).encode()).hexdigest()[:16]
    return out


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


GROUP_FILES_REQUIRED = {"text"}       # bundle kinds whose near-duplicate map lives in results/paper/groups_<kind>.json


def export_bundle(path: str, feats: ph.Features, data: ph.Dataset, tasks: list[str], *, model: str,
                  zero_shot: dict[str, np.ndarray] | None = None, extra: dict[str, np.ndarray] | None = None,
                  meta: dict | None = None) -> None:
    """Write a bundle. ``zero_shot[task]`` and ``extra[name]`` are arrays aligned with ``feats.ids``."""
    ids = list(feats.ids)
    recs = [data.record(i) for i in ids]
    arrays = {"ids": np.array(ids, dtype=str),
              "split": np.array([str(r.get("split") or "") for r in recs], dtype=str),
              "group": np.array([str(r.get("group") or r["id"]) for r in recs], dtype=str),
              "source": np.array([str(r.get("source") or "") for r in recs], dtype=str)}
    for t in tasks:
        arrays[f"y/{t}"] = data.labels(t, ids).astype(np.int8)
    if "label" in recs[0]:
        arrays["label"] = np.array([int(r["label"]) for r in recs])
    if isinstance(recs[0].get("input"), str):
        arrays["text_utf8"] = np.frombuffer(json.dumps([r["input"] for r in recs]).encode(), np.uint8)
    for k, X in feats.layers.items():
        arrays[f"X/{k}"] = np.asarray(X, np.float16)
    for t, z in (zero_shot or {}).items():
        arrays[f"zs/{t}"] = np.asarray(z, np.float32)
    for name, X in (extra or {}).items():
        arrays[f"extra/{name}"] = np.asarray(X, np.float16)
    info = {"model": model, "num_layers": feats.num_layers, "pooling": feats.pooling,
            "backbone_key": feats.backbone_key, "tasks": tasks, **(meta or {})}
    arrays["meta"] = np.array(json.dumps(info))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, **arrays)
    print("bundle", path, f"{os.path.getsize(path) / 1e6:.0f} MB")


def budget_draw(ids, groups, base, y, B: int, seed: int) -> tuple[dict[str, str], dict]:
    """One draw of ``B`` labelled records outside the test fold: ({id: role}, record of the draw).

    Whole near-duplicate groups in random order, about 60/20/20 train/val/calib by record count. ``y`` holds one
    label per id (-1 = none). The record has "rejected" when the draw cannot be used.
    """
    members: dict[str, list[str]] = {}                # near-duplicate groups stay in one role
    lab = {}
    for i, g, s, v in zip(ids, groups, base, y):
        if s != "test" and v >= 0:
            members.setdefault(g, []).append(i)
            lab[i] = v
    rng = np.random.default_rng(1000 * seed + B)
    gkeys, n_tr, n_va = list(members), round(0.6 * B), round(0.2 * B)
    role: dict[str, str] = {}
    for gi in rng.permutation(len(gkeys)):            # whole groups, in random order
        g = members[gkeys[gi]]
        if len(role) + len(g) > B:
            continue
        r = "train" if len(role) < n_tr else "val" if len(role) < n_tr + n_va else "calib"
        role.update(dict.fromkeys(g, r))
        if len(role) == B:
            break
    roles = ("train", "val", "calib")
    rec = {"counts": {r: sum(x == r for x in role.values()) for r in roles},
           "positives": {r: sum(lab[i] == 1 for i, x in role.items() if x == r) for r in roles}}
    if len(role) != B:
        rec["rejected"] = f"only {len(role)} records fit in whole groups"
    elif not all(len({lab[i] for i, x in role.items() if x == r}) == 2 for r in roles):
        rec["rejected"] = "a role lacks one class"
    return role, rec


class Bundle:
    """A loaded bundle: ``features()``, ``dataset(resplit=r)``, labels, zero-shot logits."""

    def __init__(self, path: str, strict: bool = True):
        z = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        self.tasks: list[str] = self.meta["tasks"]
        self.ids = [str(i) for i in z["ids"]]
        self.split = [str(s) for s in z["split"]]
        self.group = [str(g) for g in z["group"]]
        self.source = [str(s) for s in z["source"]]
        self.y = {t: z[f"y/{t}"].astype(int) for t in self.tasks}
        self.label = z["label"] if "label" in z.files else None
        self.text = json.loads(z["text_utf8"].tobytes().decode()) if "text_utf8" in z.files else None
        self.layers = {int(k[2:]): z[k] for k in z.files if k.startswith("X/")}
        self.zs = {k[3:]: z[k].astype(np.float64) for k in z.files if k.startswith("zs/")}
        self.extra = {k[6:]: z[k] for k in z.files if k.startswith("extra/")}
        self.num_layers = int(self.meta["num_layers"])
        gfile = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "paper",
                             f"groups_{self.meta.get('kind', '')}.json")
        kind = self.meta.get("kind", "")
        self.group_source = "bundle"
        if os.path.exists(gfile):              # near-duplicate groups computed after extraction
            gmap = json.load(open(gfile))
            missing = [i for i in self.ids if i not in gmap]
            if missing and strict:
                raise ValueError(f"{gfile} lacks {len(missing)} of {len(self.ids)} bundle ids "
                                 f"(e.g. {missing[:3]}); refusing to fall back to the bundle's groups")
            if not missing:
                self.group = [gmap[i] for i in self.ids]
                self.group_source = f"{os.path.basename(gfile)}:{file_sha256(gfile)}"
        elif strict and kind in GROUP_FILES_REQUIRED:
            raise FileNotFoundError(f"{gfile} is required for '{kind}' bundles (near-duplicate groups)")

    def fold(self, f: int, k: int = 5) -> list[str]:
        """Disjoint test folds: see ``fold_splits``."""
        return fold_splits(self.ids, self.group, f, k=k,
                           labels=None if self.label is None else self.label.tolist())

    def features(self, layers=None) -> ph.Features:
        ks = sorted(layers or self.layers)
        return ph.Features(self.ids, {k: self.layers[k].astype(np.float32) for k in ks},
                           self.meta["backbone_key"], self.num_layers, self.meta["pooling"])

    def splits(self, resplit: int = 0) -> list[str]:
        """Split per record. 0 = the original split; r > 0 = a fresh split with the same
        proportions, assigned by hashing the record's group (so groups never straddle)."""
        if resplit == 0:
            return list(self.split)
        if self.label is None:
            return [hashed_split(g, f"resplit{resplit}") for g in self.group]
        # class-labelled data: stratify by class so every split keeps every class
        out = {}
        for c in sorted(set(self.label.tolist())):
            gs = sorted({g for g, lab in zip(self.group, self.label) if lab == c},
                        key=lambda g: hashlib.sha256(f"resplit{resplit}:{g}".encode()).hexdigest())
            n = len(gs)
            k = {s: max(1, round(f * n)) for s, f in SPLITS[1:]}
            cut = n - sum(k.values())
            names = ["train"] * cut + ["val"] * k["val"] + ["calib"] * k["calib"] + ["test"] * k["test"]
            out.update(zip(gs, names))
        return [out[g] for g in self.group]

    def dataset(self, resplit: int = 0, splits: list[str] | None = None) -> ph.Dataset:
        sp = splits or self.splits(resplit)
        recs = []
        for n, i in enumerate(self.ids):
            r = {"id": i, "split": sp[n], "group": self.group[n], "source": self.source[n]}
            if self.text is not None:
                r["input"] = self.text[n]
            for t in self.tasks:
                v = int(self.y[t][n])
                r[t] = v if v >= 0 else None
            if self.label is not None:
                r["label"] = int(self.label[n])
            recs.append(r)
        return ph.Dataset.from_records(recs, text_col=None)


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    print("saved", path)


def subsample(ids: list[str], y: np.ndarray, n: int, seed: int) -> list[str]:
    """``n`` training ids drawn at random (seeded), keeping at least one of each class."""
    if n >= len(ids):
        return list(ids)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ids))
    pick = list(order[:n])
    for cls in (0, 1):
        if not any(y[i] == cls for i in pick):
            j = next(i for i in order[n:] if y[i] == cls)
            k = next(p for p in range(len(pick)) if sum(y[q] == y[pick[p]] for q in pick) > 1)
            pick[k] = j
    return [ids[i] for i in pick]


LC_SIZES = (16, 32, 64, 128, 256, 512)
LC_SEEDS = (0, 1, 2, 3, 4)
