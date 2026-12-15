"""TF-IDF on the text the probed model reads (CPU): is the ECtHR result a matter of input length?

    python benchmarks/paper/prefix_tfidf.py BUNDLE --max-tokens 2048 [--out DIR] [--folds 0 1 2 3 4]

Each text is clipped as the probe's adapter clips it (the first N tokens of the probed model's tokenizer,
decoded). Basic and tuned TF-IDF are then fitted on the clipped and on the whole texts with the recipe, splits,
Platt calibration and F1 thresholds of cpu_v2.py; the whole-text arm must match the stored fold results.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from common import calibrated_baseline  # noqa: E402
from common_paper import Bundle, save_json, split_digests  # noqa: E402
from cpu_v2 import ids_of, library_info, tag_of, tfidf_fit  # noqa: E402


def clip(texts, tok, n):
    """The adapter's clipping (probehead/adapters/hf_text.py), and how many texts it shortens."""
    out, cut = [], 0
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        cut += len(ids) > n
        out.append(t if len(ids) <= n else tok.decode(ids[:n]))
    return out, cut


def run(path, max_tokens, folds, out, tok=None):
    b, tag = Bundle(path), tag_of(path)
    if tok is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(b.meta["model"])
    short, n_cut = clip(b.text, tok, max_tokens)
    inputs = {"whole": dict(zip(b.ids, b.text)), f"first_{max_tokens}": dict(zip(b.ids, short))}
    res = {"bundle": tag, "model": b.meta["model"], "library": library_info(), "max_tokens": max_tokens,
           "records": len(b.ids), "records_clipped": int(n_cut), "folds": {}}
    out_path = os.path.join(out, f"prefix_{tag}.json")
    for f in folds:
        t0 = time.time()
        sp = b.fold(f)
        data = b.dataset(splits=sp)
        heads = {}
        for name, txt in inputs.items():
            for m, tuned in (("tfidf", False), ("tfidf_tuned", True)):
                for t in b.tasks:
                    s = {r: ids_of(sp, b.ids, b.y[t], r) for r in ("train", "val", "calib", "test")}
                    y = {r: data.labels(t, s[r]) for r in s}
                    x = {r: [txt[i] for i in s[r]] for r in s}
                    g = tfidf_fit(x["train"], y["train"], x["val"], y["val"], tuned)
                    heads.setdefault(f"{m}/{name}", {})[t] = calibrated_baseline(
                        None, g(x["calib"]), y["calib"], g(x["test"]), y["test"])
        res["folds"][str(f)] = {"heads": heads, "split_digests": split_digests(b.ids, sp),
                                "seconds": round(time.time() - t0, 1)}
        print(f"prefix {tag} f{f}: " + "  ".join(f"{m} {np.mean([r['auroc'] for r in h.values()]):.4f}"
                                                 for m, h in heads.items()), flush=True)
        save_json(res, out_path)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "paper"))
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    run(a.bundle, a.max_tokens, a.folds, a.out)
