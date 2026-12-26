"""Sentence-embedding baseline features (GPU): a frozen embedding model, CLS pooling, L2-normalised.

    python benchmarks/paper/embed.py text --model BAAI/bge-large-en-v1.5 --out paper_out

Writes embed_<kind>_<model>.npz with ``ids`` and ``X``; the CPU experiments fit the same
logistic heads, Platt calibration and thresholds on it as on the probe features.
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


def dataset(kind):
    if kind == "text":
        import text_multihead as tm
        return tm.build_dataset(1500)
    import e3_data
    return e3_data.BUILDERS[kind]()[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["text", "goemotions", "ecthr", "irony", "beavertails", "toxicchat", "aegis",
                                     "trec", "emotion"])
    ap.add_argument("--model", default="BAAI/bge-large-en-v1.5")
    ap.add_argument("--out", default="paper_out")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=512)
    a = ap.parse_args()
    import torch
    from transformers import AutoModel, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = dataset(a.kind)
    ids = list(data.ids)
    texts = [str(data.record(i)["input"]) for i in ids]
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev)
    model.eval()
    out, t0 = [], time.time()
    with torch.inference_mode():
        for i in range(0, len(texts), a.batch_size):
            enc = tok(texts[i:i + a.batch_size], truncation=True, max_length=a.max_len, padding=True,
                      return_tensors="pt").to(dev)
            h = model(**enc).last_hidden_state[:, 0].float()
            out.append(torch.nn.functional.normalize(h, dim=-1).cpu().numpy())
    X = np.concatenate(out).astype(np.float16)
    secs = time.time() - t0
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"embed_{a.kind}_{a.model.split('/')[-1].lower()}.npz")
    np.savez(path, ids=np.array(ids, dtype=str), X=X, model=a.model, max_len=a.max_len,
             seconds=secs, items_per_s=len(ids) / secs)
    print("saved", path, X.shape, f"{secs:.0f}s")


if __name__ == "__main__":
    main()
