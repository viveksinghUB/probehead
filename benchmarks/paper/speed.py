"""Clean timings (GPU, nothing else running): probe backbone per layer and the baselines' encoders.

    python benchmarks/paper/speed.py --out paper_out                    # speed_clean.json
    python benchmarks/paper/speed.py --out paper_out --mix 0 1 2        # speed_mix.json

Without --mix: the first 512 texts of the test split, which are SMS, Enron and Civil Comments only. With --mix: one
random sample of 512 texts per seed, each source in proportion to its share of the benchmark and in random order, and
the encoders also at the probe's batch size. fp16, one T4. Cost = items/s ->
$ per 1M items at $0.35 per T4-hour. An encoder's cost is per label (per-label model) or per
source (multi-task model); the CPU analysis multiplies by the number of models a text needs.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from common import T4_DOLLARS_PER_HOUR, throughput  # noqa: E402
from common_paper import save_json  # noqa: E402

import probehead as ph  # noqa: E402


def encoder_speed(name, texts, max_len, bs, cls):
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if cls:
        model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1)
    else:
        model = AutoModel.from_pretrained(name)
    model = model.half().cuda().eval()

    def run(xs):
        with torch.inference_mode():
            for i in range(0, len(xs), bs):
                enc = tok(xs[i:i + bs], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to("cuda")
                model(**enc)
        torch.cuda.synchronize()
    run(texts[:bs])
    t = time.time()
    run(texts)
    ips = len(texts) / (time.time() - t)
    return {"model": name, "max_len": max_len, "batch_size": bs, "items_per_s": round(ips, 2),
            "ms_per_item": round(1000 / ips, 2), "usd_per_1M_items_T4": round(1e6 / ips / 3600 * T4_DOLLARS_PER_HOUR, 2)}


def mixed_sample(sources: dict[str, str], n: int, seed: int) -> list[str]:
    """``n`` ids in random order, each source in proportion to its share (largest remainders)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    by: dict[str, list[str]] = {}
    for i, s in sources.items():
        by.setdefault(s, []).append(i)
    share = {s: n * len(v) / len(sources) for s, v in by.items()}
    take = {s: int(x) for s, x in share.items()}
    for s in sorted(share, key=lambda s: (take[s] - share[s], s))[:n - sum(take.values())]:
        take[s] += 1
    ids = [by[s][j] for s in sorted(by) for j in rng.permutation(len(by[s]))[:take[s]]]
    return [ids[j] for j in rng.permutation(len(ids))]


def main():
    import text_multihead as tm
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--out", default="paper_out")
    ap.add_argument("--mix", type=int, nargs="*", default=None, help="seeds of representative samples")
    a = ap.parse_args()
    data = tm.build_dataset(1500)
    if a.mix is None:
        samples = {"clean": data.split_ids("test")[:512]}
    else:
        src = {i: data.record(i)["source"] for i in data.ids}
        samples = {str(m): mixed_sample(src, 512, m) for m in a.mix}
    import torch
    import transformers
    bb = ph.Backbone(a.model, ph.Prompt(question="Read the following text and classify it.", answer_opener='{"label": "'),
                     dtype="fp16", device="cuda", pooling="last+mean", adapter_options={"max_input_tokens": 256})
    from probehead.backbone import auto_layers
    runs = {k: {"texts": len(ids), "probe": {str(n): throughput(bb, data, n, ids, 16) for n in auto_layers(bb.num_layers)}}
            for k, ids in samples.items()}
    del bb
    torch.cuda.empty_cache()
    for k, ids in samples.items():
        texts = [str(data.record(i)["input"]) for i in ids]
        runs[k]["modernbert_base"] = encoder_speed("answerdotai/ModernBERT-base", texts, 256, 32, cls=True)
        runs[k]["bge_large"] = encoder_speed("BAAI/bge-large-en-v1.5", texts, 512, 32, cls=False)
        if a.mix is not None:
            from collections import Counter
            runs[k]["sources"] = dict(Counter(src[i] for i in ids))
            runs[k]["modernbert_base_bs16"] = encoder_speed("answerdotai/ModernBERT-base", texts, 256, 16, cls=True)
            runs[k]["bge_large_bs16"] = encoder_speed("BAAI/bge-large-en-v1.5", texts, 512, 16, cls=False)
    env = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "transformers": transformers.__version__}
    if a.mix is None:
        res, name = {**runs["clean"], **env}, "speed_clean.json"
    else:
        res, name = {"samples": runs, **env}, "speed_mix.json"
    save_json(res, os.path.join(a.out, name))
    print(res)


if __name__ == "__main__":
    main()
