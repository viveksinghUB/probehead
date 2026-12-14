"""Clean timings (GPU, nothing else running): probe backbone per layer and the baselines' encoders.

    python benchmarks/paper/speed.py --out paper_out

Same 512 texts from the text benchmark (test split order), fp16, one T4. Cost = items/s ->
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


def main():
    import text_multihead as tm
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--out", default="paper_out")
    a = ap.parse_args()
    data = tm.build_dataset(1500)
    ids = data.split_ids("test")[:512]
    texts = [str(data.record(i)["input"]) for i in ids]
    bb = ph.Backbone(a.model, ph.Prompt(question="Read the following text and classify it.", answer_opener='{"label": "'),
                     dtype="fp16", device="cuda", pooling="last+mean", adapter_options={"max_input_tokens": 256})
    from probehead.backbone import auto_layers
    res = {"texts": len(ids), "probe": {str(k): throughput(bb, data, k, ids, 16) for k in auto_layers(bb.num_layers)}}
    del bb
    import torch
    torch.cuda.empty_cache()
    res["modernbert_base"] = encoder_speed("answerdotai/ModernBERT-base", texts, 256, 32, cls=True)
    res["bge_large"] = encoder_speed("BAAI/bge-large-en-v1.5", texts, 512, 32, cls=False)
    res["gpu"] = torch.cuda.get_device_name(0)
    save_json(res, os.path.join(a.out, "speed_clean.json"))
    print(res)


if __name__ == "__main__":
    main()
