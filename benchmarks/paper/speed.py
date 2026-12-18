"""Clean timings (GPU, nothing else running): probe backbone per layer and the baselines' encoders.

    python benchmarks/paper/speed.py --out paper_out                    # speed_clean.json
    python benchmarks/paper/speed.py --out paper_out --mix 0 1 2        # speed_mix.json
    python benchmarks/paper/speed.py --out paper_out --mix 0 1 2 --lora # speed_lora_mix.json

Without --mix: the first 512 texts of the test split, which are SMS, Enron and Civil Comments only. With --mix: one
random sample of 512 texts per seed, each source in proportion to its share of the benchmark and in random order, and
the encoders also at the probe's batch size. fp16, one T4. Cost = items/s ->
$ per 1M items at $0.35 per T4-hour. An encoder's cost is per label (per-label model) or per
source (multi-task model); the CPU analysis multiplies by the number of models a text needs.

With --lora: what serving the LoRA classifier of ``e4_lora.py`` costs, against the frozen full-depth probe backbone
timed again in the same session as a control (no layer sweep, no encoders). The model gets freshly initialised
adapters of the e4 configuration (rank 8, alpha 16, attention and MLP projections) and the linear layer with one output
per label on the last-token state. Timed twice on the same samples, batch size, dtype and clock as the probe: adapters
unmerged (for reference), then merged into the weights (``merge_and_unload``), which is how it would be served. Each
pass, like the probe's, goes from records to scores: token ids built exactly as the probe's (checked), left padding,
forward, the scores copied to the CPU. Timing does not depend on the weights' values, so nothing is trained.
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

QUESTION = "Read the following text and classify it."
OPENER = '{"label": "'
BATCH = 16
MAX_TOKENS = 256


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


def sync(device):
    import torch
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def timing(layer, items, dt, n_gpu=1):
    """The fields of ``common.throughput``."""
    ips = items / dt
    return {"layer": layer, "items": items, "seconds": round(dt, 2), "items_per_s": round(ips, 2),
            "ms_per_item": round(1000 / ips, 2), "gpus": n_gpu,
            "usd_per_1M_items_T4": round(1e6 / ips / 3600 * T4_DOLLARS_PER_HOUR * n_gpu, 2)}


def lora_encoder(model, data, ids, max_tokens=MAX_TOKENS):
    """``e4_lora.Encoder`` for the probe's prompt, after checking it gives the probe's token ids on ``ids``."""
    from e4_lora import Encoder
    from transformers import AutoTokenizer

    from probehead.adapters.hf_text import HFTextAdapter
    enc = Encoder(AutoTokenizer.from_pretrained(model), QUESTION, max_tokens)
    probe = HFTextAdapter(max_input_tokens=max_tokens)
    probe.tokenizer = enc.tok
    prompt = ph.Prompt(question=QUESTION, answer_opener=OPENER)
    bad = [i for i in ids if enc(data.record(i)[data.input_col])
           != probe.encode(prompt, data.record(i)[data.input_col])]
    if bad:
        raise RuntimeError(f"LoRA token ids differ from the probe's for {len(bad)} records, e.g. {bad[:3]}")
    return enc


class LoRAClassifier:
    """The e4_lora model for serving: fp16 decoder with fresh LoRA adapters, fp32 linear layer on the last token."""

    def __init__(self, model, n_labels, device, r=8, alpha=16, dropout=0.05):
        import torch
        from e4_lora import TARGETS
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModel

        from probehead.adapters.hf_common import load_kwargs
        torch.manual_seed(0)
        base = AutoModel.from_pretrained(model, **load_kwargs("fp16", device))   # as the probe loads it
        self.config = {"r": r, "alpha": alpha, "dropout": dropout, "targets": TARGETS, "n_labels": n_labels}
        self.body = get_peft_model(base, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                                                    target_modules=TARGETS, bias="none")).half().eval()
        self.head = torch.nn.Linear(base.config.hidden_size, n_labels).to(base.device).eval()
        self.num_layers = base.config.num_hidden_layers
        self.device = device
        self.merged = False

    def merge(self):
        self.body = self.body.merge_and_unload().eval()
        self.merged = True

    def lora_layers(self):
        return sum(1 for n, _ in self.body.named_modules() if n.endswith("lora_A"))

    def scores(self, enc, records, input_col):
        import numpy as np
        import torch
        ids, att = enc.batch([enc(r[input_col]) for r in records], self.head.weight.device)
        with torch.inference_mode():
            h = self.body(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1, :]
            z = self.head(h.float()).cpu().numpy()
        if not np.isfinite(z).all():
            raise FloatingPointError("Non-finite LoRA scores")
        return z


def lora_throughput(clf, enc, data, ids, batch_size=BATCH) -> dict:
    """``common.throughput`` for the LoRA classifier: warm-up on one batch, then every batch in the given order."""
    import numpy as np

    def run(xs):
        out = [clf.scores(enc, [data.record(i) for i in xs[b:b + batch_size]], data.input_col)
               for b in range(0, len(xs), batch_size)]
        return np.concatenate(out)
    run(ids[:batch_size])
    sync(clf.device)
    t = time.time()
    z = run(ids)
    sync(clf.device)
    dt = time.time() - t
    assert z.shape == (len(ids), clf.head.out_features)
    return timing(clf.num_layers, len(ids), dt)


def lora_main(a, data, samples, src):
    """Frozen full-depth probe backbone (control), then the LoRA classifier unmerged and merged, same samples."""
    import gc
    from collections import Counter

    import text_multihead as tm
    import torch
    import transformers
    bb = ph.Backbone(a.model, ph.Prompt(question=QUESTION, answer_opener=OPENER), dtype="fp16", device=a.device,
                     pooling="last+mean", adapter_options={"max_input_tokens": MAX_TOKENS})
    full = bb.num_layers
    runs = {k: {"texts": len(ids), "probe_full": throughput(bb, data, full, ids, BATCH)} for k, ids in samples.items()}
    del bb
    gc.collect()
    if a.device == "cuda":
        torch.cuda.empty_cache()
    enc = lora_encoder(a.model, data, sorted({i for ids in samples.values() for i in ids}))
    clf = LoRAClassifier(a.model, len(tm.TASKS), a.device)
    n_lora = clf.lora_layers()
    for k, ids in samples.items():
        runs[k]["lora_unmerged"] = lora_throughput(clf, enc, data, ids)
    clf.merge()
    assert clf.lora_layers() == 0
    for k, ids in samples.items():
        runs[k]["lora_merged"] = lora_throughput(clf, enc, data, ids)
        runs[k]["merged_over_probe"] = round(runs[k]["lora_merged"]["ms_per_item"]
                                             / runs[k]["probe_full"]["ms_per_item"], 3)
        if src is not None:
            runs[k]["sources"] = dict(Counter(src[i] for i in ids))
    gpu = torch.cuda.get_device_name(0) if a.device == "cuda" else a.device
    res = {"model": a.model, "batch_size": BATCH, "dtype": "fp16", "max_input_tokens": MAX_TOKENS,
           "lora": {**clf.config, "adapted_modules": n_lora, "head": "fp32 linear layer on the last-token state",
                    "weights": "freshly initialised (peft default, seed 0), not trained: timing does not depend on "
                               "the weights' values"},
           "note": "probe_full: frozen backbone, full depth, timed in this session as the control. lora_unmerged: "
                   "adapters as separate modules (reference). lora_merged: adapters merged into the weights "
                   "(merge_and_unload) plus the linear layer, i.e. the cost of serving the adapted classifier. "
                   "Same token ids (prompt, clipped text, opener), batches, order and clock as the probe.",
           "samples": runs, "gpu": gpu, "torch": torch.__version__, "transformers": transformers.__version__}
    name = "speed_lora_mix.json" if a.mix is not None else "speed_lora_clean.json"
    save_json(res, os.path.join(a.out, name))
    print(res)


def main():
    import text_multihead as tm
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--out", default="paper_out")
    ap.add_argument("--mix", type=int, nargs="*", default=None, help="seeds of representative samples")
    ap.add_argument("--lora", action="store_true", help="LoRA classifier (merged, unmerged) vs full-depth probe")
    ap.add_argument("--device", default="cuda", help="--lora only (smoke tests: mps, cpu)")
    ap.add_argument("--n", type=int, default=512, help="texts per sample (smoke tests: fewer)")
    a = ap.parse_args()
    data = tm.build_dataset(1500)
    src = None
    if a.mix is None:
        samples = {"clean": data.split_ids("test")[:a.n]}
    else:
        src = {i: data.record(i)["source"] for i in data.ids}
        samples = {str(m): mixed_sample(src, a.n, m) for m in a.mix}
    if a.lora:
        return lora_main(a, data, samples, src)
    import torch
    import transformers
    bb = ph.Backbone(a.model, ph.Prompt(question=QUESTION, answer_opener=OPENER),
                     dtype="fp16", device="cuda", pooling="last+mean", adapter_options={"max_input_tokens": MAX_TOKENS})
    from probehead.backbone import auto_layers
    runs = {k: {"texts": len(ids), "probe": {str(n): throughput(bb, data, n, ids, BATCH) for n in auto_layers(bb.num_layers)}}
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
