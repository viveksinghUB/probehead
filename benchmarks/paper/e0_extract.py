"""E0 (GPU): one extraction per benchmark, saved as a self-contained bundle.

    python benchmarks/paper/e0_extract.py text  --model Qwen/Qwen3-4B-Instruct-2507
    python benchmarks/paper/e0_extract.py image --model Qwen/Qwen3-VL-2B-Instruct
    python benchmarks/paper/e0_extract.py video --model Qwen/Qwen3-VL-2B-Instruct

Saves hidden states at every candidate layer (last+mean pooling), zero-shot logits for
every labelled record (so zero-shot can be recalibrated on any re-split), and for images
and video the CLIP ViT-L/14 embeddings. Same datasets, prompts and settings as the
published benchmarks.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from common_paper import export_bundle  # noqa: E402

import probehead as ph  # noqa: E402


def zero_shot_logits(model, impl, L, data, questions, ids, *, modality=None, dtype, device, frames, batch_size):
    out = {}
    for task, q in questions.items():
        zbb = ph.Backbone(model, ph.Prompt(question=q + " Answer YES or NO.", answer_opener='{"answer": "'),
                          modality=modality, dtype=dtype, device=device, frames=frames, model_adapter=impl)
        zbb._loaded, zbb.full_layers = True, L
        lab = [i for i in ids if data.labels(task, [i])[0] >= 0]
        z = np.full(len(ids), np.nan, np.float32)
        t = time.time()
        if lab:
            zl = zbb.zero_shot(data, "YES", "NO", ids=lab, batch_size=batch_size, logit=True)
            pos = {i: n for n, i in enumerate(ids)}
            z[[pos[i] for i in lab]] = zl
        out[task] = z
        print(f"zero-shot {task}: {len(lab)} records, {time.time() - t:.0f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["text", "image", "video", "goemotions", "ecthr", "irony", "beavertails", "toxicchat", "aegis",
                                     "trec", "emotion"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="paper_out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--ucf-root", default="/kaggle/tmp/ucf")
    ap.add_argument("--no-zero-shot", action="store_true")
    ap.add_argument("--speed", action="store_true", help="also time extraction at every candidate layer")
    ap.add_argument("--prompt-arm", default=None,
                    help="text kinds: another shared prompt from prompt_arms.py; also added to the output name")
    a = ap.parse_args()
    arm = None
    if a.prompt_arm is not None:
        from prompt_arms import ARMS
        if a.kind in ("image", "video"):
            ap.error("--prompt-arm is for the text kinds")
        if a.prompt_arm not in ARMS:
            ap.error(f"--prompt-arm must be one of {sorted(ARMS)}")
        arm = ARMS[a.prompt_arm]
    t0 = time.time()
    frames, modality, extra = 8, None, {}

    if a.kind in ("goemotions", "ecthr", "irony", "beavertails", "toxicchat", "aegis", "trec", "emotion"):
        import e3_data
        data, tasks, questions, pq, max_tok = e3_data.BUILDERS[a.kind]()
        bb = ph.Backbone(a.model, arm or ph.Prompt(question=pq, answer_opener='{"label": "'), dtype=a.dtype,
                         device=a.device, pooling="last+mean", adapter_options={"max_input_tokens": max_tok})
    elif a.kind == "text":
        import text_multihead as tm
        data, tasks, questions = tm.build_dataset(1500), tm.TASKS, tm.ZS
        prompt = arm or ph.Prompt(question="Read the following text and classify it.", answer_opener='{"label": "')
        bb = ph.Backbone(a.model, prompt, dtype=a.dtype, device=a.device, pooling="last+mean",
                         adapter_options={"max_input_tokens": 256})
    else:
        import vision_multihead as vm
        modality = "vision"
        if a.kind == "image":
            data, names = vm.cifar_dataset(300), vm.CIFAR
            tasks = [f"is_{n}" for n in names] + ["animal"]
            question, zq = "Look at the image and classify it.", "Is this a photo of a {}?"
        else:
            data, names = vm.ucf_dataset(frames, root=a.ucf_root)
            tasks = [f"is_{n}" for n in names]
            question, zq = "Watch the video and classify the action.", \
                "Is the person in this video doing this action: {}?"
        questions = {f"is_{n}": zq.format(vm.readable(n)) for n in names}
        if a.kind == "image":
            questions["animal"] = "Is there an animal in this photo?"
        bb = ph.Backbone(a.model, ph.Prompt(question=question, answer_opener='{"label": "'), modality="vision",
                         dtype=a.dtype, device=a.device, frames=frames, pooling="last+mean")
    print(a.kind, len(data.ids), data.counts(), flush=True)

    L = bb.num_layers
    t = time.time()
    feats = bb.extract(data, layers="auto", batch_size=a.batch_size, cache=a.cache)
    extract_s = round(time.time() - t, 1)
    print("extracted", feats.available_layers, f"{extract_s}s", flush=True)

    zs = None
    if not a.no_zero_shot:
        zs = zero_shot_logits(a.model, bb._impl, L, data, questions, feats.ids, modality=modality,
                              dtype=a.dtype, device=a.device, frames=frames, batch_size=a.batch_size)
    if a.kind in ("image", "video"):
        dev = "cuda" if a.device == "auto" else a.device
        clip = vm.clip_features(data, device=dev)
        extra["clip_l14"] = np.stack([clip[i] for i in feats.ids])

    speed = None
    if a.speed:
        from common import throughput
        ids = data.ids[:512 if a.kind in ("text", "goemotions", "irony", "toxicchat") else 128]
        speed = {str(k): throughput(bb, data, k, ids, a.batch_size) for k in feats.available_layers}
        print("speed", {k: v["ms_per_item"] for k, v in speed.items()}, flush=True)

    tag = a.model.split("/")[-1].lower() + (f"_{a.prompt_arm}" if a.prompt_arm else "")
    export_bundle(os.path.join(a.out, f"bundle_{a.kind}_{tag}.npz"), feats, data, tasks, model=a.model,
                  zero_shot=zs, extra=extra,
                  meta={"kind": a.kind, "extract_seconds": extract_s, "questions": questions, "speed": speed,
                        "wall_seconds": round(time.time() - t0, 1),
                        **({"prompt_arm": a.prompt_arm, "prompt": asdict(arm)} if arm else {})})
    with open(os.path.join(a.out, f"done_{a.kind}_{tag}.json"), "w") as f:
        json.dump({"wall_seconds": round(time.time() - t0, 1)}, f)


if __name__ == "__main__":
    main()
