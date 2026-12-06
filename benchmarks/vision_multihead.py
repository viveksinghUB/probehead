"""Image (CIFAR-10) and video (UCF101 subset) benchmarks with a VLM backbone.

One generic prompt, one forward pass per item, one head per class (+ an
"animal" head for CIFAR). Top-1 accuracy = argmax over the calibrated class heads.
Baselines: CLIP ViT-L/14 linear probe (same head recipe) and VLM zero-shot
(one YES/NO question per class, argmax over classes).
"""
from __future__ import annotations

import io
import os
import tarfile
import time
import warnings

import numpy as np
from common import env_info, evaluate_variants, save, scores_report, split_of, throughput

import probehead as ph

CIFAR = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
ANIMALS = {"bird", "cat", "deer", "dog", "frog", "horse"}


# ------------------------------------------------------------------ data
def cifar_dataset(per_class: int = 300, size: int = 224, seed: int = 0) -> ph.Dataset:
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from PIL import Image

    df = pd.read_parquet(hf_hub_download("uoft-cs/cifar10", "plain_text/test-00000-of-00001.parquet",
                                         repo_type="dataset"))
    rng = np.random.default_rng(seed)
    recs = []
    for c in range(10):
        rows = df[df["label"] == c]
        for j in rng.permutation(len(rows))[:per_class]:
            row = rows.iloc[j]
            img = Image.open(io.BytesIO(row["img"]["bytes"])).convert("RGB").resize((size, size), Image.BICUBIC)
            rid = f"cifar:{c}:{j}"
            recs.append({"id": rid, "input": img, "split": split_of(rid), "label": c,
                         **{f"is_{n}": int(c == k) for k, n in enumerate(CIFAR)},
                         "animal": int(CIFAR[c] in ANIMALS)})
    return ph.Dataset.from_records(recs, text_col=None)


def ucf_dataset(frames: int = 8, size: int = 224, root: str = "/content/ucf") -> tuple[ph.Dataset, list[str]]:
    """UCF101 subset (10 classes). Given train -> train/val by group; given val -> calib; test -> test."""
    from huggingface_hub import hf_hub_download
    from PIL import Image

    from probehead.adapters.hf_vision import sample_frames

    if not os.path.isdir(root):
        tar = hf_hub_download("sayakpaul/ucf101-subset", "UCF101_subset.tar.gz", repo_type="dataset")
        with tarfile.open(tar) as t:
            t.extractall(root)
    base = next(os.path.join(d, x) for d, ds, _ in os.walk(root) for x in ds if x == "train")
    base = os.path.dirname(base)
    classes = sorted(os.listdir(os.path.join(base, "train")))
    recs = []
    for given in ("train", "val", "test"):
        for ci, c in enumerate(classes):
            files = sorted(x for x in os.listdir(os.path.join(base, given, c)) if x.endswith(".avi"))
            groups = sorted({"_".join(f.split("_")[1:3]) for f in files},      # v_Class_g08_c01 -> Class_g08
                            key=lambda g: split_of(g, "ucf"))
            val_groups = set(groups[:max(1, round(0.15 * len(groups)))])        # >= 1 group per class
            for f in files:
                group = "_".join(f.split("_")[1:3])
                if given == "train":
                    split = "val" if group in val_groups else "train"
                else:
                    split = {"val": "calib", "test": "test"}[given]
                arr = sample_frames(os.path.join(base, given, c, f), frames)
                arr = np.stack([np.asarray(Image.fromarray(a).resize((size, size))) for a in arr])
                recs.append({"id": f"ucf:{f}", "input": arr, "split": split, "group": group, "label": ci,
                             **{f"is_{n}": int(ci == k) for k, n in enumerate(classes)}})
    return ph.Dataset.from_records(recs, text_col=None, group_col="group"), classes


# ------------------------------------------------------------------ baselines
def clip_features(data: ph.Dataset, model="openai/clip-vit-large-patch14", batch=32, device="cuda") -> dict:
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    dt = torch.float16 if device == "cuda" else torch.float32
    m = CLIPModel.from_pretrained(model, dtype=dt).to(device).eval()
    proc = CLIPProcessor.from_pretrained(model)
    out = {}
    ids = data.ids
    for b in range(0, len(ids), batch):
        recs = [data.record(i) for i in ids[b:b + batch]]
        imgs, owners = [], []
        for k, r in enumerate(recs):
            x = r["input"]
            frames = [x] if not isinstance(x, np.ndarray) else [Image.fromarray(f) for f in x]
            imgs += frames
            owners += [k] * len(frames)
        with torch.inference_mode():
            px = proc(images=imgs, return_tensors="pt")["pixel_values"].to(device, dt)
            f = m.get_image_features(pixel_values=px)
            f = getattr(f, "pooler_output", f)
            f = torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()
        owners = np.array(owners)
        for k, r in enumerate(recs):
            out[r["id"]] = f[owners == k].mean(0)          # video: mean over frames
    del m
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


def top1(data: ph.Dataset, probs: dict[str, np.ndarray], names: list[str]) -> float:
    ids = data.split_ids("test")
    P = np.stack([probs[f"is_{n}"] for n in names], 1)
    y = np.array([data.record(i)["label"] for i in ids])
    return round(float((P.argmax(1) == y).mean()), 4)


# ------------------------------------------------------------------ run
def run(kind="image", model="Qwen/Qwen3-VL-2B-Instruct", dtype="fp16", batch_size=16, frames=8,
        per_class=300, out=None, zero_shot=True, device="cuda", clip_model="openai/clip-vit-large-patch14",
        ucf_root="/content/ucf"):
    t0 = time.time()
    if kind == "image":
        data, names = cifar_dataset(per_class), CIFAR
        tasks = [f"is_{n}" for n in names] + ["animal"]
        question = "Look at the image and classify it."
        zq = "Is this a photo of a {}?"
    else:
        data, names = ucf_dataset(frames, root=ucf_root)
        tasks = [f"is_{n}" for n in names]
        question = "Watch the video and classify the action."
        zq = "Is the person in this video doing this action: {}?"
    print(kind, len(data.ids), data.counts())

    prompt = ph.Prompt(question=question, answer_opener='{"label": "')
    bb = ph.Backbone(model, prompt, modality="vision", dtype=dtype, device=device, frames=frames,
                     pooling="last+mean")
    L = bb.num_layers
    res = {"benchmark": f"{kind}_multihead", "model": model, "dtype": dtype, "env": env_info(),
           "records": len(data.ids), "splits": data.counts(), "classes": names, "layers_total": L,
           "prompt": question}

    t = time.time()
    feats = bb.extract(data, layers="auto", batch_size=batch_size)
    res["extract_seconds_all_layers"] = round(time.time() - t, 1)

    ev = evaluate_variants(feats, data, tasks)
    heads, choices = ev["heads"], ev["choices"]
    res["layer_choice"] = choices
    cut = res["shared_cut_layer"] = max(c["layer"] for c in choices.values())
    test_ids = data.split_ids("test")
    acc = {m: top1(data, ev["probs"][m], names) for m in heads}
    print("top-1", acc)

    clip = clip_features(data, clip_model, device=device)
    heads["clip_l14_probe"] = {}
    clip_probs = {}
    for task in tasks:
        view = ph.FeatureView(np.stack([clip[i] for i in data.ids]), data.ids, 0, "clip")
        bank = ph.HeadBank(view, data).add(task)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bank.fit()
        heads["clip_l14_probe"][task] = bank.evaluate("test", n_boot=500).rows[task]
        clip_probs[task] = bank.predict(np.stack([clip[i] for i in test_ids]))[task]["p"]
    acc["clip_l14_probe"] = top1(data, clip_probs, names)
    print("clip top-1", acc["clip_l14_probe"])

    if zero_shot:
        heads["zero_shot"], zprobs = {}, {}
        for n in names:
            zbb = ph.Backbone(model, ph.Prompt(question=zq.format(n.replace("_", " ")) + " Answer YES or NO.",
                                               answer_opener='{"answer": "'),
                              modality="vision", dtype=dtype, device=device, frames=frames,
                              model_adapter=bb._impl)
            zbb._loaded, zbb.full_layers = True, L
            p = zbb.zero_shot(data, "YES", "NO", ids=test_ids, batch_size=batch_size)
            zprobs[f"is_{n}"] = p
            heads["zero_shot"][f"is_{n}"] = scores_report(data.labels(f"is_{n}", test_ids), p, tau=0.5)
        acc["zero_shot"] = top1(data, zprobs, names)
        print("zero-shot top-1", acc["zero_shot"])
    res["heads"], res["top1_accuracy"] = heads, acc

    ids = test_ids[:256]
    res["speed"] = {"full_depth": throughput(bb, data, L, ids, batch_size),
                    "cut": throughput(bb, data, cut, ids, batch_size)}
    res["speed_by_layer"] = {str(k): throughput(bb, data, k, ids, batch_size)
                             for k in sorted({c["layer"] for c in choices.values()})}
    print(res["speed"])
    res["wall_seconds"] = round(time.time() - t0, 1)
    save(res, out or f"results/{kind}_{model.split('/')[-1].lower()}.json")
    return res
