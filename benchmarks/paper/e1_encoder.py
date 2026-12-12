"""E1 (GPU): fine-tuned encoder baseline on the text benchmark, same splits and recipe.

One ModernBERT-base classifier per label, fine-tuned on that label's train split; the
epoch is chosen on val (AUROC), Platt calibration and the F1 threshold are fit on calib,
and test is reported once, exactly as for probehead and the other baselines.

    python benchmarks/paper/e1_encoder.py --resplits 0 1 2 3 4          # E1 + its E8 spread
    python benchmarks/paper/e1_encoder.py --curve                        # E2 points for the encoder
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from common import scores_report  # noqa: E402
from common_paper import LC_SEEDS, hashed_split, save_json, subsample  # noqa: E402

from probehead.calibrate import Platt, choose_threshold  # noqa: E402
from probehead.metrics import auroc  # noqa: E402

CURVE_TASKS = ("positive", "toxic", "news_scitech", "sms_spam")
CURVE_SIZES = (32, 128, 512)


def scores(model, tok, texts, device, bs=32, max_len=256):
    import torch
    model.eval()
    out = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
            lg = model(**enc).logits.float()
            out.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def finetune(name, tr, va, device, *, epochs=4, lr=5e-5, bs=16, max_len=256, seed=0):
    """Fine-tune on ``tr`` = (texts, y); return the model at the epoch with the best val AUROC."""
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(tr[0]) + bs - 1) // bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    rng = np.random.default_rng(seed)
    best, log = (-1.0, None, 0), []
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(tr[0]))
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            enc = tok([tr[0][j] for j in b], truncation=True, max_length=max_len, padding=True,
                      return_tensors="pt").to(device)
            yb = torch.tensor([int(tr[1][j]) for j in b], device=device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
        a = auroc(va[1], scores(model, tok, va[0], device)) if len(set(va[1])) > 1 else 0.5
        log.append(round(float(a), 4))
        if a > best[0]:
            best = (a, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}), ep)
    model.load_state_dict(best[1])
    return model, tok, {"best_epoch": best[2], "val_auroc_by_epoch": log}


def task_split(data, task, splits):
    ids = [i for i in data.ids if data.labels(task, [i])[0] >= 0]
    out = {}
    for s in ("train", "val", "calib", "test"):
        sid = [i for i in ids if splits[i] == s]
        out[s] = ([str(data.record(i)["input"]) for i in sid], data.labels(task, sid))
    return out


def evaluate(model, tok, sp, device):
    zc, zt = scores(model, tok, sp["calib"][0], device), None
    t = time.time()
    zt = scores(model, tok, sp["test"][0], device)
    dt = time.time() - t
    pl = Platt.fit(zc, sp["calib"][1])
    tau = choose_threshold(pl(zc), sp["calib"][1], "f1")
    row = scores_report(sp["test"][1], pl(zt), tau)
    row["test_items_per_s"] = round(len(zt) / dt, 1)
    return row


def main():
    import text_multihead as tm
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="answerdotai/ModernBERT-base")
    ap.add_argument("--resplits", type=int, nargs="*", default=[0])
    ap.add_argument("--curve", action="store_true")
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--out", default="paper_out")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: cap records per split")
    a = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = tm.build_dataset(1500)
    tasks = a.tasks or tm.TASKS
    tag = a.model.split("/")[-1].lower()
    res = {"model": a.model, "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
           "recipe": {"epochs_max": 4, "lr": 5e-5, "batch_size": 16, "max_len": 256, "select": "val AUROC per epoch"}}

    def limit(sp):
        return {k: (v[0][:a.limit], v[1][:a.limit]) for k, v in sp.items()} if a.limit else sp

    if not a.curve:
        res["resplits"] = {}
        for r in a.resplits:
            splits = {i: (data.record(i)["split"] if r == 0 else hashed_split(i, f"resplit{r}")) for i in data.ids}
            rows = {}
            for task in tasks:
                t = time.time()
                sp = limit(task_split(data, task, splits))
                model, tok, info = finetune(a.model, sp["train"], sp["val"], device, seed=r)
                rows[task] = {**evaluate(model, tok, sp, device), **info, "train_n": len(sp["train"][1]),
                              "seconds": round(time.time() - t, 1)}
                print(f"r{r} {task:16s} AUROC {rows[task]['auroc']:.3f} F1 {rows[task]['f1']:.3f} "
                      f"ECE {rows[task]['ece']:.3f} ({rows[task]['seconds']}s)", flush=True)
                del model
                torch.cuda.empty_cache()
            res["resplits"][str(r)] = rows
            save_json(res, os.path.join(a.out, f"e1_{tag}.json"))
    else:
        splits = {i: data.record(i)["split"] for i in data.ids}
        res["curve"] = {}
        for task in (a.tasks or CURVE_TASKS):
            sp = limit(task_split(data, task, splits))
            ids = list(range(len(sp["train"][1])))
            for n in CURVE_SIZES:
                for seed in LC_SEEDS[:3]:
                    pick = [int(i) for i in subsample([str(i) for i in ids], sp["train"][1], n, seed)]
                    sub = dict(sp, train=([sp["train"][0][i] for i in pick], sp["train"][1][pick]))
                    model, tok, info = finetune(a.model, sub["train"], sub["val"], device, seed=seed)
                    row = {**evaluate(model, tok, sub, device), **info}
                    res["curve"].setdefault(task, {}).setdefault(str(n), {})[str(seed)] = row
                    print(f"curve {task} n={n} seed={seed} AUROC {row['auroc']:.3f}", flush=True)
                    del model
                    torch.cuda.empty_cache()
            save_json(res, os.path.join(a.out, f"e1_curve_{tag}.json"))


if __name__ == "__main__":
    main()
