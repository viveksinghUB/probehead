"""E1 (GPU): fine-tuned encoder baselines on the same folds, calibration and thresholds.

    python benchmarks/paper/e1_encoder.py --data text --mode perlabel --folds 0 1 2 3 4
    python benchmarks/paper/e1_encoder.py --data text --mode multitask --folds 0 1 2 3 4
    python benchmarks/paper/e1_encoder.py --data text --mode single --folds 0 1 2 3 4
    python benchmarks/paper/e1_encoder.py --data text --mode curve
    python benchmarks/paper/e1_encoder.py --data text --mode budget --budgets 48 192 768 --draws 1

perlabel : one ModernBERT-base per label.
multitask: one ModernBERT-base per source, one sigmoid output per label of that source
           (cheaper to serve: one encoder pass per source instead of one per label).
single   : one ModernBERT-base for all sources, one sigmoid output per label; the loss is the mean
           over the observed record-label pairs of a batch (so a record with four labels weighs four
           times one with a single label), and one pass scores every label.
curve    : per-label fine-tunes with 32/128/512 training labels on fold 0, at least
           ``MIN_STEPS`` optimizer steps however small the training set.
budget   : per-label fine-tunes on the probe's label-budget draws, rebuilt from their seeds (``budget_draw``), with
           every label counted: train, val (best epoch) and calib all come out of the budget. Each rebuilt draw
           must match the stored probe run before anything is trained. Takes the first ``--draws`` valid draws.
           ``--recipe`` sets the schedule (see RECIPES); every recipe picks its epoch on val.

Every model: epoch chosen on val (mean AUROC over its labels), Platt calibration and the
F1 threshold on calib, test reported once; splits from ``common_paper.fold_splits``.

Result files written before 16 December 2026 carry a top-level ``"min_steps": 200`` in every mode. It applied to the
curve and to the original and early budget schedules only; full-supervision runs and the short schedule had no minimum.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from common import scores_report  # noqa: E402
from common_paper import LC_SEEDS, budget_draw, fold_splits, save_json, split_digests, subsample  # noqa: E402

from probehead.calibrate import Platt, choose_threshold  # noqa: E402
from probehead.metrics import auroc  # noqa: E402

CURVE_TASKS = ("positive", "toxic", "news_scitech", "sms_spam")
CURVE_SIZES = (32, 128, 512)
MIN_STEPS = 200
# Budget-mode schedules. "original": at least MIN_STEPS steps, eight evaluated epochs (at 48 labels the first is
# epoch 12). "early": the same schedule, also evaluated after each of the first 10 epochs. "short": 20 epochs,
# evaluated after each one.
RECIPES = {"original": {"epochs": 4, "min_steps": MIN_STEPS, "every": 0},
           "early": {"epochs": 4, "min_steps": MIN_STEPS, "every": 10},
           "short": {"epochs": 20, "min_steps": 0, "every": 20}}
SOURCES = {"sms": ["sms_spam"], "enron": ["email_spam"], "civil": ["toxic", "insult", "obscene", "identity_attack"],
           "sst2": ["positive"], "ag": ["news_world", "news_sports", "news_business", "news_scitech"]}


def load(kind):
    """(data, tasks, groups by id, max_len, sources -> tasks)."""
    if kind == "text":
        import text_multihead as tm
        data = tm.build_dataset(1500)
        gfile = os.path.join(HERE, "..", "results", "paper", "groups_text.json")
        groups = json.load(open(gfile))
        return data, tm.TASKS, groups, 256, SOURCES
    import e3_data
    data, tasks, _, _, max_tok = e3_data.BUILDERS[kind]()
    groups = {i: data.record(i)["group"] for i in data.ids}
    return data, tasks, groups, min(max_tok, 2048), {kind: tasks}


def predict(model, tok, texts, device, max_len, bs=32):
    import torch
    model.eval()
    out = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], truncation=True, max_length=max_len, padding=True,
                      return_tensors="pt").to(device)
            out.append(model(**enc).logits.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.config.num_labels))


def eval_epochs(epochs, every=0):
    return sorted({max(1, round(epochs * k / 8)) for k in range(1, 9)} | set(range(1, min(every, epochs) + 1)))


def train(name, texts, Y, val_texts, Yv, device, *, max_len, epochs=4, lr=5e-5, bs=16, seed=0,
          min_steps=0, max_epochs=100, every=0):
    """Multi-label BCE fine-tune (Y: n x L in {0,1,-1}; -1 = no label). Best epoch by mean val AUROC.

    Evaluates eight epochs spread over the run, plus each of the first ``every`` epochs."""
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(name)
    L = Y.shape[1]
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=L, ignore_mismatched_sizes=True).to(device)
    per_epoch = math.ceil(len(texts) / bs)
    epochs = min(max(epochs, math.ceil(min_steps / per_epoch)), max_epochs)
    evals = eval_epochs(epochs, every)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * epochs * per_epoch), epochs * per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    rng = np.random.default_rng(seed)
    best, log = (-1.0, None, 0), []
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(texts))
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            enc = tok([texts[j] for j in b], truncation=True, max_length=max_len, padding=True,
                      return_tensors="pt").to(device)
            y = torch.tensor(Y[b], device=device, dtype=torch.float32)
            mask = (y >= 0).float()
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**enc).logits.float()
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(logits, y.clamp(min=0), reduction="none")
                    * mask).sum() / mask.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
        if ep not in evals:
            continue
        zv = predict(model, tok, val_texts, device, max_len)
        aucs = [auroc(Yv[Yv[:, k] >= 0, k], zv[Yv[:, k] >= 0, k]) for k in range(L)
                if len(set(Yv[Yv[:, k] >= 0, k].tolist())) > 1]
        a = float(np.mean(aucs)) if aucs else 0.5
        log.append([ep, round(a, 4)])
        if a > best[0]:
            best = (a, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}), ep)
    model.load_state_dict(best[1])
    return model, tok, {"best_epoch": best[2], "epochs": epochs, "steps": epochs * per_epoch, "val_auroc_log": log}


def matrix(data, ids, tasks):
    return np.stack([data.labels(t, ids) for t in tasks], 1)


def evaluate(model, tok, data, tasks, sp_ids, device, max_len):
    out = {}
    zc = predict(model, tok, [str(data.record(i)["input"]) for i in sp_ids["calib"]], device, max_len)
    t0 = time.time()
    zt = predict(model, tok, [str(data.record(i)["input"]) for i in sp_ids["test"]], device, max_len)
    ips = len(sp_ids["test"]) / max(time.time() - t0, 1e-9)
    Yc, Yt = matrix(data, sp_ids["calib"], tasks), matrix(data, sp_ids["test"], tasks)
    for k, t in enumerate(tasks):
        mc, mt = Yc[:, k] >= 0, Yt[:, k] >= 0
        pl = Platt.fit(zc[mc, k], Yc[mc, k])
        tau = choose_threshold(pl(zc[mc, k]), Yc[mc, k], "f1")
        out[t] = {**scores_report(Yt[mt, k], pl(zt[mt, k]), tau), "test_items_per_s": round(ips, 1)}
    return out


def split_ids(data, ids, groups, f):
    sp = fold_splits(ids, [groups[i] for i in ids], f)
    return {s: [i for i, x in zip(ids, sp) if x == s] for s in ("train", "val", "calib", "test")}


def stored_budget(f):
    name = "budget_text_qwen3-4b-instruct-2507" + (f"_f{f}" if f else "") + ".json"
    return json.load(open(os.path.join(HERE, "..", "results", "paper", name)))


def budget_plan(data, ids, tasks, groups, folds, budgets, n_draws):
    """[(budget, fold, task, seed, {id: role})], after checking every draw against the stored probe run."""
    runs = {f: stored_budget(f) for f in range(5)}
    g = [groups[i] for i in ids]
    every = [str(B) for B in runs[0]["budgets"]]
    tasks = [t for t in tasks if all(B in r["curve"].get(t, {}) for r in runs.values() for B in every)]
    plan, checked = [], 0
    for f in folds:
        base = fold_splits(ids, g, f)
        if split_digests(ids, base)["test"] != runs[f]["test_digest"]:
            raise SystemExit(f"fold {f}: the test set differs from the probe's")
        for t in tasks:
            y = [int(v) for v in data.labels(t, ids)]
            for B in budgets:
                used = 0
                for seed in LC_SEEDS:
                    role, rec = budget_draw(ids, g, base, y, B, seed)
                    old = runs[f]["draws"][t][str(B)][str(seed)]
                    if any(rec.get(k) != old.get(k) for k in ("counts", "positives", "rejected")):
                        raise SystemExit(f"fold {f} {t} B={B} seed={seed}: draw differs from the probe's: {rec} {old}")
                    checked += 1
                    if "rejected" not in rec and used < n_draws:
                        used += 1
                        plan.append((B, f, t, seed, role))
    print(f"{checked} draws match the probe's; {len(plan)} fine-tunes on {len(tasks)} labels", flush=True)
    order = {B: n for n, B in enumerate(budgets)}
    return sorted(plan, key=lambda p: (order[p[0]], p[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="text", choices=["text", "goemotions", "ecthr", "irony", "beavertails", "toxicchat", "aegis"])
    ap.add_argument("--mode", default="perlabel", choices=["perlabel", "multitask", "single", "curve", "budget"])
    ap.add_argument("--model", default="answerdotai/ModernBERT-base")
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--budgets", type=int, nargs="*", default=[48, 192, 768])
    ap.add_argument("--draws", type=int, default=1, help="budget: valid draws per label, budget and fold")
    ap.add_argument("--recipe", default="original", choices=sorted(RECIPES), help="budget: training schedule")
    ap.add_argument("--dry-run", action="store_true", help="budget: only check the draws against the probe's")
    ap.add_argument("--out", default="paper_out")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: cap records")
    a = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data, tasks, groups, max_len, sources = load(a.data)
    tasks = a.tasks or tasks
    ids = list(data.ids)[: a.limit or None]
    tag = a.model.split("/")[-1].lower()
    path = os.path.join(a.out, f"e1v2_{a.data}_{a.mode}_{tag}.json")
    res = {"model": a.model, "data": a.data, "mode": a.mode, "max_len": max_len,
           "min_steps": {"budget": RECIPES[a.recipe]["min_steps"], "curve": MIN_STEPS}.get(a.mode, 0),
           "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "folds": {}}

    def texts(xs):
        return [str(data.record(i)["input"]) for i in xs]

    if a.mode == "budget":
        if a.data != "text" or a.limit:
            raise SystemExit("--mode budget needs the full main text benchmark")
        plan = budget_plan(data, ids, tasks, groups, a.folds, a.budgets, a.draws)
        if a.dry_run:
            return
        res.update(budgets=a.budgets, draws_per_cell=a.draws, recipe=a.recipe, recipe_config=RECIPES[a.recipe],
                   batch_size=a.bs, curve={})
        if a.recipe != "original":
            path = path.replace("_budget_", f"_budget-{a.recipe}_")
        del res["folds"]
        for n, (B, f, t, seed, role) in enumerate(plan):
            t0 = time.time()
            by = {r: [i for i in ids if role.get(i) == r] for r in ("train", "val", "calib")}
            by["test"] = [i for i in split_ids(data, ids, groups, f)["test"] if data.labels(t, [i])[0] >= 0]
            model, tok, inf = train(a.model, texts(by["train"]), matrix(data, by["train"], [t]), texts(by["val"]),
                                    matrix(data, by["val"], [t]), device, max_len=max_len, bs=a.bs, seed=seed,
                                    **RECIPES[a.recipe])
            roles = [(i, x) for x, xs in by.items() for i in xs]
            row = {**evaluate(model, tok, data, [t], by, device, max_len)[t], **inf,
                   "role_digests": split_digests([i for i, _ in roles], [x for _, x in roles]),
                   "seconds": round(time.time() - t0, 1)}
            res["curve"].setdefault(str(f), {}).setdefault(t, {}).setdefault(str(B), {})[str(seed)] = row
            save_json(res, path)
            print(f"budget {n + 1}/{len(plan)} B={B} f{f} {t} seed={seed}: AUROC {row['auroc']:.3f} "
                  f"({inf['steps']} steps, {row['seconds']}s)", flush=True)
            del model
            torch.cuda.empty_cache()
    elif a.mode != "curve":
        for f in a.folds:
            sp = split_ids(data, ids, groups, f)
            rows, info = {}, {}
            units = ([[t] for t in tasks] if a.mode == "perlabel" else [list(tasks)] if a.mode == "single"
                     else [[t for t in ts if t in tasks] for ts in sources.values()])
            for unit in [u for u in units if u]:
                t0 = time.time()
                tr = [i for i in sp["train"] if (matrix(data, [i], unit) >= 0).any()]
                va = [i for i in sp["val"] if (matrix(data, [i], unit) >= 0).any()]
                if not tr or not va:
                    continue
                model, tok, inf = train(a.model, texts(tr), matrix(data, tr, unit), texts(va), matrix(data, va, unit),
                                        device, max_len=max_len, bs=a.bs, seed=f)
                ev_ids = {s: [i for i in sp[s] if (matrix(data, [i], unit) >= 0).any()] for s in ("calib", "test")}
                rows.update(evaluate(model, tok, data, unit, ev_ids, device, max_len))
                info["+".join(unit)] = {**inf, "train_n": len(tr), "seconds": round(time.time() - t0, 1)}
                print(f"fold {f} {'+'.join(unit)}: " + " ".join(f"{t} {rows[t]['auroc']:.3f}" for t in unit)
                      + f" ({info['+'.join(unit)]['seconds']}s)", flush=True)
                del model
                torch.cuda.empty_cache()
            res["folds"][str(f)] = {"heads": rows, "training": info, "split_digests": split_digests(
                ids, fold_splits(ids, [groups[i] for i in ids], f))}
            save_json(res, path)
    else:
        sp = split_ids(data, ids, groups, 0)
        res["curve"] = {}
        for t in (a.tasks or CURVE_TASKS):
            tr = [i for i in sp["train"] if data.labels(t, [i])[0] >= 0]
            va = [i for i in sp["val"] if data.labels(t, [i])[0] >= 0]
            ytr = data.labels(t, tr)
            for n in CURVE_SIZES:
                for seed in LC_SEEDS[:3]:
                    pick = subsample(tr, ytr, n, seed)
                    model, tok, inf = train(a.model, texts(pick), matrix(data, pick, [t]), texts(va),
                                            matrix(data, va, [t]), device, max_len=max_len, bs=a.bs, seed=seed,
                                            min_steps=MIN_STEPS)
                    ev_ids = {s: [i for i in sp[s] if data.labels(t, [i])[0] >= 0] for s in ("calib", "test")}
                    row = {**evaluate(model, tok, data, [t], ev_ids, device, max_len)[t], **inf}
                    res["curve"].setdefault(t, {}).setdefault(str(n), {})[str(seed)] = row
                    print(f"curve {t} n={n} seed={seed}: AUROC {row['auroc']:.3f} ({inf['steps']} steps)", flush=True)
                    del model
                    torch.cuda.empty_cache()
            save_json(res, path)


if __name__ == "__main__":
    main()
