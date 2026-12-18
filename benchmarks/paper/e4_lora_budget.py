"""E4 budget (GPU): LoRA on the probed model, one model per label, on the label-budget draws of the encoder comparison.

    python benchmarks/paper/e4_lora_budget.py --budgets 48 192 --folds 0 1 2 3 4
    python benchmarks/paper/e4_lora_budget.py --merge a.json b.json --out benchmarks/results/paper

LORA_PLAN.md item 2. For every budget, fold and label: exactly the first valid draw that ``e1_encoder.py --mode budget
--draws 1`` trained ModernBERT on, rebuilt from its seed by ``e1_encoder.budget_plan`` (which checks every draw against
the stored probe run) and, when the encoder's result file is present, checked to be the same seed. Train, val and
calib come out of the budget; test is every labelled record of the fold's test set, as for the encoder.

Recipe: ``e4_lora.py``'s (rank 8, alpha 16, dropout 0.05 on every projection, batch 8, learning rates 1e-4 adapters
and 1e-3 head, linear warm-up over 6% of the steps, the probe's prompt, opener and 256-token clip), with one output.
Two epochs of a 29-record training set are 8 steps, so the run is lengthened by the rule of the encoder's "original"
budget recipe: ``epochs = max(2, ceil(MIN_STEPS / steps_per_epoch))`` with ``MIN_STEPS = 200`` (48 labels: 50 epochs,
200 steps; 192 labels: 14 epochs, 210 steps). Val is checked eight times, evenly over the steps (as e4_lora does over
its two epochs and the encoder over its run), the best check is kept, Platt and the F1 threshold are fitted on calib.

The base model is loaded once; every run restores the adapters' initial weights (drawn once with seed 0) and draws a
new head with the draw's seed, so a run does not depend on what ran before it and a restart resumes where it stopped.
"""
from __future__ import annotations

import argparse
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
from common_paper import save_json, split_digests  # noqa: E402
from e1_encoder import MIN_STEPS, budget_plan, load, matrix, split_ids  # noqa: E402
from e4_lora import TARGETS, Encoder, Model, mean_auroc, predict, question  # noqa: E402

from probehead.calibrate import Platt, choose_threshold  # noqa: E402

CHECKS = 8
ENCODER_FILE = os.path.join(HERE, "..", "results", "paper", "e1v2_text_budget_modernbert-base.json")


def schedule(n_train, bs, epochs=2, min_steps=MIN_STEPS, checks=CHECKS):
    """(epochs, steps per epoch, total steps, steps after which val is checked)."""
    per_epoch = math.ceil(n_train / bs)
    epochs = max(epochs, math.ceil(min_steps / per_epoch))
    total = epochs * per_epoch
    return epochs, per_epoch, total, sorted({max(1, round(total * k / checks)) for k in range(1, checks + 1)})


class BudgetModel(Model):
    """``e4_lora.Model`` with one output, loaded once, reset for every run; also runs on mps."""

    def __init__(self, name, device, r, alpha, dropout, checkpointing, half):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModel
        torch.manual_seed(0)
        self.dtype = torch.float16 if half else torch.float32
        base = AutoModel.from_pretrained(name, dtype=self.dtype).to(device)
        if checkpointing:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.enable_input_require_grads()
        self.body = get_peft_model(base, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                                                    target_modules=TARGETS, bias="none"))
        for p in self.body.parameters():      # trainable weights in fp32, as in e4_lora
            if p.requires_grad:
                p.data = p.data.float()
        self.hidden, self.device = base.config.hidden_size, device
        self.init = {n: p.detach().clone() for n, p in self.body.named_parameters() if p.requires_grad}
        self.reset(0)

    def reset(self, seed):
        import torch
        body = dict(self.body.named_parameters())
        for n, v in self.init.items():
            body[n].data.copy_(v)
        torch.manual_seed(seed)
        self.head = torch.nn.Linear(self.hidden, 1).to(self.device)

    def __call__(self, ids, att):
        import torch
        dev = ids.device.type
        with torch.autocast(dev, dtype=torch.float16, enabled=self.dtype == torch.float16 and dev in ("cuda", "mps")):
            h = self.body(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1, :]
        return self.head(h.float())


def train(model, enc, seqs, Y, val_seqs, Yv, *, bs, lr, head_lr, seed, eval_bs, min_steps=MIN_STEPS):
    """``e4_lora.train`` with the encoder's minimum-steps rule and eight val checks spread over the steps."""
    import torch
    from transformers import get_linear_schedule_with_warmup
    model.reset(seed)
    lora, head = model.trainable()
    opt = torch.optim.AdamW([{"params": lora, "lr": lr}, {"params": head, "lr": head_lr}], weight_decay=0.0)
    epochs, per_epoch, total, marks = schedule(len(seqs), bs, min_steps=min_steps)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=model.device == "cuda" and model.dtype == torch.float16)
    rng = np.random.default_rng(seed)
    best, log, step, t0 = (-1.0, None, 0), [], 0, time.time()
    while step < total:
        order = rng.permutation(len(seqs))
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            model.body.train()
            y = torch.tensor(Y[b], device=model.device, dtype=torch.float32)
            mask = (y >= 0).float()
            logits = model(*enc.batch([seqs[j] for j in b], model.device))
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(logits, y.clamp(min=0), reduction="none")
                    * mask).sum() / mask.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(lora + head, 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
            step += 1
            if step in marks:
                a = mean_auroc(Yv, predict(model, enc, val_seqs, eval_bs))
                log.append([step, round(a, 4), round(loss.item(), 4), round(time.time() - t0)])
                if a > best[0]:
                    best = (a, model.state(), step)
    model.load_state(best[1])
    del opt
    return {"best_step": best[2], "epochs": epochs, "steps": total, "steps_per_epoch": per_epoch,
            "val_auroc_log": log, "train_seconds": round(time.time() - t0, 1)}


def check_encoder_draws(plan, path=ENCODER_FILE):
    """The seeds picked here are the ones the ModernBERT budget run trained on (when its file is present)."""
    if not os.path.exists(path):
        print("no encoder budget file: seeds not cross-checked", flush=True)
        return
    curve = json.load(open(path))["curve"]
    n = 0
    for B, f, t, seed, _ in plan:
        have = curve.get(str(f), {}).get(t, {}).get(str(B))
        if have is None:
            continue
        if list(have) != [str(seed)]:
            raise SystemExit(f"B={B} f{f} {t}: draw seed {seed}, the encoder trained on {list(have)}")
        n += 1
    print(f"{n} of {len(plan)} draws are the encoder's", flush=True)


def merge(paths, out):
    """One file with every fold, as summarize_v2 reads the encoder's; the runs must share their setup."""
    xs = [json.load(open(p)) for p in paths]
    skip = ("curve", "budgets", "device")
    for x in xs[1:]:
        diff = {k for k in set(x) | set(xs[0]) if k not in skip and x.get(k) != xs[0].get(k)}
        if diff:
            raise SystemExit(f"cannot merge runs with different {sorted(diff)}")
    res = {k: v for k, v in xs[0].items() if k not in skip}
    res["budgets"] = sorted({B for x in xs for B in x["budgets"]})
    res["device"] = " + ".join(sorted({x["device"] for x in xs}))
    res["curve"] = {}
    for x in xs:
        for f, ts in x["curve"].items():
            for t, bs in ts.items():
                for B, rows in bs.items():
                    cell = res["curve"].setdefault(f, {}).setdefault(t, {}).setdefault(B, {})
                    if set(cell) & set(rows):
                        raise SystemExit(f"f{f} {t} B={B}: in two files")
                    cell.update(rows)
    res["curve"] = {f: res["curve"][f] for f in sorted(res["curve"])}
    save_json(res, os.path.join(out, f"e4_lora_text_budget_{res['model'].split('/')[-1].lower()}.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--budgets", type=int, nargs="*", default=[48, 192])
    ap.add_argument("--tasks", nargs="*", default=None, help="smoke test: a subset of the nine labels")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--eval-bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--min-steps", type=int, default=MIN_STEPS)
    ap.add_argument("--no-checkpointing", action="store_true")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the first available)")
    ap.add_argument("--fp32", action="store_true", help="full precision (default: fp16 on cuda, fp32 elsewhere)")
    ap.add_argument("--fp16", action="store_true", help="fp16 weights with autocast on mps")
    ap.add_argument("--limit-test", type=int, default=0, help="smoke test: cap test records")
    ap.add_argument("--dry-run", action="store_true", help="only rebuild and check the draws")
    ap.add_argument("--merge", nargs="*", default=None, help="merge result files into one under --out")
    ap.add_argument("--out", default="paper_out")
    a = ap.parse_args()
    if a.merge:
        return merge(a.merge, a.out)
    import torch
    from transformers import AutoTokenizer
    device = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available()
                          else "cpu")
    half = not a.fp32 and (device == "cuda" or a.fp16)
    data, tasks, groups, max_len, _ = load("text")
    ids = list(data.ids)
    plan = budget_plan(data, ids, a.tasks or tasks, groups, a.folds, a.budgets, 1)
    labels = sorted({p[2] for p in plan})
    print(f"labels: {labels}", flush=True)
    check_encoder_draws(plan)
    if a.dry_run:
        return
    tag = a.model.split("/")[-1].lower()
    suffix = ("" if a.folds == [0, 1, 2, 3, 4] else "_f" + "".join(map(str, a.folds))) + \
        ("" if a.budgets == [48, 192] else "_b" + "-".join(map(str, a.budgets)))
    path = os.path.join(a.out, f"e4_lora_text_budget_{tag}{suffix}.json")
    cfg = {k: getattr(a, k) for k in ("bs", "eval_bs", "lr", "head_lr", "r", "alpha", "dropout", "min_steps",
                                      "limit_test")}
    cfg.update(epochs="max(2, ceil(min_steps / steps_per_epoch))", val_checks=CHECKS, warmup=0.06,
               checkpointing=not a.no_checkpointing, fp16=half)
    res = {"model": a.model, "data": "text", "mode": "budget", "method": "lora", "max_len": max_len,
           "min_steps": a.min_steps, "targets": TARGETS, "config": cfg, "draws_per_cell": 1, "recipe": "lora",
           "device": torch.cuda.get_device_name(0) if device == "cuda" else device, "budgets": a.budgets,
           "batch_size": a.bs, "curve": {}}
    if os.path.exists(path):
        old = json.load(open(path))
        if {k: old.get(k) for k in ("model", "config", "budgets", "max_len")} != \
                {k: res[k] for k in ("model", "config", "budgets", "max_len")}:
            raise SystemExit(f"{path} holds a run with another setup; move it away or match its options")
        res["curve"] = old["curve"]
    done = {(B, f, t, s) for f, x in res["curve"].items() for t, c in x.items() for B, r in c.items() for s in r}
    todo = [p for p in plan if (str(p[0]), str(p[1]), p[2], str(p[3])) not in done]
    print(f"{len(plan) - len(todo)} runs already in {path}; {len(todo)} to go", flush=True)
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(a.model)
    enc = Encoder(tok, question("text"), max_len)
    cache = {}

    def seqs(xs):
        for i in xs:
            if i not in cache:
                cache[i] = enc(data.record(i)["input"])
        return [cache[i] for i in xs]

    t0 = time.time()
    model = BudgetModel(a.model, device, a.r, a.alpha, a.dropout, not a.no_checkpointing, half)
    print(f"model on {device} ({'fp16' if half else 'fp32'}) in {time.time() - t0:.0f}s", flush=True)
    tests = {}
    for n, (B, f, t, seed, role) in enumerate(todo):
        t0 = time.time()
        by = {r: [i for i in ids if role.get(i) == r] for r in ("train", "val", "calib")}
        if (f, t) not in tests:
            tests[(f, t)] = [i for i in split_ids(data, ids, groups, f)["test"] if data.labels(t, [i])[0] >= 0]
        by["test"] = tests[(f, t)][: a.limit_test or None]
        Y = {r: matrix(data, by[r], [t]) for r in by}
        inf = train(model, enc, seqs(by["train"]), Y["train"], seqs(by["val"]), Y["val"], bs=a.bs, lr=a.lr,
                    head_lr=a.head_lr, seed=seed, eval_bs=a.eval_bs, min_steps=a.min_steps)
        zc = predict(model, enc, seqs(by["calib"]), a.eval_bs)[:, 0]
        st = seqs(by["test"])
        t1 = time.time()
        zt = predict(model, enc, st, a.eval_bs)[:, 0]
        ips = len(st) / max(time.time() - t1, 1e-9)
        pl = Platt.fit(zc, Y["calib"][:, 0])
        tau = choose_threshold(pl(zc), Y["calib"][:, 0], "f1")
        roles = [(i, x) for x, xs in by.items() for i in xs]
        row = {**scores_report(Y["test"][:, 0], pl(zt), tau), "test_items_per_s": round(ips, 1), **inf,
               "role_digests": split_digests([i for i, _ in roles], [x for _, x in roles]),
               "seconds": round(time.time() - t0, 1)}
        res["curve"].setdefault(str(f), {}).setdefault(t, {}).setdefault(str(B), {})[str(seed)] = row
        save_json(res, path)
        print(f"lora budget {n + 1}/{len(todo)} B={B} f{f} {t} seed={seed}: AUROC {row['auroc']:.3f} "
              f"(best step {inf['best_step']}/{inf['steps']}, train {inf['train_seconds']:.0f}s, "
              f"test {len(st)} at {ips:.1f}/s, {row['seconds']:.0f}s)", flush=True)
        if device == "cuda":
            torch.cuda.empty_cache()
        elif device == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
