"""E4 (GPU): LoRA fine-tuning of the probed model itself, as one multi-label classifier, on the paper's folds.

    python benchmarks/paper/e4_lora.py --data text --folds 0 1 2 3 4

One model for all labels of a dataset, so one forward pass scores every label, as for a probe bank: the frozen
Qwen3-4B-Instruct-2507 gets LoRA adapters (rank 8, alpha 16, dropout 0.05, on the attention and MLP projections of
every layer, the defaults of ``probehead.LoRA``) and a linear layer with one output per label on the final hidden
state at the last prompt token. The input is the probe's: the same chat prompt, the answer opener ``{"label": "``
and the record clipped to the same number of tokens. The loss is the mean binary cross-entropy over the observed
record-label pairs of a batch, as in ``e1_encoder.py --mode single``.

Every fold: train on train, evaluate the mean val AUROC over labels four times an epoch and keep the best checkpoint,
fit Platt calibration and the F1 threshold on calib, report test once; splits from ``common_paper.fold_splits``.

``--seed S`` (default 0): fold ``f`` uses seed ``1000 * S + f`` for the LoRA and head initialisation (torch is seeded
just before the model is built), the batch order and dropout. Seed 0 trains with the original run's seeds (the fold
number); the original run did not seed the initialisation, which therefore came from torch's per-process random
default seed and cannot be reproduced. Results of ``S != 0`` go to ``..._seedS.json``.

``--exclude-source SRC`` (main benchmark only; LORA_PLAN.md item 5): train on the labels of the other four sources
(records of SRC dropped from train and val; folds unchanged), report their test metrics as usual, then save, from
the best checkpoint, the adapted model's features of every SRC record of the fold, in the form the Fixed probe
reads from the frozen model: the output of the last decoder layer, last token and mean over all prompt tokens
concatenated (``probehead.adapters.hf_common.pool``, "last+mean"), float16, one ``.npz`` per fold. Results go to
``..._excl-SRC.json``; ``e4_heldout_probe.py`` fits the probe on those features.
"""
from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from common import scores_report  # noqa: E402
from common_paper import fold_splits, save_json, split_digests  # noqa: E402
from e1_encoder import load, matrix, split_ids  # noqa: E402

from probehead.adapters.hf_common import pool, template_kwargs  # noqa: E402
from probehead.adapters.hf_text import chat_ids  # noqa: E402
from probehead.calibrate import Platt, choose_threshold  # noqa: E402
from probehead.metrics import auroc  # noqa: E402

QUESTIONS = {"text": "Read the following text and classify it."}
OPENER = '{"label": "'
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def question(kind):
    if kind in QUESTIONS:
        return QUESTIONS[kind]
    import e3_data
    return e3_data.BUILDERS[kind]()[3]


class Encoder:
    """Token ids exactly as the probe's text adapter builds them (``probehead.adapters.hf_text``)."""

    def __init__(self, tok, q, max_tokens):
        self.tok, self.q, self.max_tokens = tok, q, max_tokens
        self.kw = template_kwargs(getattr(tok, "chat_template", None), {"enable_thinking": False})
        self.opener = tok.encode(OPENER, add_special_tokens=False)
        self.pad = next(x for x in (tok.pad_token_id, tok.eos_token_id, 0) if x is not None)

    def __call__(self, text):
        ids = self.tok.encode(str(text), add_special_tokens=False)
        if len(ids) > self.max_tokens:
            text = self.tok.decode(ids[: self.max_tokens])
        msgs = [{"role": "user", "content": f"{self.q}\n\nText:\n{text}"}]
        return chat_ids(self.tok.apply_chat_template, msgs, self.kw) + self.opener

    def batch(self, seqs, device):
        import torch
        n = max(map(len, seqs))
        ids = torch.full((len(seqs), n), self.pad, dtype=torch.long)
        att = torch.zeros((len(seqs), n), dtype=torch.long)
        for r, s in enumerate(seqs):          # left padding: the last position is every record's last token
            ids[r, n - len(s):] = torch.tensor(s)
            att[r, n - len(s):] = 1
        return ids.to(device), att.to(device)


class Model:
    def __init__(self, name, n_labels, device, r, alpha, dropout, checkpointing):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModel
        dtype = torch.float16 if device == "cuda" else torch.float32     # fp32 on cpu and mps
        base = AutoModel.from_pretrained(name, dtype=dtype).to(device)
        if checkpointing:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.enable_input_require_grads()
        self.body = get_peft_model(base, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                                                    target_modules=TARGETS, bias="none"))
        for p in self.body.parameters():      # trainable weights in fp32 so the gradient scaler can unscale them
            if p.requires_grad:
                p.data = p.data.float()
        self.head = torch.nn.Linear(base.config.hidden_size, n_labels).to(device)
        self.device = device

    def trainable(self):
        return [p for p in self.body.parameters() if p.requires_grad], list(self.head.parameters())

    def state(self):
        return {n: p.detach().cpu().clone() for n, p in self.body.named_parameters() if p.requires_grad}, \
            {n: p.detach().cpu().clone() for n, p in self.head.named_parameters()}

    def load_state(self, st):
        body = dict(self.body.named_parameters())
        for n, v in st[0].items():
            body[n].data.copy_(v)
        self.head.load_state_dict(st[1])

    def free(self):
        """Release the weights' device memory even if something still references the modules (a fold's model
        is dead once its results are saved)."""
        import torch
        for m in (self.body, self.head):
            for t in [*m.parameters(), *m.buffers()]:
                t.grad = None
                t.data = torch.empty(0, dtype=t.dtype, device="cpu")

    def __call__(self, ids, att):
        import torch
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            h = self.body(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1, :]
        return self.head(h.float())


def predict(model, enc, seqs, bs):
    import torch
    model.body.eval()
    order = np.argsort([len(s) for s in seqs])
    out = np.zeros((len(seqs), model.head.out_features), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            out[b] = model(*enc.batch([seqs[j] for j in b], model.device)).float().cpu().numpy()
    return out


def hidden_features(model, enc, seqs, bs):
    """(n, 2 * hidden) float32: the last decoder layer's output, last token and masked mean over every prompt token
    concatenated, as probehead's extractor reads the frozen model (a forward hook on the layer, then
    ``hf_common.pool(..., "last+mean")`` with the left-padded attention mask). Not the final norm's output."""
    import torch
    layer = model.body.get_base_model().layers[-1]
    got = {}

    def hook(_mod, _inp, out):
        got["h"] = out[0] if isinstance(out, (tuple, list)) else out

    model.body.eval()
    order = np.argsort([len(s) for s in seqs])
    out = None
    handle = layer.register_forward_hook(hook)
    try:
        with torch.inference_mode():
            for i in range(0, len(order), bs):
                b = order[i:i + bs]
                ids, att = enc.batch([seqs[j] for j in b], model.device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=model.device == "cuda"):
                    model.body(input_ids=ids, attention_mask=att, use_cache=False)
                x = pool(got.pop("h"), att, "last+mean").cpu().numpy()
                if out is None:
                    out = np.zeros((len(seqs), x.shape[1]), dtype=np.float32)
                out[b] = x
    finally:
        handle.remove()
    return out


def mean_auroc(Y, Z):
    a = [auroc(Y[Y[:, k] >= 0, k], Z[Y[:, k] >= 0, k]) for k in range(Y.shape[1])
         if len(set(Y[Y[:, k] >= 0, k].tolist())) > 1]
    return float(np.mean(a)) if a else 0.5


def train(model, enc, seqs, Y, val_seqs, Yv, *, epochs, bs, lr, head_lr, seed, evals_per_epoch, max_steps, eval_bs):
    import torch
    from transformers import get_linear_schedule_with_warmup
    torch.manual_seed(seed)
    lora, head = model.trainable()
    opt = torch.optim.AdamW([{"params": lora, "lr": lr}, {"params": head, "lr": head_lr}], weight_decay=0.0)
    per_epoch = math.ceil(len(seqs) / bs)
    total = min(epochs * per_epoch, max_steps or 10**9)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=model.device == "cuda")
    marks = {min(total, round(total * k / (epochs * evals_per_epoch))) for k in range(1, epochs * evals_per_epoch + 1)}
    rng = np.random.default_rng(seed)
    best, log, step, t0 = (-1.0, None, 0), [], 0, time.time()
    while step < total:
        order = rng.permutation(len(seqs))
        for i in range(0, len(order), bs):
            if step >= total:
                break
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
                log.append([step, round(a, 4), round(float(loss), 4), round(time.time() - t0)])
                print(f"  step {step}/{total}: val AUROC {a:.4f}, loss {float(loss):.4f}, {time.time() - t0:.0f}s",
                      flush=True)
                if a > best[0]:
                    best = (a, model.state(), step)
    model.load_state(best[1])
    best_step = best[2]
    opt.zero_grad(set_to_none=True)
    del opt, sch, scaler, best                # the optimizer state is as large as the adapters: drop it now
    return {"best_step": best_step, "steps": total, "steps_per_epoch": per_epoch, "val_auroc_log": log,
            "train_seconds": round(time.time() - t0, 1)}


def device_allocated_mb(device):
    import torch
    if device == "cuda":
        return round(torch.cuda.memory_allocated() / 2**20, 1)
    if device == "mps":
        return round(torch.mps.current_allocated_memory() / 2**20, 1)
    return None


def release(device):
    """Free a finished fold's tensors: PEFT and checkpointing hooks form reference cycles, so ``del`` alone leaves
    the model (and its optimizer) on the device until the garbage collector runs."""
    import torch
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def run_seed(seed, fold):
    """Training seed of a fold: the fold number for seed 0 (the original recipe)."""
    return 1000 * seed + fold


def out_name(data, tag, folds, seed=0, exclude=None):
    """Result file name; seed 0 and no excluded source give the original name."""
    excl = f"_excl-{exclude}" if exclude else ""
    sd = f"_seed{seed}" if seed else ""
    suffix = "" if list(folds) == [0, 1, 2, 3, 4] else "_f" + "".join(map(str, folds))
    return f"e4_lora_{data}_{tag}{excl}{sd}{suffix}.json"


def features_name(data, tag, fold, seed=0, exclude=None):
    sd = f"_seed{seed}" if seed else ""
    return f"e4_lora_feats_{data}_{tag}_excl-{exclude}{sd}_f{fold}.npz"


def save_features(path, ids, roles, X, Y, tasks, meta):
    import json
    arrays = {"ids": np.array(ids, dtype=str), "split": np.array(roles, dtype=str),
              "X": np.asarray(X, np.float16), "meta": np.array(json.dumps(meta))}
    for k, t in enumerate(tasks):
        arrays[f"y/{t}"] = Y[:, k].astype(np.int8)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, **arrays)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="text", choices=["text", "goemotions", "ecthr", "irony"])
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--eval-bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--evals-per-epoch", type=int, default=4)
    ap.add_argument("--no-checkpointing", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="0 = the original recipe; see the module docstring")
    ap.add_argument("--exclude-source", default=None, help="main benchmark: train without this source's labels "
                                                           "and save the adapted features of its records")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"],
                    help="auto = cuda if available, else cpu")
    ap.add_argument("--out", default="paper_out")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: cap records")
    ap.add_argument("--limit-per-source", type=int, default=0,
                    help="smoke test: keep the first N records of each source (main benchmark)")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: cap optimizer steps")
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer
    device = a.device if a.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu"
    data, tasks, groups, max_len, sources = load(a.data)
    all_ids = list(data.ids)
    ids = all_ids[: a.limit or None]
    ex = a.exclude_source
    if (ex or a.limit_per_source) and a.data != "text":
        ap.error("--exclude-source and --limit-per-source apply to the main benchmark (--data text) only")
    src_of = {i: data.record(i)["source"] for i in ids} if a.data == "text" else {}
    if a.limit_per_source:
        kept, n_src = [], {}
        for i in ids:
            n_src[src_of[i]] = n_src.get(src_of[i], 0) + 1
            if n_src[src_of[i]] <= a.limit_per_source:
                kept.append(i)
        ids = kept
    if ex and ex not in sources:
        ap.error(f"--exclude-source must be one of {sorted(sources)}")
    held = [t for t in sources[ex] if t in tasks] if ex else []
    train_tasks = [t for t in tasks if t not in held]
    tok = AutoTokenizer.from_pretrained(a.model)
    enc = Encoder(tok, question(a.data), max_len)
    tag = a.model.split("/")[-1].lower()
    path = os.path.join(a.out, out_name(a.data, tag, a.folds, a.seed, ex))
    cfg = {k: getattr(a, k) for k in ("epochs", "bs", "lr", "head_lr", "r", "alpha", "dropout", "evals_per_epoch",
                                      "limit", "max_steps", "seed")}
    cfg["init_seed"] = "1000 * seed + fold"
    if a.limit_per_source:
        cfg["limit_per_source"] = a.limit_per_source
    res = {"model": a.model, "data": a.data, "method": "LoRA + linear layer, one model for all labels",
           "max_len": max_len, "targets": TARGETS, "config": cfg, "checkpointing": not a.no_checkpointing,
           "device": torch.cuda.get_device_name(0) if device == "cuda" else device, "folds": {}}
    if ex:
        res["exclude_source"] = {"source": ex, "held_out_tasks": held, "trained_tasks": train_tasks,
                                 "features": "last decoder layer, last+mean over the prompt tokens, float16"}
    for f in a.folds:
        t0 = time.time()
        mem0 = device_allocated_mb(device)
        sp = split_ids(data, ids, groups, f)
        use = {s: [i for i in v if src_of.get(i) != ex] for s, v in sp.items()} if ex else sp
        seqs = {s: [enc(data.record(i)["input"]) for i in use[s]] for s in use}
        Ys = {s: matrix(data, use[s], train_tasks) for s in use}
        print(f"fold {f}: {', '.join(f'{s} {len(use[s])}' for s in use)}; "
              f"mean tokens {np.mean([len(x) for x in seqs['train']]):.0f}"
              + (f"; {ex} excluded" if ex else ""), flush=True)
        torch.manual_seed(run_seed(a.seed, f))      # LoRA and head initialisation
        model = Model(a.model, len(train_tasks), device, a.r, a.alpha, a.dropout, not a.no_checkpointing)
        info = train(model, enc, seqs["train"], Ys["train"], seqs["val"], Ys["val"], epochs=a.epochs, bs=a.bs,
                     lr=a.lr, head_lr=a.head_lr, seed=run_seed(a.seed, f), evals_per_epoch=a.evals_per_epoch,
                     max_steps=a.max_steps, eval_bs=a.eval_bs)
        zc = predict(model, enc, seqs["calib"], a.eval_bs)
        t1 = time.time()
        zt = predict(model, enc, seqs["test"], a.eval_bs)
        ips = len(seqs["test"]) / max(time.time() - t1, 1e-9)
        rows = {}
        for k, t in enumerate(train_tasks):
            mc, mt = Ys["calib"][:, k] >= 0, Ys["test"][:, k] >= 0
            pl = Platt.fit(zc[mc, k], Ys["calib"][mc, k])
            tau = choose_threshold(pl(zc[mc, k]), Ys["calib"][mc, k], "f1")
            rows[t] = {**scores_report(Ys["test"][mt, k], pl(zt[mt, k]), tau), "test_items_per_s": round(ips, 1)}
        info.update(train_n=len(use["train"]), seconds=round(time.time() - t0, 1), allocated_mb_at_start=mem0)
        digests = split_digests(ids, fold_splits(ids, [groups[i] for i in ids], f))
        res["folds"][str(f)] = {"heads": rows, "training": info, "split_digests": digests}
        if ex:
            t2 = time.time()
            hid = [(i, s) for s in sp for i in sp[s] if src_of[i] == ex]
            X = hidden_features(model, enc, [enc(data.record(i)["input"]) for i, _ in hid], a.eval_bs)
            fpath = os.path.join(a.out, features_name(a.data, tag, f, a.seed, ex))
            meta = {"model": a.model, "data": a.data, "fold": f, "seed": a.seed, "exclude_source": ex,
                    "tasks": held, "trained_tasks": train_tasks, "layer": int(model.body.get_base_model().config
                                                                                .num_hidden_layers),
                    "pooling": "last+mean", "best_step": info["best_step"], "split_digests": digests,
                    "limit": a.limit, "limit_per_source": a.limit_per_source, "max_steps": a.max_steps}
            save_features(fpath, [i for i, _ in hid], [s for _, s in hid], X,
                          matrix(data, [i for i, _ in hid], held), held, meta)
            res["folds"][str(f)]["features"] = {
                "file": os.path.basename(fpath), "n": len(hid), "dim": int(X.shape[1]),
                "split_counts": {s: sum(r == s for _, r in hid) for s in sp}, "seconds": round(time.time() - t2, 1)}
        save_json(res, path)
        print(f"fold {f}: mean test AUROC {np.mean([r['auroc'] for r in rows.values()]):.4f} "
              f"({info['seconds']:.0f}s)", flush=True)
        model.free()
        del model, zc, zt
        release(device)
        print(f"fold {f}: device memory allocated {mem0} MB at the start, {device_allocated_mb(device)} MB after "
              f"release", flush=True)


if __name__ == "__main__":
    main()
