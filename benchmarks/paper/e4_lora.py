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
"""
from __future__ import annotations

import argparse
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

from probehead.adapters.hf_common import template_kwargs  # noqa: E402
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
        dtype = torch.float16 if device == "cuda" else torch.float32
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
    return {"best_step": best[2], "steps": total, "steps_per_epoch": per_epoch, "val_auroc_log": log,
            "train_seconds": round(time.time() - t0, 1)}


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
    ap.add_argument("--out", default="paper_out")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: cap records")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: cap optimizer steps")
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data, tasks, groups, max_len, _ = load(a.data)
    all_ids = list(data.ids)
    ids = all_ids[: a.limit or None]
    tok = AutoTokenizer.from_pretrained(a.model)
    enc = Encoder(tok, question(a.data), max_len)
    tag = a.model.split("/")[-1].lower()
    suffix = "" if a.folds == [0, 1, 2, 3, 4] else "_f" + "".join(map(str, a.folds))
    path = os.path.join(a.out, f"e4_lora_{a.data}_{tag}{suffix}.json")
    cfg = {k: getattr(a, k) for k in ("epochs", "bs", "lr", "head_lr", "r", "alpha", "dropout", "evals_per_epoch",
                                      "limit", "max_steps")}
    res = {"model": a.model, "data": a.data, "method": "LoRA + linear layer, one model for all labels",
           "max_len": max_len, "targets": TARGETS, "config": cfg, "checkpointing": not a.no_checkpointing,
           "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "folds": {}}
    for f in a.folds:
        t0 = time.time()
        sp = split_ids(data, ids, groups, f)
        seqs = {s: [enc(data.record(i)["input"]) for i in sp[s]] for s in sp}
        Ys = {s: matrix(data, sp[s], tasks) for s in sp}
        print(f"fold {f}: {', '.join(f'{s} {len(sp[s])}' for s in sp)}; "
              f"mean tokens {np.mean([len(x) for x in seqs['train']]):.0f}", flush=True)
        model = Model(a.model, len(tasks), device, a.r, a.alpha, a.dropout, not a.no_checkpointing)
        info = train(model, enc, seqs["train"], Ys["train"], seqs["val"], Ys["val"], epochs=a.epochs, bs=a.bs,
                     lr=a.lr, head_lr=a.head_lr, seed=f, evals_per_epoch=a.evals_per_epoch, max_steps=a.max_steps,
                     eval_bs=a.eval_bs)
        zc = predict(model, enc, seqs["calib"], a.eval_bs)
        t1 = time.time()
        zt = predict(model, enc, seqs["test"], a.eval_bs)
        ips = len(seqs["test"]) / max(time.time() - t1, 1e-9)
        rows = {}
        for k, t in enumerate(tasks):
            mc, mt = Ys["calib"][:, k] >= 0, Ys["test"][:, k] >= 0
            pl = Platt.fit(zc[mc, k], Ys["calib"][mc, k])
            tau = choose_threshold(pl(zc[mc, k]), Ys["calib"][mc, k], "f1")
            rows[t] = {**scores_report(Ys["test"][mt, k], pl(zt[mt, k]), tau), "test_items_per_s": round(ips, 1)}
        info.update(train_n=len(sp["train"]), seconds=round(time.time() - t0, 1))
        res["folds"][str(f)] = {"heads": rows, "training": info,
                                "split_digests": split_digests(ids, fold_splits(ids, [groups[i] for i in ids], f))}
        save_json(res, path)
        print(f"fold {f}: mean test AUROC {np.mean([r['auroc'] for r in rows.values()]):.4f} "
              f"({info['seconds']:.0f}s)", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
