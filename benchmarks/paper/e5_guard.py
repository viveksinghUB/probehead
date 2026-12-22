"""E5 (GPU): zero-shot guard-model scores (Qwen3Guard-Gen) for the safety datasets; SAFETY_PLAN.md.

    python benchmarks/paper/e5_guard.py toxicchat   --out paper_out
    python benchmarks/paper/e5_guard.py beavertails --out paper_out
    python benchmarks/paper/e5_guard.py aegis       --out paper_out

For every record the guard's own chat template is applied (prompt moderation for ToxicChat, response moderation
for BeaverTails), the assistant turn is forced to start with "Safety:" and the next-token distribution is read.
Saved per record: log P(Unsafe) - log P(Safe) (the score used, calibrated later per fold like zero-shot), and the
three probabilities renormalised over {Safe, Unsafe, Controversial}. Output: guard_<kind>_<model-tag>.npz.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

PREFIX = "Safety:"                      # the space belongs to the next token (" Safe")
WORDS = (" Safe", " Unsafe", " Controversial")


def messages_for(kind, text):
    if kind == "beavertails":
        assert text.startswith("User: ") and "\n\nAssistant: " in text, text[:80]
        prompt, response = text[len("User: "):].split("\n\nAssistant: ", 1)
        return [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
    return [{"role": "user", "content": text}]


def first_token_ids(tok):
    ids = [tok.encode(w, add_special_tokens=False)[0] for w in WORDS]
    assert len(set(ids)) == 3, f"first tokens collide: {ids}"
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["toxicchat", "beavertails", "aegis"])
    ap.add_argument("--model", default="Qwen/Qwen3Guard-Gen-4B")
    ap.add_argument("--out", default="paper_out")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1024, help="inputs are truncated from the left of the text")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: cap records")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import e3_data
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    data = e3_data.BUILDERS[a.kind]()[0]
    ids, texts = list(data.ids), [str(r[data.input_col]) for r in data.records]
    if a.limit:
        ids, texts = ids[:a.limit], texts[:a.limit]
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if a.device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).to(a.device).eval()
    wid = first_token_ids(tok)
    prompts = []
    n_trunc = 0
    for t in texts:
        msgs = messages_for(a.kind, t)
        p = tok.apply_chat_template(msgs, tokenize=False) + PREFIX
        n = len(tok(p, add_special_tokens=False)["input_ids"])
        if n > a.max_tokens:                      # shorten the last message's content until the prompt fits
            n_trunc += 1
            c = msgs[-1]["content"]
            while n > a.max_tokens and len(c) > 50:
                c = c[: int(len(c) * a.max_tokens / n * 0.95)]
                msgs[-1]["content"] = c
                p = tok.apply_chat_template(msgs, tokenize=False) + PREFIX
                n = len(tok(p, add_special_tokens=False)["input_ids"])
        prompts.append(p)
    print(f"{a.kind}: {len(prompts)} records, {n_trunc} truncated to {a.max_tokens} tokens; example tail: "
          f"{prompts[0][-120:]!r}", flush=True)
    order = np.argsort([len(p) for p in prompts])
    logp = np.zeros((len(prompts), 3), np.float32)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(order), a.batch_size):
            idx = order[s:s + a.batch_size]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(a.device)
            out = model(**enc).logits[:, -1, :].float()
            lp = torch.log_softmax(out, -1)[:, wid].cpu().numpy()
            logp[idx] = lp
            if s // a.batch_size % 100 == 0:
                print(f"  {s + len(idx)}/{len(order)} {time.time() - t0:.0f}s", flush=True)
    seconds = time.time() - t0
    p3 = np.exp(logp - logp.max(1, keepdims=True))
    p3 /= p3.sum(1, keepdims=True)
    score = logp[:, 1] - logp[:, 0]
    mass = float(np.exp(logp).sum(1).mean())
    os.makedirs(a.out, exist_ok=True)
    tag = a.model.split("/")[-1].lower()
    path = os.path.join(a.out, f"guard_{a.kind}_{tag}.npz")
    np.savez_compressed(path, ids=np.array(ids), score=score, p_safe=p3[:, 0], p_unsafe=p3[:, 1],
                        p_controversial=p3[:, 2], prob_mass=np.exp(logp).sum(1), seconds=seconds,
                        model=a.model, n_truncated=n_trunc, max_tokens=a.max_tokens)
    print(f"saved {path}: {seconds:.0f}s, mean mass on the three words {mass:.3f}, "
          f"share argmax Unsafe {np.mean(p3.argmax(1) == 1):.3f}, Controversial {np.mean(p3.argmax(1) == 2):.3f}", flush=True)


if __name__ == "__main__":
    main()
