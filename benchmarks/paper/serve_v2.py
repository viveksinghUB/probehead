"""Direct timings (GPU) of *trained* multi-head systems, from raw records to calibrated probabilities and decisions.

    python benchmarks/paper/serve_v2.py fit   --data goemotions --bundle B.npz --work W     # probe banks; CPU only
    python benchmarks/paper/serve_v2.py train --data goemotions --system encoder --work W   # also: --system lora
    python benchmarks/paper/serve_v2.py time  --data goemotions --bundle B.npz --work W --out OUT
    python benchmarks/paper/serve_v2.py zeroshot --data goemotions --bundle B.npz --work W --out OUT   # after fit

``speed.py`` times backbone passes per layer, a single-output ModernBERT and untrained adapters. Here every system has
been trained on fold 0 with the paper's recipe, scores all labels of a record in one pass, and is timed end to end:
tokenisation, forward pass, copy to the CPU, linear heads, Platt calibration, thresholds.

Systems, all on the same test records of fold 0:
  shared_<k>  probe bank whose heads all read layer k (last+mean); the backbone stops there. The largest k is the
              Fixed probe.
  chosen      probe bank whose heads each read the layer and pooling chosen on val (the Chosen probe; the choices of
              fold 0 stored in results/paper/folds_<data>_*.json).
  encoder     ModernBERT-base with one output per label (e1_encoder.py; masked loss on the main benchmark), fp16.
  lora        Qwen3-4B with trained LoRA adapters merged into the weights and one output per label (e4_lora.py), fp16.

Throughput: ``--reps`` passes over ``--n`` records at the probe's batch size, the systems in a different order in every
pass (lora runs after the others, because two 4B models do not fit on one T4). Latency: one record per call,
``--n-latency`` records, median and 95th percentile. ``quality`` is measured on the scores the timed passes returned,
so a system that was timed is also shown to work; probes are also compared with their scores on the cached features.

``zeroshot`` (added after an outside review) times zero-shot prompting for all labels of GoEmotions against the Fixed
probe on the same records, in the same way, up to the YES/NO log-odds:
  separate     the paper's template (question, then text): one full prompt per label.
  shared_text  the text first, then the question: the text is run once, its key-value cache is reused for every label.
               This is another prompt, so its quality is reported too, with the largest difference from the same prompts
               run without a cache. It is an implementation of ours, not a tuned serving system.
Questions: "Does this comment express <label>?", as in the paper, here for all 18 labels.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import e1_encoder as e1  # noqa: E402
import e4_lora as e4  # noqa: E402
from common import T4_DOLLARS_PER_HOUR, env_info  # noqa: E402
from common_paper import Bundle, fold_splits, save_json, split_digests  # noqa: E402

import probehead as ph  # noqa: E402
from probehead.calibrate import Platt, choose_threshold  # noqa: E402
from probehead.metrics import auroc  # noqa: E402

FOLD = 0
OPENER = '{"label": "'
ENCODER = "answerdotai/ModernBERT-base"


def sync(device):
    import torch
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def empty_cache(device):
    import torch
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def weights_path(work, data, system):
    return os.path.join(work, f"serve_{data}_{system}.pt")


def fit_maps(Z, Y):
    """Platt map and F1 threshold per label, on calib."""
    out = []
    for k in range(Y.shape[1]):
        m = Y[:, k] >= 0
        pl = Platt.fit(Z[m, k], Y[m, k])
        out.append((pl, float(choose_threshold(pl(Z[m, k]), Y[m, k], "f1"))))
    return out


def apply_maps(Z, maps):
    P = np.stack([pl(Z[:, k]) for k, (pl, _) in enumerate(maps)], 1)
    return P, P >= np.array([t for _, t in maps])


# ------------------------------------------------------------------ training
def cmd_train(a):
    import torch
    data, tasks, groups, max_len, _ = e1.load(a.data)
    ids = list(data.ids)
    sp = e1.split_ids(data, ids, groups, FOLD)
    if a.limit:
        sp = {s: v[:a.limit] for s, v in sp.items()}
    X = {s: [str(data.record(i)["input"]) for i in sp[s]] for s in ("train", "val", "calib")}
    Y = {s: e1.matrix(data, sp[s], tasks) for s in ("train", "val", "calib")}
    t0 = time.time()
    if a.system == "encoder":
        model, tok, info = e1.train(ENCODER, X["train"], Y["train"], X["val"], Y["val"], a.device, max_len=max_len,
                                    bs=4 if a.data == "ecthr" else 16, seed=FOLD, epochs=1 if a.limit else 4)
        Zc = e1.predict(model, tok, X["calib"], a.device, max_len)
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    else:
        from transformers import AutoTokenizer
        enc = e4.Encoder(AutoTokenizer.from_pretrained(a.model), e4.question(a.data), max_len)
        S = {s: [enc(x) for x in X[s]] for s in X}
        torch.manual_seed(e4.run_seed(0, FOLD))
        model = e4.Model(a.model, len(tasks), a.device, 8, 16, 0.05, True)
        info = e4.train(model, enc, S["train"], Y["train"], S["val"], Y["val"], epochs=2, bs=8, lr=1e-4, head_lr=1e-3,
                        seed=e4.run_seed(0, FOLD), evals_per_epoch=4, max_steps=4 if a.limit else 0, eval_bs=16)
        Zc = e4.predict(model, enc, S["calib"], 16)
        state = model.state()
    os.makedirs(a.work, exist_ok=True)
    maps = [(p.a, p.c, t) for p, t in fit_maps(Zc, Y["calib"])]
    torch.save({"state": state, "maps": maps, "tasks": tasks, "training": {**info, "seconds": round(time.time() - t0, 1)},
                "split_digests": split_digests(ids, fold_splits(ids, [groups[i] for i in ids], FOLD))},
               weights_path(a.work, a.data, a.system))
    print(f"trained {a.data} {a.system}: {info} ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------ probe banks (CPU)
def open_bundle(a):
    """(bundle, dataset with fold 0's splits, backbone, token limit); nothing is loaded on the GPU yet."""
    b = Bundle(a.bundle)
    data = b.dataset(splits=b.fold(FOLD))
    if a.data == "text":
        q, max_len = "Read the following text and classify it.", 256
    else:
        import e3_data
        q, max_len = e3_data.BUILDERS[a.data]()[3:5]
    bb = ph.Backbone(a.model, ph.Prompt(question=q, answer_opener=OPENER), dtype=a.dtype, device=a.device,
                     pooling="last+mean", adapter_options={"max_input_tokens": max_len})
    return b, data, bb, max_len


def cmd_fit(a):
    b, data, bb, _ = open_bundle(a)
    old = b.features()
    # The cached features may carry the key of an older library version; ``time`` compares live and cached scores.
    feats = ph.Features(old.ids, old.layers, bb.key, old.num_layers, old.pooling)
    layers = sorted(feats.available_layers)
    where = {f"shared_{k}": dict.fromkeys(b.tasks, (k, "last+mean")) for k in layers}
    tag = a.model.split("/")[-1].lower()
    stored = os.path.join(HERE, "..", "results", "paper", f"folds_{a.data}_{tag}.json")
    if os.path.exists(stored):
        ch = json.load(open(stored))["folds"][str(FOLD)]["choices"]
        where["chosen"] = {t: (int(ch[t]["layer"]), ch[t]["pooling"]) for t in b.tasks}
    test = [i for i, s in zip(b.ids, b.fold(FOLD)) if s == "test"]
    for s in a.systems or where:
        t0 = time.time()
        bank = ph.HeadBank(feats, data)
        for t, (k, pooling) in where[s].items():
            bank.add(t, layer=k, pooling=pooling)
        bank.fit()
        bank.export(os.path.join(a.work, f"bank_{a.data}_{s}"))
        out = bank.predict(feats.subset(test, bank.layers))
        np.savez(os.path.join(a.work, f"cached_{a.data}_{s}.npz"), ids=np.array(test),
                 p=np.stack([out[t]["p"] for t in b.tasks], 1))
        print(f"fitted {a.data} {s}: layers {bank.layers} ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------ systems: ids -> (P, decisions)
class ProbeSystem:
    def __init__(self, bb, data, bank, tasks):
        self.bb, self.data, self.bank, self.tasks = bb, data, bank, tasks

    def __call__(self, ids, bs):
        f = self.bb.extract(self.data, layers=self.bank.layers, ids=ids, batch_size=bs, progress=False)
        out = self.bank.predict(f)
        return np.stack([out[t]["p"] for t in self.tasks], 1), np.stack([out[t]["decision"] for t in self.tasks], 1)


class EncoderSystem:
    def __init__(self, ck, data, max_len, device):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(ENCODER)
        m = AutoModelForSequenceClassification.from_pretrained(ENCODER, num_labels=len(ck["tasks"]))
        m.load_state_dict(ck["state"])
        self.model = (m.half() if device == "cuda" else m).to(device).eval()
        self.maps = [(Platt(a, c), t) for a, c, t in ck["maps"]]
        self.data, self.max_len, self.device = data, max_len, device

    def __call__(self, ids, bs):
        import torch
        Z = []
        with torch.inference_mode():
            for b in range(0, len(ids), bs):
                x = [str(self.data.record(i)["input"]) for i in ids[b:b + bs]]
                enc = self.tok(x, truncation=True, max_length=self.max_len, padding=True, return_tensors="pt")
                Z.append(self.model(**enc.to(self.device)).logits.float().cpu().numpy())
        return apply_maps(np.concatenate(Z), self.maps)


class LoRASystem:
    def __init__(self, ck, model, data, kind, max_len, device):
        from transformers import AutoTokenizer
        self.enc = e4.Encoder(AutoTokenizer.from_pretrained(model), e4.question(kind), max_len)
        m = e4.Model(model, len(ck["tasks"]), device, 8, 16, 0.05, False)
        m.load_state(ck["state"])
        body = m.body.half() if device == "cuda" else m.body
        self.body, self.head = body.merge_and_unload().eval(), m.head.eval()
        self.maps = [(Platt(a, c), t) for a, c, t in ck["maps"]]
        self.data, self.device = data, device

    def __call__(self, ids, bs):
        import torch
        Z = []
        with torch.inference_mode():
            for b in range(0, len(ids), bs):
                t, att = self.enc.batch([self.enc(self.data.record(i)["input"]) for i in ids[b:b + bs]], self.device)
                h = self.body(input_ids=t, attention_mask=att, use_cache=False).last_hidden_state[:, -1, :]
                Z.append(self.head(h.float()).cpu().numpy())
        return apply_maps(np.concatenate(Z), self.maps)


def common_prefix(seqs):
    """Number of leading tokens that all sequences share, leaving each at least one token of its own."""
    n = min(map(len, seqs)) - 1
    return next((j for j in range(n) if len({s[j] for s in seqs}) > 1), n)


def plain_scores(body, seqs, d, pad_id):
    """Last-token log-odds of whole prompts (left-padded batch); ``d`` = w_yes - w_no of the output head."""
    from probehead.adapters.hf_text import left_pad
    enc = {k: v.to(d.device) for k, v in left_pad(seqs, pad_id).items()}
    return body(**enc, use_cache=False).last_hidden_state[:, -1, :].float() @ d


def shared_prefix_scores(body, prefixes, suffixes, d, pad_id, max_rows=96):
    """Log-odds [records, labels]: each prefix is run once, and its key-value cache is reused for every suffix."""
    import copy

    import torch

    from probehead.adapters.hf_text import left_pad
    enc = {k: v.to(d.device) for k, v in left_pad(prefixes, pad_id).items()}
    mask = enc["attention_mask"]
    past = body(**enc, position_ids=(mask.cumsum(-1) - 1).clamp(min=0), use_cache=True).past_key_values
    n, m, out = len(prefixes), len(suffixes[0]), []
    step = max(1, max_rows // n)
    for a in range(0, m, step):
        part = [s for row in suffixes for s in row[a:a + step]]
        reps, width = len(part) // n, max(map(len, part))
        ids = torch.tensor([s + [pad_id] * (width - len(s)) for s in part], device=d.device)
        length = torch.tensor([len(s) for s in part], device=d.device)
        own = (torch.arange(width, device=d.device)[None] < length[:, None]).long()
        pm = mask.repeat_interleave(reps, 0)
        cache = copy.deepcopy(past)
        cache.batch_repeat_interleave(reps)
        pos = pm.sum(-1, keepdim=True) + torch.arange(width, device=d.device)[None]
        h = body(input_ids=ids, attention_mask=torch.cat([pm, own], 1), position_ids=pos, past_key_values=cache,
                 use_cache=True).last_hidden_state
        out.append((h[torch.arange(len(part), device=d.device), length - 1].float() @ d).view(n, reps))
    return torch.cat(out, 1)


class ZeroShotSystem:
    """Zero-shot prompting for every label; returns log-odds in place of probabilities."""

    def __init__(self, impl, data, questions, mode):
        from probehead.adapters.hf_common import forward_module
        self.impl, self.data, self.mode = impl, data, mode
        self.questions = [q + " Answer YES or NO." for q in questions]
        self.body, w = forward_module(impl.model), impl.model.get_output_embeddings().weight
        self.d = (w[impl.token_id("YES")] - w[impl.token_id("NO")]).detach().float()

    def prompts(self, i):
        text, opener = self.data.record(i)["input"], '{"answer": "'
        if self.mode == "separate":
            return [self.impl.encode(ph.Prompt(question=q, answer_opener=opener), text) for q in self.questions]
        text = self.impl._clip(text)
        return [self.impl.encode(ph.Prompt(question=f"Text:\n{text}\n\n{q}", answer_opener=opener, include_text=False), None)
                for q in self.questions]

    def __call__(self, ids, bs, cached=True):
        import torch
        Z = []
        with torch.inference_mode():
            for b in range(0, len(ids), bs):
                P = [self.prompts(i) for i in ids[b:b + bs]]
                if self.mode == "separate" or not cached:
                    flat = [s for row in P for s in row]
                    z = torch.cat([plain_scores(self.body, flat[a:a + bs], self.d, self.impl.pad_id)
                                   for a in range(0, len(flat), bs)]).view(len(P), -1)
                else:
                    cut = [common_prefix(row) for row in P]
                    z = shared_prefix_scores(self.body, [row[0][:c] for row, c in zip(P, cut)],
                                             [[s[c:] for s in row] for row, c in zip(P, cut)], self.d, self.impl.pad_id)
                Z.append(z.cpu().numpy())
        Z = np.concatenate(Z)
        return Z, Z > 0


# ------------------------------------------------------------------ timing
def mean_auroc(Y, P):
    v = [auroc(Y[Y[:, k] >= 0, k], P[Y[:, k] >= 0, k]) for k in range(Y.shape[1])
         if len(set(Y[Y[:, k] >= 0, k].tolist())) == 2]
    return (round(float(np.mean(v)), 4), len(v)) if v else (None, 0)


def measure(systems, ids, lat_ids, Y, bs, reps, device, rng):
    """{system: throughput, latency, quality}; also the probabilities each system returned."""
    ms, lat, probs = {s: [] for s in systems}, {s: [] for s in systems}, {}
    for f in systems.values():
        f(ids[:bs], bs)                                        # warm-up
    for r in range(reps):
        for s in rng.permutation(list(systems)):
            sync(device)
            t = time.perf_counter()
            P, _ = systems[s](ids, bs)
            sync(device)
            ms[s].append(1000 * (time.perf_counter() - t) / len(ids))
            probs[s] = P
        print(f"  rep {r}: " + "  ".join(f"{s} {v[-1]:.1f}" for s, v in ms.items()), flush=True)
    for s, f in systems.items():
        for i in lat_ids[:3]:
            f([i], 1)
        for i in lat_ids:
            sync(device)
            t = time.perf_counter()
            f([i], 1)
            sync(device)
            lat[s].append(1000 * (time.perf_counter() - t))
    out = {}
    for s in systems:
        m = float(np.median(ms[s]))
        q, n_lab = mean_auroc(Y, probs[s])
        out[s] = {"ms_per_item": round(m, 3), "ms_per_item_reps": [round(x, 3) for x in ms[s]],
                  "usd_per_1M_items_T4": round(m * 1e6 / 1000 / 3600 * T4_DOLLARS_PER_HOUR, 2),
                  "latency_ms": {"p50": round(float(np.percentile(lat[s], 50)), 2),
                                 "p95": round(float(np.percentile(lat[s], 95)), 2), "n": len(lat[s])},
                  "quality": {"auroc_on_timed_records": q, "labels_with_both_classes": n_lab}}
    return out, probs


def cmd_time(a):
    import torch
    b, data, bb, max_len = open_bundle(a)
    tasks, digests = b.tasks, split_digests(b.ids, b.fold(FOLD))
    names = [f"shared_{k}" for k in sorted(b.layers)] + ["chosen"]
    banks = {s: ph.Bundle.load(p) for s in names if os.path.exists(p := os.path.join(a.work, f"bank_{a.data}_{s}"))}
    full = f"shared_{max(b.layers)}"
    if full not in banks:
        raise SystemExit(f"no fitted probe banks in {a.work}: run fit first")
    rng = np.random.default_rng(0)
    test = [i for i, s in zip(b.ids, b.fold(FOLD)) if s == "test"]
    ids = [test[j] for j in rng.permutation(len(test))[:a.n]]
    lat_ids = [test[j] for j in rng.permutation(len(test))[:a.n_latency]]
    Y = np.stack([data.labels(t, ids) for t in tasks], 1)
    systems, training = {s: ProbeSystem(bb, data, bank, tasks) for s, bank in banks.items()}, {}

    def checkpoint(name):
        p = weights_path(a.work, a.data, name)
        if not os.path.exists(p):
            return None
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if ck["tasks"] != tasks or ck["split_digests"] != digests:
            raise SystemExit(f"{name}: the trained model's labels or splits differ from the bundle's")
        training[name] = ck["training"]
        return ck
    ck = checkpoint("encoder")
    if ck:
        systems["encoder"] = EncoderSystem(ck, data, max_len, a.device)
    res, probs = measure(systems, ids, lat_ids, Y, a.batch_size, a.reps, a.device, rng)
    for s, bank in banks.items():
        z = np.load(os.path.join(a.work, f"cached_{a.data}_{s}.npz"))
        row = {i: n for n, i in enumerate(z["ids"].tolist())}
        C = z["p"][[row[i] for i in ids]]
        d = np.abs(C - probs[s])
        res[s]["layers"] = bank.layers
        res[s]["against_cached_features"] = {"auroc_on_timed_records": mean_auroc(Y, C)[0],
                                             "mean_abs_dp": round(float(d.mean()), 5), "max_abs_dp": round(float(d.max()), 4)}
    meta = {"data": a.data, "model": a.model, "fold": FOLD, "labels": len(tasks), "records": len(ids),
            "batch_size": a.batch_size, "max_input_tokens": max_len, "reps": a.reps,
            "bundle_key": b.meta["backbone_key"], "backbone_key": bb.key, "split_digests": digests,
            "timed": "raw records to calibrated probabilities and decisions for every label", **env_info()}

    def save():
        for s in res:
            res[s]["time_over_full_depth"] = round(res[s]["ms_per_item"] / res[full]["ms_per_item"], 3)
        save_json({**meta, "training": training, "systems": res}, os.path.join(a.out, f"serve_{a.data}.json"))
    save()                                                     # kept if the LoRA stage fails
    del systems, probs
    bb._impl = None
    del bb
    empty_cache(a.device)
    ck = checkpoint("lora")
    if ck:
        r, _ = measure({"lora": LoRASystem(ck, a.model, data, a.data, max_len, a.device)}, ids, lat_ids, Y,
                       a.batch_size, a.reps, a.device, rng)
        res.update(r)
        save()
    for s, r in res.items():
        print(f"{a.data} {s:10s} {r['ms_per_item']:8.2f} ms/item  x{r['time_over_full_depth']:.3f}  p50 "
              f"{r['latency_ms']['p50']:.1f} p95 {r['latency_ms']['p95']:.1f}  AUROC {r['quality']['auroc_on_timed_records']}"
              f"  {r.get('against_cached_features', '')}", flush=True)


def cmd_zeroshot(a):
    if a.data != "goemotions":
        raise SystemExit("zeroshot is written for goemotions")
    b, data, bb, max_len = open_bundle(a)
    tasks, full = b.tasks, f"shared_{max(b.layers)}"
    rng = np.random.default_rng(0)                             # the records of ``time``
    test = [i for i, s in zip(b.ids, b.fold(FOLD)) if s == "test"]
    ids = [test[j] for j in rng.permutation(len(test))[:a.n]]
    lat_ids = [test[j] for j in rng.permutation(len(test))[:a.n_latency]]
    Y = np.stack([data.labels(t, ids) for t in tasks], 1)
    bank = ph.Bundle.load(os.path.join(a.work, f"bank_{a.data}_{full}"))
    impl = bb._ensure_loaded()
    qs = ["Is this comment emotionally neutral?" if t == "neutral" else f"Does this comment express {t}?" for t in tasks]
    systems = {full: ProbeSystem(bb, data, bank, tasks),
               **{m: ZeroShotSystem(impl, data, qs, m) for m in ("separate", "shared_text")}}
    res, probs = measure(systems, ids, lat_ids, Y, a.batch_size, a.reps, a.device, rng)
    for s in res:
        res[s]["time_over_full_depth"] = round(res[s]["ms_per_item"] / res[full]["ms_per_item"], 3)
    plain = systems["shared_text"](ids[:64], a.batch_size, cached=False)[0]
    diff = np.abs(plain - probs["shared_text"][:64])
    res["shared_text"]["against_no_cache"] = {"records": len(plain), "mean_abs_dz": round(float(diff.mean()), 4),
                                              "max_abs_dz": round(float(diff.max()), 4)}
    save_json({"data": a.data, "model": a.model, "fold": FOLD, "labels": len(tasks), "records": len(ids),
               "batch_size": a.batch_size, "max_input_tokens": max_len, "reps": a.reps, "backbone_key": bb.key,
               "questions": dict(zip(tasks, qs)), "split_digests": split_digests(b.ids, b.fold(FOLD)),
               "timed": "raw records to YES/NO log-odds (zero-shot) or calibrated probabilities (probe) for every label",
               **env_info(), "systems": res}, os.path.join(a.out, f"serve_zeroshot_{a.data}.json"))
    for s, r in res.items():
        print(f"{a.data} {s:12s} {r['ms_per_item']:8.2f} ms/item  x{r['time_over_full_depth']:.3f}  p50 "
              f"{r['latency_ms']['p50']:.1f}  AUROC {r['quality']['auroc_on_timed_records']} {r.get('against_no_cache', '')}",
              flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "train", "time", "zeroshot"])
    ap.add_argument("--data", required=True, choices=["text", "goemotions", "ecthr"])
    ap.add_argument("--system", choices=["encoder", "lora"])
    ap.add_argument("--systems", nargs="*", help="fit: only these probe banks, e.g. shared_18 chosen")
    ap.add_argument("--dtype", default="fp16", help="probe backbone")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--bundle")
    ap.add_argument("--work", default="serve_work")
    ap.add_argument("--out", default="paper_out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--n-latency", type=int, default=200)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: cap training records and steps")
    a = ap.parse_args()
    {"fit": cmd_fit, "train": cmd_train, "time": cmd_time, "zeroshot": cmd_zeroshot}[a.cmd](a)
