"""Text benchmark: ONE backbone, ONE generic prompt, ONE forward pass, many heads.

Five public datasets are merged into one probehead Dataset. Each record carries
labels only for its own source's tasks (others are missing), so every head
trains on its own data but all of them read the same feature vector.

Heads: sms_spam, email_spam, toxic, insult, obscene, identity_attack,
positive (sentiment), news_world / news_sports / news_business / news_scitech.

probehead variants (pooling = decision token / mean-pool / both; layer) are chosen
per head on validation only. Also reported: every variant at full depth, TF-IDF + LR,
and zero-shot generation with a task-specific prompt.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from common import env_info, evaluate_variants, save, scores_report, split_of, tfidf_baseline, throughput

import probehead as ph

ZS = {  # task -> zero-shot question (answered YES/NO)
    "sms_spam": "Is this SMS message spam?",
    "email_spam": "Is this email spam?",
    "toxic": "Is this comment toxic (rude, disrespectful or unreasonable)?",
    "insult": "Is this comment insulting?",
    "obscene": "Is this comment obscene?",
    "identity_attack": "Does this comment attack someone's identity (race, religion, gender, ...)?",
    "positive": "Is the sentiment of this sentence positive?",
    "news_world": "Is this news article about world politics or international affairs?",
    "news_sports": "Is this news article about sports?",
    "news_business": "Is this news article about business or the economy?",
    "news_scitech": "Is this news article about science or technology?",
}
TASKS = list(ZS)


def hf_parquet(repo: str, path: str) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download
    return pd.read_parquet(hf_hub_download(repo, path, repo_type="dataset"))


def build_dataset(n: int = 1500, seed: int = 0) -> ph.Dataset:
    rng = np.random.default_rng(seed)
    recs: list[dict] = []

    def add(source, texts, labels: dict):
        seen = set()
        for i, t in enumerate(texts):
            t = str(t).strip()
            if not t or t in seen:  # exact duplicates would leak across splits
                continue
            seen.add(t)
            rid = f"{source}:{i}"
            recs.append({"id": rid, "input": t, "source": source, "split": split_of(rid),
                         **{k: int(v[i]) for k, v in labels.items()}})

    def take(df, k):
        return df.iloc[rng.permutation(len(df))[:k]].reset_index(drop=True)

    sms = take(hf_parquet("ucirvine/sms_spam", "plain_text/train-00000-of-00001.parquet"), n)
    add("sms", sms["sms"], {"sms_spam": sms["label"]})

    from huggingface_hub import hf_hub_download
    enron = pd.read_json(hf_hub_download("SetFit/enron_spam", "train.jsonl", repo_type="dataset"), lines=True)
    enron = take(enron[enron["text"].str.len() > 20], n)
    add("enron", enron["text"], {"email_spam": enron["label"]})

    cc = hf_parquet("google/civil_comments", "data/train-00000-of-00002.parquet")
    tox, non = cc[cc["toxicity"] >= 0.5], cc[cc["toxicity"] < 0.5]
    cc = take(pd.concat([take(tox, n), take(non, n)]), 2 * n)   # balanced so rarer heads have positives
    add("civil", cc["text"], {"toxic": cc["toxicity"] >= 0.5, "insult": cc["insult"] >= 0.5,
                              "obscene": cc["obscene"] >= 0.5,
                              "identity_attack": cc["identity_attack"] >= 0.5})

    sst = take(hf_parquet("stanfordnlp/sst2", "data/train-00000-of-00001.parquet"), n)
    add("sst2", sst["sentence"], {"positive": sst["label"]})

    ag = take(hf_parquet("fancyzhx/ag_news", "data/test-00000-of-00001.parquet"), n)
    add("ag", ag["text"], {f"news_{c}": ag["label"] == i
                           for i, c in enumerate(["world", "sports", "business", "scitech"])})
    return ph.Dataset.from_records(recs, text_col=None)


def run(model="Qwen/Qwen3-4B-Instruct-2507", n=1500, dtype="fp16", batch_size=16,
        out="results/text_qwen3-4b.json", zero_shot=True, device="cuda", cache=None):
    t0 = time.time()
    data = build_dataset(n)
    counts = {s: sum(1 for r in data.records if r["source"] == s) for s in ("sms", "enron", "civil", "sst2", "ag")}
    print("records", len(data.ids), counts, data.counts())

    prompt = ph.Prompt(question="Read the following text and classify it.", answer_opener='{"label": "')
    bb = ph.Backbone(model, prompt, dtype=dtype, device=device, pooling="last+mean",
                     adapter_options={"max_input_tokens": 256})
    L = bb.num_layers
    res = {"benchmark": "text_multihead", "model": model, "dtype": dtype, "env": env_info(),
           "records": len(data.ids), "per_source": counts, "splits": data.counts(), "layers_total": L,
           "prompt": prompt.question}

    t = time.time()
    feats = bb.extract(data, layers="auto", batch_size=batch_size, cache=cache)   # one pass, all variants
    res["extract_seconds_all_layers"] = round(time.time() - t, 1)

    ev = evaluate_variants(feats, data, TASKS)
    heads, choices = ev["heads"], ev["choices"]
    res["layer_choice"] = choices
    res["shared_cut_layer"] = max(c["layer"] for c in choices.values())
    heads["tfidf_lr"] = {t: tfidf_baseline(data, t) for t in TASKS}

    if zero_shot:
        heads["zero_shot"] = {}
        for task, q in ZS.items():
            ids = [i for i in data.split_ids("test") if data.labels(task, [i])[0] >= 0]
            zbb = ph.Backbone(model, ph.Prompt(question=q + " Answer YES or NO.", answer_opener='{"answer": "'),
                              dtype=dtype, device=device, model_adapter=bb._impl)  # pooling irrelevant here
            zbb._loaded, zbb.full_layers = True, L
            p = zbb.zero_shot(data, "YES", "NO", ids=ids, batch_size=batch_size)
            heads["zero_shot"][task] = scores_report(data.labels(task, ids), p, tau=0.5)
            print(task, "zero-shot AUROC", heads["zero_shot"][task]["auroc"])
    res["heads"] = heads

    ids = data.split_ids("test")[:512]
    cut = res["shared_cut_layer"]
    res["speed"] = {"full_depth": throughput(bb, data, L, ids, batch_size),
                    "cut": throughput(bb, data, cut, ids, batch_size)}
    res["speed_by_layer"] = {str(k): throughput(bb, data, k, ids, batch_size)
                             for k in sorted({v["layer"] for v in choices.values()})}
    print(res["speed"])
    res["wall_seconds"] = round(time.time() - t0, 1)
    save(res, out)
    return res
