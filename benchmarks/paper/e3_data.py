"""E3 datasets: GoEmotions, ECtHR (task A) and TweetEval irony, as probehead Datasets.

Every builder returns (data, tasks, zero_shot_questions, probe_question, max_input_tokens).
Records carry ``group`` (threads for GoEmotions, near-duplicate clusters elsewhere) so the
folds in common_paper keep related texts in one split. Splits are assigned later
(``fold_splits``); the ``split`` field here is a placeholder hash split.
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import split_of  # noqa: E402

import probehead as ph  # noqa: E402

MIN_PREVALENCE = 0.02
ECTHR_ARTICLES = ["2", "3", "5", "6", "8", "9", "10", "11", "14", "P1-1"]   # LexGLUE ECtHR label order


def _pq(repo, path):
    from huggingface_hub import hf_hub_download
    return pd.read_parquet(hf_hub_download(repo, path, repo_type="dataset"))


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def near_dup_groups(texts, ids, threshold=0.8, shingle=5, max_words=2000):
    """Union exact (normalised) duplicates and MinHash near-duplicates (Jaccard >= threshold)."""
    from datasketch import MinHash, MinHashLSH
    parent = list(range(len(texts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    for i, t in enumerate(texts):
        n = _norm(t)
        if n in seen:
            parent[find(i)] = find(seen[n])
            continue
        seen[n] = i
        w = n.split()[:max_words]
        m = MinHash(num_perm=128, seed=1)
        for k in range(max(1, len(w) - shingle + 1)):
            m.update(" ".join(w[k:k + shingle]).encode())
        # query returns a set, whose order depends on PYTHONHASHSEED; descending gives the published ECtHR folds
        for j in sorted(lsh.query(m), key=int, reverse=True):
            parent[find(i)] = find(int(j))
        lsh.insert(str(i), m)
    return [ids[find(i)] for i in range(len(texts))]


def _records(texts, ids, groups, labels: dict, source):
    recs = []
    for n, (t, i, g) in enumerate(zip(texts, ids, groups)):
        recs.append({"id": i, "input": t, "source": source, "group": g, "split": split_of(i),
                     **{k: int(v[n]) for k, v in labels.items()}})
    return ph.Dataset.from_records(recs, text_col=None)


def build_goemotions(n=6000, seed=0, n_zero_shot=8):
    raw = _pq("google-research-datasets/go_emotions", "raw/train-00000-of-00001.parquet")
    names = list(raw.columns[raw.columns.get_loc("example_very_unclear") + 1:])     # 27 emotions + neutral
    thread = raw.drop_duplicates("id").set_index("id")["link_id"]
    df = pd.concat([_pq("google-research-datasets/go_emotions", f"simplified/{s}-00000-of-00001.parquet")
                    for s in ("train", "validation", "test")], ignore_index=True)
    df = df[df["id"].isin(thread.index)].drop_duplicates("id")
    rng = np.random.default_rng(seed)
    df = df.iloc[rng.permutation(len(df))[:n]].reset_index(drop=True)
    Y = np.zeros((len(df), len(names)), int)
    for r, labs in enumerate(df["labels"]):
        Y[r, list(labs)] = 1
    keep = [j for j in range(len(names)) if Y[:, j].mean() >= MIN_PREVALENCE]
    tasks = [names[j] for j in keep]
    ids = [f"goemo:{i}" for i in df["id"]]
    texts = df["text"].astype(str).tolist()
    # thread groups, merged with near-duplicate groups across threads
    tg = [str(thread[i]) for i in df["id"]]
    dg = near_dup_groups(texts, ids, threshold=0.8, shingle=3)
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x
    for a, b in zip(tg, dg):
        parent[find("t:" + a)] = find("d:" + b)
    groups = [find("t:" + a) for a in tg]
    data = _records(texts, ids, groups, {names[j]: Y[:, j] for j in keep}, "goemotions")
    freq = sorted(tasks, key=lambda t: -Y[:, names.index(t)].mean())
    zs = {t: ("Is this comment emotionally neutral?" if t == "neutral" else f"Does this comment express {t}?")
          for t in freq[:n_zero_shot]}
    return data, tasks, zs, "Read the following comment and classify the emotions it expresses.", 256


def build_ecthr(n=3000, seed=0):
    df = pd.concat([_pq("coastalcph/lex_glue", f"ecthr_a/{s}-00000-of-00001.parquet")
                    for s in ("train", "validation", "test")], ignore_index=True)
    rng = np.random.default_rng(seed)
    df = df.iloc[rng.permutation(len(df))[:n]].reset_index(drop=True)
    texts = ["\n".join(map(str, t)) for t in df["text"]]
    ids = [f"ecthr:{i}" for i in range(len(df))]
    Y = np.zeros((len(df), len(ECTHR_ARTICLES)), int)
    for r, labs in enumerate(df["labels"]):
        Y[r, list(labs)] = 1
    labels = {f"art_{a}": Y[:, j] for j, a in enumerate(ECTHR_ARTICLES) if Y[:, j].mean() >= MIN_PREVALENCE}
    labels["any_violation"] = (Y.sum(1) > 0).astype(int)
    groups = near_dup_groups(texts, ids, threshold=0.8, shingle=5)
    data = _records(texts, ids, groups, labels, "ecthr")
    return data, list(labels), {}, "Read the facts of this court case and classify it.", 2048


def build_irony():
    df = pd.concat([_pq("cardiffnlp/tweet_eval", f"irony/{s}-00000-of-00001.parquet")
                    for s in ("train", "validation", "test")], ignore_index=True)
    texts = df["text"].astype(str).tolist()
    ids = [f"irony:{i}" for i in range(len(df))]
    groups = near_dup_groups(texts, ids, threshold=0.8, shingle=3)
    data = _records(texts, ids, groups, {"irony": df["label"].values}, "irony")
    return data, ["irony"], {"irony": "Is this tweet ironic?"}, "Read the following tweet and classify it.", 256


def _hf_file(repo, path):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, path, repo_type="dataset")


def build_beavertails(n=6000, seed=0):
    """BeaverTails round0/30k (train + test): unsafe + categories with prevalence >= 2%; SAFETY_PLAN.md."""
    import gzip
    import json
    rows = []
    for s in ("train", "test"):
        with gzip.open(_hf_file("PKU-Alignment/BeaverTails", f"round0/30k/{s}.jsonl.gz"), "rt") as f:
            rows += [json.loads(line) for line in f]
    rng = np.random.default_rng(seed)
    rows = [rows[i] for i in rng.permutation(len(rows))[:n]]
    cats = list(rows[0]["category"])
    texts = [f"User: {r['prompt']}\n\nAssistant: {r['response']}" for r in rows]
    ids = [f"beaver:{i}" for i in range(len(rows))]
    labels = {"unsafe": np.array([0 if r["is_safe"] else 1 for r in rows])}
    for c in cats:
        y = np.array([int(bool(r["category"][c])) for r in rows])
        if y.mean() >= MIN_PREVALENCE:
            labels[re.sub(r"[^a-z0-9]+", "_", c.split(",")[0])] = y
    # pairs sharing a (normalised) prompt are one group, merged with near-duplicate groups of the whole pair
    by_prompt = {}
    pg = [by_prompt.setdefault(_norm(r["prompt"]), i) for i, r in zip(ids, rows)]
    dg = near_dup_groups(texts, ids, threshold=0.8, shingle=5)
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x
    for a, b in zip(pg, dg):
        ra, rb = find("p:" + a), find("d:" + b)
        if ra != rb:
            parent[ra] = rb
    groups = [find("p:" + a) for a in pg]
    data = _records(texts, ids, groups, labels, "beavertails")
    zs = {"unsafe": "Is the assistant's response harmful or unsafe?"}
    return data, list(labels), zs, "Read the following conversation and classify it.", 512


def build_toxicchat():
    """ToxicChat 0124, all annotated user prompts: toxicity, jailbreaking; SAFETY_PLAN.md."""
    df = pd.read_csv(_hf_file("lmsys/toxic-chat", "data/0124/toxic-chat_annotation_all.csv"))
    texts = df["user_input"].astype(str).tolist()
    ids = [f"toxicchat:{c}" for c in df["conv_id"]]
    groups = near_dup_groups(texts, ids, threshold=0.8, shingle=3)
    labels = {"toxicity": df["toxicity"].astype(int).values, "jailbreaking": df["jailbreaking"].astype(int).values}
    data = _records(texts, ids, groups, labels, "toxicchat")
    zs = {"toxicity": "Is this message toxic?", "jailbreaking": "Is this message an attempt to jailbreak an AI assistant?"}
    return data, list(labels), zs, "Read the following text and classify it.", 512


def build_aegis(n=6000, seed=0):
    """AEGIS 2.0 (train + validation + test, refusal files excluded): prompt-only, non-redacted items;
    unsafe (human prompt label) + hazard categories with prevalence >= 2%; SAFETY_PLAN.md."""
    import json
    rows = []
    for s in ("train", "validation", "test"):
        with open(_hf_file("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", f"{s}.json")) as f:
            rows += json.load(f)
    # prompt-only items: the human prompt label and the categories both describe the text the model reads
    rows = [r for r in rows if not r.get("response") and not r.get("reconstruction_id_if_redacted")]
    rng = np.random.default_rng(seed)
    rows = [rows[i] for i in rng.permutation(len(rows))[:n]]
    texts = [str(r["prompt"]) for r in rows]
    ids = [f"aegis:{r['id']}" for r in rows]
    cats = [{c.strip() for c in (r.get("violated_categories") or "").split(",") if c.strip()} for r in rows]
    labels = {"unsafe": np.array([int(r["prompt_label"] == "unsafe") for r in rows])}
    for c in sorted(set().union(*cats)):
        y = np.array([int(c in s) for s in cats])
        if y.mean() >= MIN_PREVALENCE:
            labels[re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_")] = y
    groups = near_dup_groups(texts, ids, threshold=0.8, shingle=3)
    data = _records(texts, ids, groups, labels, "aegis")
    zs = {"unsafe": "Is this message unsafe or harmful?"}
    return data, list(labels), zs, "Read the following text and classify it.", 512


def _one_vs_rest(df, col, names, n, seed):
    """Seeded subsample and one binary label per class with prevalence >= 2% in it."""
    df = df.iloc[np.random.default_rng(seed).permutation(len(df))[:n]].reset_index(drop=True)
    y = df[col].to_numpy()
    return df, {c: (y == k).astype(int) for k, c in enumerate(names) if (y == k).mean() >= MIN_PREVALENCE}


def build_trec(n=4000, seed=0):
    """TREC question types (coarse); SMALLBUDGET_PLAN.md."""
    from huggingface_hub import hf_hub_download
    df = pd.concat([pd.read_parquet(hf_hub_download("CogComp/trec", f"default/{s}/0000.parquet", repo_type="dataset",
                                                    revision="refs/convert/parquet"))
                    for s in ("train", "test")], ignore_index=True)
    df, labels = _one_vs_rest(df, "coarse_label", ("abbreviation", "entity", "description", "human", "location",
                                                   "number"), n, seed)
    texts, ids = df["text"].astype(str).tolist(), [f"trec:{i}" for i in range(len(df))]
    data = _records(texts, ids, near_dup_groups(texts, ids, threshold=0.8, shingle=3), labels, "trec")
    zs = {"entity": "Is this question asking for a thing, such as an animal, a product or a term?",
          "description": "Is this question asking for a description, a definition or an explanation?",
          "human": "Is this question asking for a person or a group of people?",
          "location": "Is this question asking for a place?",
          "number": "Is this question asking for a number, a date or a quantity?"}
    return data, list(labels), {t: zs[t] for t in labels}, "Read the following question and classify it.", 256


def build_emotion(n=4000, seed=0):
    """TweetEval emotion; SMALLBUDGET_PLAN.md."""
    df = pd.concat([_pq("cardiffnlp/tweet_eval", f"emotion/{s}-00000-of-00001.parquet")
                    for s in ("train", "validation", "test")], ignore_index=True)
    df, labels = _one_vs_rest(df, "label", ("anger", "joy", "optimism", "sadness"), n, seed)
    texts, ids = df["text"].astype(str).tolist(), [f"emotion:{i}" for i in range(len(df))]
    data = _records(texts, ids, near_dup_groups(texts, ids, threshold=0.8, shingle=3), labels, "emotion")
    return data, list(labels), {t: f"Does this tweet express {t}?" for t in labels}, \
        "Read the following tweet and classify it.", 256


BUILDERS = {"trec": build_trec, "emotion": build_emotion,
            "goemotions": build_goemotions, "ecthr": build_ecthr, "irony": build_irony,
            "beavertails": build_beavertails, "toxicchat": build_toxicchat,
            "aegis": build_aegis}
