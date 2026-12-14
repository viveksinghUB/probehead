"""A tuned TF-IDF baseline on the text bundle's splits (CPU).

    python benchmarks/paper/tfidf_strong.py BUNDLE.npz

Word 1-2-gram + char_wb 2-5-gram TF-IDF, logistic regression with C and class weights
chosen on val AUROC; test AUROC per head, on the same 5 splits as E8.
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_paper import Bundle  # noqa: E402

from probehead.metrics import auroc  # noqa: E402

RECIPE = ("word 1-2-gram + char_wb 2-5-gram TF-IDF (min_df 2, sublinear), logistic regression with C in "
          "{0.1,1,10,100,1000} and class_weight in {None, balanced} chosen on val AUROC")


def vectorizer():
    kw = {"min_df": 2, "sublinear_tf": True, "max_features": 200_000}
    return FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), **kw)),
                         ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), **kw))])


def head_auroc(b, sp, task):
    y = b.y[task]
    idx = {s: [i for i in range(len(sp)) if sp[i] == s and y[i] >= 0] for s in ("train", "val", "test")}
    vec = vectorizer()
    X = vec.fit_transform([b.text[i] for i in idx["train"]])
    Xv = vec.transform([b.text[i] for i in idx["val"]])
    Xt = vec.transform([b.text[i] for i in idx["test"]])
    ytr = y[idx["train"]]

    def fit(C, cw):
        return LogisticRegression(C=C, class_weight=cw, max_iter=3000).fit(X, ytr)

    best = max(((auroc(y[idx["val"]], fit(C, cw).decision_function(Xv)), C, cw)
                for C in (0.1, 1, 10, 100, 1000) for cw in (None, "balanced")), key=lambda r: r[0])
    return auroc(y[idx["test"]], fit(best[1], best[2]).decision_function(Xt))


def main(path):
    warnings.filterwarnings("ignore")
    b = Bundle(path)
    res = {}
    for r in range(5):
        sp = b.splits(r)
        rows = {t: head_auroc(b, sp, t) for t in b.tasks}
        res[str(r)] = round(float(np.mean(list(rows.values()))), 4)
        print(r, res[str(r)], {k: round(v, 3) for k, v in rows.items()}, flush=True)
    v = list(res.values())
    out = {"recipe": RECIPE, "metric": "mean test AUROC over 11 text heads", "resplits": res,
           "mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v, ddof=1)), 4)}
    with open(os.path.join(HERE, "..", "results", "paper", "tfidf_strong.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
