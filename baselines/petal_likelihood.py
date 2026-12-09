"""PETAL, Zlib and Min-K% rows of Table 8 from the instrumented PETAL run.

The instrumented run keeps token-level outputs (Section 2.1). Its AUC over all scored
records (table3_petal_auc) differs slightly from Table 3, which reports PETAL's
original, uninstrumented run.

Zlib and Min-K% use PETAL's estimated token log-probabilities (black-box):
  Zlib   = -(mean estimated NLL) / len(zlib.compress(text))
  Min-K% = mean of the lowest 20% estimated log-probabilities
Folds are PA-MIA's (5 stratified folds, seed 13, over all passages of the dataset),
restricted to the passages PETAL scored. AUC is the mean over folds; TPR@1%FPR is
on the pooled scores. Higher score = member.

Reads results/samia_scores.csv (labels and passage order), results/petal_scores.csv
and $PETAL_DIR/<name>/records_postprocessed.jsonl (default results/petal).
usage: python baselines/petal_likelihood.py
"""
import json, os, zlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

PETAL_DIR = os.environ.get("PETAL_DIR", "results/petal")
NAMES = {"WikiMIA_length32": "WikiMIA", "arxiv": "arxiv", "dm_mathematics": "dm", "github": "github",
         "hackernews": "hackernews", "pile_cc": "pile_cc", "pubmed_central": "pubmed",
         "wikipedia_(en)": "wikipedia"}


def tpr1(y, s):
    f, t, _ = roc_curve(y, s)
    return float(t[f <= 0.01 + 1e-12].max())


S = pd.read_csv("results/samia_scores.csv")
P = pd.read_csv("results/petal_scores.csv")
rows = []
for d, name in NAMES.items():
    y_all = S[S.dataset == d].sort_values("idx").label.to_numpy()
    fold = np.empty(len(y_all), int)
    for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=13).split(np.zeros(len(y_all)), y_all)):
        fold[te] = k
    recs = {r["example_index"]: r for r in map(json.loads, open(f"{PETAL_DIR}/{name}/records_postprocessed.jsonl"))}
    p = P[P.dataset == d].copy()
    lp = [np.array([t["estimated_logprob"] for t in recs[e]["petal"]["tokens"]]) for e in p.example_index]
    text = [recs[e]["input"] for e in p.example_index]
    p["zlib"] = [l.mean() / len(zlib.compress(t.encode())) for l, t in zip(lp, text)]
    p["min_k"] = [np.sort(l)[:max(1, int(len(l) * 0.2))].mean() for l in lp]
    p["fold"] = fold[p.idx.to_numpy()]
    y_rec = [int(r["label"]) for r in recs.values()]
    row = dict(dataset=d, table3_petal_auc=100 * roc_auc_score(y_rec, [-float(r["pred"]["PETAL"]) for r in recs.values()]),
               passages=len(p))
    for c in ("petal", "zlib", "min_k"):
        row[f"{c}_auc"] = 100 * np.mean([roc_auc_score(g.label, g[c]) for _, g in p.groupby("fold")])
        row[f"{c}_tpr"] = 100 * tpr1(p.label, p[c])
    rows.append(row)
R = pd.DataFrame(rows)
R.to_csv("results/petal_likelihood.csv", index=False)
print(R.round(1).to_string(index=False))
