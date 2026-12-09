"""Category emphasis on the target model's NLL (Section 2.1, Table 5).

Tokens are assigned to the eight categories of Table 4 (reweighting.category).
On a stratified 70/30 split (seed 0), a passage's score is
    0.7 * (mean NLL of the emphasized category) + 0.3/7 * sum of the other seven,
with a category absent from a test passage imputed by its pooled training mean.
Reports held-out AUC (higher score = nonmember, so AUC uses -score) and its change
from the passage's plain mean NLL. Categories with no training tokens are n/a.

usage: python analysis/nll_categories.py --nll results/true_nll --out results/nll_categories.csv
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reweighting import CATEGORIES, category

ap = argparse.ArgumentParser()
ap.add_argument("--nll", default="results/true_nll")
ap.add_argument("--weight", type=float, default=0.7)
ap.add_argument("--out", default="results/nll_categories.csv")
a = ap.parse_args()
rows = []
for f in sorted(glob.glob(f"{a.nll}/*_true_ppl.jsonl")):
    if os.path.basename(f).startswith("ALL_DOMAINS"):
        continue
    y, S, N = [], [], []
    for o in map(json.loads, open(f)):
        n, s = np.zeros(8), np.zeros(8)
        for t in o["token_results"]:
            k = category(t["decoded_token"]); n[k] += 1; s[k] += float(t["nll"])
        y.append(int(o["label"])); S.append(s); N.append(n); dom = o["domain"]
    y, S, N = np.array(y), np.array(S), np.array(N)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=0, stratify=y)
    nt = N[tr].sum(0)
    grand = np.divide(S[tr].sum(0), nt, out=np.zeros(8), where=nt > 0)
    per = np.divide(S[te], N[te], out=np.broadcast_to(grand, (len(te), 8)).copy(), where=N[te] > 0)
    base = roc_auc_score(y[te], -(S[te].sum(1) / N[te].sum(1)))
    row = dict(dataset=dom, unweighted_auc=100 * base)
    for k in range(8):
        w = np.full(8, (1 - a.weight) / 7); w[k] = a.weight
        row[CATEGORIES[k]] = 100 * (roc_auc_score(y[te], -(per @ w)) - base) if nt[k] > 0 else np.nan
    rows.append(row)
R = pd.DataFrame(rows)
R.to_csv(a.out, index=False)
print(R.round(1).to_string(index=False))
