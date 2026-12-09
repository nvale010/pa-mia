"""Passages misclassified by all four measurements (Section 2.4).

Input: aligned per-passage scores (domain, hash, label, simmia, petal, samia,
true_evidence), one row per passage present in all four score sets
(analysis/align_scores.py). Higher score = member.

For each held-out fold of a 5-fold StratifiedGroupKFold (seed 42, grouped by
passage hash), each measurement's threshold is its per-domain median on the
training folds. A passage is a joint error when all four measurements are wrong.

usage: python analysis/joint_errors.py --scores results/aligned_scores.csv
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

COLS = ["simmia", "petal", "samia", "true_evidence"]

ap = argparse.ArgumentParser()
ap.add_argument("--scores", default="results/aligned_scores.csv")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="results/joint_errors.csv")
args = ap.parse_args()

a = pd.read_csv(args.scores)
wrong = np.zeros((len(a), len(COLS)), bool)
folds = StratifiedGroupKFold(5, shuffle=True, random_state=args.seed)
for tr, te in folds.split(a, a.domain + "_" + a.label.astype(str), groups=a["hash"]):
    for d in a.domain.unique():
        ii = te[a.iloc[te].domain.to_numpy() == d]
        tt = tr[a.iloc[tr].domain.to_numpy() == d]
        threshold = np.median(a.iloc[tt][COLS].to_numpy(), axis=0)
        wrong[ii] = (a.iloc[ii][COLS].to_numpy() >= threshold) != a.iloc[ii].label.to_numpy()[:, None]
a["joint_error"] = wrong.all(axis=1)
a["error_type"] = np.where(a.joint_error, np.where(a.label == 0, "FP", "FN"), "")
a.to_csv(args.out, index=False)
print(f"{len(a)} passages, {a.joint_error.sum()} joint errors "
      f"({(a.error_type == 'FP').sum()} FP, {(a.error_type == 'FN').sum()} FN)")
print(a.groupby("domain").joint_error.sum().to_string())
