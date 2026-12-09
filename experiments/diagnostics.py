"""Diagnostic predictors (Section 4.4, Table 9 rows "Text only" and "Model evidence only").

Both are logistic regressions trained on the same five folds as PA-MIA.
  text only            log property counts and log passage length; no model queries
  model evidence only  property means and SimMIA's score; no counts or length
Reports mean held-out AUC over folds and TPR@1%FPR on the pooled held-out scores.
usage: PAMIA_FEATURES=results/features.csv python experiments/diagnostics.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

out = {}
for d in DOMS:
    g = G[d]; X, y = g["X"], g["y"]
    views = {"text_only": X[:, 8:17], "model_evidence_only": np.column_stack([X[:, :8], g["U"]])}
    out[d] = []
    for name, V in views.items():
        pooled = np.zeros(len(y)); aucs = []
        for tr, te in folds(y):
            p = lr().fit(V[tr], y[tr]).predict_proba(V[te])[:, 1]
            pooled[te] = p; aucs.append(roc_auc_score(y[te], p))
        out[d].append([100 * np.mean(aucs), 100 * tpr1(y, pooled)])
    print(f"{d:18s} text only {out[d][0][0]:5.1f} / {out[d][0][1]:4.1f}   "
          f"model evidence only {out[d][1][0]:5.1f} / {out[d][1][1]:4.1f}")
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/diagnostics.json", "w"), indent=1)
