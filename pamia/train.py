#!/usr/bin/env python3
"""PA-MIA training and cross-fitted scoring.

features  records.jsonl from `python -m pamia.run --probe rl_live` -> features.pkl
          (property features, SimMIA score, specialist evidence)
train     features.pkl -> out-of-fold scores and per-dataset AUC / TPR@1%FPR

Cross-fitting (default): 5 stratified folds; within the four training folds,
72% fits the experts and specialists and 28% trains the reliability
calibrators and the policy (75/25 update / early-stopping split).
Every passage is scored once, by models that never saw its label.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import types
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DOMAINS = ["WikiMIA_length32", "arxiv", "dm_mathematics", "github", "hackernews",
           "pile_cc", "pubmed_central", "wikipedia_(en)"]
CATS = ["identifier_word", "numeric", "mixed_other", "keyword", "string_quote",
        "comment_marker", "punctuation_operator", "whitespace_newline"]
POLICY_CATS = ["numeric", "identifier_word", "keyword", "punctuation_operator", "mixed_other"]
BOUNDARY_COLS = [f"boundary_{s}_{q}" for s in ("embed", "exact")
                 for q in ("mean", "std", "q10", "q90", "early", "late", "prefixmean")]
SEEDS = [13, 29, 41, 53, 67]


# --------------------------------------------------------------------------- utils
def _clf(C=.1):
    return make_pipeline(SimpleImputer(strategy="constant", fill_value=0),
                         StandardScaler(), LogisticRegression(C=C, max_iter=500))


def _auc(y, s):
    return float(roc_auc_score(y, s))


def _tpr1(y, s):
    f, t, _ = roc_curve(y, s)
    return float(t[f <= .01000000001].max())


def _sha(text: str) -> str:
    return hashlib.sha256(str(text).encode()).hexdigest()


# ------------------------------------------------------------------ stage 1: features
def build_features(args):
    """Postprocess live records and extract every feature the policy uses."""
    from sentence_transformers import SentenceTransformer
    from pamia.postprocess.process_word import process_relative_word_data
    from pamia.probes.rl_policy import _semantic_row, _boundary_summary
    from pamia.probes.hackernews_hierarchical import _build_features

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = SentenceTransformer(args.embedding_model, device=device)
    embedder.eval()
    pp_args = types.SimpleNamespace(smoothing=args.smoothing,
                                    exact_match_number=args.exact_match_number)

    out = {"meta": vars(args).copy(), "domains": {}}
    for spec in args.run:
        dom, path = spec.split("=", 1)
        p = Path(path)
        p = p / "records.jsonl" if p.is_dir() else p
        recs = [json.loads(l) for l in open(p, encoding="utf-8")]
        rows = []
        for i, rec in enumerate(recs):
            rec = process_relative_word_data(0, pp_args, embedder, rec)
            row = _semantic_row(rec, args.prefix_ratio)
            row.update(passage_id=i, label=int(rec["label"]), sha=_sha(rec["input"]))
            if dom == "wikipedia_(en)":
                b = np.concatenate([_boundary_summary(rec.get("rl_boundary_embed") or {}),
                                    _boundary_summary(rec.get("rl_boundary_exact") or {})])
                row.update(dict(zip(BOUNDARY_COLS, b)))
            rows.append(row)
            if (i + 1) % 100 == 0:
                print(f"[features] {dom}: {i + 1}/{len(recs)}", flush=True)
        entry = {"table": pd.DataFrame(rows)}
        if dom == "hackernews":
            nested = []
            for rec in recs:
                h = rec.get("rl_hierarchy")
                if not h:
                    raise ValueError("hackernews records lack rl_hierarchy; run with --probe rl_policy")
                nested.append({"input": rec["input"], "label": rec["label"],
                               "label_results": h["label_results"],
                               "sample_results": h["sample_results"]})
            entry["hier"] = _build_features(nested, k=args.hierarchical_positions)
        out["domains"][dom] = entry
        print(f"[features] {dom}: {len(rows)} passages", flush=True)
    missing = [d for d in DOMAINS if d not in out["domains"]]
    if missing:
        print(f"[features] WARNING: no run for {missing}; the shared actor will be "
              "trained without them.", flush=True)
    with open(args.out, "wb") as f:
        pickle.dump(out, f)
    print(f"[features] wrote {args.out}")


# ------------------------------------------------------------------ action builder
def _x17(g: pd.DataFrame) -> np.ndarray:
    means = np.column_stack([np.where(g[c + "_count"] > 0, g[c + "_mean"], g["uniform_log"]) for c in CATS])
    cnt = np.log1p(np.column_stack([g[c + "_count"].to_numpy(float) for c in CATS]))
    return np.column_stack([means, cnt, np.log1p(g["n_positions"].to_numpy(float))])


def _hier_scores(hfeat, fit, score_idx, seed):
    """Locked hierarchy scorer fitted on `fit`; logistic calibrator (C=.25) on
    inner out-of-fold raw scores within `fit`, as in the saved artifact."""
    from pamia.probes.hackernews_hierarchical import _score_fold
    raw = _score_fold(hfeat, fit, score_idx)
    oof = np.full(len(fit), np.nan)
    for t, v in StratifiedKFold(5, shuffle=True, random_state=seed).split(fit, hfeat.y[fit]):
        oof[v] = _score_fold(hfeat, fit[t], fit[v])
    cal = LogisticRegression(C=.25, max_iter=500).fit(oof[:, None], hfeat.y[fit])
    return cal.predict_proba(raw[:, None])[:, 1]


def domain_actions(dom, entry, fit, parts, seed, hn_override=None):
    """Fit per-domain experts on `fit`; return run.py-format records for `parts`
    ({split_name: idx}). Mirrors run_nine_action_rl.build + train_with_all8.build."""
    g = entry["table"].sort_values("passage_id").reset_index(drop=True)
    y = g["label"].to_numpy(int)
    X17 = _x17(g)
    models = {}
    for c in POLICY_CATS:
        j = CATS.index(c)
        Xc = np.column_stack([X17[:, j], X17[:, 8 + j]])
        models[c] = (_clf().fit(Xc[fit], y[fit]), Xc)
    Xu = g[["uniform_raw"]].to_numpy(float)
    uni = _clf().fit(Xu[fit], y[fit])
    all8 = _clf().fit(X17[fit], y[fit])
    if dom == "wikipedia_(en)":
        B = g[BOUNDARY_COLS].to_numpy(float)
        bmod = _clf().fit(B[fit], y[fit])
        bjoint = _clf().fit(np.column_stack([X17, B])[fit], y[fit])

    out = []
    for split, idx in parts.items():
        n = len(idx)
        sc = [m.predict_proba(Xc[idx])[:, 1] for m, Xc in (models[c] for c in POLICY_CATS)]
        sc.append(uni.predict_proba(Xu[idx])[:, 1])
        avail = np.zeros((n, 9), np.float32)
        avail[:, :6] = 1
        avail[:, 8] = 1
        a8 = all8.predict_proba(X17[idx])[:, 1]
        protected = a8.copy()  # reporting only, except HN/Wikipedia below
        if dom == "hackernews":
            hs = (hn_override[split] if hn_override is not None
                  else _hier_scores(entry["hier"], fit, idx, seed))
            sc += [hs, np.full(n, .5)]
            avail[:, 6] = 1
            protected = hs
        elif dom == "wikipedia_(en)":
            sc += [np.full(n, .5), bmod.predict_proba(B[idx])[:, 1]]
            avail[:, 7] = 1
            protected = bjoint.predict_proba(np.column_stack([X17, B])[idx])[:, 1]
        else:
            sc += [np.full(n, .5), np.full(n, .5)]
        aa = np.clip(np.column_stack(sc), 1e-5, 1 - 1e-5)
        ctx = np.column_stack([X17[idx], aa, avail[:, :8], a8])
        out.append(dict(seed=seed, dataset=dom, split=split, ids=np.asarray(idx), y=y[idx],
                        actions=np.column_stack([aa, a8]),
                        mask=np.column_stack([avail[:, :8], np.ones(n, np.float32)]),
                        context=ctx, protected=protected))
    return out


# ------------------------------------------------------------------ stage 2: train
def _load_trainer(outdir: Path):
    from pamia.policy import trainer
    trainer.ROOT = outdir  # policy checkpoints are written next to the results
    return trainer


def train(args):
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    trainer = _load_trainer(outdir)
    data = pickle.load(open(args.features, "rb"))["domains"]
    hn_override = pickle.load(open(args.hn_override, "rb")) if args.hn_override else None

    preds = []
    if args.protocol == "offline":
        units = [(s, None) for s in SEEDS]
    else:
        units = [(args.seed * 1000 + k, k) for k in range(args.folds)]

    for unit_seed, fold in units:
        recs = []
        for dom, entry in data.items():
            y = entry["table"].sort_values("passage_id")["label"].to_numpy(int)
            n = len(y)
            if fold is None:  # offline protocol, identical to run_nine_action_rl.build
                fitval, te = train_test_split(np.arange(n), test_size=.25, random_state=unit_seed, stratify=y)
                fit_seed = unit_seed
            else:
                skf = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed)
                fitval, te = list(skf.split(np.zeros(n), y))[fold]
                fit_seed = args.seed + fold
            fit, va = train_test_split(fitval, test_size=.28, random_state=fit_seed + 120, stratify=y[fitval])
            ov = None
            if hn_override is not None and dom == "hackernews":
                if "per_passage" in hn_override:
                    arr = hn_override["per_passage"]
                    ov = {"policy_train": arr[va], "heldout_test": arr[te]}
                else:
                    ov = {"policy_train": hn_override[(unit_seed, "policy_train")],
                          "heldout_test": hn_override[(unit_seed, "heldout_test")]}
            recs += domain_actions(dom, entry, fit, {"policy_train": va, "heldout_test": te},
                                   unit_seed, ov)
        for variant in args.variants:
            res, pred, routing, hist = trainer.run(recs, unit_seed, variant, args.epochs)
            for p in pred:
                p["unit"] = unit_seed
            preds += pred
            print(f"[train] {variant} unit {unit_seed}: " + ", ".join(
                f"{r['dataset']} {r['auc']:.4f}" for r in res), flush=True)

    P = pd.DataFrame(preds)
    P.to_csv(outdir / "predictions.csv", index=False)
    rows = []
    for (variant, dom), d in P.groupby(["variant", "dataset"]):
        per_unit = d.groupby("unit").apply(lambda z: _auc(z.label, z.score), include_groups=False)
        row = dict(variant=variant, dataset=dom, mean_unit_auc=per_unit.mean(), sd=per_unit.std())
        if args.protocol == "crossfit":  # every passage scored exactly once
            row.update(pooled_auc_all_passages=_auc(d.label, d.score),
                       tpr_at_1pct_fpr=_tpr1(d.label, d.score), n=len(d))
            if dom == "hackernews":
                row["note"] = "rl_policy reports the hierarchy action for HN; see hierarchy_auc"
                row["hierarchy_auc"] = _auc(d.label, d.protected)
        rows.append(row)
    S = pd.DataFrame(rows)
    S.to_csv(outdir / "summary.csv", index=False)
    print(S.round(4).to_string(index=False))


# ------------------------------------------------------------------------------ cli
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--run", nargs="+", required=True,
                   help="DOMAIN=path/to/output_dir_or_records.jsonl, one per domain")
    f.add_argument("--out", default="features.pkl")
    f.add_argument("--embedding_model", default="sentence-transformers/all-MiniLM-L6-v2")
    f.add_argument("--smoothing", action="store_true")
    f.add_argument("--exact_match_number", action="store_true")
    f.add_argument("--prefix_ratio", type=float, default=0.0)
    f.add_argument("--hierarchical_positions", type=int, default=120)
    t = sub.add_parser("train")
    t.add_argument("--features", default="features.pkl")
    t.add_argument("--outdir", default="rl_live_results")
    t.add_argument("--protocol", choices=["crossfit", "offline"], default="crossfit")
    t.add_argument("--folds", type=int, default=5)
    t.add_argument("--seed", type=int, default=13)
    t.add_argument("--variants", nargs="+", default=["reliability"])
    t.add_argument("--epochs", type=int, default=44)
    t.add_argument("--hn_override", default=None, help=argparse.SUPPRESS)  # validation only
    a = ap.parse_args()
    build_features(a) if a.cmd == "features" else train(a)


if __name__ == "__main__":
    main()
