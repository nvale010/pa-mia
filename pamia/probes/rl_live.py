"""PA-MIA scoring inside a benchmark run (``--probe rl_live``).

Evidence collection is inherited from rl_policy.py. ``score_records`` trains
the experts, specialists, reliability calibrators and policy with stratified
K-fold cross-fitting on the run's own records: for each fold, the other folds
are split 72/28 into an expert-fitting partition and a policy partition, and
the fold is scored by models that never saw its labels. Defaults: 5 folds,
fold seed 13, 44 epochs. Per-fold results are written to
<output_dir>/rl_live/<domain>/.
"""
from __future__ import annotations

import copy
import logging
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pamia._internal import PROBE_REGISTRY
from pamia.probes.rl_policy import (CATS, POLICY_CATS, RLPolicyProbe,
                                     _boundary_summary, _semantic_row)

logger = logging.getLogger(__name__)

NAMES = ['numeric', 'identifier_word', 'keyword', 'punctuation_operator', 'mixed_other',
         'uniform_simmia', 'hackernews_hierarchy', 'wikipedia_boundary', 'stop']
BOUNDARY_COLS = [f"boundary_{s}_{q}" for s in ("embed", "exact")
                 for q in ("mean", "std", "q10", "q90", "early", "late", "prefixmean")]


def auc(y, s):
    return float(roc_auc_score(y, s))


def tpr(y, s):
    f, t, _ = roc_curve(y, s)
    return float(t[f <= .01000000001].max())


def _clf(C=.1):
    return make_pipeline(SimpleImputer(strategy="constant", fill_value=0),
                         StandardScaler(), LogisticRegression(C=C, max_iter=500))


# ---------------------------------------------------------------- per-domain experts
def _x17(g: pd.DataFrame) -> np.ndarray:
    means = np.column_stack([np.where(g[c + "_count"] > 0, g[c + "_mean"], g["uniform_log"]) for c in CATS])
    cnt = np.log1p(np.column_stack([g[c + "_count"].to_numpy(float) for c in CATS]))
    return np.column_stack([means, cnt, np.log1p(g["n_positions"].to_numpy(float))])


def _hier_scores(hfeat, fit, score_idx, seed):
    """Locked hierarchy scorer fitted on `fit`; logistic calibrator (C=.25) on
    inner out-of-fold raw scores within `fit`."""
    from pamia.probes.hackernews_hierarchical import _score_fold
    raw = _score_fold(hfeat, fit, score_idx)
    oof = np.full(len(fit), np.nan)
    for t, v in StratifiedKFold(5, shuffle=True, random_state=seed).split(fit, hfeat.y[fit]):
        oof[v] = _score_fold(hfeat, fit[t], fit[v])
    cal = LogisticRegression(C=.25, max_iter=500).fit(oof[:, None], hfeat.y[fit])
    return cal.predict_proba(raw[:, None])[:, 1]


def domain_actions(dom, g, hfeat, fit, parts, seed):
    """Fit per-domain experts on `fit`; return actor records for `parts`."""
    y = g["label"].to_numpy(int)
    X17 = _x17(g)
    models = []
    for c in POLICY_CATS:
        j = CATS.index(c)
        Xc = np.column_stack([X17[:, j], X17[:, 8 + j]])
        models.append((_clf().fit(Xc[fit], y[fit]), Xc))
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
        sc = [m.predict_proba(Xc[idx])[:, 1] for m, Xc in models]
        sc.append(uni.predict_proba(Xu[idx])[:, 1])
        avail = np.zeros((n, 9), np.float32)
        avail[:, :6] = 1
        avail[:, 8] = 1
        a8 = all8.predict_proba(X17[idx])[:, 1]
        protected = a8.copy()
        if dom == "hackernews":
            hs = _hier_scores(hfeat, fit, idx, seed)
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


# ------------------------------- actor trainer (verbatim from offline run.py)
class Actor(nn.Module):
    def __init__(self, d, na):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 48), nn.Tanh(), nn.Linear(48, na))

    def forward(self, x, mask, temp=1.):
        return F.softmax(self.net(x).masked_fill(mask < .5, -1e8) / temp, dim=-1)


def augment(record, variant):
    r = record.copy(); a = np.array(r['actions'], copy=True); m = np.array(r['mask'], copy=True); ctx = np.array(r['context'], copy=True)
    if variant == 'joint':
        available = (r['dataset'] == 'wikipedia_(en)')
        extra = np.array(r['protected'] if available else np.full(len(a), .5), float)[:, None]
        a = np.column_stack([a, extra]); m = np.column_stack([m, np.full(len(a), float(available), dtype=np.float32)])
    dist = np.abs(a - .5); disagreement = np.abs(a - a[:, [8]])
    feats = np.column_stack([dist, disagreement])
    return dict(r, actions=a, mask=m, context=np.column_stack([ctx, feats]))


def crossfit_reliability(records, splits, seed):
    na = records[0]['actions'].shape[1]
    train_arrays = []; train_targets = []; train_masks = []; rowmap = []
    for j, (r, (ii, vv)) in enumerate(zip(records, splits)):
        for k in ii: rowmap.append((j, int(k)))
        train_arrays.extend(r['actions'][ii]); train_targets.extend(r['y'][ii]); train_masks.extend(r['mask'][ii])
    A = np.asarray(train_arrays); Y = np.asarray(train_targets); M = np.asarray(train_masks)
    oof = np.zeros((len(Y), na)); full = []
    for j in range(na):
        avail = M[:, j] > .5
        if avail.sum() < 40 or len(np.unique(Y[avail])) < 2:
            full.append(None); continue
        pos = np.where(avail)[0]; kfold = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + 317 + j)
        x = A[pos, j, None]
        for t, v in kfold.split(x, Y[pos]):
            clf = LogisticRegression(C=.3, max_iter=300).fit(x[t], Y[pos[t]])
            oof[pos[v], j] = clf.predict_proba(x[v])[:, 1]
        full.append(LogisticRegression(C=.3, max_iter=300).fit(x, Y[pos]))
    values = []
    for idx, r in enumerate(records):
        v = np.zeros((len(r['y']), na))
        for j, c in enumerate(full):
            if c is not None:
                use = r['mask'][:, j] > .5
                if use.any(): v[use, j] = c.predict_proba(r['actions'][use, j, None])[:, 1]
        values.append(v)
    for n, (j, k) in enumerate(rowmap): values[j][k, :] = oof[n]
    return [np.column_stack([np.abs(v - .5), np.abs(v - r['actions'])]) for r, v in zip(records, values)]


def train_actor(recs, seed, variant, epochs, save_dir=None, lr=.0015):
    tr = [augment(r, variant) for r in recs if r['seed'] == seed and r['split'] == 'policy_train']
    te = [augment(r, variant) for r in recs if r['seed'] == seed and r['split'] == 'heldout_test']
    splits = [train_test_split(np.arange(len(z['y'])), test_size=.25, random_state=seed + 77, stratify=z['y']) for z in tr]
    if variant in ('reliability', 'joint'):
        extras = crossfit_reliability(tr + te, splits + [(np.array([], dtype=int), np.array([], dtype=int)) for z in te], seed)
        for r, ext in zip(tr + te, extras): r['context'] = np.column_stack([r['context'], ext])
    scaler = StandardScaler().fit(np.concatenate([r['context'][s[0]] for r, s in zip(tr, splits)]))

    def prep(r, ii):
        X = np.clip(np.nan_to_num(scaler.transform(r['context'][ii]), nan=0, posinf=0, neginf=0), -5, 5)
        return (torch.from_numpy(X).float(), torch.from_numpy(r['actions'][ii]).float(),
                torch.from_numpy(r['mask'][ii]).float(), torch.from_numpy(r['y'][ii]).float())
    train = [prep(z, s[0]) for z, s in zip(tr, splits)]; val = [prep(z, s[1]) for z, s in zip(tr, splits)]
    torch.manual_seed(seed); random.seed(seed); rng = np.random.default_rng(seed); torch.set_num_threads(1)
    actor = Actor(train[0][0].shape[1], tr[0]['actions'].shape[1]); opt = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=.01)
    best = -1; state = copy.deepcopy(actor.state_dict()); bestep = 0; stale = 0
    for ep in range(epochs):
        actor.train()
        for j in rng.permutation(len(train)):
            X, A, M, Y = train[j]; yp = np.flatnonzero(Y.numpy() > 0); yn = np.flatnonzero(Y.numpy() == 0)
            if len(yp) == 0 or len(yn) == 0: continue
            pos = rng.choice(yp, 128, replace=True); neg = rng.choice(yn, 128, replace=True)
            p = actor(X[pos], M[pos]); n = actor(X[neg], M[neg])
            dp = torch.distributions.Categorical(p); dn = torch.distributions.Categorical(n)
            cp1 = dp.sample(); cp2 = dp.sample(); cn1 = dn.sample(); cn2 = dn.sample()
            sp = .5 * (A[pos].gather(1, cp1[:, None]).squeeze(1) + A[pos].gather(1, cp2[:, None]).squeeze(1))
            sn = .5 * (A[neg].gather(1, cn1[:, None]).squeeze(1) + A[neg].gather(1, cn2[:, None]).squeeze(1))
            with torch.no_grad():
                base = torch.sigmoid(7 * ((p * A[pos]).sum(1) - (n * A[neg]).sum(1)))
                adv = torch.sigmoid(7 * (sp - sn)) - base
            lp = dp.log_prob(cp1) + dp.log_prob(cp2) + dn.log_prob(cn1) + dn.log_prob(cn2)
            loss = -(lp * adv).mean() - .004 * (dp.entropy() + dn.entropy()).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(actor.parameters(), 3); opt.step()
        if ep % 2 == 0:
            actor.eval(); vals = []
            with torch.no_grad():
                for X, A, M, Y in val: vals.append(auc(Y.numpy(), (actor(X, M) * A).sum(1).numpy()))
            macro = float(np.mean(vals))
            if macro > best + 1e-5: best = macro; state = copy.deepcopy(actor.state_dict()); bestep = ep; stale = 0
            else: stale += 1
            if stale >= 12: break
    actor.load_state_dict(state); actor.eval(); scores = {}
    names = NAMES[:8] + ['all8_supervised'] + (['boundary_plus_all8'] if variant == 'joint' else [])
    with torch.no_grad():
        for r in te:
            X, A, M, Y = prep(r, np.arange(len(r['y']))); w = actor(X, M).numpy()
            scores[r['dataset']] = ((w * A.numpy()).sum(1), r['protected'], w)
    if save_dir is not None:
        torch.save(dict(seed=seed, variant=variant, state_dict=state, scaler_mean=scaler.mean_,
                        scaler_scale=scaler.scale_, best_epoch=bestep, actions=names),
                    Path(save_dir) / f'{variant}_unit{seed}.pt')
    return scores, names


# ----------------------------------------------------------------------- probe
class RLLiveProbe(RLPolicyProbe):
    name = "rl_live"

    def score_records(self, args, records) -> Tuple[List[float], List[bool]]:
        if not records:
            raise ValueError("No records to score")
        dom = str(records[0].get("domain") or getattr(args, "sub_dataset", ""))
        variant = str(getattr(args, "rl_probe_variant", "reliability"))
        folds = int(getattr(args, "rl_live_folds", 5) or 5)
        base_seed = int(getattr(args, "rl_live_seed", 13) or 13)
        epochs = int(getattr(args, "rl_live_epochs", 44) or 44)
        prefix_ratio = float(getattr(args, "prefix_ratio", 0.0) or 0.0)

        rows = []
        for i, rec in enumerate(records):
            row = _semantic_row(rec, prefix_ratio)
            row.update(passage_id=i, label=int(bool(rec["label"])))
            if dom == "wikipedia_(en)":
                b = np.concatenate([_boundary_summary(rec.get("rl_boundary_embed") or {}),
                                    _boundary_summary(rec.get("rl_boundary_exact") or {})])
                row.update(dict(zip(BOUNDARY_COLS, b)))
            rows.append(row)
        g = pd.DataFrame(rows)
        y = g["label"].to_numpy(int)
        hfeat = None
        if dom == "hackernews":
            from pamia.probes.hackernews_hierarchical import _build_features
            nested = []
            for rec in records:
                h = rec.get("rl_hierarchy")
                if not h:
                    raise ValueError("hackernews records lack rl_hierarchy evidence")
                nested.append({"input": rec["input"], "label": rec["label"],
                               "label_results": h["label_results"], "sample_results": h["sample_results"]})
            hfeat = _build_features(nested, k=int(getattr(args, "hierarchical_positions", 120)))

        save_dir = Path(getattr(args, "output_dir", ".") or ".") / "rl_live" / dom
        save_dir.mkdir(parents=True, exist_ok=True)
        final = np.full(len(y), np.nan)
        mixture = np.full(len(y), np.nan)
        skf = StratifiedKFold(folds, shuffle=True, random_state=base_seed)
        for k, (fitval, te) in enumerate(skf.split(np.zeros(len(y)), y)):
            unit = base_seed * 1000 + k
            fit, va = train_test_split(fitval, test_size=.28, random_state=base_seed + k + 120,
                                       stratify=y[fitval])
            recs = domain_actions(dom, g, hfeat, fit, {"policy_train": va, "heldout_test": te}, unit)
            scores, _ = train_actor(recs, unit, variant, epochs, save_dir)
            mix, protected, _ = scores[dom]
            mixture[te] = mix
            # rl_policy reports the hierarchy action for HackerNews; mirror that.
            final[te] = protected if dom == "hackernews" else mix
            logger.info("[rl_live] %s fold %d/%d: AUC %.4f (n=%d)", dom, k + 1, folds,
                        auc(y[te], final[te]), len(te))

        logger.info("[rl_live] %s cross-fitted over all %d passages: AUC %.4f, TPR@1%%FPR %.4f",
                    dom, len(y), auc(y, final), tpr(y, final))
        if dom == "hackernews":
            logger.info("[rl_live] hackernews RL-mixture AUC (not reported): %.4f", auc(y, mixture))
        pd.DataFrame({"passage_id": np.arange(len(y)), "label": y, "score": final,
                      "rl_mixture": mixture}).to_csv(save_dir / f"predictions_{variant}.csv", index=False)
        return final.astype(float).tolist(), [bool(v) for v in y]


PROBE_REGISTRY.register("rl_live")(RLLiveProbe())
