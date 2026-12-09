"""Category reweighting of existing attacks (Section 2.3, Table 7).

For each attack, a passage's score is the weighted mean of its saved unit-level
contributions, grouped into the eight token categories:
    score = sum_k w_k * sum_k / sum_k w_k * count_k
w = 1 for all k reproduces the attack's saved score. Candidates are the
unweighted score and 40 settings that multiply one category by
{0.25, 0.5, 2, 4, 8}. The setting with the highest validation AUC is applied
once to the test split. Accuracy uses the median score on the training split
as threshold.

Units and contributions (higher = member):
  SimMIA  each evaluated word, its relative semantic contribution c_i
          (simmia_word_contributions.csv.gz from analysis/property_signals.py)
  PETAL   each scored token, minus its petal_token_contribution
  SaMIA   each reference word, the fraction of samples containing it
          (ROUGE-1 clipping; the mean over words equals SaMIA's score)
Units are assigned to categories by the target token / word.
Passages are those in the aligned table (analysis/align_scores.py), ordered by
their index; test = 30% (stratified, seed 0), validation = 2/7 of the rest
(stratified, seed 1), train = the remainder.

usage:
  python analysis/reweighting.py --aligned results/aligned_scores.csv \
      --simmia_words results/property_signals/simmia_word_contributions.csv.gz \
      --petal_scores results/petal_scores.csv
  (PETAL records: results/petal/<name>/records_postprocessed.jsonl; SaMIA records under results/samia;
   or --data reweighting_data.json to evaluate a saved build)
"""
import argparse, glob, json, re
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

CATEGORIES = ["Identifier / word", "Numeric", "Mixed / other", "Keyword", "String / quote",
              "Comment markers", "Punctuation / operator", "Whitespace / newline"]
MULTIPLIERS = [0.25, 0.5, 2.0, 4.0, 8.0]


KEYWORDS = set("if else elif for while return def class import from as try except finally raise with "
                "yield lambda pass break continue global nonlocal assert async await True False None and "
                "or not in is del print function var let const public private static void int float "
                "double char boolean new this switch case default do instanceof typeof export require "
                "include using namespace struct enum template auto null true false".split())


def category(unit):
    t = unit.strip()
    if not t:
        return 7
    if t.startswith(("#", "//", "/*", "*/", "--", "<!--", "-->")):
        return 5
    if t in ('"', "'", "`", '"""', "'''") or (t.startswith(('"', "'", "`")) and len(t) > 1):
        return 4
    if t.lower() in KEYWORDS or t in KEYWORDS:
        return 3
    if re.fullmatch(r"\d+(?:[.,]\d+)*", t):
        return 1
    if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", t):
        return 0
    if re.fullmatch(r"[^\w\s]+", t):
        return 6
    return 2


def _accumulate(units):
    s, c = np.zeros(8), np.zeros(8)
    for unit, value in units:
        k = category(unit); c[k] += 1; s[k] += value
    return s.tolist(), c.tolist()


def samia_units(rec):
    ref = rec["suffix"].split()
    pl = len([w for w in rec["prefix"].split(" ") if w])
    cands = [[w for w in re.sub(r"<\|endoftext\|>", "", c).split(" ") if w][pl:] for c in rec["sample_results"]]
    rc, val = Counter(ref), np.zeros(len(ref))
    for cand in cands:
        cc = Counter(cand)
        val += [min(rc[w], cc[w]) / rc[w] for w in ref]
    return zip(ref, val / max(len(cands), 1))


PETAL_NAMES = {"WikiMIA_length32": "WikiMIA", "arxiv": "arxiv", "dm_mathematics": "dm", "github": "github",
               "hackernews": "hackernews", "pile_cc": "pile_cc", "pubmed_central": "pubmed",
               "wikipedia_(en)": "wikipedia"}


def build(a):
    al = pd.read_csv(a.aligned)
    words = pd.read_csv(a.simmia_words, keep_default_na=False)
    pet = pd.read_csv(a.petal_scores)
    D = {"categories": CATEGORIES, "datasets": {}}
    for dom, g in al.groupby("domain", sort=False):
        g = g.sort_values("idx")
        idx, y = g.idx.to_numpy(), g.label.to_numpy()
        sp = np.array(["train"] * len(y), dtype=object)
        rest, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=0, stratify=y)
        _, va = train_test_split(rest, test_size=2 / 7, random_state=1, stratify=y[rest])
        sp[te], sp[va] = "test", "validation"
        W = words[words.dataset == dom].groupby("idx")
        pr = {r["example_index"]: r for r in map(json.loads, open(a.petal_records.format(petal=PETAL_NAMES[dom])))}
        pidx = pet[pet.dataset == dom].set_index("idx").example_index
        sf = sorted(glob.glob(f"{a.samia_dir}/**/{dom}/**/records.jsonl", recursive=True))
        sf = [f for f in sf if "/7/" in f] or sf
        sr = [json.loads(l) for l in open(sf[0])]
        att = {"simmia": [_accumulate(zip(W.get_group(i).target_raw, W.get_group(i).contribution)) for i in idx],
               "petal": [_accumulate((t["target_token"], -t["petal_token_contribution"])
                                     for t in pr[pidx[i]]["petal"]["tokens"]) for i in idx],
               "samia": [_accumulate(samia_units(sr[i])) for i in idx]}
        D["datasets"][dom] = {"y": y.tolist(), "source_index": idx.tolist(), "splits": sp.tolist(),
                              "attacks": {k: {"sums": [u[0] for u in v], "counts": [u[1] for u in v]}
                                          for k, v in att.items()}}
    return D


def candidates():
    yield [1.0] * 8
    for k in range(8):
        for m in MULTIPLIERS:
            w = [1.0] * 8; w[k] = m
            yield w


def score(sums, counts, w):
    w = np.asarray(w)
    num, den = sums @ w, counts @ w
    out = np.full(len(num), np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return np.array([float(f"{v:.12g}") for v in out])   # 12 significant digits, as saved


def evaluate(y, base, s, ids, thr_base, thr_w):
    ids = ids[np.isfinite(base[ids]) & np.isfinite(s[ids])]
    yy = y[ids]
    return dict(baseline_auc=roc_auc_score(yy, base[ids]), weighted_auc=roc_auc_score(yy, s[ids]),
                baseline_accuracy=np.mean((base[ids] >= thr_base) == yy),
                weighted_accuracy=np.mean((s[ids] >= thr_w) == yy), n=len(ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--aligned"); ap.add_argument("--simmia_words"); ap.add_argument("--petal_scores")
    ap.add_argument("--petal_records", default="results/petal/{petal}/records_postprocessed.jsonl")
    ap.add_argument("--samia_dir", default="results/samia")
    ap.add_argument("--save_data", default="results/reweighting_data.json")
    ap.add_argument("--out", default="results/reweighting.csv")
    a = ap.parse_args()
    if a.data:
        D = json.load(open(a.data))
    else:
        D = build(a)
        json.dump(D, open(a.save_data, "w"))
    rows = []
    for dom, g in D["datasets"].items():
        y = np.asarray(g["y"]); sp = np.asarray(g["splits"])
        tr, va, te = (np.where(sp == s)[0] for s in ("train", "validation", "test"))
        for att, at in g["attacks"].items():
            S, C = np.asarray(at["sums"], float), np.asarray(at["counts"], float)
            base = score(S, C, [1.0] * 8)
            best, best_auc = None, -np.inf
            for w in candidates():
                s = score(S, C, w)
                ok = va[np.isfinite(s[va]) & np.isfinite(base[va])]
                v = roc_auc_score(y[ok], s[ok])
                if v > best_auc:
                    best, best_auc = w, v
            s = score(S, C, best)
            tb, tw = np.nanmedian(base[tr]), np.nanmedian(s[tr])
            for split, ids in (("validation", va), ("test", te)):
                r = evaluate(y, base, s, ids, tb, tw)
                rows.append(dict(domain=dom, attack=att, split=split, weights=best, **r,
                                 baseline_threshold=tb, weighted_threshold=tw))
    R = pd.DataFrame(rows)
    R["auc_change"] = R.weighted_auc - R.baseline_auc
    R.to_csv(a.out, index=False)
    T = R[R.split == "test"].copy()
    T["selected"] = [", ".join(f"{CATEGORIES[k]} x{w[k]:g}" for k in range(8) if w[k] != 1) or "none" for w in T.weights]
    print((T.assign(**{c: T[c] * 100 for c in ["baseline_auc", "weighted_auc", "auc_change"]})
           [["domain", "attack", "baseline_auc", "weighted_auc", "auc_change", "selected"]]).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
