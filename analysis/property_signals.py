"""Property-restricted and positional SimMIA evidence (Section 2.2, Table 6).

For each passage, SimMIA's word-level contribution at position i is
    c_i = -(prefix-conditioned semantic score / original semantic score),
and the property-restricted score S_p is the mean of c_i over positions whose
target word has property p. ROC AUC of S_p is reported per dataset and property.
Positional AUC uses the mean of c_i within each 10% interval of the evaluated
positions (position i of n falls in interval floor(10 (i+1) / n), capped at 9).

Also writes each passage's SimMIA score (mean of c_i) for analysis/align_scores.py
and every c_i with its target word for analysis/reweighting.py.

Input: SimMIA records.jsonl files from the baseline run
(--sampling relative_word_by_word). Records without semantic fields are
post-processed here with process_relative_word_data and cached next to the input.

usage: python analysis/property_signals.py \
           --records results/simmia/*/records.jsonl --out results/property_signals
"""
import argparse, json, math, re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from pamia.utils import extract_first_word

URL_RE = re.compile(r"(https?://|www\.|[\w.-]+\.(?:com|org|net|io|ai|edu|gov|co|dev)(?:/|$))", re.I)
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
HEX_RE = re.compile(r"^(?:0x)?[0-9a-f]{6,}$|^0b[01]+$", re.I)
VERSION_RE = re.compile(r"^(?:v)?\d+(?:\.\d+){1,3}(?:[-_a-z0-9.]*)$", re.I)
CAMEL_RE = re.compile(r"^[a-z]+(?:[A-Z][A-Za-z0-9]*)+$")
SNAKE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+$")
KEBAB_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*-[A-Za-z0-9-]+$")
CODE_OP_RE = re.compile(r"(::|->|=>|==|!=|<=|>=|\+\+|--|&&|\|\||\\|/|\.{2,})")
MATH_RE = re.compile(r"[=+\-*/^<>±×÷√∑∏∞≈≠≤≥∂∫]")
NUM_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$")
EPS = 1e-12


def word(raw):
    """Target word: first NLTK token, or the whole unit when it contains an apostrophe."""
    s = (raw or "").strip()
    return s if "'" in s else extract_first_word(raw or "")


def surface(raw):
    """Fine-grained property label used in Table 6."""
    w = word(raw)
    if not w:
        return "empty"
    if URL_RE.search(w) or EMAIL_RE.fullmatch(w):
        return "url_path_email"
    if HEX_RE.fullmatch(w):
        return "hex_hash_like"
    if VERSION_RE.fullmatch(w):
        return "version_like"
    if CAMEL_RE.fullmatch(w) or SNAKE_RE.fullmatch(w) or KEBAB_RE.fullmatch(w) or CODE_OP_RE.search(w):
        return "code_identifier_like"
    ascii_alnum = any(c.isascii() and c.isalnum() for c in w)
    if (NUM_RE.fullmatch(w) or w.isdigit()
            or (any(c.isdigit() for c in w) and MATH_RE.search(w))
            or (MATH_RE.search(w) and not ascii_alnum)):
        return "math_numeric_like"
    if all(not c.isalnum() for c in w):
        return "structural_punctuation"
    if any(not c.isalnum() for c in w):
        return "punctuation_bearing"
    return "ordinary_word"


def pure_numeric(raw):
    """'Numeric' row for WikiMIA: a number written with digits only."""
    w = word(raw)
    if not w or not all(c.isalnum() for c in w):
        return False
    if w.isdigit():
        return True
    try:
        return math.isfinite(float(w))
    except ValueError:
        return False


def contributions(r):
    def ws(sim, freq):
        s = (np.asarray(sim, float) + 1) / 2; f = np.asarray(freq, float); m = min(s.size, f.size)
        return float(s[:m] @ f[:m]) if m else 0.0
    n = min(len(r["sem_target"]), len(r["prefix_sem_target"]), len(r["label_results"]))
    c = [-(ws(r["prefix_sem_target"][i], r["prefix_freq_target"][i]) /
           (ws(r["sem_target"][i], r["freq_target"][i]) + EPS)) for i in range(n)]
    return np.nan_to_num(np.asarray(c)), [str(t) for t in r["label_results"][:n]]


def load(path, exact_match_number):
    path = Path(path); cache = path.with_name("records_processed.jsonl")
    src = cache if cache.exists() else path
    recs = [json.loads(l) for l in open(src)]
    if "sem_target" not in recs[0]:
        from types import SimpleNamespace
        from pamia.model import get_embedder
        from pamia.postprocess.process_word import process_relative_word_data
        args = SimpleNamespace(embedding_model="sentence-transformers/all-MiniLM-L6-v2",
                               smoothing=False, exact_match_number=exact_match_number)
        emb = get_embedder(0, args)
        recs = [process_relative_word_data(0, args, emb, r) for r in recs]
        with open(cache, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
    return recs


def auc_of(y, s):
    y, s = np.asarray(y), np.asarray(s)
    ok = np.isfinite(s)
    return roc_auc_score(y[ok], s[ok]) * 100 if len(set(y[ok])) == 2 else np.nan, int(ok.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="+", required=True)
    ap.add_argument("--out", default="results/property_signals")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    prop_rows, pos_rows, passage_rows, token_rows = [], [], [], []
    for p in a.records:
        recs = load(p, exact_match_number="dm_mathematics" in p)
        name = recs[0].get("domain") or Path(p).parent.name
        y = [int(r["label"]) for r in recs]
        per = [contributions(r) for r in recs]
        labels = sorted({surface(t) for _, ts in per for t in ts} - {"empty"})
        for lab, fn in [(l, (lambda t, l=l: surface(t) == l)) for l in labels] + [("numeric", pure_numeric)]:
            s = [np.mean(c[m]) if (m := np.array([fn(t) for t in ts], bool)).any() else np.nan for c, ts in per]
            auc, n = auc_of(y, s)
            prop_rows.append(dict(dataset=name, property=lab, auc=auc, passages=n))
        for b in range(10):
            s = []
            for c, _ in per:
                idx = np.minimum((np.arange(1, len(c) + 1) * 10) // max(len(c), 1), 9)
                s.append(np.mean(c[idx == b]) if (idx == b).any() else np.nan)
            auc, n = auc_of(y, s)
            pos_rows.append(dict(dataset=name, interval=f"{10*b}-{10*b+10}%", auc=auc, passages=n))
        token_rows += [dict(dataset=name, idx=i, position=k, target_raw=t, contribution=float(v))
                       for i, (c, ts) in enumerate(per) for k, (v, t) in enumerate(zip(c, ts))]
        passage_rows += [dict(dataset=name, idx=i, label=yi, simmia=float(np.mean(c)))
                         for i, (yi, (c, _)) in enumerate(zip(y, per))]
        auc, _ = auc_of(y, [np.mean(c) for c, _ in per])
        prop_rows.append(dict(dataset=name, property="all", auc=auc, passages=len(y)))
    P, Q = pd.DataFrame(prop_rows), pd.DataFrame(pos_rows)
    pd.DataFrame(passage_rows).to_csv(out / "simmia_passage_scores.csv", index=False)
    pd.DataFrame(token_rows).to_csv(out / "simmia_word_contributions.csv.gz", index=False)
    P.to_csv(out / "property_auc.csv", index=False); Q.to_csv(out / "position_auc.csv", index=False)
    print(P.pivot(index="property", columns="dataset", values="auc").round(1).to_string())
    print(Q.pivot(index="interval", columns="dataset", values="auc").round(1).to_string())


if __name__ == "__main__":
    main()
