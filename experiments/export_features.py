"""Collect per-dataset features.pkl files (from pamia-train features) into one CSV.

usage: python experiments/export_features.py results/pythia-6.9b/*/features.pkl --out results/features.csv
"""
import argparse, pickle
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("features", nargs="+")
ap.add_argument("--out", default="results/features.csv")
a = ap.parse_args()
KEEP = ["dataset", "passage_id", "label", "n_positions", "uniform_raw", "uniform_log",
        "year_positions", "url_positions"]
CATS = ["identifier_word", "numeric", "mixed_other", "keyword", "string_quote",
        "comment_marker", "punctuation_operator", "whitespace_newline"]
cols = KEEP + [f"{c}_{s}" for c in CATS for s in ("mean", "count")]
frames = []
for path in a.features:
    for dom, entry in pickle.load(open(path, "rb"))["domains"].items():
        frames.append(entry["table"].assign(dataset=dom))
df = pd.concat(frames, ignore_index=True)
df[[c for c in cols if c in df]].sort_values(["dataset", "passage_id"]).to_csv(a.out, index=False)
print(df.groupby("dataset").size().to_string())
