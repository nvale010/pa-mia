"""Align per-passage scores of SimMIA, SaMIA, PETAL and the target model's NLL.

All four are keyed by the passage's index in the benchmark file of its dataset;
the passage hash (SHA-256 of its text) comes from the NLL output, and labels must agree. Only passages
with all four scores are kept. Higher score = member for every column
(petal_scores.csv is already negated; NLL is negated here).

inputs:
  --simmia  results/property_signals/simmia_passage_scores.csv  (dataset, idx, label, simmia)
  --samia   samia_scores.csv   (dataset, idx, label, samia)
  --petal   petal_scores.csv   (dataset, idx, label, petal, ambiguous) from baselines/petal_match.py
  --nll     directory of <dataset>_true_ppl.jsonl from analysis/true_nll.py
usage: python analysis/align_scores.py --simmia ... --samia ... --petal ... --nll results/true_nll
"""
import argparse, json
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--simmia", required=True)
ap.add_argument("--samia", required=True)
ap.add_argument("--petal", required=True)
ap.add_argument("--nll", required=True)
ap.add_argument("--out", default="results/aligned_scores.csv")
a = ap.parse_args()

sim = pd.read_csv(a.simmia)
sam = pd.read_csv(a.samia)
pet = pd.read_csv(a.petal)
if "ambiguous" in pet:  # PETAL record whose text prefix matched several passages
    pet = pet[~pet.ambiguous.astype(bool)]
nll = pd.DataFrame([
    dict(dataset=r["domain"], idx=r["source_record_index"], label_nll=r["label"], hash=r["text_sha256"], true_nll=r["mean_nll"])
    for f in sorted(Path(a.nll).glob("*_true_ppl.jsonl")) for r in map(json.loads, open(f))])

df = (sim.merge(sam[["dataset", "idx", "label", "samia"]], on=["dataset", "idx"], suffixes=("", "_samia"))
         .merge(pet[["dataset", "idx", "label", "petal"]], on=["dataset", "idx"], suffixes=("", "_petal"))
         .merge(nll, on=["dataset", "idx"]))
assert ((df.label == df.label_samia) & (df.label == df.label_petal) & (df.label == df.label_nll)).all(), "label mismatch"
df["true_evidence"] = -df.true_nll
df = df.rename(columns={"dataset": "domain"})[
    ["domain", "idx", "hash", "label", "simmia", "petal", "samia", "true_evidence", "true_nll"]]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(a.out, index=False)
print(df.groupby("domain").size().to_string(), f"\ntotal {len(df)}")
