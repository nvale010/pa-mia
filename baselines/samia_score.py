"""SaMIA scores (ROUGE-1 over 10 sampled continuations) from the toolkit's SaMIA records.
Reads $SAMIA_DIR (default results/samia), writes results/samia_scores.csv."""
import json, glob, os, re, sys, numpy as np, pandas as pd
SAMIA_DIR=os.environ.get("SAMIA_DIR","results/samia")
from collections import Counter
from sklearn.metrics import roc_auc_score
def ngrams(s,n): return zip(*[s[i:] for i in range(n)])
def rouge1(c,r):
    if not c or not r: return 0
    o=Counter(ngrams(r,1))&Counter(ngrams(c,1)); return sum(o.values())/len(r)
def score(rec):
    ref=rec["suffix"].split(); pl=len([w for w in rec["prefix"].split(" ") if w!=""])
    s=[]
    for cand in rec["sample_results"]:
        t=re.sub(r"<\|endoftext\|>","",cand); w=[x for x in t.split(" ") if x!=""][pl:]
        s.append(rouge1(w,ref))
    return float(np.mean(s)) if s else 0.0
dirs={"WikiMIA_length32":"WikiMIA/WikiMIA_length32","arxiv":"arxiv","dm_mathematics":"dm_mathematics","github":"github","hackernews":"hackernews","pile_cc":"pile_cc","pubmed_central":"pubmed_central","wikipedia_(en)":"wikipedia_(en)"}
rows=[]
for d,sub in dirs.items():
    f=[p for p in glob.glob(SAMIA_DIR+"/**/records.jsonl",recursive=True) if ("/"+sub.split("/")[-1]+"/") in p and p.endswith("/7/records.jsonl")]
    assert len(f)==1,(d,f)
    fd=[json.loads(l) for l in open(f[0].replace("records.jsonl","full_dataset.jsonl"))]
    R=[json.loads(l) for l in open(f[0])]
    same=all(a["input"]==b["input"] for a,b in zip(fd,R)) and len(fd)==len(R)
    sc=[score(r) for r in R]; y=[int(r["label"]) for r in R]
    print(f"{d:18s} n={len(R)} order_matches_full_dataset={same} SaMIA AUC={roc_auc_score(y,sc):.3f}")
    for i,(r,s) in enumerate(zip(R,sc)): rows.append(dict(dataset=d,idx=i,label=int(r["label"]),samia=s,text=r["input"][:300]))
pd.DataFrame(rows).to_csv("results/samia_scores.csv",index=False)
