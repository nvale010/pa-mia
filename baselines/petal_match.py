"""Match PETAL's per-passage outputs to benchmark passages (by text prefix) and write
dataset, idx, label, petal (negated: higher = member), ambiguous, example_index.
Reads $SAMIA_DIR (benchmark texts, default results/samia), $PETAL_DIR (default results/petal,
one <name>/records_postprocessed.jsonl per dataset) and results/samia_scores.csv."""
import json, os, re, pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
N=lambda s:" ".join(s.split())
PETAL_DIR=os.environ.get("PETAL_DIR","results/petal"); SAMIA_DIR=os.environ.get("SAMIA_DIR","results/samia")
S=pd.read_csv("results/samia_scores.csv")
# full texts from samia records (text col truncated to 300) -> reload full inputs
import glob, sys
OUT=sys.argv[1] if len(sys.argv)>1 else "results/petal_scores.csv"
full={}
for p in glob.glob(SAMIA_DIR+"/**/7/records.jsonl",recursive=True):
    for d in ["WikiMIA_length32","arxiv","dm_mathematics","github","hackernews","pile_cc","pubmed_central","wikipedia_(en)"]:
        if "/"+d+"/" in p: full[d]=[N(json.loads(l)["input"]) for l in open(p)]
pmap={"WikiMIA":"WikiMIA_length32","arxiv":"arxiv","dm":"dm_mathematics","github":"github","hackernews":"hackernews","pile_cc":"pile_cc","pubmed":"pubmed_central","wikipedia":"wikipedia_(en)"}
rows=[]
for pd_,d in pmap.items():
    R=[json.loads(l) for l in open(f"{PETAL_DIR}/{pd_}/records_postprocessed.jsonl")]
    texts=full[d]; idx={}
    for i,t in enumerate(texts): idx.setdefault(t[:60],[]).append(i)
    hit=0; amb=0
    for r in R:
        q=N(r["input"]); c=[i for i in idx.get(q[:60],[]) if texts[i].startswith(q) or q.startswith(texts[i])]
        ambiguous=len(c)>1
        if len(c)>1:
            c=[i for i in c if int(S[(S.dataset==d)&(S.idx==i)].label.iloc[0])==int(r["label"])] ; amb+=1
        if c:
            hit+=1; rows.append(dict(dataset=d,idx=c[0],label=int(r["label"]),petal=-float(r["pred"]["PETAL"]),ambiguous=ambiguous,example_index=int(r["example_index"])))
    sub=pd.DataFrame([x for x in rows if x["dataset"]==d])
    lab=S.set_index(["dataset","idx"]).label
    ok=all(lab[(d,i)]==l for i,l in zip(sub.idx,sub.label))
    print(f"{d:18s} petal={len(R)} matched={hit} ambiguous={amb} labels_agree={ok} AUC(matched)={roc_auc_score(sub.label,sub.petal):.3f}")
pd.DataFrame(rows).drop_duplicates(["dataset","idx"]).to_csv(OUT,index=False)
