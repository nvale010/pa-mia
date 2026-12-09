"""Domain specificity of property weights (Section 4.6, Table 11).

Heuristic weights (best single-category multiplier) and the learned policy are
selected or trained on one dataset and applied to each of the others.
usage: python experiments/domain_specificity.py  -> results/transfer_results.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
os.makedirs('results',exist_ok=True)
rows=[]
# (a) heuristic fixed weights: best single-category multiplier chosen on the whole source domain, applied to target
cfg={d:best_cfg(G[d]['m'],G[d]['n'],G[d]['y']) for d in DOMS}
for s in DOMS:
    c,w,_=cfg[s]
    for t in DOMS:
        g=G[t]; a=roc_auc_score(g['y'],reweight(g['m'],g['n'],0 if c is None else c,w))
        rows.append(dict(kind='heuristic',source=s,target=t,auc=a,cfg=f"{CATS[c] if c is not None else 'neutral'} x{w}"))
# (b) learned PA-MIA policy (experts + RL) trained on source, applied to target without target labels
for s in DOMS:
    g=G[s]; X,U,y=g['X'],g['U'],g['y']
    for f,(tv,te) in enumerate(folds(y)):
        fit,pt=train_test_split(tv,test_size=.28,stratify=y[tv],random_state=13+f+120)
        ms=fit_experts(X,U,y,fit); At=actions(ms,X[pt],U[pt]); mod=train(X[pt],y[pt],At,13000+f,'rl')
        for t in DOMS:
            h=G[t]
            if t==s: a=roc_auc_score(y[te],score(mod,X[te],actions(ms,X[te],U[te])))
            else: a=roc_auc_score(h['y'],score(mod,h['X'],actions(ms,h['X'],h['U'])))
            rows.append(dict(kind='learned',source=s,target=t,fold=f,auc=a))
    print('done',s,flush=True)
pd.DataFrame(rows).to_csv('results/transfer_results.csv',index=False)
for d,c in cfg.items(): print(d, CATS[c[0]] if c[0] is not None else 'neutral', c[1], round(c[2],4))
