"""Learned alternatives on the same experts and folds (Section 4.3, Table 9).

Fixed property weights, all-8 logistic regression, stacked logistic regression,
and gates trained on the seven general experts. Writes
results/main_fold_results.csv and results/main_predictions_seed0.csv.
usage: python experiments/learned_alternatives.py [--seeds 0 1 2]
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); ap.add_argument('--out',default='results')
A=ap.parse_args(); os.makedirs(A.out,exist_ok=True)
SEEDS=A.seeds; rows=[]; keep=[]
for d in DOMS:
    g=G[d]; X,U,y,m,n=g['X'],g['U'],g['y'],g['m'],g['n']
    for f,(tv,te) in enumerate(folds(y)):
        c,w,_=best_cfg(m[tv],n[tv],y[tv])  # heuristic: best single-category multiplier on training folds
        base={'SimMIA (native)':g['native'][te],'Fixed heuristic weights':reweight(m[te],n[te],0 if c is None else c,w)}
        for s in SEEDS:
            fit,pt=train_test_split(tv,test_size=.28,stratify=y[tv],random_state=13+f+120+100*s)
            ms=fit_experts(X,U,y,fit); At=actions(ms,X[pt],U[pt]); Ae=actions(ms,X[te],U[te]); seed=13000+f+1000*s
            stack=LogisticRegression(C=1.0,max_iter=1000).fit(np.log(At/(1-At)),y[pt])
            sc={**base,
                'All-8 logistic regression':Ae[:,6],
                'Stacked LR over experts':stack.predict_proba(np.log(Ae/(1-Ae)))[:,1],
                'Equal-weight experts':Ae.mean(1),
                'Supervised gate (BCE)':score(train(X[pt],y[pt],At,seed,'gate_bce'),X[te],Ae),
                'Supervised gate (pairwise rank)':score(train(X[pt],y[pt],At,seed,'gate_rank'),X[te],Ae),
                'RL policy, no passage context':score(train(X[pt],y[pt],At,seed,'rl',no_ctx=True),X[te],Ae),
                'RL policy (PA-MIA)':score(train(X[pt],y[pt],At,seed,'rl'),X[te],Ae)}
            for k,v in sc.items():
                rows.append(dict(dataset=d,fold=f,seed=s,method=k,auc=roc_auc_score(y[te],v),tpr1=tpr1(y[te],v)))
                if s==0: keep+= [dict(dataset=d,fold=f,passage_id=int(g['pid'][i]),label=int(y[i]),method=k,score=float(v[j])) for j,i in enumerate(te)]
            if s==0: keep+=[dict(dataset=d,fold=f,passage_id=int(g['pid'][i]),label=int(y[i]),method='calibrated_uniform',score=float(Ae[j,5])) for j,i in enumerate(te)]
    print('done',d,flush=True)
pd.DataFrame(rows).to_csv(f'{A.out}/main_fold_results.csv',index=False); pd.DataFrame(keep).to_csv(f'{A.out}/main_predictions_seed0.csv',index=False)
r=pd.DataFrame(rows); print(r.groupby(['dataset','method']).auc.mean().unstack().round(3).T.to_string())
