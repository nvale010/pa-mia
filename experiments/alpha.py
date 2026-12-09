"""Interpolation between SimMIA and PA-MIA (Section 4.8, Fig. 3).

score = (1 - alpha) * calibrated SimMIA + alpha * PA-MIA, per held-out fold.
--pamia takes PA-MIA's out-of-fold predictions (dataset, passage_id, label, fold, score);
calibrated SimMIA comes from learned_alternatives.py (method 'calibrated_uniform').
usage: python experiments/alpha.py --pamia results/pamia_predictions.csv
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
ap=argparse.ArgumentParser(); ap.add_argument('--pamia',required=True); ap.add_argument('--alternatives',default='results/main_predictions_seed0.csv'); ap.add_argument('--out',default='results/alpha.csv')
A_=ap.parse_args()
M=pd.read_csv(A_.alternatives); R=pd.read_csv(A_.pamia); al=np.round(np.linspace(0,1,11),2); rows=[]
for d in DOMS:
    u=M[(M.dataset==d)&(M.method=='calibrated_uniform')].set_index('passage_id'); r=R[R.dataset==d].set_index('passage_id').loc[u.index]
    for a in al:
        s=(1-a)*u.score.values+a*r.score.values
        aucs=[roc_auc_score(u.label.values[u.fold.values==k],s[u.fold.values==k]) for k in range(5)]
        rows.append(dict(dataset=d,alpha=a,auc=np.mean(aucs),sd=np.std(aucs,ddof=1)))
pd.DataFrame(rows).to_csv(A_.out,index=False)
print(pd.DataFrame(rows).pivot(index='alpha',columns='dataset',values='auc').round(3).to_string())
