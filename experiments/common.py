"""Shared helpers for the offline experiments (Sections 4.3-4.8).

All experiments read features.csv, one row per passage with the eight
property means and counts, SimMIA's score and the label (see export_features.py).
"""
import copy, os, numpy as np, pandas as pd, torch
from torch import nn
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
torch.set_num_threads(1)
CATS=['identifier_word','numeric','mixed_other','keyword','string_quote','comment_marker','punctuation_operator','whitespace_newline']
POLICY=['numeric','identifier_word','keyword','punctuation_operator','mixed_other']
DOMS=['WikiMIA_length32','arxiv','dm_mathematics','github','hackernews','pile_cc','pubmed_central','wikipedia_(en)']
FEATURES=os.environ.get('PAMIA_FEATURES','results/features.csv')
df=pd.read_csv(FEATURES) if os.path.exists(FEATURES) else None
def prep(g):
    g=g.sort_values('passage_id')
    means=np.column_stack([np.where(g[c+'_count'].to_numpy()>0,g[c+'_mean'],g.uniform_log) for c in CATS])
    counts=np.log1p(g[[c+'_count' for c in CATS]].to_numpy(float))
    X=np.column_stack([means,counts,np.log1p(g.n_positions.to_numpy(float))])
    raw_m=g[[c+'_mean' for c in CATS]].fillna(0).to_numpy(float); raw_n=g[[c+'_count' for c in CATS]].fillna(0).to_numpy(float)
    return dict(X=X,U=g[['uniform_raw']].to_numpy(float),y=g.label.to_numpy(int),m=raw_m,n=raw_n,native=g.uniform_raw.to_numpy(float),pid=g.passage_id.to_numpy())
G={d:prep(df[df.dataset==d]) for d in DOMS} if df is not None else {}
def folds(y): return list(StratifiedKFold(5,shuffle=True,random_state=13).split(np.zeros(len(y)),y))
def lr(): return make_pipeline(SimpleImputer(strategy='constant',fill_value=0),StandardScaler(),LogisticRegression(C=.1,max_iter=1000))
def fit_experts(X,U,y,idx):
    e=[lr().fit(X[np.ix_(idx,[CATS.index(c),8+CATS.index(c)])],y[idx]) for c in POLICY]
    return e,lr().fit(U[idx],y[idx]),lr().fit(X[idx],y[idx])
def actions(m,X,U):
    e,un,a8=m
    P=np.column_stack([e[j].predict_proba(X[:,[CATS.index(c),8+CATS.index(c)]])[:,1] for j,c in enumerate(POLICY)]+[un.predict_proba(U)[:,1],a8.predict_proba(X)[:,1]])
    return np.clip(P,1e-5,1-1e-5)
def context(X,A): return np.column_stack([X,A,np.abs(A-.5),np.abs(A-A[:,[-1]]),A.std(1),A.max(1)-A.min(1)])
class Actor(nn.Module):
    def __init__(s,d,k=7): super().__init__(); s.net=nn.Sequential(nn.Linear(d,64),nn.Tanh(),nn.Linear(64,48),nn.Tanh(),nn.Linear(48,k))
    def forward(s,x): return torch.softmax(s.net(x),-1)
def _prep(X,A,Y,seed,no_ctx):
    it,iv=train_test_split(np.arange(len(Y)),test_size=.25,stratify=Y,random_state=seed+77)
    cx=context(X,A)
    if no_ctx: cx=np.zeros((len(Y),1))
    sc=StandardScaler().fit(cx[it]); xx=torch.from_numpy(np.clip(np.nan_to_num(sc.transform(cx)),-5,5)).float()
    return it,iv,sc,xx,torch.tensor(A,dtype=torch.float32)
def _val(net,xx,aa,iv,Y):
    net.eval()
    with torch.no_grad(): v=(net(xx[iv])*aa[iv]).sum(1).numpy()
    return roc_auc_score(Y[iv],v)
def train(X,Y,A,seed,kind='rl',no_ctx=False):
    it,iv,sc,xx,aa=_prep(X,A,Y,seed,no_ctx); Y=np.asarray(Y)
    torch.manual_seed(seed); rng=np.random.default_rng(seed); net=Actor(xx.shape[1],A.shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01); best=-1; bs=copy.deepcopy(net.state_dict()); stale=0
    yt=torch.tensor(Y,dtype=torch.float32)
    for ep in range(44):
        net.train()
        pp=rng.choice(it[Y[it]==1],128,replace=True); nn_=rng.choice(it[Y[it]==0],128,replace=True)
        if kind=='rl':
            p=net(xx[pp]); n=net(xx[nn_]); dp=torch.distributions.Categorical(p); dn=torch.distributions.Categorical(n)
            a1,a2,b1,b2=dp.sample(),dp.sample(),dn.sample(),dn.sample()
            sp=.5*(aa[pp].gather(1,a1[:,None]).squeeze(1)+aa[pp].gather(1,a2[:,None]).squeeze(1))
            sn=.5*(aa[nn_].gather(1,b1[:,None]).squeeze(1)+aa[nn_].gather(1,b2[:,None]).squeeze(1))
            with torch.no_grad(): adv=torch.sigmoid(7*(sp-sn))-torch.sigmoid(7*((p*aa[pp]).sum(1)-(n*aa[nn_]).sum(1)))
            loss=-((dp.log_prob(a1)+dp.log_prob(a2)+dn.log_prob(b1)+dn.log_prob(b2))*adv).mean()-.004*(dp.entropy()+dn.entropy()).mean()
        elif kind=='gate_bce':
            pred=(net(xx[it])*aa[it]).sum(1).clamp(1e-5,1-1e-5); loss=nn.functional.binary_cross_entropy(pred,yt[it])
        elif kind=='gate_rank':
            sp=(net(xx[pp])*aa[pp]).sum(1); sn=(net(xx[nn_])*aa[nn_]).sum(1); loss=nn.functional.softplus(-7*(sp-sn)).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),3); opt.step()
        if ep%2==0:
            ac=_val(net,xx,aa,iv,Y)
            if ac>best+1e-5: best=ac; bs=copy.deepcopy(net.state_dict()); stale=0
            else: stale+=1
            if stale>=12: break
    net.load_state_dict(bs); return net,sc,no_ctx
@torch.no_grad()
def score(model,X,A):
    net,sc,no_ctx=model; cx=np.zeros((len(A),1)) if no_ctx else context(X,A)
    xx=torch.from_numpy(np.clip(np.nan_to_num(sc.transform(cx)),-5,5)).float(); net.eval()
    return (net(xx)*torch.tensor(A,dtype=torch.float32)).sum(1).numpy()
def reweight(m,n,c,w):
    W=np.ones(8); W[c]=w; num=(n*W*m).sum(1); den=(n*W).sum(1); return np.where(den>0,num/np.maximum(den,1e-12),0)
GRID=[(c,w) for c in range(8) for w in (0.25,0.5,2,4,8)]
def best_cfg(m,n,y):
    best=(None,1.0,roc_auc_score(y,reweight(m,n,0,1.0)))
    for c,w in GRID:
        a=roc_auc_score(y,reweight(m,n,c,w))
        if a>best[2]+1e-9: best=(c,w,a)
    return best
def tpr1(y,s):
    f,t,_=roc_curve(y,s); return float(t[f<=0.01+1e-12].max())
