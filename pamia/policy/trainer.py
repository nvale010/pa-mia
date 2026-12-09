"""Policy over expert actions, trained with pairwise REINFORCE (Section 3.5).

Reliability descriptors are computed out of fold on the policy partition
(Section 3.4). The trainer is called once per cross-fitting split by
pamia.train; it never sees held-out labels.
"""
from pathlib import Path
import copy, random
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

NAMES = ['numeric', 'identifier_word', 'keyword', 'punctuation_operator', 'mixed_other',
         'uniform_simmia', 'hackernews_hierarchy', 'wikipedia_boundary']
ROOT = Path('.')  # checkpoint directory; set by the caller


def auc(y, s):
    return float(roc_auc_score(y, s))


def tpr(y, s):
    f, t, _ = roc_curve(y, s)
    return float(t[f <= .01000000001].max())


class Actor(nn.Module):
 def __init__(self,d,na):
  super().__init__();self.net=nn.Sequential(nn.Linear(d,64),nn.Tanh(),nn.Linear(64,48),nn.Tanh(),nn.Linear(48,na))
 def forward(self,x,mask,temp=1.):
  return F.softmax(self.net(x).masked_fill(mask<.5,-1e8)/temp,dim=-1)

def augment(record,variant):
 r=record.copy();a=np.array(r['actions'],copy=True);m=np.array(r['mask'],copy=True);ctx=np.array(r['context'],copy=True)
 if variant=='joint':
  # Add the original boundary + semantic retained combined score as one optional
  # action, rather than overriding the learned controller prediction with it.
  available=(r['dataset']=='wikipedia_(en)')
  extra=np.array(r['protected'] if available else np.full(len(a),.5),float)[:,None]
  a=np.column_stack([a,extra]);m=np.column_stack([m,np.full(len(a),float(available),dtype=np.float32)])
 # Add *observable*, passage-dependent reliability descriptors; none use labels.
 # OOF label-calibrated components are appended separately below.
 dist=np.abs(a-.5); disagreement=np.abs(a-a[:,[8]])
 feats=np.column_stack([dist,disagreement])
 return dict(r,actions=a,mask=m,context=np.column_stack([ctx,feats]))

def crossfit_reliability(records,splits,seed):
 """Train-only OOF logistic calibration of each available action using action scores.
    Heldout validation and test use a refit on policy-training training fold.
    Returns per-row logit-based confidence as policy *context*, not an action score.
 """
 na=records[0]['actions'].shape[1]
 # no cross-domain oracle: fit a single pooled calibrator per action across datasets
 train_arrays=[];train_targets=[];train_masks=[];rowmap=[]
 for j,(r,(ii,vv)) in enumerate(zip(records,splits)):
  for k in ii: rowmap.append((j,int(k)))
  train_arrays.extend(r['actions'][ii]);train_targets.extend(r['y'][ii]);train_masks.extend(r['mask'][ii])
 A=np.asarray(train_arrays);Y=np.asarray(train_targets);M=np.asarray(train_masks)
 oof=np.zeros((len(Y),na));full=[]
 for j in range(na):
  avail=M[:,j]>.5
  if avail.sum()<40 or len(np.unique(Y[avail]))<2:
   full.append(None);continue
  pos=np.where(avail)[0]; kfold=StratifiedKFold(n_splits=4,shuffle=True,random_state=seed+317+j)
  x=A[pos,j,None]
  for t,v in kfold.split(x,Y[pos]):
   clf=LogisticRegression(C=.3,max_iter=300).fit(x[t],Y[pos[t]])
   oof[pos[v],j]=clf.predict_proba(x[v])[:,1]
  full.append(LogisticRegression(C=.3,max_iter=300).fit(x,Y[pos]))
 values=[]
 for idx,r in enumerate(records):
  v=np.zeros((len(r['y']),na))
  for j,c in enumerate(full):
   if c is not None:
    use=r['mask'][:,j]>.5
    if use.any():v[use,j]=c.predict_proba(r['actions'][use,j,None])[:,1]
  values.append(v)
 for n,(j,k) in enumerate(rowmap):values[j][k,:]=oof[n]
 # Estimated confidence and disagreement to observed score. No Y on val/test.
 return [np.column_stack([np.abs(v-.5),np.abs(v-r['actions'])]) for r,v in zip(records,values)]

def run(recs,seed,variant,epochs=50,lr=.0015):
 tr=[augment(r,variant) for r in recs if r['seed']==seed and r['split']=='policy_train']
 te=[augment(r,variant) for r in recs if r['seed']==seed and r['split']=='heldout_test']
 splits=[train_test_split(np.arange(len(z['y'])),test_size=.25,random_state=seed+77,stratify=z['y']) for z in tr]
 # OOF reliability descriptors are learned on only training-side observations.
 if variant in ('reliability','joint'):
  extras=crossfit_reliability(tr+te,splits+[ (np.array([],dtype=int),np.array([],dtype=int)) for z in te],seed)
  for r,ext in zip(tr+te,extras):r['context']=np.column_stack([r['context'],ext])
 scaler=StandardScaler().fit(np.concatenate([r['context'][s[0]] for r,s in zip(tr,splits)]))
 def prep(r,ii):
  X=np.clip(np.nan_to_num(scaler.transform(r['context'][ii]),nan=0,posinf=0,neginf=0),-5,5)
  return (torch.from_numpy(X).float(),torch.from_numpy(r['actions'][ii]).float(),torch.from_numpy(r['mask'][ii]).float(),torch.from_numpy(r['y'][ii]).float())
 train=[prep(z,s[0]) for z,s in zip(tr,splits)];val=[prep(z,s[1]) for z,s in zip(tr,splits)]
 torch.manual_seed(seed);random.seed(seed);rng=np.random.default_rng(seed);torch.set_num_threads(1)
 actor=Actor(train[0][0].shape[1],tr[0]['actions'].shape[1]);opt=torch.optim.AdamW(actor.parameters(),lr=lr,weight_decay=.01)
 best=-1;state=copy.deepcopy(actor.state_dict());bestep=0;stale=0;hist=[]
 for ep in range(epochs):
  actor.train()
  for j in rng.permutation(len(train)):
   X,A,M,Y=train[j];yp=np.flatnonzero(Y.numpy()>0);yn=np.flatnonzero(Y.numpy()==0)
   if len(yp)==0 or len(yn)==0:continue
   pos=rng.choice(yp,128,replace=True);neg=rng.choice(yn,128,replace=True)
   p=actor(X[pos],M[pos]);n=actor(X[neg],M[neg])
   dp=torch.distributions.Categorical(p);dn=torch.distributions.Categorical(n)
   cp1=dp.sample();cp2=dp.sample();cn1=dn.sample();cn2=dn.sample()
   sp=.5*(A[pos].gather(1,cp1[:,None]).squeeze(1)+A[pos].gather(1,cp2[:,None]).squeeze(1))
   sn=.5*(A[neg].gather(1,cn1[:,None]).squeeze(1)+A[neg].gather(1,cn2[:,None]).squeeze(1))
   with torch.no_grad():
    base=torch.sigmoid(7*((p*A[pos]).sum(1)-(n*A[neg]).sum(1)))
    adv=torch.sigmoid(7*(sp-sn))-base
   lp=dp.log_prob(cp1)+dp.log_prob(cp2)+dn.log_prob(cn1)+dn.log_prob(cn2)
   loss=-(lp*adv).mean()-.004*(dp.entropy()+dn.entropy()).mean()
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(actor.parameters(),3);opt.step()
  if ep%2==0:
   actor.eval();vals=[]
   with torch.no_grad():
    for X,A,M,Y in val: vals.append(auc(Y.numpy(),(actor(X,M)*A).sum(1).numpy()))
   macro=float(np.mean(vals));hist.append(dict(seed=seed,variant=variant,epoch=ep,macro_val_auc=macro))
   if macro>best+1e-5:best=macro;state=copy.deepcopy(actor.state_dict());bestep=ep;stale=0
   else:stale+=1
   if stale>=12:break
 actor.load_state_dict(state);actor.eval();res=[];pred=[];routing=[]
 with torch.no_grad():
  for r in te:
   X,A,M,Y=prep(r,np.arange(len(r['y'])));w=actor(X,M).numpy();sc=(w*A.numpy()).sum(1);y=Y.numpy()
   res.append(dict(seed=seed,variant=variant,dataset=r['dataset'],auc=auc(y,sc),tpr=tpr(y,sc),retained_auc=auc(y,r['protected']),best_epoch=bestep,val_auc=best))
   for i,idx in enumerate(r['ids']):pred.append(dict(seed=seed,variant=variant,dataset=r['dataset'],passage_id=int(idx),label=int(y[i]),score=float(sc[i]),protected=float(r['protected'][i])))
   names=NAMES[:8]+['all8_supervised']+(['boundary_plus_all8'] if variant=='joint' else [])
   for k,name in enumerate(names):routing.append(dict(seed=seed,variant=variant,dataset=r['dataset'],action=name,mean_weight=float(w[:,k].mean()),top_fraction=float((w.argmax(1)==k).mean())))
 torch.save(dict(seed=seed,variant=variant,state_dict=state,scaler_mean=scaler.mean_,scaler_scale=scaler.scale_,best_epoch=bestep,actions=names),ROOT/f'{variant}_seed{seed}.pt')
 return res,pred,routing,hist
