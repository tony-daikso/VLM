"""Attention-MIL over per-unit tokens (bone3+rib3+pelvis_fx+lumbar, 295 tokens). Confounder-balanced negative sampling (propensity on age/sex/contrast
-> sample negatives to match positive propensity distribution each epoch), per-case residual normalisation of tokens (subtract case mean token).
args: mode(oof|final) tag [--nobal] [--nores]"""
import sys,time,numpy as np,torch,torch.nn as nn
sys.path.insert(0,"/mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/head")
from common import *
from sklearn.linear_model import LogisticRegression
mode,tag=sys.argv[1],sys.argv[2];BAL="--nobal" not in sys.argv;RES="--nores" not in sys.argv
EP=int(dict(a.split("=") for a in sys.argv if a.startswith("ep=")).get("ep",12))
ids,X,Mk,tm,lab,fo,split,sub,cov=load();y=lab.y_cs.values.astype(float);N=len(ids)
dev="cuda";torch.manual_seed(0);np.random.seed(0)
Xt=torch.from_numpy(X).to(dev);Mt=torch.from_numpy(Mk).to(dev)   # fp16 on GPU

cvz=(cov-np.nanmean(cov,0))/np.nanstd(cov,0);cvz=np.nan_to_num(cvz)
class Net(nn.Module):
    def __init__(s,D=448,T=295,h=128):
        super().__init__();s.ln=nn.LayerNorm(D);s.p=nn.Sequential(nn.Dropout(0.3),nn.Linear(D,h),nn.GELU());s.pe=nn.Parameter(torch.zeros(T,h))
        s.a=nn.Sequential(nn.Linear(h,64),nn.Tanh(),nn.Linear(64,1));s.o=nn.Linear(h,1)
    def forward(s,x,m):
        h=s.p(s.ln(x))+s.pe;a=s.a(h).squeeze(-1).masked_fill(~m,-1e4);w=torch.softmax(a,1)
        return s.o((w.unsqueeze(-1)*h).sum(1)).squeeze(-1)
def prep(idx):
    x=Xt[idx].float();m=Mt[idx]
    if RES:
        mm=m.unsqueeze(-1).float();mean=(x*mm).sum(1,keepdim=True)/mm.sum(1,keepdim=True).clamp(min=1);x=x-mean
    return x,m
def propensity(fit):
    lr=LogisticRegression(C=1.0,max_iter=300).fit(cvz[fit],y[fit].astype(int));return lr.predict_proba(cvz)[:,1]
def train(fit):
    net=Net().to(dev);opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-2)
    pos=fit[y[fit]==1];neg=fit[y[fit]==0]
    if BAL:
        pr=propensity(fit);# weight negatives so that their propensity distribution matches positives (density ratio via 10 bins)
        bins=np.quantile(pr[fit],np.linspace(0,1,11));bi=np.clip(np.digitize(pr,bins[1:-1]),0,9)
        pp=np.bincount(bi[pos],minlength=10)/len(pos);pn=np.bincount(bi[neg],minlength=10)/len(neg);wt=(pp/np.maximum(pn,1e-6))[bi[neg]];wt/=wt.sum()
    else:wt=None
    nb=int(len(pos)*3)  # negatives per epoch: 3x positives (balanced draw), different each epoch
    t0=time.time()
    for ep in range(EP):
        net.train();ng=np.random.choice(neg,nb,replace=False,p=wt) if BAL else np.random.choice(neg,nb,replace=False)
        ix=np.random.permutation(np.r_[pos,ng])
        for b in range(0,len(ix),64):
            j=ix[b:b+64];x,m=prep(torch.from_numpy(j).to(dev));l=nn.functional.binary_cross_entropy_with_logits(net(x,m),torch.from_numpy(y[j]).float().to(dev),pos_weight=torch.tensor(1.0 if False else 1.0,device=dev))
            opt.zero_grad();l.backward();opt.step()
    return net,time.time()-t0
@torch.no_grad()
def score(net,e):
    net.eval();o=[]
    for b in range(0,len(e),256):
        x,m=prep(torch.from_numpy(e[b:b+256]).to(dev));o.append(net(x,m).float().cpu().numpy())
    return np.concatenate(o)
s=np.full(N,np.nan);ok=(split=="train")&~np.isnan(y)
for k in range(5):
    fit=np.where(ok&(fo!=k))[0];e=np.where((split=="train")&(fo==k))[0]
    net,t=train(fit);s[e]=score(net,e);print("fold",k,"train s",round(t,1),flush=True)
trm=(split=="train")&~np.isnan(y)
a,lo,hi=auc(np.where(trm,y,np.nan),np.where(trm,s,np.nan));print(tag,"OOF",round(a,4),round(lo,4),round(hi,4),flush=True)
if mode=="final":
    nets=[train(np.where(ok)[0])[0] for _ in range(1)]
    v=np.where(split=="val")[0];s[v]=np.mean([score(n,v) for n in nets],0);vm=(split=="val")&~np.isnan(y)
    a,lo,hi=auc(np.where(vm,y,np.nan),np.where(vm,s,np.nan));print(tag,"VAL",round(a,4),round(lo,4),round(hi,4))
np.save(H/f"scores/MIL_{tag}.npy",s)
