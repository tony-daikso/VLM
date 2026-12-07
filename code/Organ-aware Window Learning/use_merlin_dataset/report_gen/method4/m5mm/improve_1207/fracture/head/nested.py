"""Strict nested validation of per-unit-LR ensemble combination. Outer: 5 folds (folds.csv) on train. For each outer fold k: unit LRs get INNER OOF
(over the other 4 folds) -> pick combination scheme (cross-fitted selection AUC) using inner OOF only -> refit unit LRs on outer-train, score fold k.
Final: scheme picked on full-train 5-fold OOF (B_units_C0.01.npy), val scored once. Writes scores/NESTED_final.csv (study_id,split,score,...)."""
import sys,warnings,numpy as np,pandas as pd
sys.path.insert(0,"/mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/head")
from common import *
from joblib import Parallel,delayed
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
ids,X,Mk,tm,lab,fo,split,sub,cov=load();y=lab.y_cs.values.astype(float);N=len(ids)
tr=(split=="train")&~np.isnan(y);va=(split=="val")&~np.isnan(y)
units=[("bone3",u) for u in pd.unique(tm[tm.group=="bone3"].unit)]+[("rib3",u) for u in pd.unique(tm[tm.group=="rib3"].unit)]+[("ru_pelvis_fx",u) for u in pd.unique(tm[tm.group=="ru_pelvis_fx"].unit)]+[("organ3","lumbar_spine")]
names=[f"{g}:{u}" for g,u in units]
class LR:
    def __init__(s,C=0.01):s.C=C
    def fit(s,Xa,ya):
        s.mu=np.nan_to_num(np.nanmean(Xa,0));Z=np.where(np.isnan(Xa),s.mu,Xa);s.sd=Z.std(0)+1e-6
        s.m=LogisticRegression(C=s.C,class_weight="balanced",max_iter=300).fit(np.clip((Z-s.mu)/s.sd,-8,8),ya.astype(int));return s
    def score(s,Xa):return s.m.decision_function(np.clip((np.where(np.isnan(Xa),s.mu,Xa)-s.mu)/s.sd,-8,8))
def flat(g,u):
    ix=np.where((tm.group==g)&(tm.unit==u))[0];x=X[:,ix].astype(np.float32);x[~Mk[:,ix]]=np.nan;return x.reshape(N,-1)
def task(ui,k):
    g,u=units[ui];F=flat(g,u);inner=np.full(N,np.nan);outer=np.full(N,np.nan)
    ok=tr&(fo!=k)
    for j in range(5):
        if j==k:continue
        fit=np.where(ok&(fo!=j))[0];e=np.where(ok&(fo==j))[0];inner[e]=LR().fit(F[fit],y[fit]).score(F[e])
    e=np.where((split=="train")&(fo==k))[0];outer[e]=LR().fit(F[np.where(ok)[0]],y[ok]).score(F[e])
    return ui,k,inner,outer
res=Parallel(n_jobs=8)(delayed(task)(ui,k) for k in range(5) for ui in range(len(units)))
INN=np.full((5,N,len(units)),np.nan);OUT=np.full((N,len(units)),np.nan)
for ui,k,i,o in res:
    INN[k,:,ui]=i;m=~np.isnan(o);OUT[m,ui]=o[m]
np.save(H/"scores/nested_inner.npy",INN);np.save(H/"scores/nested_outer_units.npy",OUT)
idx=lambda f:np.array([i for i,n in enumerate(names) if f(n)])
SUBS={"mean_all":np.arange(len(names)),"no_rib3":idx(lambda n:not n.startswith("rib3")),"bone3_lum":idx(lambda n:n.startswith("bone3") or n.startswith("organ3"))}
def make(kind,Z,yy,pre=None):
    """return scorer fitted on (Z,yy): Z already z-scored."""
    if kind in SUBS:ix=SUBS[kind];return lambda Zn:Zn[:,ix].mean(1)
    if kind.startswith("w"):
        p=int(kind[1:]);au=np.array([roc_auc_score(yy,Z[:,i]) for i in range(Z.shape[1])]);w=np.maximum(au-.5,0)**p;return lambda Zn:(Zn*w[None]).sum(1)
    if kind=="stack":
        m=LogisticRegression(C=0.1,class_weight="balanced",max_iter=300).fit(Z,yy.astype(int));return lambda Zn:m.decision_function(Zn)
KINDS=["mean_all","no_rib3","bone3_lum","w2","w4","stack"]
def select(S,rows,fr):
    """S: unit scores (N x U) on rows (unit OOF); cross-fitted selection AUC for each kind; returns best kind, scorer, z stats"""
    mu=np.nanmean(S[rows],0);sd=np.nanstd(S[rows],0);Z=(S-mu)/sd;aucs={}
    for kd in KINDS:
        sc=np.full(N,np.nan)
        for j in np.unique(fr[rows]):
            f=rows[fr[rows]!=j];e=rows[fr[rows]==j];sc[e]=make(kd,Z[f],y[f])(Z[e])
        aucs[kd]=roc_auc_score(y[rows],sc[rows])
    best=max(aucs,key=aucs.get);return best,make(best,Z[rows],y[rows]),mu,sd,aucs
nest=np.full(N,np.nan);rec=[]
for k in range(5):
    rows=np.where(tr&(fo!=k))[0];best,sc,mu,sd,aucs=select(INN[k],rows,fo)
    e=np.where((split=="train")&(fo==k))[0];nest[e]=sc((OUT[e]-mu)/sd);rec.append(dict(outer=k,chosen=best,**{"sel_"+a:round(b,4) for a,b in aucs.items()}))
    print(rec[-1],flush=True)
pd.DataFrame(rec).to_csv(H/"nested_choices.csv",index=False)
fixed={}
for kd in KINDS:   # reference: non-nested outer OOF of each fixed scheme, using fold-local z (mean_all etc.)
    pass
a,lo,hi=auc(np.where(tr,y,np.nan),np.where(tr,nest,np.nan));print("NESTED OOF",a,lo,hi,flush=True)
# fixed-scheme reference with same outer unit scores (weights from outer-train OOF only -> still some leak for w/stack; mean_all has none)
Zo=(OUT-np.nanmean(OUT[tr],0))/np.nanstd(OUT[tr],0)
for kd in ["mean_all","no_rib3"]:
    s=SUBS[kd];print("fixed",kd,auc(np.where(tr,y,np.nan),np.where(tr,Zo[:,s].mean(1),np.nan)),flush=True)
# FINAL: pick on full-train 5-fold OOF, val once
U=np.load(H/"scores/B_units_C0.01.npy")   # final run: train OOF + val from full-train fit
rows=np.where(tr)[0];best,sc,mu,sd,aucs=select(U,rows,fo);print("final choice",best,aucs,flush=True)
fin=sc((U-mu)/sd);fin[split=="train"]=fin[split=="train"]   # train rows = OOF-unit based (selection weights fit on same OOF: mild optimistic; nested number above is the unbiased one)
out=pd.DataFrame({"study_id":ids,"split":split,"y_cs":y,"score_final":fin,"score_nested_oof":np.where(split=="train",nest,np.nan),"score_mean_all":((U-mu)/sd).mean(1)})
out.to_csv(H/"scores/NESTED_final.csv",index=False)
a,lo,hi=auc(np.where(va,y,np.nan),np.where(va,fin,np.nan));print("FINAL VAL",best,a,lo,hi)
a,lo,hi=auc(np.where(va,y,np.nan),np.where(va,out.score_mean_all.values,np.nan));print("VAL mean_all(ref)",a,lo,hi)
