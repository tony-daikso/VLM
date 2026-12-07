import sys,time,warnings,numpy as np,pandas as pd
sys.path.insert(0,"/mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/head")
from common import *
from joblib import Parallel,delayed
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.decomposition import PCA
warnings.filterwarnings("ignore")
FINAL=len(sys.argv)>1 and sys.argv[1]=="final"   # val computed only when final (chosen schemes)
only=sys.argv[2].split(",") if len(sys.argv)>2 else None
ids,X,Mk,tm,lab,fo,split,sub,cov=load()
y=lab.y_cs.values.astype(float);N=len(ids)
tr=(split=="train")&~np.isnan(y);va=(split=="val")&~np.isnan(y)
print("loaded",X.shape,tr.sum(),va.sum(),flush=True)
def toks(group,unit=None,units=None):
    m=(tm.group==group)
    if unit is not None:m&=(tm.unit==unit)
    if units is not None:m&=tm.unit.isin(units)
    return np.where(m)[0]
def flat(ix):   # flatten tokens, absent -> nan
    x=X[:,ix].astype(np.float32);x[~Mk[:,ix]]=np.nan;return x.reshape(N,-1)
def pool(ix,by):  # mean+max over tokens sharing key within ix
    x=X[:,ix].astype(np.float32);m=Mk[:,ix];key=tm.loc[ix,by].astype(str).agg("|".join,axis=1).values if len(by)>1 else tm.loc[ix,by[0]].astype(str).values
    outs=[]
    for k in pd.unique(key):
        j=np.where(key==k)[0];xx=x[:,j];mm=m[:,j][...,None]
        cnt=mm.sum(1);mean=(xx*mm).sum(1)/np.maximum(cnt,1);mx=np.where(mm,xx,-np.inf).max(1);mx[cnt[:,0]==0]=np.nan;mean[cnt[:,0]==0]=np.nan
        outs+= [mean,mx]
    return np.concatenate(outs,1)
class LR:
    def __init__(s,C=0.01,cw="balanced",pen="l2",down=0,bag=1):s.C,s.cw,s.pen,s.down,s.bag=C,cw,pen,down,bag
    def fit(s,Xa,ya):
        s.mu=np.nanmean(Xa,0);s.mu=np.nan_to_num(s.mu);Z=np.where(np.isnan(Xa),s.mu,Xa);s.sd=Z.std(0)+1e-6
        Z=np.clip((Z-s.mu)/s.sd,-8,8);rng=np.random.RandomState(0);s.ms=[]
        for b in range(s.bag):
            idx=np.arange(len(ya))
            if s.down:
                pos=np.where(ya==1)[0];neg=np.where(ya==0)[0];idx=np.r_[pos,rng.choice(neg,min(len(neg),s.down*len(pos)),replace=False)]
            kw=dict(solver="liblinear") if s.pen=="l1" else {}
            s.ms.append(LogisticRegression(C=s.C,penalty=s.pen,class_weight=s.cw,max_iter=300,**kw).fit(Z[idx],ya[idx].astype(int)))
        return s
    def score(s,Xa):
        Z=np.clip((np.where(np.isnan(Xa),s.mu,Xa)-s.mu)/s.sd,-8,8);return np.mean([m.decision_function(Z) for m in s.ms],0)
class HGB:
    def __init__(s,npc=64,**kw):s.npc,s.kw=npc,kw
    def fit(s,Xa,ya):
        s.l=LR().fit(Xa,ya);Z=np.clip((np.where(np.isnan(Xa),s.l.mu,Xa)-s.l.mu)/s.l.sd,-8,8);s.p=PCA(s.npc,random_state=0).fit(Z)
        s.m=HistGradientBoostingClassifier(class_weight="balanced",random_state=0,**s.kw).fit(s.p.transform(Z),ya.astype(int));return s
    def score(s,Xa):
        Z=np.clip((np.where(np.isnan(Xa),s.l.mu,Xa)-s.l.mu)/s.l.sd,-8,8);return s.m.predict_proba(s.p.transform(Z))[:,1]
def oof_scores(F,mk,ytrain=None,fitmask=None):
    """OOF on train (5 folds); if FINAL also val from full-train fit. ytrain: label vector for fitting (nan = excluded)."""
    yy=y if ytrain is None else ytrain;s=np.full(N,np.nan)
    ok=~np.isnan(yy)&(split=="train")
    for k in range(5):
        fit=np.where(ok&(fo!=k))[0];e=np.where((split=="train")&(fo==k))[0]
        s[e]=mk().fit(F[fit],yy[fit]).score(F[e])
    if FINAL:
        v=np.where(split=="val")[0];s[v]=mk().fit(F[np.where(ok)[0]],yy[ok]).score(F[v])
    return s
R=[]
def rep(name,s,note=""):
    a,lo,hi=auc(np.where(tr,y,np.nan),np.where(tr,s,np.nan));r=dict(scheme=name,oof=a,lo=lo,hi=hi,note=note)
    if FINAL:
        a2,l2,h2=auc(np.where(va,y,np.nan),np.where(va,s,np.nan));r.update(val=a2,vlo=l2,vhi=h2)
    R.append(r);np.save(H/f"scores/{name}.npy",s);print({k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()},flush=True)
    pd.DataFrame(R).to_csv(H/("results_final_%s.csv"%(sys.argv[3] if len(sys.argv)>3 else "x") if FINAL else "results_oof_%s.csv"%("_".join(only) if only else "all")),index=False)
def want(g):return only is None or g in only
def zs(s):  # z-score by train OOF stats
    m=np.nanmean(s[tr]);sd=np.nanstd(s[tr]);return (s-m)/sd
def agg(S,name,note=""):
    Z=np.stack([zs(s) for s in S],1)
    rep(name+"_max",Z.max(1),note);rep(name+"_top3",np.sort(Z,1)[:,-3:].mean(1),note);rep(name+"_mean",Z.mean(1),note)
    rep(name+"_nor",np.log1p(-np.prod(1-1/(1+np.exp(-(Z-1.5))),1)+1e-9)*-1,note)
bone=toks("bone3");rib=toks("rib3");pel=toks("ru_pelvis_fx");lum=toks("organ3","lumbar_spine")
if want("A"):   # subsets, pooled mean/max over units per (window,pool)
    for nm,ix in (("bone3",bone),("rib3",rib),("bone3_rib3",np.r_[bone,rib]),("bone3_pelvfx",np.r_[bone,pel]),("all",np.r_[bone,rib,pel])):
        F=pool(ix,["window","pool"])
        for C in (0.003,0.01,0.03):rep(f"A_pool_{nm}_C{C}",oof_scores(F,lambda:LR(C)))
    F=np.c_[flat(lum),pool(bone,["window","pool"])];rep("A_lumorgan+bone3pool_C0.01",oof_scores(F,lambda:LR(0.01)))
    F=flat(lum);
    for C in (0.003,0.01,0.03):rep(f"A_lumorgan_C{C}",oof_scores(F,lambda:LR(C)))
if want("B"):   # per-unit LR + aggregation
    units=[("bone3",u) for u in pd.unique(tm[tm.group=="bone3"].unit)]+[("rib3",u) for u in pd.unique(tm[tm.group=="rib3"].unit)]+[("ru_pelvis_fx",u) for u in pd.unique(tm[tm.group=="ru_pelvis_fx"].unit)]+[("organ3","lumbar_spine")]
    def one(g,u,C=0.01):
        F=flat(toks(g,u));return oof_scores(F,lambda:LR(C))
    for C in [float(c) for c in __import__("os").environ.get("CS","0.01").split(",")]:
        S=Parallel(n_jobs=8)(delayed(one)(g,u,C) for g,u in units)
        res=pd.DataFrame({f"{g}:{u}":auc(np.where(tr,y,np.nan),np.where(tr,s,np.nan),ci=False) for (g,u),s in zip(units,S)},index=["oof"]).T;print(res.round(3).to_string())
        np.save(H/f"scores/B_units_C{C}.npy",np.stack(S,1));res.to_csv(H/f"unit_auc_C{C}.csv")
        agg(S,f"B_unit_C{C}")
        agg([s for (g,u),s in zip(units,S) if g!="ru_pelvis_fx"],f"B_unitnopel_C{C}")
        Zs=np.stack([zs(s) for s in S],1);nm_=[f"{g}:{u}" for g,u in units]
        sel_=lambda f:[i for i,n in enumerate(nm_) if f(n)]
        rep("B_mean_no_rib3",Zs[:,sel_(lambda n:not n.startswith("rib3"))].mean(1),"select by OOF")
        rep("B_mean_bone3_lum",Zs[:,sel_(lambda n:n.startswith("bone3") or n.startswith("organ3"))].mean(1),"select by OOF")
        # stacker (approx: unit OOF scores of other folds came from models that saw this fold -> mild optimism)
        Z=np.stack([zs(s) for s in S],1)
        st=np.full(N,np.nan)
        for k in range(5):
            fit=np.where(tr&(fo!=k))[0];e=np.where((split=="train")&(fo==k))[0];st[e]=LR(0.1).fit(Z[fit],y[fit]).score(Z[e])
        rep("B_unit_stackLR(approx)",st,"mild optimistic")
if want("E"):   # subtype heads
    def subhead(name,ix,by,col):
        F=pool(ix,by);yy=y.copy();bad=(y==1)&~sub[col].values;yy[bad]=np.nan
        s=oof_scores(F,lambda:LR(0.01),ytrain=yy);rep("E_head_"+name,s,f"pos={int(((y==1)&sub[col].values&tr).sum())}");return s
    bv=toks("bone3",units=[f"T{i}" for i in range(8,13)]+[f"L{i}" for i in range(1,6)])
    br=np.r_[toks("rib3"),toks("bone3",units=["ribs_left","ribs_right"])]
    bp=np.r_[toks("bone3",units=["sacrum","hip_left","hip_right","femur_left","femur_right"]),pel]
    allb=np.r_[bone,rib,pel]
    # pool over units: key = window,pool for bone/rib ; pelvis_fx mixes windows w*, so key by (window,pool)
    sv=subhead("vert",bv,["window","pool"],"vert");sr=subhead("rib",br,["window","pool"],"rib")
    sp=subhead("pelvis",bp,["window","pool"],"pelvis");so=subhead("other",allb,["window","pool"],"other")
    agg([sv,sr,sp,so],"E_sub4");agg([sv,sr,sp],"E_sub3")
if want("C"):   # imbalance / L1 / HGB on pooled bone+rib
    F=pool(np.r_[bone,rib],["window","pool"])
    rep("C_pool_L2_C0.01",oof_scores(F,lambda:LR(0.01)),"mean/max-over-units pooled bone+rib")
    rep("C_pool_L2_C0.003",oof_scores(F,lambda:LR(0.003)))
    rep("C_pool_L2_C0.03",oof_scores(F,lambda:LR(0.03)))
    rep("C_pool_L1_C0.03",oof_scores(F,lambda:LR(0.03,pen="l1")))
    rep("C_pool_noCW",oof_scores(F,lambda:LR(0.01,cw=None)))
    rep("C_pool_down5x3",oof_scores(F,lambda:LR(0.01,cw=None,down=5,bag=3)))
    rep("C_pool_HGB_pca64",oof_scores(F,lambda:HGB(64,max_iter=200,learning_rate=0.05,max_depth=3)))
    Fc=np.c_[F,cov];rep("C_pool_L2_cov",oof_scores(Fc,lambda:LR(0.01)),"age/sex/contrast appended")
