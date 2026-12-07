"""Sludge head improvement. Selection by train-OOF only (folds.csv). Val reported once per chosen scheme (--val)."""
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
M5=Path("/mnt/home/tony.tu/Tony/merlin_m4"); OUT=M5/"sludge_improve/head"
sys.path.insert(0,str(M5/"code/m5mm"))
from s5_common import whitelist
from s5b_heads import Head
warnings.filterwarnings("ignore")
fd=M5/"oof5/s5feat"
ids,Fs,Ps=[],[],[]
for p in sorted(fd.glob("part_*of*.npz")):
    z=np.load(p); ids+=list(z["ids"]); Fs.append(z["X"]); Ps.append(z["present"])
F=np.concatenate(Fs); P=np.concatenate(Ps); ids=np.array(ids)
lay=json.load(open(fd/"blocks.json"))["blocks"]
_,sp=whitelist(M5); split=np.array([sp[i] for i in ids])
fo=pd.read_csv(M5/"oof5/folds.csv").set_index("study_id")["fold"].reindex(ids).values
lab=pd.read_csv(M5/"oof5_split/labels/labels_split_trval.csv").set_index("study_id").reindex(ids)
y=lab.y_sludge.values.astype(float)
comb=pd.read_csv(M5/"oof5/scores_trval.csv").set_index("study_id").reindex(ids)
clab=pd.read_csv(M5/"oof5/labels14_trval.csv").set_index("study_id").reindex(ids)
gs=comb["gallstones"].values; ab=comb["surgically_absent_gallbladder"].values
absent_lab=clab["surgically_absent_gallbladder"].values
hu=pd.concat([pd.read_csv(f) for f in sorted((OUT/"hu_parts").glob("part_*.csv"))]).drop_duplicates("study_id").set_index("study_id").reindex(ids)
def blk(names,slot=None):
    cols=[]
    for b in names:
        s0,n=lay[b]["start"],lay[b]["n"]; x=F[:,s0:s0+n].astype(np.float32); x[~P[:,s0:s0+n]]=np.nan
        sl=range(n) if slot is None else slot(lay[b]["slots"])
        cols.append(x[:,list(sl)].reshape(len(ids),-1))
    return np.concatenate(cols,1)
def boot(yy,s,n=1000,seed=0):
    rng=np.random.RandomState(seed); pos=np.where(yy==1)[0]; neg=np.where(yy==0)[0]; v=[]
    for _ in range(n):
        i=np.concatenate([rng.choice(pos,len(pos)),rng.choice(neg,len(neg))]); v.append(roc_auc_score(yy[i],s[i]))
    return np.percentile(v,[2.5,97.5])
def ev(mask,s):
    k=mask&~np.isnan(y)&~np.isnan(s); a=roc_auc_score(y[k],s[k]); lo,hi=boot(y[k],s[k]); return a,lo,hi,int(y[k].sum()),int(k.sum())
tr=(split=="train")&~np.isnan(y); va=split=="val"
class Tab:   # standardised LR on a dense table, NaN->median
    def __init__(s,C): s.C=C
    def fit(s,X,rows):
        s.mm=np.nanmedian(X[rows],0); s.mm=np.nan_to_num(s.mm); Z=np.where(np.isnan(X[rows]),s.mm,X[rows]); s.mu=Z.mean(0); s.sd=Z.std(0)+1e-6
        s.lr=LogisticRegression(C=s.C,max_iter=500,class_weight="balanced").fit(np.clip((Z-s.mu)/s.sd,-8,8),y[rows].astype(int)); return s
    def score(s,X,rows):
        Z=np.where(np.isnan(X[rows]),s.mm,X[rows]); return s.lr.decision_function(np.clip((Z-s.mu)/s.sd,-8,8))
class HGB:
    def __init__(s,**kw): s.kw=kw
    def fit(s,X,rows):
        s.m=HistGradientBoostingClassifier(class_weight="balanced",random_state=0,**s.kw).fit(X[rows],y[rows].astype(int)); return s
    def score(s,X,rows): return s.m.predict_proba(X[rows])[:,1]
class EmbLR:
    def __init__(s,C,extra=None): s.C=C
    def fit(s,X,rows): s.h=Head(s.C,"balanced").fit(X,None,y,rows); return s
    def score(s,X,rows): return s.h.score(X,None,rows)
def run(name,X,mk,excl=None,final=False,res=None):
    """OOF over train folds; excl: boolean mask of rows removed from fit AND eval-subset (c)."""
    keep=np.ones(len(ids),bool) if excl is None else ~excl
    oof=np.full(len(ids),np.nan)
    for k in range(5):
        fit=np.where(tr&(fo!=k)&keep)[0]; e=np.where((split=="train")&(fo==k))[0]
        oof[e]=mk().fit(X,fit).score(X,e)
    a,lo,hi,npos,n=ev((split=="train")&keep,oof)
    r=dict(scheme=name,oof_auc=a,oof_lo=lo,oof_hi=hi,oof_pos=npos,oof_n=n)
    if final:
        s=oof.copy(); v=np.where(va)[0]; s[v]=mk().fit(X,np.where(tr&keep)[0]).score(X,v)
        a,lo,hi,npos,n=ev(va&keep,s); r.update(val_auc=a,val_lo=lo,val_hi=hi,val_pos=npos,val_n=n)
        pd.DataFrame({"study_id":ids,"split":split,"score":s}).to_csv(OUT/f"scores_{name}.csv",index=False)
    print({k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()},flush=True); return r
