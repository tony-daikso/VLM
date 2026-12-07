import json,glob,numpy as np,pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
M5=Path("/mnt/home/tony.tu/Tony/merlin_m4");H=M5/"fracture_improve/head"
def load():
    ids=[];X=[];Mk=[]
    for p in sorted(glob.glob(str(H/"tok/p*.npz"))):
        z=np.load(p,allow_pickle=True);ids+=[str(i) for i in z["ids"]];X.append(z["X"]);Mk.append(z["M"]);sel=z["sel"]
    X=np.concatenate(X);Mk=np.concatenate(Mk);ids=np.array(ids)
    o=np.argsort(ids);ids,X,Mk=ids[o],X[o],Mk[o]
    tm=pd.read_csv(M5/"feat5/token_meta.csv").set_index("tok").loc[sel].reset_index()
    lab=pd.read_csv(M5/"oof5_split/labels/labels_cs_fracture_trval.csv").set_index("study_id").reindex(ids)
    fo=pd.read_csv(M5/"oof5/folds.csv").set_index("study_id").reindex(ids)
    assert (lab.split.values==fo.split.values).all()
    # subtype flags from Qwen fracture labels (sites)
    st={}
    for l in open(M5/"token_route/data_Z/labels_d14_trval.jsonl"):
        r=json.loads(l);f=r["answer"]["fracture"];s=set((f.get("detail") or {}).get("sites") or [])
        st[r["study_id"]]=s
    S=[st.get(i,set()) for i in ids]
    sub=pd.DataFrame({"vert":[("vertebra" in s) for s in S],"rib":[("rib" in s) for s in S],
      "pelvis":[bool(s&{"pelvis","sacrum","hip_femur"}) for s in S],"other":[("other" in s) for s in S]},index=ids)
    meta=pd.read_csv(M5/"eval_5mm/inputs/metadata.csv").rename(columns={"study id":"study_id"}).drop_duplicates("study_id").set_index("study_id").reindex(ids)
    cov=np.c_[meta.Age.values.astype(float),(meta.Gender=="Male").values.astype(float),(meta.contrast.astype(str)=="True").values.astype(float)]
    return ids,X,Mk,tm,lab,fo.fold.values.astype(int),lab.split.values,sub,cov
def boot(y,s,n=1000,seed=0):
    rng=np.random.RandomState(seed);pos=np.where(y==1)[0];neg=np.where(y==0)[0];v=[]
    for _ in range(n):
        i=np.concatenate([rng.choice(pos,len(pos)),rng.choice(neg,len(neg))]);v.append(roc_auc_score(y[i],s[i]))
    return np.percentile(v,[2.5,97.5])
def auc(y,s,ci=True):
    k=~np.isnan(y)&~np.isnan(s);a=roc_auc_score(y[k],s[k])
    if not ci:return a
    lo,hi=boot(y[k],s[k]);return a,lo,hi
