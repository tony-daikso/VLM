import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
M5="/mnt/home/tony.tu/Tony/merlin_m4"; O=M5+"/sludge_improve/head/"
new=pd.read_csv(O+"scores_base_C0.00001.csv").set_index("study_id")
old=pd.read_csv(M5+"/oof5_split/scores_split_trval.csv").set_index("study_id")
lab=pd.read_csv(M5+"/oof5_split/labels/labels_split_trval.csv").set_index("study_id").reindex(new.index)
ab=pd.read_csv(M5+"/oof5/labels14_trval.csv").set_index("study_id").reindex(new.index)["surgically_absent_gallbladder"].values
y=lab.y_sludge.values.astype(float)
def boot(yy,s,n=2000,seed=0):
    r=np.random.RandomState(seed);p=np.where(yy==1)[0];q=np.where(yy==0)[0];v=[]
    for _ in range(n):
        i=np.concatenate([r.choice(p,len(p)),r.choice(q,len(q))]);v.append(roc_auc_score(yy[i],s[i]))
    return np.percentile(v,[2.5,97.5])
rows=[]
for nm,sc in (("C=0.01 (current)",old["gb_sludge"].reindex(new.index).values),("C=1e-5 (selected)",new["score"].values)):
    for sp in ("train","val"):
        for ex in (False,True):
            k=(new.split.values==sp)&~np.isnan(y)&~np.isnan(sc)&((ab!=1) if ex else True)
            a=roc_auc_score(y[k],sc[k]);lo,hi=boot(y[k],sc[k])
            rows.append(dict(scheme=nm,split="train_OOF" if sp=="train" else "val",exclude_absent_gb=ex,auroc=a,ci_lo=lo,ci_hi=hi,pos=int(y[k].sum()),n=int(k.sum())))
d=pd.DataFrame(rows);d.to_csv(O+"results_excl_absent.csv",index=False,float_format="%.4f");print(d.round(3).to_string())
