import numpy as np,pandas as pd,glob
from sklearn.metrics import roc_auc_score
M5="/mnt/home/tony.tu/Tony/merlin_m4"
ids=[]
for p in sorted(glob.glob(M5+"/fracture_improve/head/tok/p*.npz")): ids+=[str(i) for i in np.load(p,allow_pickle=True)["ids"]]
ids=np.array(ids);ids=np.sort(ids)
l=pd.read_csv(M5+"/oof5_split/labels/labels_cs_fracture_trval.csv").set_index("study_id").reindex(ids)
y=l.y_cs.values;tr=(l.split.values=="train")&~np.isnan(y)
S=np.load(H:=M5+"/fracture_improve/head/scores/B_units.npy");ua=pd.read_csv(M5+"/fracture_improve/head/unit_auc.csv",index_col=0)
names=list(ua.index);Z=(S-np.nanmean(S[tr],0))/np.nanstd(S[tr],0)
def a(s):return round(roc_auc_score(y[tr],s[tr]),4)
g=lambda pre:[i for i,n in enumerate(names) if n.startswith(pre)]
print("mean all",a(Z.mean(1)))
for nm,ix in (("bone3",g("bone3")),("rib3",g("rib3")),("pelvfx",g("ru_")),("spine+lum",[i for i,n in enumerate(names) if n.split(":")[1] in ["T8","T9","T10","T11","T12","L1","L2","L3","L4","L5","lumbar_spine"]]),("bone3+lum",g("bone3")+g("organ3")),("bone3+rib3",g("bone3")+g("rib3")),("no_rib3",[i for i in range(len(names)) if i not in g("rib3")])):
    print(nm,a(Z[:,ix].mean(1)))
au=ua.oof.values;
for p in (1,2,4,8): print("w=(auc-.5)^%d"%p,a((Z*np.maximum(au-.5,0)[None]**p).sum(1)))
print("median",a(np.median(Z,1)))
