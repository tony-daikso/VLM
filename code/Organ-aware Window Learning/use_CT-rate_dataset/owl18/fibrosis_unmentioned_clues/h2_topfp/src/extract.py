import pandas as pd, numpy as np, re
O="/media/daikso/Tony/CT-rate/owl18/"; D=O+"fibrosis_unmentioned_clues/h2_topfp/"
l=pd.read_csv(O+"fibrosis_3class/labels_fib3_v1.csv")
st=pd.read_csv(O+"labels_disease18_status.csv")
dz=[c for c in st.columns[5:]]
print("status values:",pd.unique(st[dz].values.ravel()))
st=st.set_index("volume")
rep=pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv"); rep["VolumeName"]=rep.VolumeName.str.replace(".nii.gz","",regex=False); rep=rep.drop_duplicates("VolumeName").set_index("VolumeName")
LUNG=re.compile(r"lung|pulmon|lob|parenchym|pleur|interstit|fibro|septal|reticul|ground|glass|opacit|consolid|atelect|emphysem|bronch|nodul|honeycomb|traction|band|scar|sequel|subpleural|effusion|pneumon|infiltrat|mosaic|air|densit|thicken|mass|lesion|cavit|bulla|bleb|thorax|hemithorax|diaphragm|apical|basal|segment",re.I)
def lung_sents(t):
    if not isinstance(t,str): return ""
    ss=re.split(r"(?<=[.;])\s+",t)
    return " | ".join(s.strip() for s in ss if LUNG.search(s))
rows=[]
for nm,split in [("stack_oof","train"),("stack_dev","dev")]:
    z=np.load(O+f"fibrosis_mil/runs/full_c1/{nm}.npz",allow_pickle=True)
    P=np.clip(z["P"],1e-9,1); sc=np.log(P[:,2])-np.log(P[:,0])
    df=pd.DataFrame({"volume":z["vol"],"score":sc}).merge(l,on="volume")
    pos=np.sort(df.loc[df.fib3==2,"score"].values)
    df["pct_in_pos"]=np.searchsorted(pos,df.score,side="right")/len(pos)*100
    df["pct_all"]=df.score.rank(pct=True)*100
    un=df[(df.fib3==0)&(df.neg_type=="unmentioned")].sort_values("score",ascending=False)
    k=40 if split=="train" else 10
    top=un.head(k).assign(group=f"top_{split}")
    med=un[(un.score>=un.score.quantile(.45))&(un.score<=un.score.quantile(.55))].sample(5,random_state=0).assign(group=f"median_{split}")
    rows+= [top,med]
    print(split,"n",len(df),"n_pos2",len(pos),"n_unmentioned_neg",len(un))
R=pd.concat(rows)
assert set(R.volume.str.startswith("train_"))=={True}
def pos_dz(v):
    if v not in st.index: return ""
    s=st.loc[v,dz]; return ",".join(c for c in dz if s[c]=="present")
R["v6_pos"]=R.volume.map(pos_dz)
R["findings_lung"]=R.volume.map(lambda v: lung_sents(rep.loc[v,"Findings_EN"]))
R["impression_lung"]=R.volume.map(lambda v: lung_sents(rep.loc[v,"Impressions_EN"]))
R["findings_full"]=R.volume.map(lambda v: rep.loc[v,"Findings_EN"])
R["impression_full"]=R.volume.map(lambda v: rep.loc[v,"Impressions_EN"])
R[["group","volume","split","age","sex","score","pct_in_pos","pct_all","v6_pos","findings_lung","impression_lung","findings_full","impression_full"]].to_csv(D+"tables/candidates_raw.csv",index=False)
