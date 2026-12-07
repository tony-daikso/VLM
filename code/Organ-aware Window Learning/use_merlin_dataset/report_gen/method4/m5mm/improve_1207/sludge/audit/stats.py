import sys, json, re
sys.path.insert(0,"/mnt/home/tony.tu/Tony/merlin_m4/sludge_improve/audit")
import numpy as np, pandas as pd
import sl_labels_ref as S
M5="/mnt/home/tony.tu/Tony/merlin_m4"; A=M5+"/sludge_improve/audit/"
lab=pd.read_csv(M5+"/oof5_split/labels/labels_split_trval.csv")[["study_id","split","y_sludge"]]
l14=pd.read_csv(M5+"/oof5/labels14_trval.csv")[["study_id","surgically_absent_gallbladder","gallstones"]]
d=lab.merge(l14,on="study_id",how="left")
cat={};
for l in open(M5+"/token_route/data_Z/labels_d14_trval.jsonl"):
    r=json.loads(l); g=r["answer"]["gallstones"]; cat[r["study_id"]]=(g["category"],r["answer"]["surgically_absent_gallbladder"]["category"],len(g.get("quotes") or []))
d["gs_cat"]=d.study_id.map(lambda x:cat[x][0]); d["chole_cat"]=d.study_id.map(lambda x:cat[x][1]); d["nq"]=d.study_id.map(lambda x:cat[x][2])
rep={}
for l in open(M5+"/token_route/data_Z/reports_trval.jsonl"):
    r=json.loads(l); rep[r["case_id"]]=r["report"]
d["has_rep"]=d.study_id.map(lambda x:bool(rep.get(x)))
chx=re.compile(r"cholecystitis",re.I); chn=re.compile(r"\b(?:no|without|negative for|not)\b[^.;]{0,60}cholecystitis",re.I)
d["chx"]=d.study_id.map(lambda x:int(bool(chx.search(rep.get(x,"")))))
d["chx_pos"]=d.study_id.map(lambda x:int(any(chx.search(s) and not chn.search(s) for s in S.sentences(rep.get(x,"")))))
d.to_pickle(A+"d.pkl")
for sp in ["train","val"]:
    t=d[d.split==sp]; print("==",sp,"n",len(t),"y NaN",t.y_sludge.isna().sum(),"pos",int(t.y_sludge.sum()),"rate %.4f"%(t.y_sludge.mean()))
    print(" chole yes n",(t.chole_cat=="yes").sum(),"chole cats",t.chole_cat.value_counts().to_dict())
    print(" y by chole_cat\n",t.groupby("chole_cat").y_sludge.agg(["sum","count",lambda x:x.isna().sum()]).to_string())
    print(" y by gs_cat\n",t.groupby("gs_cat").y_sludge.agg(["sum","count",lambda x:x.isna().sum()]).to_string())
    print(" cholecystitis kw any/pos:",t.chx.sum(),t.chx_pos.sum()," among y=1:",t[t.y_sludge==1].chx.sum(),t[t.y_sludge==1].chx_pos.sum(), " rate y|chx_pos %.3f"%t[t.chx_pos==1].y_sludge.mean())
    print(" nan reasons: no report",(~t.has_rep).sum(), " nan & chole yes",((t.y_sludge.isna())&(t.chole_cat=="yes")).sum())
