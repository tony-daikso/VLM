import json,re,collections,sys
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
M5="/mnt/home/tony.tu/Tony/merlin_m4"
sys.path.insert(0,M5+"/oof5_split/code")
import cs_fracture_labels as L
rows=[]
for l in open(M5+"/token_route/data_Z/labels_d14_trval.jsonl"):
    r=json.loads(l)
    if r["split"]=="test": continue
    f=r["answer"]["fracture"]; d=f.get("detail") or {}
    q=" || ".join(f.get("quotes") or []).lower()
    x=dict(study_id=r["study_id"],split=r["split"],cat=f["category"],sites="|".join(sorted(d.get("sites") or [])),acute=d.get("acute"),comp=d.get("vertebral_compression"),p=f.get("p"),
      neg_ms=int(bool(re.search(r"\b(no|without|not)\b[^.]{0,40}(significant|moderate|severe|marked)",q))),
      ms_only_sig=int(bool(re.search("significant",q)) and not re.search("moderate|severe|marked|burst|retropuls|plana|>\s?(?:40|50)",q)),
      nq=len(f.get("quotes") or []), qlen=len(q))
    x.update(L.rules(f["category"],d,f.get("quotes")))
    rows.append(x)
df=pd.DataFrame(rows)
sc=pd.read_csv(M5+"/oof5_split/scores_cs_fracture_trval.csv")
df=df.merge(sc[["study_id","cs_fracture"]],on="study_id",how="left")
def sub(r):
    s=set(r.sites.split("|")) if r.sites else set()
    if r.y_cs!=1: return None
    if r.comp=="yes" or "spine" in s or "vertebra" in s: return "vert"
    if "rib" in s: return "rib"
    if s&{"pelvis","hip_femur"}: return "pelvis_hip"
    return "limb_other"
df["sub"]=df.apply(sub,axis=1)
df["agegrp"]=np.where(df.y_cs!=1,None,df.grp)
df.to_csv(M5+"/fracture_improve/audit/audit_rows.csv",index=False)
out=[]
print("site values",collections.Counter(s for x in df.sites for s in (x.split("|") if x else [])))
print("cs pos by split/sub");print(pd.crosstab(df[df.y_cs==1]["sub"],df[df.y_cs==1].split))
print("cs pos by sub x grp");print(pd.crosstab(df[df.y_cs==1]["sub"],df[df.y_cs==1].grp))
print("rules combos");print(df[df.y_cs==1].groupby(["r_acute","r_comp","r_hip"]).size())
print("excluded orig-pos by grp/sites");print(df[(df.y_any==1)&(df.y_cs.isna())].grp.value_counts())
def auc(g,mask,name):
    pos=g[mask]; neg=g[g.y_cs==0]; 
    if len(pos)<5: return
    t=pd.concat([pos,neg]); y=np.r_[np.ones(len(pos)),np.zeros(len(neg))]
    return dict(name=name,n_pos=len(pos),auc=round(roc_auc_score(y,t.cs_fracture),3))
res=[]
for sp in ["train","val"]:
    g=df[df.split==sp]
    res.append(dict(split=sp,**auc(g,g.y_cs==1,"ALL_cs")))
    for s in ["vert","rib","pelvis_hip","limb_other"]: 
        a=auc(g,g["sub"]==s,"sub_"+s); 
        if a: res.append(dict(split=sp,**a))
    for k in ["acute","old","not_stated"]:
        a=auc(g,(g.y_cs==1)&(g.grp==k),"grp_"+k); 
        if a: res.append(dict(split=sp,**a))
    for k in ["r_acute","r_comp","r_hip"]:
        a=auc(g,g[k]==1,k); 
        if a: res.append(dict(split=sp,**a))
    a=auc(g,(g.r_comp==1)&(g.r_acute==0)&(g.r_hip==0),"comp_only"); a and res.append(dict(split=sp,**a))
    a=auc(g,(g.r_comp==1)&(g.ms_kw==1)&(g.neg_ms==1),"comp_with_negated_ms"); a and res.append(dict(split=sp,**a))
    a=auc(g,(g.r_comp==1)&(g.r_acute==0)&(g.r_hip==0)&(g.ms_only_sig==1),"comp_only_sigkw_only"); a and res.append(dict(split=sp,**a))
    a=auc(g,(g.r_hip==1)&(g.r_acute==0),"hip_only"); a and res.append(dict(split=sp,**a))
    # orig-positive excluded (old) scored as pos
    a=auc(g,(g.y_any==1)&(g.y_cs.isna()),"EXCLUDED_oldpos_vs_neg"); a and res.append(dict(split=sp,**a))
R=pd.DataFrame(res);print(R.to_string());R.to_csv(M5+"/fracture_improve/audit/subtype_auroc.csv",index=False)
print("neg-with-sites (orig neg but sites listed / old frx mention):",(df[(df.y_cs==0)].sites!="").sum(),"of",(df.y_cs==0).sum())
print(df[df.y_cs==0].groupby("cat").size())
print("p dist among cs pos by sub");print(df[df.y_cs==1].groupby("sub").p.describe())
print("mean score by group");print(df.groupby(["split",df.y_cs.fillna(-1)]).cs_fracture.mean())
print("ms_kw among comp_yes pos:",df[(df.y_any==1)&(df.comp_yes==1)].ms_kw.value_counts().to_dict(),"; with neg_ms",df[(df.r_comp==1)].neg_ms.sum(),"sig-only",df[df.r_comp==1].ms_only_sig.sum(),"of",int(df.r_comp.sum()))
