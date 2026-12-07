import json,re,pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score
M5="/mnt/home/tony.tu/Tony/merlin_m4"
df=pd.read_csv("audit_rows.csv"); Q={}
for l in open(M5+"/token_route/data_Z/labels_d14_trval.jsonl"):
    r=json.loads(l)
    if r["split"]=="test": continue
    Q[r["study_id"]]=" || ".join(r["answer"]["fracture"].get("quotes") or []).lower()
df["q"]=df.study_id.map(Q)
df["tp"]=df.q.str.contains("transverse process")
df["oldkw"]=df.q.str.contains(r"chronic|old |healed|healing|remote|stable|unchanged|prior|redemonstrated|known")
df["hw2"]=df.q.str.contains(r"repair|status post|s/p|postop|post-op|cement|vertebroplast|kyphoplast")
df["mm"]=df.q.str.contains(r"minimally|nondisplaced|non-displaced|non displaced|mild|tiny|subtle")
df["single"]=df.nq==1 if "nq" in df else False
res=[]
def A(g,m,n):
    pos=g[m]; neg=g[g.y_cs==0]
    if len(pos)<5: return
    y=np.r_[np.ones(len(pos)),np.zeros(len(neg))]; s=pd.concat([pos,neg]).cs_fracture
    res.append(dict(split=g.split.iloc[0],name=n,n_pos=len(pos),auc=round(roc_auc_score(y,s),3)))
for sp in ["train","val"]:
    g=df[df.split==sp]; p=g.y_cs==1
    A(g,p&g.tp,"cs_pos_with_TP_quote"); A(g,p&~g.tp,"cs_pos_no_TP")
    A(g,p&(g.grp=="acute")&g.oldkw,"acute_but_oldkw_in_quotes"); A(g,p&(g.grp=="acute")&~g.oldkw,"acute_clean")
    A(g,p&g.mm,"mild/nondisplaced_kw"); A(g,p&~g.mm,"not_mild_kw")
    A(g,p&(g.r_hip==1)&g.hw2,"r_hip_with_postop_kw"); A(g,p&(g.r_comp==1)&g.oldkw,"r_comp_oldkw"); A(g,p&(g.r_comp==1)&~g.oldkw,"r_comp_no_oldkw")
    A(g,p&(g["sub"]=="rib")&~g.tp,"rib_noTP"); A(g,p&(g["sub"]=="rib")&g.oldkw,"rib_oldkw")
    # clean: acute, no oldkw, no tp
    A(g,p&(g.grp=="acute")&~g.oldkw&~g.tp,"acute_clean_noTP")
    A(g,p&(g.grp=="acute")&g.tp&~g.sites.fillna("").str.contains("rib|pelvis|vertebra|sacrum|hip"),"TP_only")
R=pd.DataFrame(res);print(R.to_string());R.to_csv("extra_auroc.csv",index=False)
p=df[df.y_cs==1]
print("n cs pos",len(p),"oldkw",p.oldkw.sum(),"acute&oldkw",((p.grp=="acute")&p.oldkw).sum(),"tp",p.tp.sum(),"mm",p.mm.sum(),"r_hip&hw2",((p.r_hip==1)&p.hw2).sum())
print(p.groupby("sub").agg(n=("tp","size"),tp=("tp","sum"),oldkw=("oldkw","sum"),mm=("mm","sum")))
print("test rows seen:",(df.split=="test").sum())
