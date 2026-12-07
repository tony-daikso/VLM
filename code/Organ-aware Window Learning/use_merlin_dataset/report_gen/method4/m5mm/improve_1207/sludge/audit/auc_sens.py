import sys, json
sys.path.insert(0,"/mnt/home/tony.tu/Tony/merlin_m4/sludge_improve/audit")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
import sl_labels_ref as S
M5="/mnt/home/tony.tu/Tony/merlin_m4"
d=pd.read_pickle(M5+"/sludge_improve/audit/d.pkl").set_index("study_id")
sc=pd.read_csv(M5+"/oof5_split/scores_split_trval.csv").set_index("study_id")
rep={}
for l in open(M5+"/token_route/data_Z/reports_trval.jsonl"):
    r=json.loads(l); rep[r["case_id"]]=r["report"]
quo={}
for l in open(M5+"/token_route/data_Z/labels_d14_trval.jsonl"):
    r=json.loads(l); quo[r["study_id"]]=" ".join(r["answer"]["gallstones"].get("quotes") or [])
F={}
for sid in d.index:
    f,_=S.classify(S.sentences(rep[sid])); q,_=S.classify(S.sentences(quo[sid]),need_ctx=False)
    F[sid]=(f["sl_unc"],f["kw_vicarious"],f["sl_stone_sent"],f["kw_debris"])
d["unc"]=[F[i][0] for i in d.index]; d["vic"]=[F[i][1] for i in d.index]; d["stn"]=[F[i][2] for i in d.index]; d["deb"]=[F[i][3] for i in d.index]
d["s"]=sc.gb_sludge.reindex(d.index)
for sp in ["train","val"]:
    t=d[d.split==sp]; y=t.y_sludge.values; s=t.s.values
    print("==",sp,"all",round(A(y,s),4))
    nc=t.chole_cat!="yes"; print(" excl chole-yes: n",nc.sum(),"pos",int(y[nc].sum()),"AUC",round(A(y[nc],s[nc]),4))
    gb=(t.chole_cat=="no")&(t.gs_cat.isin(["no","probably_no","not_mentioned","unclear","yes","probably_yes"])); 
    for nm,mk in [("strict(pos w/o unc/vic; drop other pos)",(t.y_sludge==0)|((t.unc==0)&(t.vic==0))),("drop vic-pos",(t.y_sludge==0)|(t.vic==0)),("drop sludge-or-stone pos (unc&stn)",(t.y_sludge==0)|~((t.unc==1)&(t.stn==1))),("only sludge_only(gs no/pn) pos+all neg", (t.y_sludge==0)|t.gs_cat.isin(["no","probably_no"])),("strict & excl chole",((t.y_sludge==0)|((t.unc==0)&(t.vic==0)))&nc)]:
        mk=mk.values; print(" ",nm,"pos",int(y[mk].sum()),"n",mk.sum(),"AUC",round(A(y[mk],s[mk]),4))
    # score distribution of chole-yes
    print(" mean score chole-yes %.3f other %.3f"%(s[(t.chole_cat=="yes").values].mean(), s[(t.chole_cat!="yes").values].mean()))
    # AUC among gs-label strata
    for g in ["no","probably_no","yes","unclear"]:
        m=(t.gs_cat==g).values
        if y[m].sum()>3: print("  within gs=",g,"pos",int(y[m].sum()),"n",m.sum(),"AUC",round(A(y[m],s[m]),4))
