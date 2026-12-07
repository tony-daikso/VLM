import sys, json, re
sys.path.insert(0,"/mnt/home/tony.tu/Tony/merlin_m4/sludge_improve/audit")
import numpy as np, pandas as pd
import sl_labels_ref as S
M5="/mnt/home/tony.tu/Tony/merlin_m4"; A=M5+"/sludge_improve/audit/"
d=pd.read_pickle(A+"d.pkl"); d=d[d.split=="train"].set_index("study_id")
rep={}; 
for l in open(M5+"/token_route/data_Z/reports_trval.jsonl"):
    r=json.loads(l)
    if r["case_id"] in d.index: rep[r["case_id"]]=r["report"]
quo={}
for l in open(M5+"/token_route/data_Z/labels_d14_trval.jsonl"):
    r=json.loads(l)
    if r["study_id"] in d.index: quo[r["study_id"]]=" ".join(r["answer"]["gallstones"].get("quotes") or [])
rows=[]
broad=re.compile(r"sludge|microlith|debris|vicarious|layering|hyperdense bile|dense bile|excreted contrast|milk of calcium|echogenic bile|dependent (?:material|density|hyperdens)|biliary (?:sand|gravel)|\bsand\b",re.I)
for sid in d.index:
    t=rep[sid]; fr,sr=S.classify(S.sentences(t)); fq,sq=S.classify(S.sentences(quo[sid]),need_ctx=False)
    bs=[x for x in S.sentences(t) if broad.search(x) and (S.GBWORD.search(x) or re.search("sludge|vicarious|microlith",x,re.I))]
    rows.append(dict(study_id=sid,y=d.y_sludge[sid],gs=d.gs_cat[sid],ch=d.chole_cat[sid],broad=len(bs),
        neg=fr["sl_neg"],hypo=fr["sl_hypo"],hist=fr["sl_hist"],duct=fr["sl_duct_only"],unc=fr["sl_unc"],vic=fr["kw_vicarious"],deb=fr["kw_debris"],stone=fr["sl_stone_sent"],
        qtxt=fq["sl_txt"],span=" ## ".join((sr+sq)[:2]) if (sr+sq) else "", bsent=" ## ".join(x[:230] for x in bs[:2])))
c=pd.DataFrame(rows); c.to_pickle(A+"cand.pkl")
print("y=1",int(c.y.sum()),"| y=0 w/ broad kw",int(((c.y==0)&(c.broad>0)).sum()))
n=c[c.y==0]
for k in ["neg","hypo","hist","duct","vic","deb","qtxt"]: print(" y0 flag",k,int(n[k].sum()))
print(" y0 broad but no sludge/microlith word",int(((n.broad>0)&(n["neg"]+n.hypo+n["hist"]+n.duct==0)&(n.span=="")).sum()))
p=c[c.y==1]
for k in ["unc","vic","stone","qtxt"]: print(" y1 flag",k,int(p[k].sum()))
print(" y1 report-vs-quote only: report txt?")
