import json,re,numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
M5="/mnt/home/tony.tu/Tony/merlin_m4"
V=[json.loads(l) for l in open(M5+"/runs_m5/work/data/val600.jsonl")]
ids=[v["case_id"] for v in V]; ix={c:i for i,c in enumerate(ids)}
lab=pd.read_csv(M5+"/oof5_split/labels/labels_split_trval.csv").set_index("study_id")
sc=pd.read_csv(M5+"/oof5_split/scores_split_trval.csv").set_index("study_id")
def wil(k,n,z=1.96):
    if n==0: return (0,0)
    p=k/n;d=1+z*z/n;c=(p+z*z/2/n)/d;h=z*np.sqrt(p*(1-p)/n+z*z/4/n/n)/d;return (round(c-h,3),round(c+h,3))
def f1ci(y,p,B=4000,seed=0):
    rng=np.random.RandomState(seed);n=len(y);v=[]
    for _ in range(B):
        i=rng.randint(0,n,n);t=(y[i]&p[i]).sum();d=y[i].sum()+p[i].sum()
        v.append(2*t/d if d else 0)
    return np.percentile(v,[2.5,97.5]).round(3).tolist()
def m(y,p):
    tp=int((y&p).sum());fp=int((~y&p).sum());fn=int((y&~p).sum())
    return dict(TP=tp,FP=fp,FN=fn,TN=int((~y&~p).sum()),F1=round(2*tp/max(1,2*tp+fp+fn),3),prec=round(tp/max(1,tp+fp),3),rec=round(tp/max(1,tp+fn),3),rec_ci=wil(tp,tp+fn),prec_ci=wil(tp,tp+fp),F1_ci=f1ci(y,p))
inl=[c for c in ids if c in lab.index and c in sc.index]
print("val600 in labels",len(inl),"of",len(ids), lab.loc[inl,"split"].value_counts().to_dict())
y=lab.loc[inl,"y_sludge"].values; print("y nan",np.isnan(y).sum(),"pos",np.nansum(y),"n",len(y))
out={"n_val600":len(ids),"n_with_label":len(inl),"n_pos":int(np.nansum(y))}
# keyword in references / gens
kw=re.compile(r"sludge|debris|sand|layering|dependent|echogenic bile",re.I)
ref_kw=[c for c,v in zip(ids,V) if kw.search(v["target"])]
out["ref_text_kw_hits"]=len(ref_kw); out["ref_kw_in_y1"]=int(sum(lab.y_sludge.get(c,0)==1 for c in ref_kw))
arms={}
for a in ["M2","M2dec","Y1","W1"]:
    G={}
    for l in open(f"{M5}/eval_5mm/gen/{a}_val600.jsonl"):
        r=json.loads(l);G[r["case_id"]]=r
    cat={}
    for l in open(f"{M5}/eval_5mm/results/{a}_val600/per_case_categories.jsonl"):
        r=json.loads(l);cat[r["case_id"]]=r
    arms[a]=(G,cat)
    txt={c:" ".join(G[c]["findings"].values()) if isinstance(G[c].get("findings"),dict) else G[c].get("report","") for c in G}
    out[f"{a}_gen_kw_hits"]=sum(bool(kw.search(t)) for t in txt.values())
    out[f"{a}_gen_kw_hits_on_sludge_pos"]=sum(bool(kw.search(txt[c])) for c in inl if lab.y_sludge[c]==1)
    # gallstones/gb mention
    ypos=np.array([lab.y_sludge[c]==1 for c in inl])
    gs=np.array([cat[c]["gallstones"][1] for c in inl]); gref=np.array([cat[c]["gallstones"][0] for c in inl])
    out[f"{a}_gen_gallstones_cat_on_sludge_pos"]=pd.Series(gs[ypos]).value_counts().to_dict()
    out[f"{a}_gen_gallstones_cat_on_sludge_neg"]=pd.Series(gs[~ypos]).value_counts().to_dict()
    out[f"{a}_ref_gallstones_cat_on_sludge_pos"]=pd.Series(gref[ypos]).value_counts().to_dict()
    out[f"{a}_gen_gb_present_surg_absent"]=pd.Series(np.array([cat[c]["surgically_absent_gallbladder"][1] for c in inl])[ypos]).value_counts().to_dict()
    # "gallbladder abnormal" proxy: gen gallstones yes/probably_yes
    gb_abn=np.array([x in("yes","probably_yes") for x in gs])
    out[f"{a}_proxy_gallstones_yes_as_sludge"]=m(ypos,gb_abn)
    # gallbladder text non-normal
    def gbtxt(c):
        f=G[c].get("findings",{});return f.get("gallstones","")
    nn=np.array([not re.search(r"normal",gbtxt(c),re.I) for c in inl])
    out[f"{a}_proxy_gbtext_nonnormal"]=m(ypos,nn)
# cue / lists
pre={}
for tag,p in [("M2","M2/prefix_M2_val600.jsonl"),("T2","T2/prefix_T2_val600.jsonl")]:
    pre[tag]={json.loads(l)["case_id"]:json.loads(l)["unit_list"] for l in open(f"{M5}/runs_m5/work/infer/val600/{p}")}
    gbl=np.array([("gallbladder" in pre[tag][c].lower()) for c in inl]);ypos=np.array([lab.y_sludge[c]==1 for c in inl])
    out[f"list_{tag}_gallbladder_unit_mentioned"]=m(ypos,gbl)
    out[f"list_{tag}_gallstones_label_present"]=m(ypos,np.array(["(gallstones" in pre[tag][c] or "gallstones)" in pre[tag][c] or "gallstones" in pre[tag][c] for c in inl]))
cue=np.array([float(re.search(r"gallstones ([0-9.]+)",v["prompt"]).group(1)) for v in V])
cue=pd.Series(cue,index=ids)
ypos=np.array([lab.y_sludge[c]==1 for c in inl])
out["cue_gallstones_prob_auc_for_sludge"]=round(roc_auc_score(ypos,cue[inl].values),3)
# gt gallstones in refs among sludge pos (from reference category)
# S5
s=sc.loc[inl,"gb_sludge"].values
out["S5_auc_val600"]=round(roc_auc_score(ypos,s),3)
out["S5_score_pos_quantiles"]=np.percentile(s[ypos],[0,10,25,50,75,90,100]).round(2).tolist()
out["S5_score_neg_quantiles"]=np.percentile(s[~ypos],[0,10,25,50,75,90,100]).round(2).tolist()
# train OOF threshold
tr=[c for c in sc.index if lab.split.get(c)=="train"]
yt=lab.loc[tr,"y_sludge"].values.astype(bool);st=sc.loc[tr,"gb_sludge"].values
out["train_n"]=len(tr);out["train_pos"]=int(yt.sum());out["S5_auc_trainOOF"]=round(roc_auc_score(yt,st),3)
ths=np.unique(np.quantile(st,np.linspace(0.5,0.999,500)))
def f1t(y,s,t):
    p=s>=t;tp=(y&p).sum();return 2*tp/max(1,y.sum()+p.sum())
best=max(ths,key=lambda t:f1t(yt,st,t))
out["thr_trainOOF_maxF1"]=round(float(best),3);out["trainOOF_F1_at_thr"]=round(float(f1t(yt,st,best)),3)
out["val600_at_thr"]=m(ypos,s>=best)
# prevalence-matched / sens-priority threshold
for tgt in (0.5,0.7):
    t=max([t for t in ths if (st[yt]>=t).mean()>=tgt]);out[f"val600_at_thr_trainSens{tgt}"]=dict(thr=round(float(t),3),**m(ypos,s>=t))
# oracle upper bound on val600 (not usable)
bo=max(np.unique(s),key=lambda t:f1t(ypos,s,t));out["val600_oracle_thr_F1_bound"]=dict(thr=round(float(bo),3),**m(ypos,s>=bo))
# FN/FP detail at thr: gallstones ref label
cat=arms["M2"][1]
pr=s>=best
out["S5_FP_gallstones_ref_cat"]=pd.Series([cat[c]["gallstones"][0] for c,q,yy in zip(inl,pr,ypos) if q and not yy]).value_counts().to_dict()
out["S5_TP_gallstones_ref_cat"]=pd.Series([cat[c]["gallstones"][0] for c,q,yy in zip(inl,pr,ypos) if q and yy]).value_counts().to_dict()
out["sludge_pos_ref_gallstones_cat"]=pd.Series([cat[c]["gallstones"][0] for c,yy in zip(inl,ypos) if yy]).value_counts().to_dict()
out["sludge_pos_ref_gb_absent"]=pd.Series([cat[c]["surgically_absent_gallbladder"][0] for c,yy in zip(inl,ypos) if yy]).value_counts().to_dict()
json.dump(out,open(M5+"/sludge_improve/report_side/sludge_report_side.json","w"),ensure_ascii=False,indent=1,default=str)
print(json.dumps(out,ensure_ascii=False,indent=1,default=str))
