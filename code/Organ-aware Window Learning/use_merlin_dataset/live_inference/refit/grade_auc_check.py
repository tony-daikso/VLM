import sys, numpy as np, pandas as pd, json
sys.path.insert(0, "/media/daikso/Tony/owl_live/code/refit"); sys.argv=["x","verify"]
import refit_pillar_cues as R
oa=R.oa; sys.path.insert(0, R.OUT); import report_cues_loader as RL
pf=oa.PF(); C=pd.read_csv(R.W+"in/cases.csv"); A=pd.read_csv(R.W+"in/attrs.csv",low_memory=False).set_index("study_id").reindex(C.study_id).reset_index()
ref=pd.read_csv(R.REF).set_index("case_id"); va=(C.split=="val").values; idv=C.study_id.values[va]; r,_=pf.rows(idv)
rr=np.where(r>=0,r,0); P=dict(vec64=pf.vec64[rr],vec16=pf.vec16[rr],w64=pf.w64[rr],w16=pf.w16[rr])
out={}
for t,d in (("hs_grade","hepatic_steatosis"),("asc_amount","ascites"),("ath_grade","atherosclerosis")):
    x=dict(owl=C[f"owl_{d}"].values[va],pillar=P)
    if t=="hs_grade": x.update(liver_hu_med=A.liver_hu_med.values[va],spleen_hu_med=A.spleen_hu_med.values[va])
    a=RL.cue_batch(t,x); b=ref.loc[idv,t].values; y=A[t].values[va].astype(float)
    d_=np.abs(a-b); out[t]=dict(auroc_refit=oa.auc(y,a),auroc_orig=oa.auc(y,b),max_d=float(d_.max()),p99_d=float(np.percentile(d_,99)),mean_d=float(d_.mean()),
       thr_flip=int(((a>=json.load(open(R.BK+"report_gen/m4/improve/probe_pillar/unit_cue_pillar.json"))["thresholds"][t])!=(b>=json.load(open(R.BK+"report_gen/m4/improve/probe_pillar/unit_cue_pillar.json"))["thresholds"][t])).sum()))
print(json.dumps(out,indent=1)); json.dump(out,open(R.OUT+"grade_diff_detail.json","w"),indent=1)
