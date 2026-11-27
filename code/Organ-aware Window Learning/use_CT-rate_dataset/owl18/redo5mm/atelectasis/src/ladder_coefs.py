import pickle, sys, numpy as np, pandas as pd
R5="/media/daikso/Tony/CT-rate/owl18/redo5mm/atelectasis"
s=pickle.load(open(R5+"/models/stack_radar5_owl3_5mm.pkl","rb"))
print("stack setting", s["setting"]); print(pd.DataFrame(s["grid"]).round(4).to_string())
m=s["full_models"]["atelectasis"]; print("stack atel model", m)
try:
    lr=m[-1] if hasattr(m,"__getitem__") else m; print("coef", np.round(lr.coef_,3), [b for b,_ in s["bases"]])
except Exception as e: print("coef err", e)
f=pickle.load(open(R5+"/models/opt6_final_5mm.pkl","rb"))
a=f["stackers_6"]["atelectasis"]; print("opt6 atel", {k:a[k] for k in ("C","oof_auroc","extras","cross")}, "platt", f["platt"]["atelectasis"])
fm=a["full_model"]; lr=fm[-1] if hasattr(fm,"steps") else fm; c=lr.coef_.ravel(); print("opt6 atel coef first10", np.round(c[:10],3), "n", len(c), "cross17 abs mean", np.round(np.abs(c[10:]).mean(),3))
r=pickle.load(open(R5+"/models/atel3_v2_R3_5mm.pkl","rb")); lr=r["full_model"][-1]; C=lr.coef_
names=["radar:lin_gate","radar:mlp_gate","radar:shared_mlp","radar:organ_attn","radar:xgb","owl:E2","owl:E3_late","owl:E0","ens5_mt6_w0","at_max_w0"]
print("R3 classes", lr.classes_)
print(pd.DataFrame({"name":names,"sev":C[2,:10],"sev-neg":C[2,:10]-C[0,:10],"mild-neg":C[1,:10]-C[0,:10]}).round(3).to_string())
print("R3 cross17 |sev-neg| mean", np.round(np.abs(C[2,10:]-C[0,10:]).mean(),3), "max", np.round(np.abs(C[2,10:]-C[0,10:]).max(),3))
k=pickle.load(open(R5+"/models/stkSev_lobe_v2_5mm.pkl","rb")); lr=k["stacker"]["full"][-1]
print(pd.DataFrame({"in":k["stacker_inputs"],"coef":lr.coef_.ravel()}).round(3).to_string())
print("lobe feats n", len(k["lobe_features"])); print(k["lobe_features"])
W=pd.read_csv(R5+"/work/scores_5mm.csv",index_col=0); t=W[W.split=="train"]
import numpy as np
from scipy.stats import spearmanr
print("spearman train", pd.DataFrame({"s5":t.s5,"r3p2":t.r3_p2,"lobe":t.lobeG3_p2,"stack":t["stack"]}).corr("spearman").round(3).to_string())
