import json,pandas as pd,numpy as np
M5="/mnt/home/tony.tu/Tony/merlin_m4"
df=pd.read_csv("audit_rows.csv"); df=df[df.split=="train"]
rs=np.random.RandomState(0); pick=[]
for s in ["vert","rib","pelvis_hip","limb_other"]:
    g=df[df["sub"]==s]; pick+= [(i,s) for i in g.sample(min(20,len(g)),random_state=0).study_id]
neg=df[df.y_cs==0].sort_values("cs_fracture",ascending=False).head(20); pick+=[(i,"FPtop") for i in neg.study_id]
fn=df[df.y_cs==1].sort_values("cs_fracture").head(20); pick+=[(i,"FNlow") for i in fn.study_id]
pd.DataFrame(pick,columns=["study_id","tag"]).to_csv("sample_ids.csv",index=False)
want=dict(pick); rows=df.set_index("study_id")
for l in open(M5+"/token_route/data_Z/labels_d14_trval.jsonl"):
    r=json.loads(l)
    if r["study_id"] not in want: continue
    f=r["answer"]["fracture"]; x=rows.loc[r["study_id"]]
    q=" || ".join(f.get("quotes") or [])
    print(f"## {want[r[chr(115)+chr(116)+chr(117)+chr(100)+chr(121)+chr(95)+chr(105)+chr(100)]]} {r[chr(115)+chr(116)+chr(117)+chr(100)+chr(121)+chr(95)+chr(105)+chr(100)][-4:]} cat={f[chr(99)+chr(97)+chr(116)+chr(101)+chr(103)+chr(111)+chr(114)+chr(121)]} grp={x.grp} sites={x.sites} comp={x.comp} ms={x.ms_kw} sc={x.cs_fracture:.1f} | {q[:170]}")
