import os; os.environ["OMP_NUM_THREADS"]="2"
import pandas as pd, re, collections
R="/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv"
U="/media/daikso/Tony/CT-rate/owl18/all5mm/heads/U5_opt6/data5mm"
r=pd.read_csv(R); r["volume"]=r.VolumeName.str.replace(".nii.gz","",regex=False)
a=pd.read_csv(U+"/opt6_aux_traindev.csv",usecols=["volume","split","st_hiatal_hernia"])
assert not a.volume.str.startswith("valid").any()
d=a.merge(r,on="volume",how="left"); print("missing reports",d.Findings_EN.isna().sum())
d["txt"]=(d.Findings_EN.fillna("")+" || "+d.Impressions_EN.fillna(""))
d["pos"]=d.st_hiatal_hernia.isin(["present"])
def sents(t): return re.split(r"(?<=[.;])\s+|\|\|",t)
for key,pat in [("herni",r"herni\w*"),("hiat",r"hiat\w*"),("stomach_thor",r"(stomach|gastric|fundus)[^.]{0,60}(thora|diaphragm|mediast|hiat)")]:
  for grp,sub in [("POS",d[d.pos]),("NEG",d[d.st_hiatal_hernia.isin(["unmentioned","absent"])])]:
    c=collections.Counter()
    for t in sub.txt:
      for s in sents(t):
        m=re.search(pat,s,re.I)
        if m:
          w=re.sub(r"\d+","#",s.lower())[:90]; c[w]+=1
    print("=====",key,grp,sum(c.values()))
    for w,n in c.most_common(25): print(n,"|",w)
