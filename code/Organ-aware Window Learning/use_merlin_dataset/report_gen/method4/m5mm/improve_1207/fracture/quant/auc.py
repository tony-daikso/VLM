import pandas as pd,numpy as np,sys
from sklearn.metrics import roc_auc_score
M5="/mnt/home/tony.tu/Tony/merlin_m4"
f=pd.read_csv(sys.argv[1]); l=pd.read_csv(f"{M5}/oof5_split/labels/labels_cs_fracture_trval.csv")[['study_id','split','y_cs']]
d=f.merge(l,on='study_id'); assert (d.split=='train').all(); d=d.dropna(subset=['y_cs'])
print(len(d),d.y_cs.sum(),'err',d.get('err',pd.Series()).notna().sum(),'sec/case',d.sec.mean())
rows=[]
for c in f.columns:
    if c in('study_id','sec','err'):continue
    x=d[c]; k=x.notna()
    if k.sum()<30 or d.y_cs[k].nunique()<2 or x[k].nunique()<2: continue
    a=roc_auc_score(d.y_cs[k],x[k]); rows.append((c,round(a,3),round(max(a,1-a),3),int(k.sum()),round(x.isna().mean(),2)))
print(pd.DataFrame(rows,columns=['feat','auc','auc_dir','n','nan']).sort_values('auc_dir',ascending=False).to_string(index=False))
