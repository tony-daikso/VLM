import os, sys
sys.addaudithook(lambda e,a: (_ for _ in ()).throw(PermissionError(str(a[0]))) if e=="open" and a and isinstance(a[0],str) and any(f in a[0] for f in ("/CTDATA","/owl18/masks/","ft_cache","test_locked","valid_","mosaic_attenuation_analysis")) else None)
os.nice(10)
import numpy as np, pandas as pd
M="/home/daikso_spark/Desktop/Tony/mosaic_5mm/F_MIL"; H="/home/daikso_spark/Desktop/Tony/mosaic_5mm/H_error/H3_image"
c=pd.read_csv(f"{H}/in/cases.csv"); grp=dict(zip(c.volume_name,c.grp))
rows=[]
for k in range(5):
    o=pd.read_csv(f"{M}/runs/pilot_spark/oof_fold{k}.csv"); A=np.load(f"{M}/runs/pilot_spark/att_oof_fold{k}.npy").astype(np.float32)
    for v,a in zip(o.volume.values,A):
        if v not in grp: continue
        m=np.load(f"{M}/work/meta/{v}.npz"); assert abs(float(m["zooms"][2])-5)<1e-3
        t=np.argsort(-a)[:13]
        rows.append(dict(volume_name=v,grp=grp[v],yf_top=m["y_frac"][t].mean(),yf_all=m["y_frac"].mean(),zf_top=m["z_frac"][t].mean(),zf_all=m["z_frac"].mean(),
            dep_top=m["depth_mm"][t].mean(),dep_all=m["depth_mm"].mean(),post_top=(m["y_frac"][t]<1/3).mean(),post_all=(m["y_frac"]<1/3).mean(),
            low_top=(m["z_frac"][t]<1/3).mean(),low_all=(m["z_frac"]<1/3).mean(),
            lll=np.isin(m["lobe"][t],[11,14]).mean(), ent=float(-(a/a.sum()*np.log(a/a.sum()+1e-12)).sum()/np.log(128)), amax=float(a.max()/a.sum())))
d=pd.DataFrame(rows); d.to_csv(f"{H}/in/att_summary.csv",index=False)
print(d.groupby("grp").agg(n=("yf_top","size"),yf_top=("yf_top","mean"),yf_all=("yf_all","mean"),post_top=("post_top","mean"),post_all=("post_all","mean"),zf_top=("zf_top","mean"),low_top=("low_top","mean"),low_all=("low_all","mean"),dep_top=("dep_top","mean"),dep_all=("dep_all","mean"),ent=("ent","mean")).round(3).to_string())
