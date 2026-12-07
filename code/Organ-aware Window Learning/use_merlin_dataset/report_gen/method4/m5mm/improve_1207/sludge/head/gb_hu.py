import sys, numpy as np, pandas as pd
from pathlib import Path
from scipy import ndimage as ndi
M5=Path("/mnt/home/tony.tu/Tony/merlin_m4"); out=Path(sys.argv[3])
k,n=int(sys.argv[1]),int(sys.argv[2])
ids=pd.read_csv(M5/"oof5/folds.csv")["study_id"].tolist()[k::n]
Q=[5,10,25,50,75,90,95]
rows=[]
for sid in ids:
    r={"study_id":sid}
    try:
        z=np.load(M5/"ts5/prep"/f"{sid}.npz"); h=z["hu"].astype(np.float32); u=z["units"]; A=z["affine"]
        gb=u==6; r["gb_n"]=int(gb.sum())
        if gb.sum()>=10:
            core=ndi.binary_erosion(gb,iterations=1); r["core_n"]=int(core.sum())
            for nm,m in (("all",gb),("core",core if core.sum()>=10 else gb)):
                v=h[m]; r[f"{nm}_mean"]=v.mean(); r[f"{nm}_sd"]=v.std()
                for q,p in zip(Q,np.percentile(v,Q)): r[f"{nm}_p{q}"]=p
                r[f"{nm}_max"]=v.max()
                for t in (20,40,60,100): r[f"{nm}_f{t}"]=(v>t).mean()
            # AP gradient
            idx=np.argwhere(gb).astype(np.float64); w=(A[:3,:3]@idx.T).T
            sp=np.argwhere(u==12)
            ap=int(np.argmax(np.abs(A[1,:3]))) if False else None
            wy=w[:,1]; 
            if len(sp)>0:
                wsp=(A[:3,:3]@sp.mean(0))
                sgn=np.sign(wsp[1]-w[:,1].mean()) or 1.0   # +1 if spine has larger y => posterior = +y
            else: sgn=-1.0
            post=sgn*wy; post=(post-post.mean())
            v=h[gb]
            if post.std()>1e-6:
                r["ap_slope"]=np.polyfit(post/ (post.std()),v,1)[0]
                lo,hi=np.percentile(post,[33,67]); a_=v[post<=lo]; p_=v[post>=hi]
                r["ap_diff"]=p_.mean()-a_.mean(); r["ap_p90diff"]=np.percentile(p_,90)-np.percentile(a_,90)
            # z gradient (cranio-caudal) not used; layering vs liver
            lv=h[u==1]
            if len(lv): r["liver_mean"]=lv.mean(); r["gb_minus_liver"]=r["core_mean"]-lv.mean()
            # texture: local sd within core
            r["grad_mean"]=float(np.mean(np.abs(np.array(np.gradient(ndi.gaussian_filter(h,0.7))))[:, core].sum(0))) if core.sum()>=10 else np.nan
    except Exception as e:
        r["err"]=str(e)[:80]
    rows.append(r)
pd.DataFrame(rows).to_csv(out/f"hu_parts/part_{k}.csv",index=False)
