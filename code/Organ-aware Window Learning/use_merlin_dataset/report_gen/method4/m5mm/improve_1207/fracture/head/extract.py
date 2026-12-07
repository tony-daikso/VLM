import sys,numpy as np,pandas as pd
M5="/mnt/home/tony.tu/Tony/merlin_m4";H=M5+"/fracture_improve/head"
k,K=int(sys.argv[1]),int(sys.argv[2])
m=pd.read_csv(M5+"/feat5/manifest.csv");assert set(m.split)<={"train","val"}
m=m.iloc[k::K]
sel=np.r_[55:60,60:270,794:874]
X=np.zeros((len(m),len(sel),448),np.float16);M=np.zeros((len(m),len(sel)),bool)
for i,(s,p) in enumerate(zip(m.study_id,m.path)):
    z=np.load(M5+"/feat5/"+p);X[i]=z["tok"][sel];M[i]=z["mask"][sel]
np.savez(H+f"/tok/p{k}.npz",ids=m.study_id.values.astype(str),X=X,M=M,sel=sel)
