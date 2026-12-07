import sys, os, time, json, numpy as np, nibabel as nib
from scipy import ndimage as ndi
M5=os.environ.get("M5","/mnt/home/tony.tu/Tony/merlin_m4")
# TotalSegmentator v2 total labels
VERT={'L5':27,'L4':28,'L3':29,'L2':30,'L1':31,'T12':32,'T11':33,'T10':34,'T9':35}
CORD=79
RIBL=list(range(92,104)); RIBR=list(range(104,116))
HIP=(77,78); FEM=(75,76); SAC=25
def comps(m):
    l,n=ndi.label(m); 
    if n==0: return 0,0.0,0
    c=np.bincount(l.ravel())[1:]; return n,c.max()/c.sum(),int(c.sum())
def vert_feats(seg,hu,cord_c,lab):
    m=seg==lab; n=m.sum()
    if n<150: return None
    z,y,x=np.nonzero(m)
    if z.max()-z.min()<3: return None
    zs=slice(z.min(),z.max()+1)
    # in-plane direction from cord to vertebra
    cm=(seg[zs]==CORD); 
    if cm.sum()>5:
        cz,cy,cx=np.nonzero(cm); c=np.array([cy.mean(),cx.mean()])
    elif cord_c is not None: c=cord_c
    else: return None
    v=np.array([y.mean(),x.mean()])-c; nv=np.linalg.norm(v)
    if nv<1e-3: return None
    u=v/nv; w=np.array([-u[1],u[0]])
    t=(y-c[0])*u[0]+(x-c[1])*u[1]; s=(y-c[0])*w[0]+(x-c[1])*w[1]
    k=t>0.5   # body: ahead of cord centre
    if k.sum()<80: return None
    zb,tb,sb=z[k],t[k],s[k]
    t0,t1=tb.min(),tb.max()
    if t1-t0<3: return None
    bins=np.minimum(((tb-t0)/(t1-t0+1e-6)*3).astype(int),2)
    H=[]
    sbi=np.round(sb).astype(int)
    for b in range(3):
        sel=bins==b; hs=[]
        for sv in np.unique(sbi[sel]):
            q=sel&(sbi==sv); zz=zb[q]
            if len(zz)>=2: hs.append(zz.max()-zz.min()+1)
        H.append(np.mean(hs)*3.0 if hs else np.nan)
    Hp,Hm,Ha=H
    er=ndi.binary_erosion(m,iterations=1)
    core=hu[er] if er.sum()>20 else hu[m]
    return dict(Hp=Hp,Hm=Hm,Ha=Ha,vol=n*27/1000.,hu_mean=float(core.mean()),hu_p10=float(np.percentile(core,10)),
                hu_low=float((core<100).mean()),zc=float(z.mean()),
                ratio_ap=Ha/Hp if Hp>0 else np.nan, ratio_mp=Hm/Hp if Hp>0 else np.nan, ratio_ma=Hm/Ha if Ha>0 else np.nan,
                cord_c=c)
def feats(sid):
    d=np.load(f"{M5}/ts5/prep/{sid}.npz",allow_pickle=True); hu=d['hu'].astype(np.float32)
    seg=np.asarray(nib.load(f"{M5}/ts5/masks/{sid}.nii.gz").dataobj).transpose(2,1,0)
    assert seg.shape==hu.shape,(seg.shape,hu.shape)
    f={}
    V={}; cc=None
    for nme,lab in VERT.items():
        r=vert_feats(seg,hu,cc,lab)
        if r is not None: cc=r['cord_c']; V[nme]=r
    names=list(VERT)
    f['n_vert']=len(V)
    for key in ['ratio_ap','ratio_mp','ratio_ma']:
        a=np.array([V[n][key] for n in V if np.isfinite(V[n][key])])
        f[f'v_{key}_min']=a.min() if len(a) else np.nan
        f[f'v_{key}_mean']=a.mean() if len(a) else np.nan
    # relative to neighbours
    rel_h=[];rel_hu=[];rel_vol=[]; 
    for i,n in enumerate(names):
        if n not in V: continue
        nb=[V[names[j]] for j in (i-1,i+1) if 0<=j<len(names) and names[j] in V]
        if not nb: continue
        mh=np.nanmean([(b['Ha']+b['Hm']+b['Hp'])/3 for b in nb]); h=np.nanmean([V[n]['Ha'],V[n]['Hm'],V[n]['Hp']])
        rel_h.append(h/mh); rel_hu.append(V[n]['hu_mean']-np.mean([b['hu_mean'] for b in nb])); rel_vol.append(V[n]['vol']/np.mean([b['vol'] for b in nb]))
        # wedge ratio relative to neighbours
    f['v_relh_min']=min(rel_h) if rel_h else np.nan
    f['v_relhu_min']=min(rel_hu) if rel_hu else np.nan
    f['v_relvol_min']=min(rel_vol) if rel_vol else np.nan
    f['v_hu_min']=min(V[n]['hu_mean'] for n in V) if V else np.nan
    f['v_hu_mean']=np.mean([V[n]['hu_mean'] for n in V]) if V else np.nan
    f['v_hulow_max']=max(V[n]['hu_low'] for n in V) if V else np.nan
    f['v_hup10_min']=min(V[n]['hu_p10'] for n in V) if V else np.nan
    # L1-L4 specific
    for n in ['L1','L2','L3']:
        f[f'{n}_hu']=V[n]['hu_mean'] if n in V else np.nan
    # ribs
    ex=0;lost=0;tot=0;nr=0;hmax=[];hstd=[];ncomp=0
    for side in (RIBL,RIBR):
        vols=[]
        for lab in side:
            m=seg==lab
            if m.sum()<30: continue
            nrr,fr,sz=comps(m); nr+=1; ncomp+=nrr; ex+=max(0,nrr-1); lost+=(1-fr); 
            h=hu[m]; hmax.append(np.percentile(h,95)); hstd.append(h.std()); vols.append(sz)
        tot+=sum(vols)
    f['rib_n']=nr; f['rib_extra_comp']=ex; f['rib_frag_frac']=lost; f['rib_frag_per_rib']=lost/max(nr,1)
    f['rib_hu_p95_max']=max(hmax) if hmax else np.nan; f['rib_hu_std_mean']=np.mean(hstd) if hstd else np.nan
    # rib L/R volume asym
    vl=sum((seg==l).sum() for l in RIBL); vr=sum((seg==l).sum() for l in RIBR)
    f['rib_asym']=abs(vl-vr)/max(vl+vr,1)
    # pelvis / femur
    for nme,(a,b) in {'hip':HIP,'fem':FEM}.items():
        ma,mb=seg==a,seg==b; va,vb=ma.sum(),mb.sum()
        f[f'{nme}_asym']=abs(va-vb)/max(va+vb,1) if va+vb>0 else np.nan
        ca,fa,_=comps(ma); cb,fb,_=comps(mb)
        f[f'{nme}_extra_comp']=max(0,ca-1)+max(0,cb-1); f[f'{nme}_frag']=(1-fa if ca else 0)+(1-fb if cb else 0)
        f[f'{nme}_hu_asym']=abs(hu[ma].mean()-hu[mb].mean()) if va>50 and vb>50 else np.nan
        f[f'{nme}_vol']=(va+vb)*27/1000.
    sc=seg==SAC; f['sac_hu']=hu[sc].mean() if sc.sum()>50 else np.nan
    # hardware proxy: very dense voxels in bone / anywhere
    f['hw_vox']=int((hu>2500).sum())
    bone=(seg>=25)&(seg<=50)|(seg>=69)&(seg<=78)|(seg>=92)&(seg<=117)
    f['bone_hu_med']=float(np.median(hu[bone])) if bone.sum() else np.nan
    return f
if __name__=="__main__":
    ids=[l.strip() for l in open(sys.argv[1])]; out=sys.argv[2]; import pandas as pd
    from multiprocessing import Pool
    t=time.time()
    def run(s):
        t0=time.time()
        try: r=feats(s)
        except Exception as e: r={'err':repr(e)[:80]}
        r['study_id']=s; r['sec']=time.time()-t0; return r
    with Pool(int(os.environ.get('NP','8'))) as p: R=p.map(run,ids,chunksize=2)
    pd.DataFrame(R).to_csv(out,index=False); print('wall',time.time()-t)
