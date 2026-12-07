import pandas as pd, numpy as np, json
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr, rankdata
M='/mnt/home/tony.tu/Tony/merlin_m4/'; O=M+'fracture_improve/ts_ft/compare_fold0/'
f=pd.read_csv(M+'oof5/folds.csv'); f=f[(f.split=='train')&(f.fold==0)][['study_id']]
y=pd.read_csv(M+'oof5_split/labels/labels_cs_fracture_trval.csv')[['study_id','y_cs']]
d=f.merge(y,on='study_id')
d=d.merge(pd.read_csv(M+'oof5_split/scores_cs_fracture_trval.csv')[['study_id','cs_fracture']].rename(columns={'cs_fracture':'S5'}),on='study_id')
d=d.merge(pd.read_csv(M+'fracture_improve/head/scores/NESTED_final.csv')[['study_id','score_nested_oof']].rename(columns={'score_nested_oof':'Bunit'}),on='study_id')
d=d.merge(pd.read_csv(M+'fracture_improve/r4/cpu/scores_selected.csv')[['study_id','sel_score']].rename(columns={'sel_score':'BSR'}),on='study_id')
for r in ['f0_full','f0_last2']:
    s=pd.read_csv(M+'fracture_improve/ts_ft/runs/%s/fold_scores_best.csv'%r)[['study_id','y','logit']]
    d=d.merge(s.rename(columns={'logit':'FT_'+r,'y':'y_'+r}),on='study_id',how='left')
print(len(d), d.y_cs.isna().sum(), d.y_cs.sum())
for r in ['f0_full','f0_last2']:
    m=d['y_'+r].notna()&d.y_cs.notna(); print(r,'match',m.sum(),'label agree',(d.loc[m,'y_'+r]==d.loc[m,'y_cs']).mean())
d=d[d.y_cs.notna()].copy(); d.to_csv(O+'fold0_merged.csv',index=False)
z=lambda a:(a-a.mean())/a.std()
rng=np.random.default_rng(0); y=d.y_cs.values; n=len(y); B=2000
idx=[rng.integers(0,n,n) for _ in range(B)]
idx=[i for i in idx if 0<y[i].sum()<n]
def boot(s):
    return np.array([roc_auc_score(y[i],s[i]) for i in idx])
sc={'S5':d.S5.values,'Bunit':d.Bunit.values,'B+S5+RADAR':d.BSR.values}
for r in ['f0_full','f0_last2']: sc['FT_'+r]=d['FT_'+r].values
for r in ['f0_full','f0_last2']:
    sc['FT_%s+BSR(z mean)'%r]=(z(d['FT_'+r])+z(d.BSR)).values/2
rows=[];bs={}
for k,s in sc.items():
    b=boot(s); bs[k]=b; rows.append(dict(model=k,auc=roc_auc_score(y,s),lo=np.percentile(b,2.5),hi=np.percentile(b,97.5)))
res=pd.DataFrame(rows); res.to_csv(O+'auc_fold0.csv',index=False); print(res.round(4).to_string())
def pd_(a,b):
    x=np.array([roc_auc_score(y[i],sc[a][i])-roc_auc_score(y[i],sc[b][i]) for i in idx])
    return dict(a=a,b=b,diff=roc_auc_score(y,sc[a])-roc_auc_score(y,sc[b]),lo=np.percentile(x,2.5),hi=np.percentile(x,97.5))
pr=[]
for r in ['f0_full','f0_last2']:
    F='FT_'+r
    for b in ['S5','Bunit','B+S5+RADAR']: pr.append(pd_(F,b))
    pr.append(pd_(F+'+BSR(z mean)','B+S5+RADAR')); pr.append(pd_(F+'+BSR(z mean)',F))
pr.append(pd_('FT_f0_full','FT_f0_last2'))
pr=pd.DataFrame(pr); pr.to_csv(O+'paired_diff.csv',index=False); print(pr.round(4).to_string())
rc=[]
for r in ['f0_full','f0_last2']:
    F='FT_'+r
    rc.append(dict(run=r,spearman_vs_BSR=spearmanr(d[F],d.BSR)[0],spearman_vs_Bunit=spearmanr(d[F],d.Bunit)[0],spearman_vs_S5=spearmanr(d[F],d.S5)[0],
      spearman_pos_only_vs_BSR=spearmanr(d[F][y==1],d.BSR[y==1])[0],spearman_neg_only_vs_BSR=spearmanr(d[F][y==0],d.BSR[y==0])[0]))
rc=pd.DataFrame(rc); rc.to_csv(O+'rank_corr.csv',index=False); print(rc.round(3).to_string())
# sensitivity at fixed specificity
for k in ['B+S5+RADAR','FT_f0_full','FT_f0_full+BSR(z mean)','FT_f0_last2+BSR(z mean)']:
    s=sc[k]; t=np.quantile(s[y==0],0.9); print(k,'sens@spec90',(s[y==1]>t).mean().round(3))
# checkpoint curves
for r in ['f0_full','f0_last2']:
    L=json.load(open(M+'fracture_improve/ts_ft/runs/%s/log.json'%r))['log']; a=np.array([e['fold_auc'] for e in L])
    print(r,'min %.3f max %.3f last %.3f mean(last5) %.3f mean(all) %.3f'%(a.min(),a.max(),a[-1],a[-5:].mean(),a.mean()))
