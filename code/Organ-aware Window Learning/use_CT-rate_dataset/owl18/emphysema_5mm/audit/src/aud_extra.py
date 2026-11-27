"""AUDIT (read-only): GBM without kgroup/manu (acquisition-metadata shortcut) + mask-QC outliers by label."""
import os, json
for k in ("OMP_NUM_THREADS",): os.environ[k] = "6"
os.nice(10)
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
W = os.path.expanduser("~/Desktop/Tony/emphysema_5mm/B_quant/work")
M = pd.read_csv(f"{W}/meta.csv", index_col=0); X = pd.read_csv(f"{W}/features_5mm.csv.gz", index_col=0); M = M.loc[X.index]
G = pd.read_csv(f"{W}/gbm_fusion_scores.csv.gz", index_col=0).loc[X.index]
tr = (M.split == "train").values; dv = (M.split == "dev").values; fold = M.fold.values.astype(int)
y = M.emph_binary.values.astype(float); lab = ~np.isnan(y); trD = tr & lab; dvD = dv & lab; yf = np.nan_to_num(y)
sev = M.severity.values; yS = np.where(sev == "嚴重", 1.0, np.where(sev == "陰性", 0.0, np.nan)); trS = tr & ~np.isnan(yS); dvS = dv & ~np.isnan(yS)
QC = [c for c in X.columns if not c.endswith(("_b", "_eb"))]
P = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=0)
out = {}
def run(Q, yy, rt, rd, cat):
    oof = np.full(len(Q), np.nan)
    for k in range(5):
        fit = rt & (fold != k); pr = rt & (fold == k)
        oof[pr] = HistGradientBoostingClassifier(categorical_features=cat, **P).fit(Q[fit], yy[fit]).predict_proba(Q[pr])[:, 1]
    m = HistGradientBoostingClassifier(categorical_features=cat, **P).fit(Q[rt], yy[rt])
    return roc_auc_score(yy[rt], oof[rt]), roc_auc_score(yy[rd], m.predict_proba(Q[rd])[:, 1])
Qn = X[QC].values
out["D0_no_kgroup_manu (oof, dev)"] = run(Qn, yf, trD, dvD, None)
out["D0_stored (oof, dev)"] = (roc_auc_score(yf[trD], G.gbm_q.values[trD]), roc_auc_score(yf[dvD], G.gbm_q.values[dvD]))
out["sev_no_kgroup_manu (oof, dev)"] = run(Qn, np.nan_to_num(yS), trS, dvS, None)
out["sev_stored (oof, dev)"] = (roc_auc_score(yS[trS], G.gbm_sev.values[trS]), roc_auc_score(yS[dvS], G.gbm_sev.values[dvS]))
Qk = np.column_stack([pd.Categorical(M.kgroup).codes, pd.Categorical(M.manu).codes])
out["D0_kgroup_manu_only (oof, dev)"] = run(Qk.astype(float), yf, trD, dvD, np.array([True, True]))
# mask QC outliers
bad = (X.whole_p50 > -500) | (X.lung_ml < 1000) | (X.lung_ml > 9500)
out["qc_outliers_n"] = int(bad.sum()); out["qc_outliers_by_split"] = M.split[bad].value_counts().to_dict()
out["qc_outliers_by_severity"] = M.severity[bad].value_counts().to_dict()
out["qc_whole_p50_gt_-500"] = int((X.whole_p50 > -500).sum()); out["qc_lung_ml_lt_1000"] = int((X.lung_ml < 1000).sum()); out["qc_lung_ml_gt_9500"] = int((X.lung_ml > 9500).sum())
out["qc_whole_mean_gt_-600"] = int((X.whole_mean > -600).sum())
ok = ~bad.values
out["D0_stored_oof_excl_qc"] = roc_auc_score(yf[trD & ok], G.gbm_q.values[trD & ok])
try:
    ref = set(open(os.path.expanduser("~/Desktop/Tony/nod5/lists/lung_hu_p50_gt_m500.txt")).read().split())
    out["nod5_list_p50_gt_-500_n"] = len(ref); out["overlap_with_our_p50"] = len(ref & set(X.index[X.whole_p50 > -500]))
except Exception as e:
    out["nod5_list"] = repr(e)
print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
