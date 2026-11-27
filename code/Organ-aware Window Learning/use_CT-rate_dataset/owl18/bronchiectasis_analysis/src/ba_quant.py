"""Q8: image quantitative airway / density features (nodule_feats/cases, 7,402 train/dev cases; read from the already-parsed
fibrosis_analysis/work/quant_raw.pkl, read-only) for 支氣管擴張 and 支氣管周圍增厚.
Single-feature AUROC (direction-corrected) + age-matched, partial correlation with age, small HistGradientBoosting (xgboost not installed) on the subset,
cross-fitted fusion with the current best score.  Labels are never changed.  Writes tables/q8_*.csv"""
import sys, json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/bronchiectasis_analysis/src")
from ba_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
Q = pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl")
Q = Q[Q.index.isin(M.index)]
X = Q.copy()
eps = 1e-6
# derived airway ratios (normalise by lung / artery size)
X["r_aw_art_inlung"] = Q.a_aw_inlung_ml / (Q.a_art_inlung_ml + eps)
X["r_aw_lung"] = Q.a_aw_inlung_ml / (Q.d_lung_vol_ml + eps)
X["r_awwall_aw_inlung"] = Q.a_awwall_inlung_ml / (Q.a_aw_inlung_ml + eps)
X["r_awwall_lung"] = Q.a_awwall_inlung_ml / (Q.d_lung_vol_ml + eps)
for s in ("10", "20", "30"):
    X[f"r_aw_art_shell{s}"] = Q[f"a_aw_shell{s}_ml"] / (Q[f"a_art_shell{s}_ml"] + eps)
    X[f"r_aw_shell{s}_frac"] = Q[f"a_aw_shell{s}_ml"] / (Q[f"a_shell{s}_ml"] + eps)
    X[f"r_awwall_shell{s}_frac"] = Q[f"a_awwall_shell{s}_ml"] / (Q[f"a_shell{s}_ml"] + eps)
    X[f"r_end_shell{s}_per_L"] = Q[f"a_aw_end_shell{s}_n"] / (Q[f"a_shell{s}_ml"] / 1000 + eps)
X["r_end_per_L"] = Q.a_aw_end_n / (Q.d_lung_vol_ml / 1000 + eps)
X["r_skel_per_L"] = Q.a_aw_skel_n / (Q.d_lung_vol_ml / 1000 + eps)
X["r_aw_art_skel"] = Q.a_aw_skel_n / (Q.a_art_skel_n + eps)
for l in ["LUL", "LLL", "RUL", "RML", "RLL"]:
    X[f"r_aw_art_{l}"] = Q[f"a_aw_{l}_ml"] / (Q[f"a_art_{l}_ml"] + eps)
X["r_aw_art_lobe_max"] = X[[f"r_aw_art_{l}" for l in ["LUL", "LLL", "RUL", "RML", "RLL"]]].max(1)
X["r_aw_art_lower"] = (Q.a_aw_LLL_ml + Q.a_aw_RLL_ml) / (Q.a_art_LLL_ml + Q.a_art_RLL_ml + eps)
X = X.replace([np.inf, -np.inf], np.nan)
feats = [c for c in X.columns if c.startswith(("a_", "r_", "d_lung_", "d_lower_", "d_upper_"))]
D = M.loc[X.index]
tr = D[D.split == "train"]; dv = D[D.split == "dev"]
print("subset train", len(tr), "dev", len(dv), flush=True)
TARGETS = {"bronchiectasis": "支氣管擴張", "peribronchial_thickening": "支氣管周圍增厚"}

rows = []
for f, zh in TARGETS.items():
    t = tr[tr["y_" + f].notna()]; y = t["y_" + f].values
    neg = t[t["y_" + f] == 0]
    for c in feats:
        v = X.loc[t.index, c].values
        if np.isnan(v).mean() > .2:
            continue
        a = auroc(y, v); sgn = 1 if a >= .5 else -1
        rows.append({"疾病": zh, "特徵": c, "AUROC": max(a, 1 - a), "方向": "高→陽性" if sgn > 0 else "低→陽性",
                     "年齡配對": matched_auc(y, sgn * v, t.age.values),
                     "陰性中與年齡Spearman": pd.Series(X.loc[neg.index, c]).corr(neg.age, method="spearman"),
                     "dev": (lambda dd: auroc(dd["y_" + f].values, sgn * X.loc[dd.index, c].values))(dv[dv["y_" + f].notna()])})
S1 = pd.DataFrame(rows).sort_values(["疾病", "年齡配對"], ascending=[True, False])
S1.to_csv(T + "q8_single_feature_auc.csv", index=False)
for zh in TARGETS.values():
    print(S1[S1.疾病 == zh].head(15).to_string(), flush=True)

# models on the subset
def cv(model_fn, Xtr, y, folds, Xdv):
    oof = np.full(len(y), np.nan)
    for k in sorted(np.unique(folds)):
        m = folds == k
        mdl = model_fn().fit(Xtr[~m], y[~m]); oof[m] = mdl.predict_proba(Xtr[m])[:, 1]
    return oof, model_fn().fit(Xtr, y).predict_proba(Xdv)[:, 1]


gbm = lambda: HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=.05, min_samples_leaf=40,
                                             l2_regularization=2.0, random_state=0)
lrf = lambda: LogisticRegression(C=1.0, max_iter=2000)
rows = []
for f, zh in TARGETS.items():
    t = tr[tr["y_" + f].notna()]; d = dv[dv["y_" + f].notna()]
    y = t["y_" + f].values.astype(int); yd = d["y_" + f].values.astype(int); fo = t.fold.values
    Xa = X.loc[t.index, feats].values; Xad = X.loc[d.index, feats].values
    awf = [c for c in feats if c.startswith(("a_", "r_"))]
    Xw = X.loc[t.index, awf].values; Xwd = X.loc[d.index, awf].values
    s0 = logit(t["s_" + f].values); s0d = logit(d["s_" + f].values)
    age = lambda z: np.c_[(z.age.fillna(50) - 50) / 15]

    def rec(name, o, od):
        rows.append({"疾病": zh, "模型": name, "OOF": auroc(y, o), "OOF年齡配對": matched_auc(y, o, t.age.values),
                     "dev": auroc(yd, od), "dev年齡配對": matched_auc(yd, od, d.age.values), "n_train": len(y), "npos_train": int(y.sum()),
                     "n_dev": len(yd), "npos_dev": int(yd.sum())})
    rec("現行最佳（子集）", s0, s0d)
    og, odg = cv(gbm, Xw, y, fo, Xwd); rec("氣道特徵 GBM", og, odg)
    oa, oda = cv(gbm, Xa, y, fo, Xad); rec("氣道＋密度特徵 GBM", oa, oda)
    # fusion: logistic on [current logit, GBM logit] cross-fitted (GBM OOF already out-of-fold)
    Z = np.c_[s0, logit(np.clip(oa, 1e-4, 1 - 1e-4))]; Zd = np.c_[s0d, logit(np.clip(oda, 1e-4, 1 - 1e-4))]
    of, odf = cv(lrf, Z, y, fo, Zd); rec("融合：現行＋定量 GBM（logistic）", of, odf)
    Z2 = np.c_[s0, Xw]; Z2d = np.c_[s0d, Xwd]
    o2, od2 = cv(gbm, Z2, y, fo, Z2d); rec("GBM：現行 logit＋氣道特徵", o2, od2)
    # other-disease logits + quant (does airway quant add beyond the 18-score vector?)
    oth = [g for g in FINDINGS]
    L = logit(t[["s_" + g for g in oth]].values); Ld = logit(d[["s_" + g for g in oth]].values)
    o3, od3 = cv(gbm, np.c_[L, Xw], y, fo, np.c_[Ld, Xwd]); rec("GBM：18 類 logit＋氣道特徵", o3, od3)
    o4, od4 = cv(gbm, L, y, fo, Ld); rec("GBM：18 類 logit（對照）", o4, od4)
Q8 = pd.DataFrame(rows); Q8.to_csv(T + "q8_models.csv", index=False); print(Q8.to_string(), flush=True)

# descriptive: key airway features by bx label group (train subset)
key = ["r_aw_art_inlung", "a_ba_in_gt1_all", "a_ba_in_gt15_all", "a_ba_in_p90_all", "a_aw_dlum_p90_all", "r_end_per_L",
       "r_end_shell10_per_L", "r_aw_shell10_frac", "r_awwall_aw_inlung", "a_aw_wt_p90_all", "r_aw_art_lower"]
grp = np.select([tr.y_bronchiectasis == 1, tr.neg_type == "absent_整體正常句", tr.neg_type == "unmentioned"], ["支擴陽性", "整體正常句", "unmentioned"], "其他")
G = X.loc[tr.index, key].groupby(grp).median().T
G.to_csv(T + "q8_feature_medians_by_group.csv"); print(G.to_string())
