"""Quantitative image features (nodule_feats/cases densitometry + airway; 7,402 train/dev cases; read from the already-parsed
fibrosis_analysis/work/quant_raw.pkl, read-only) for 肺塌陷.  Single-feature AUROC (direction-corrected) + age-matched + age
correlation, sklearn HistGradientBoosting (xgboost not installed) on the subset, cross-fitted fusion with the current best score,
per-group AUROC (current vs quant vs fusion).  Labels are never changed.  Writes tables/q8_*.csv, q9_*.csv, work/quant_scores.pkl"""
import sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/src")
from at_common import *

T = FA + "/tables/"
PE = "pleural_effusion"; FIB = "pulmonary_fibrotic_sequela"
M = pd.read_pickle(FA + "/work/master.pkl")
Q = pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl")
Q = Q[Q.index.isin(M.index)]
eps = 1e-6
D = pd.DataFrame(index=Q.index)
for s in ["mean", "haa", "dense250", "p85", "p95", "sd", "laa950"]:
    D[f"x_low_minus_up_{s}"] = Q[f"d_zlow_{s}"] - Q[f"d_zup_{s}"]
    D[f"x_LR_absdiff_{s}"] = (Q[f"d_left_{s}"] - Q[f"d_right_{s}"]).abs()
    D[f"x_lowerL_R_absdiff_{s}"] = (Q[f"d_L_zlow_{s}"] - Q[f"d_R_zlow_{s}"]).abs()
    lob = Q[[f"d_{l}_{s}" for l in ["LUL", "LLL", "RUL", "RML", "RLL"]]]
    D[f"x_lobe_max_{s}"] = lob.max(1); D[f"x_lobe_range_{s}"] = lob.max(1) - lob.min(1)
for l in ["LUL", "LLL", "RUL", "RML", "RLL"]:
    D[f"x_{l}_volfrac"] = Q[f"d_{l}_vol_ml"] / (Q.d_lung_vol_ml + eps)
D["x_lobe_volfrac_min_rel"] = pd.concat([D["x_LUL_volfrac"] / .23, D["x_LLL_volfrac"] / .20, D["x_RUL_volfrac"] / .19,
                                         D["x_RML_volfrac"] / .09, D["x_RLL_volfrac"] / .25], axis=1).min(1)
D["x_lower_volfrac"] = Q.d_lower_vol_ml / (Q.d_lung_vol_ml + eps)
D["x_LR_volratio"] = Q.d_left_vol_ml / (Q.d_right_vol_ml + eps)
D["x_LR_volratio_abslog"] = np.log(D.x_LR_volratio.clip(1e-3)).abs()
D["x_dense_ml_lower"] = Q.d_lower_dense250 * Q.d_lower_vol_ml
D["x_dense_ml_lung"] = Q.d_lung_dense250 * Q.d_lung_vol_ml
D["x_aw_art_inlung"] = Q.a_aw_inlung_ml / (Q.a_art_inlung_ml + eps)
X = pd.concat([Q, D], axis=1).replace([np.inf, -np.inf], np.nan)
dens = [c for c in X.columns if c.startswith(("d_", "x_"))]
airw = [c for c in X.columns if c.startswith("a_")]
allf = dens + airw
DD = M.loc[X.index]
tr = DD[DD.split == "train"]; dv = DD[DD.split == "dev"]
print("subset train", len(tr), "dev", len(dv), "pos", int(tr.y.sum()), int(dv.y.sum()), flush=True)
t = tr[tr.y.notna()]; d = dv[dv.y.notna()]
y = t.y.values.astype(int); yd = d.y.values.astype(int); fo = t.fold.values
neg = t[t.y == 0]
rows = []
for c in allf:
    v = X.loc[t.index, c].values
    if np.isnan(v).mean() > .2:
        continue
    a = auroc(y, v); sgn = 1 if a >= .5 else -1
    rows.append({"特徵": c, "群": "密度" if c in dens else "氣道", "AUROC": max(a, 1 - a), "方向": "高→陽性" if sgn > 0 else "低→陽性",
                 "年齡配對": matched_auc(y, sgn * v, t.age.values),
                 "陰性中與年齡Spearman": pd.Series(X.loc[neg.index, c]).corr(neg.age, method="spearman"),
                 "dev": auroc(yd, sgn * X.loc[d.index, c].values)})
S1 = pd.DataFrame(rows).sort_values("年齡配對", ascending=False)
S1.to_csv(T + "q8_single_feature_auc.csv", index=False)
print(S1.head(30).to_string(), flush=True)


def cv(model_fn, Xtr, y, folds, Xdv):
    oof = np.full(len(y), np.nan)
    for k in sorted(np.unique(folds)):
        m = folds == k
        mdl = model_fn().fit(Xtr[~m], y[~m]); oof[m] = mdl.predict_proba(Xtr[m])[:, 1]
    return oof, model_fn().fit(Xtr, y).predict_proba(Xdv)[:, 1]


gbm = lambda: HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=.05, min_samples_leaf=40,
                                             l2_regularization=2.0, random_state=0)
lrf = lambda: LogisticRegression(C=1.0, max_iter=3000)
rows = []
SC = {}


def rec(name, o, od):
    SC[name] = (o, od)
    rows.append({"模型": name, "OOF": auroc(y, o), "OOF年齡配對": matched_auc(y, o, t.age.values),
                 "dev": auroc(yd, od), "dev年齡配對": matched_auc(yd, od, d.age.values), "n_train": len(y), "npos_train": int(y.sum()),
                 "n_dev": len(yd), "npos_dev": int(yd.sum())})


s0 = logit(t.s.values); s0d = logit(d.s.values)
age = lambda z: np.c_[(z.age.fillna(50).values - 50) / 15]
rec("現行最佳（子集）", s0, s0d)
og, odg = cv(gbm, X.loc[t.index, dens].values, y, fo, X.loc[d.index, dens].values); rec("密度／容積特徵 GBM", og, odg)
ow, odw = cv(gbm, X.loc[t.index, airw].values, y, fo, X.loc[d.index, airw].values); rec("氣道特徵 GBM", ow, odw)
oa, oda = cv(gbm, X.loc[t.index, allf].values, y, fo, X.loc[d.index, allf].values); rec("密度＋氣道特徵 GBM", oa, oda)
oaa, odaa = cv(gbm, np.c_[X.loc[t.index, allf].values, age(t)], y, fo, np.c_[X.loc[d.index, allf].values, age(d)]); rec("密度＋氣道＋年齡 GBM", oaa, odaa)
Z = np.c_[s0, logit(np.clip(oa, 1e-4, 1 - 1e-4))]; Zd = np.c_[s0d, logit(np.clip(oda, 1e-4, 1 - 1e-4))]
of, odf = cv(lrf, Z, y, fo, Zd); rec("融合：現行＋定量 GBM（logistic）", of, odf)
fus = LogisticRegression(max_iter=3000).fit(Z, y); print("fusion coef (current logit, quant logit):", fus.coef_, flush=True)
Z1 = np.c_[s0, logit(np.clip(og, 1e-4, 1 - 1e-4))]; Z1d = np.c_[s0d, logit(np.clip(odg, 1e-4, 1 - 1e-4))]
o1, od1 = cv(lrf, Z1, y, fo, Z1d); rec("融合：現行＋密度 GBM（logistic）", o1, od1)
o2, od2 = cv(gbm, np.c_[s0, X.loc[t.index, allf].values], y, fo, np.c_[s0d, X.loc[d.index, allf].values]); rec("GBM：現行 logit＋定量特徵", o2, od2)
L = logit(t[["s_" + g for g in FINDINGS]].values); Ld = logit(d[["s_" + g for g in FINDINGS]].values)
o4, od4 = cv(gbm, L, y, fo, Ld); rec("GBM：18 類 logit（對照）", o4, od4)
o3, od3 = cv(gbm, np.c_[L, X.loc[t.index, allf].values], y, fo, np.c_[Ld, X.loc[d.index, allf].values]); rec("GBM：18 類 logit＋定量特徵", o3, od3)
Q8 = pd.DataFrame(rows); Q8.to_csv(T + "q8_models.csv", index=False); print(Q8.to_string(), flush=True)
pd.DataFrame({"q": np.r_[oa, oda], "fu": np.r_[of, odf]}, index=list(t.index) + list(d.index)).to_pickle(FA + "/work/quant_scores.pkl")

# patient-bootstrap CI of the fusion gain (OOF)
W = boot_counts(t.patient_id.values, 500, seed=5)
g_ = np.array([auroc(y, of, w) - auroc(y, s0, w) for w in W])
Wd = boot_counts(d.patient_id.values, 500, seed=6)
gd_ = np.array([auroc(yd, odf, w) - auroc(yd, s0d, w) for w in Wd])
pd.DataFrame([{"集合": "OOF", "增益": auroc(y, of) - auroc(y, s0), "lo": np.percentile(g_, 2.5), "hi": np.percentile(g_, 97.5)},
              {"集合": "dev", "增益": auroc(yd, odf) - auroc(yd, s0d), "lo": np.percentile(gd_, 2.5), "hi": np.percentile(gd_, 97.5)}]
             ).to_csv(T + "q8_fusion_gain_ci.csv", index=False)
print("fusion gain CI OOF", np.percentile(g_, [2.5, 97.5]), "dev", np.percentile(gd_, [2.5, 97.5]), flush=True)

# per-group AUROC (current vs quant vs fusion)
OTH = [f for f in LUNG10 + [FIB] if f != F]
tq = t.assign(q=oa, fu=of); dq = d.assign(q=oda, fu=odf)


def groups(z):
    p = z.y == 1; n = z.y == 0; iso = z[["y_" + f for f in OTH]].fillna(0).sum(1) == 0
    un = z.neg_type == "unmentioned"
    return {"pos": {"全部陽性": p, "<60 歲陽性": p & (z.age < 60), "≥60 歲陽性": p & (z.age >= 60),
                    "線狀／亞節段／盤狀": p & z.grp.isin(["linear", "subseg", "plate"]), "纖維性塌陷": p & (z.grp == "fibroatel"),
                    "被動性／壓迫性": p & (z.grp == "compress"), "肺葉性／節段性": p & (z.grp == "lobar"), "泛稱": p & (z.grp == "generic"),
                    "輕度字眼陽性": p & z.mild & ~z.severe, "無肋膜積液的陽性": p & (z["y_" + PE] == 0), "單純肺塌陷（無其他肺病）": p & iso},
            "neg": {"全部陰性": n, "整體正常句": z.neg_type == "absent_整體正常句", "unmentioned 無其他肺病": un & iso,
                    "unmentioned 有纖維化": un & (z["y_" + FIB] == 1), "unmentioned 有肋膜積液": un & (z["y_" + PE] == 1),
                    "unmentioned 有灰區字眼": un & (z.rep_grey != ""), "unmentioned ≥60 歲": un & (z.age >= 60), "unmentioned <60 歲": un & (z.age < 60)}}


rows = []
for nm, z in (("OOF", tq), ("dev", dq)):
    G = groups(z); allp = G["pos"]["全部陽性"]; alln = G["neg"]["全部陰性"]
    for side, gg in G.items():
        for g, m in gg.items():
            pm, nm_ = (m, alln) if side == "pos" else (allp, m)
            sel = pm | nm_; yy = pm[sel].astype(int).values
            if m.sum() < 15:
                continue
            r = {"集合": nm, "比較": ("陽性子群 對 全部陰性：" if side == "pos" else "全部陽性 對 陰性組：") + g, "n": int(m.sum())}
            for s, lab in (("s", "現行"), ("q", "定量 GBM"), ("fu", "融合")):
                r[lab] = auroc(yy, z.loc[sel, s].values)
                r[lab + "_年齡配對"] = matched_auc(yy, z.loc[sel, s].values, z.loc[sel, "age"].values) if len(yy) > 50 else np.nan
            rows.append(r)
Q9 = pd.DataFrame(rows); Q9.to_csv(T + "q9_quant_by_group.csv", index=False); print(Q9.to_string(), flush=True)
key = [c for c in S1.特徵.head(12)]
grp = np.select([t.y == 1, t.neg_type == "absent_整體正常句", t.neg_type == "unmentioned"], ["肺塌陷陽性", "整體正常句", "unmentioned"], "其他")
X.loc[t.index, key].groupby(grp).median().T.to_csv(T + "q8_feature_medians_by_group.csv")
X.loc[list(t.index) + list(d.index), key].to_pickle(FA + "/work/quant_keyfeats.pkl")
print("done")
