"""Q8: existing image quantitative density / airway features (nodule_feats/cases, 7,402 train/dev cases; read from the already-parsed
fibrosis_analysis/work/quant_raw.pkl, read-only) for 肺浸潤.  Single-feature AUROC (direction-corrected) + age-matched, Spearman with age
in negatives, small HistGradientBoosting (xgboost not installed) on the subset, cross-fitted fusion with the current best score,
per-subgroup AUROC of current vs quant vs fusion.  CPU only; no images read.  Labels are never changed.  Writes tables/q8_*.csv"""
import sys, json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/lung_opacity_analysis/src")
from lo_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
Q = pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl")
Q = Q[Q.index.isin(M.index)]
X = Q.copy()
LOB = ["LUL", "LLL", "RUL", "RML", "RLL"]
for s in ["haa", "dense250", "p85", "p95", "mean", "sd", "p50"]:
    lob = Q[[f"d_{l}_{s}" for l in LOB]]
    X[f"x_lobe_max_{s}"] = lob.max(1); X[f"x_lobe_min_{s}"] = lob.min(1); X[f"x_lobe_range_{s}"] = lob.max(1) - lob.min(1)
    X[f"x_LR_absdiff_{s}"] = (Q[f"d_left_{s}"] - Q[f"d_right_{s}"]).abs()
    X[f"x_low_minus_up_{s}"] = Q[f"d_zlow_{s}"] - Q[f"d_zup_{s}"]
    zones = Q[[f"d_{z}_{s}" for z in ["L_zlow", "L_zmid", "L_zup", "R_zlow", "R_zmid", "R_zup"]]]
    X[f"x_zone_max_{s}"] = zones.max(1); X[f"x_zone_range_{s}"] = zones.max(1) - zones.min(1)
X["x_haa_plus_dense_lung"] = Q.d_lung_haa + Q.d_lung_dense250
X["x_haa_plus_dense_lobemax"] = pd.concat([Q[f"d_{l}_haa"] + Q[f"d_{l}_dense250"] for l in LOB], axis=1).max(1)
X = X.replace([np.inf, -np.inf], np.nan)
dens = [c for c in X.columns if c.startswith(("d_", "x_"))]
allf = dens + [c for c in X.columns if c.startswith("a_")]
D = M.loc[X.index]
tr = D[(D.split == "train") & D.y.notna()]; dv = D[(D.split == "dev") & D.y.notna()]
print("subset train", len(tr), int(tr.y.sum()), "dev", len(dv), int(dv.y.sum()), flush=True)
OUT = {"n_train": len(tr), "npos_train": int(tr.y.sum()), "n_dev": len(dv), "npos_dev": int(dv.y.sum())}

# single features
rows = []
y = tr.y.values; neg = tr[tr.y == 0]
for c in allf:
    v = X.loc[tr.index, c].values
    if np.isnan(v).mean() > .2:
        continue
    a = auroc(y, v); sgn = 1 if a >= .5 else -1
    rows.append({"特徵": c, "AUROC": max(a, 1 - a), "方向": "高→陽性" if sgn > 0 else "低→陽性",
                 "年齡配對": matched_auc(y, sgn * v, tr.age.values),
                 "陰性中與年齡Spearman": pd.Series(X.loc[neg.index, c]).corr(neg.age, method="spearman"),
                 "dev": auroc(dv.y.values, sgn * X.loc[dv.index, c].values)})
S1 = pd.DataFrame(rows).sort_values("年齡配對", ascending=False)
S1.to_csv(T + "q8_single_feature_auc.csv", index=False)
print(S1.head(30).to_string(), flush=True)


def cv(model_fn, Xtr, yv, folds, Xdv):
    oof = np.full(len(yv), np.nan)
    for k in sorted(np.unique(folds)):
        m = folds == k
        oof[m] = model_fn().fit(Xtr[~m], yv[~m]).predict_proba(Xtr[m])[:, 1]
    return oof, model_fn().fit(Xtr, yv).predict_proba(Xdv)[:, 1]


gbm = lambda: HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=.05, min_samples_leaf=40, l2_regularization=2.0, random_state=0)
lrf = lambda: LogisticRegression(C=1.0, max_iter=3000)
yt = tr.y.values.astype(int); yd = dv.y.values.astype(int); fo = tr.fold.values
s0 = logit(tr.s.values); s0d = logit(dv.s.values)
age = lambda z: np.c_[(z.age.fillna(50) - 50) / 15]
W = boot_counts(tr.patient_id.values, 1000, seed=5)
base_bs = np.array([auroc(yt, s0, w) for w in W])
rows = []; SC = pd.DataFrame(index=list(tr.index) + list(dv.index))


def rec(name, o, od, delta=False):
    r = {"模型": name, "OOF": auroc(yt, o), "OOF年齡配對": matched_auc(yt, o, tr.age.values),
         "dev": auroc(yd, od), "dev年齡配對": matched_auc(yd, od, dv.age.values)}
    if delta:
        bs = np.array([auroc(yt, o, w) for w in W]) - base_bs
        r["ΔOOF"] = r["OOF"] - auroc(yt, s0); r["ΔOOF_CI"] = f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]"
        r["Δdev"] = r["dev"] - auroc(yd, s0d)
    rows.append(r); SC[name] = np.r_[o, od]
    print(r, flush=True)


rec("現行最佳（子集）", s0, s0d)
Xd_ = X.loc[tr.index, dens].values; Xdd_ = X.loc[dv.index, dens].values
Xa_ = X.loc[tr.index, allf].values; Xad_ = X.loc[dv.index, allf].values
og, odg = cv(gbm, Xd_, yt, fo, Xdd_); rec("密度定量 GBM（全肺／分區／肺葉）", og, odg)
oa, oda = cv(gbm, Xa_, yt, fo, Xad_); rec("密度＋氣道定量 GBM", oa, oda)
ob, odb = cv(gbm, np.c_[Xa_, age(tr)], yt, fo, np.c_[Xad_, age(dv)]); rec("定量 GBM＋年齡", ob, odb)
Z = np.c_[s0, logit(np.clip(oa, 1e-4, 1 - 1e-4))]; Zd = np.c_[s0d, logit(np.clip(oda, 1e-4, 1 - 1e-4))]
of, odf = cv(lrf, Z, yt, fo, Zd); rec("融合：現行＋定量 GBM（logistic）", of, odf, True)
o2, od2 = cv(gbm, np.c_[s0, Xa_], yt, fo, np.c_[s0d, Xad_]); rec("GBM：現行 logit＋定量特徵", o2, od2, True)
L = logit(tr[["s_" + g for g in FINDINGS]].values); Ld = logit(dv[["s_" + g for g in FINDINGS]].values)
o4, od4 = cv(gbm, np.c_[L, age(tr)], yt, fo, np.c_[Ld, age(dv)]); rec("GBM：18 類 logit＋年齡（對照）", o4, od4, True)
o3, od3 = cv(gbm, np.c_[L, age(tr), Xa_], yt, fo, np.c_[Ld, age(dv), Xad_]); rec("GBM：18 類 logit＋年齡＋定量特徵", o3, od3, True)
Q8 = pd.DataFrame(rows); Q8.to_csv(T + "q8_models.csv", index=False); print(Q8.to_string(), flush=True)
SC.to_pickle(FA + "/work/quant_scores.pkl")

# per-subgroup: current vs quant GBM vs fusion
ISO = ["y_" + f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]


def groups(d):
    p = d.y == 1; n = d.y == 0
    return {"pos": {"全部陽性": p, "GGO 型": p & (d.pattern == "ground_glass"), "含實質化型": p & d.pattern.isin(["mixed", "consolidation"]),
                    "輕度字眼": p & d.mild & ~d.severe, "單側／1 葉": p & ((d.nlobes == 1) | d.side.isin(["left", "right"])),
                    "結節狀／樹芽": p & d.grp.isin(["nodular", "tib"]), "<40 歲": p & (d.age < 40), "≥60 歲": p & (d.age >= 60)},
            "neg": {"全部陰性": n, "absent": n & (d.status == "absent"), "unmentioned": n & (d.status == "unmentioned"),
                    "陰性合併肋膜積液或肺塌陷": n & ((d.y_pleural_effusion == 1) | (d.y_atelectasis == 1)),
                    "陰性無其他肺病": n & (d[ISO].fillna(0).sum(1) == 0), "陰性 ≥60 歲": n & (d.age >= 60)}}


rows = []
cols = {"現行": "現行最佳（子集）", "定量 GBM": "密度＋氣道定量 GBM", "融合": "融合：現行＋定量 GBM（logistic）"}
for nm, d in (("OOF", tr), ("dev", dv)):
    G = groups(d); allp = G["pos"]["全部陽性"]; alln = G["neg"]["全部陰性"]
    for side, gg in G.items():
        for g, m in gg.items():
            pm, nm_ = (m, alln) if side == "pos" else (allp, m)
            sel = (pm | nm_).values; yy = pm[pm | nm_].astype(int).values
            r = {"集合": nm, "比較": ("陽性子群 對 全部陰性：" if side == "pos" else "全部陽性 對 陰性組：") + g, "n": int(m.sum())}
            for lab_, c in cols.items():
                v = SC.loc[d.index, c].values[sel]
                r[lab_] = auroc(yy, v); r[lab_ + "_年齡配對"] = matched_auc(yy, v, d.age.values[sel])
            rows.append(r)
Q8g = pd.DataFrame(rows); Q8g.to_csv(T + "q8_quant_by_group.csv", index=False); print(Q8g.to_string(), flush=True)

# descriptive medians by group (train subset)
key = ["d_lung_haa", "d_lung_dense250", "x_lobe_max_haa", "x_lobe_max_dense250", "x_haa_plus_dense_lobemax", "x_zone_max_p95", "d_lung_p85", "x_low_minus_up_haa"]
grp = np.select([tr.y == 1, tr.status == "absent", tr.status == "unmentioned"], ["陽性", "absent", "unmentioned"], "其他")
pat = np.where(tr.y == 1, "陽性_" + tr.pattern.astype(str), grp)
Gm = pd.concat([X.loc[tr.index, key].groupby(grp).median().T, X.loc[tr.index, key].groupby(pat).median().T], axis=1)
Gm = Gm.loc[:, ~Gm.columns.duplicated()]
Gm.to_csv(T + "q8_feature_medians_by_group.csv"); print(Gm.to_string())
json.dump(OUT, open(FA + "/work/quant_out.json", "w"), ensure_ascii=False, indent=1)
