"""Q8: image quantitative airway / density features (nodule_feats/cases, 7,402 train/dev cases; read-only from
fibrosis_analysis/work/quant_raw.pkl) for 支氣管周圍增厚.  Same feature derivation and GBM settings as
bronchiectasis_analysis/src/ba_quant.py; adds strata (kernel, bronchiectasis co-occurrence, age, wording) for the fusion.
Labels are never changed.  Writes tables/q8_*.csv, work/quant_scores.pkl"""
import sys, json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/src")
from pt_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
Q = pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl")
Q = Q[Q.index.isin(M.index)]
X = Q.copy(); eps = 1e-6
X["r_aw_art_inlung"] = Q.a_aw_inlung_ml / (Q.a_art_inlung_ml + eps)
X["r_aw_lung"] = Q.a_aw_inlung_ml / (Q.d_lung_vol_ml + eps)
X["r_awwall_aw_inlung"] = Q.a_awwall_inlung_ml / (Q.a_aw_inlung_ml + eps)
X["r_awwall_lung"] = Q.a_awwall_inlung_ml / (Q.d_lung_vol_ml + eps)
X["r_awwall_art_inlung"] = Q.a_awwall_inlung_ml / (Q.a_art_inlung_ml + eps)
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
awf = [c for c in feats if c.startswith(("a_", "r_"))]
D = M.loc[X.index]
tr = D[(D.split == "train") & D.y.notna()]; dv = D[(D.split == "dev") & D.y.notna()]
print("subset train", len(tr), int(tr.y.sum()), "dev", len(dv), int(dv.y.sum()), flush=True)
OUT = {"n_train": len(tr), "npos_train": int(tr.y.sum()), "n_dev": len(dv), "npos_dev": int(dv.y.sum())}

# ---- single features
rows = []
y = tr.y.values; neg = tr[tr.y == 0]
for c in feats:
    v = X.loc[tr.index, c].values
    if np.isnan(v).mean() > .2:
        continue
    a = auroc(y, v); sgn = 1 if a >= .5 else -1
    # within-kernel weighted
    num = den = 0.
    for k, g in tr.groupby("kernel"):
        if g.y.sum() >= 20 and g.y.nunique() == 2:
            num += auroc(g.y.values, sgn * X.loc[g.index, c].values) * g.y.sum(); den += g.y.sum()
    rows.append({"特徵": c, "AUROC": max(a, 1 - a), "方向": "高→陽性" if sgn > 0 else "低→陽性",
                 "年齡配對": matched_auc(y, sgn * v, tr.age.values), "kernel層內加權": num / den,
                 "陰性中與年齡Spearman": pd.Series(X.loc[neg.index, c].values).corr(neg.age.reset_index(drop=True), method="spearman"),
                 "dev": auroc(dv.y.values, sgn * X.loc[dv.index, c].values)})
S1 = pd.DataFrame(rows).sort_values("年齡配對", ascending=False)
S1.to_csv(T + "q8_single_feature_auc.csv", index=False); print(S1.head(25).round(3).to_string(), flush=True)
print(S1[S1.特徵.str.contains("wall|wt|wtr|dlum")].round(3).to_string(), flush=True)
# wall-thickness features by kernel (quantised at 1.5 mm grid?)
wk = ["a_aw_wt_med_all", "a_aw_wt_p90_all", "a_aw_wtr_med_all", "r_awwall_aw_inlung", "a_wall_hu"]
print(X[wk].describe().round(3).to_string())
print("n unique", {c: X[c].nunique() for c in wk})


def cv(model_fn, Xtr, y, folds, Xdv):
    oof = np.full(len(y), np.nan)
    for k in sorted(np.unique(folds)):
        m = folds == k
        oof[m] = model_fn().fit(Xtr[~m], y[~m]).predict_proba(Xtr[m])[:, 1]
    return oof, model_fn().fit(Xtr, y).predict_proba(Xdv)[:, 1]


gbm = lambda: HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=.05, min_samples_leaf=40,
                                             l2_regularization=2.0, random_state=0)
lrf = lambda: LogisticRegression(C=1.0, max_iter=2000)
y = tr.y.values.astype(int); yd = dv.y.values.astype(int); fo = tr.fold.values
s0 = logit(tr.s.values); s0d = logit(dv.s.values)
Xa = X.loc[tr.index, feats].values; Xad = X.loc[dv.index, feats].values
Xw = X.loc[tr.index, awf].values; Xwd = X.loc[dv.index, awf].values
rows = []
P = {}


def rec(name, o, od):
    P[name] = (o, od)
    rows.append({"模型": name, "OOF": auroc(y, o), "OOF年齡配對": matched_auc(y, o, tr.age.values),
                 "dev": auroc(yd, od), "dev年齡配對": matched_auc(yd, od, dv.age.values)})


rec("現行最佳（子集）", s0, s0d)
og, odg = cv(gbm, Xw, y, fo, Xwd); rec("氣道特徵 GBM", og, odg)
oa, oda = cv(gbm, Xa, y, fo, Xad); rec("氣道＋密度特徵 GBM", oa, oda)
Z = np.c_[s0, logit(np.clip(oa, 1e-4, 1 - 1e-4))]; Zd = np.c_[s0d, logit(np.clip(oda, 1e-4, 1 - 1e-4))]
of, odf = cv(lrf, Z, y, fo, Zd); rec("融合：現行＋定量 GBM（logistic）", of, odf)
OUT["fusion_coef"] = lrf().fit(Z, y).coef_.tolist()
L = logit(tr[["s_" + g for g in FINDINGS]].values); Ld = logit(dv[["s_" + g for g in FINDINGS]].values)
o3, od3 = cv(gbm, np.c_[L, Xa], y, fo, np.c_[Ld, Xad]); rec("GBM：18 類 logit＋定量特徵", o3, od3)
o4, od4 = cv(gbm, L, y, fo, Ld); rec("GBM：18 類 logit（對照）", o4, od4)
# kernel one-hot as a feature (does the label depend on kernel beyond the image score?)
K = pd.get_dummies(tr.kernel.where(tr.kernel.isin(["YA", "Br40f", "Bl56f", "EA", "A", "Bl57d", "B"]), "other")).reindex(
    columns=["YA", "Br40f", "Bl56f", "EA", "A", "Bl57d", "B", "other"], fill_value=0).values.astype(float)
Kd = pd.get_dummies(dv.kernel.where(dv.kernel.isin(["YA", "Br40f", "Bl56f", "EA", "A", "Bl57d", "B"]), "other")).reindex(
    columns=["YA", "Br40f", "Bl56f", "EA", "A", "Bl57d", "B", "other"], fill_value=0).values.astype(float)
o5, od5 = cv(lrf, np.c_[s0, K], y, fo, np.c_[s0d, Kd]); rec("現行＋kernel one-hot（logistic）", o5, od5)
Q8 = pd.DataFrame(rows); Q8.to_csv(T + "q8_models.csv", index=False); print(Q8.round(4).to_string(), flush=True)

# ---- strata: where does the fusion help?
FU = P["融合：現行＋定量 GBM（logistic）"][0]; QG = oa
tr = tr.assign(fu=FU, qg=QG); dv = dv.assign(fu=P["融合：現行＋定量 GBM（logistic）"][1], qg=oda)
pos = tr[tr.y == 1]; ng = tr[tr.y == 0]; dpos = dv[dv.y == 1]; dng = dv[dv.y == 0]
OTH = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]
iso = lambda d: d[["y_" + f for f in OTH]].fillna(0).sum(1) == 0
pa = lambda p, n, s: auroc(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p[s].values, n[s].values])
CMP = [("全部", lambda d: d.y == 1, lambda d: d.y == 0),
       ("陽性 對 有支擴的陰性", lambda d: d.y == 1, lambda d: (d.y == 0) & (d.y_bronchiectasis == 1)),
       ("陽性 對 有肺氣腫的陰性", lambda d: d.y == 1, lambda d: (d.y == 0) & (d.y_emphysema == 1)),
       ("陽性 對 有肺浸潤的陰性", lambda d: d.y == 1, lambda d: (d.y == 0) & (d.y_lung_opacity == 1)),
       ("無支擴陽性 對 全部陰性", lambda d: (d.y == 1) & (d.y_bronchiectasis == 0), lambda d: d.y == 0),
       ("單純陽性 對 全部陰性", lambda d: (d.y == 1) & iso(d), lambda d: d.y == 0),
       ("輕度字眼陽性 對 全部陰性", lambda d: (d.y == 1) & (d.sev == "輕度字眼"), lambda d: d.y == 0),
       ("≥60 歲內", lambda d: (d.y == 1) & (d.age >= 60), lambda d: (d.y == 0) & (d.age >= 60)),
       ("<40 歲內", lambda d: (d.y == 1) & (d.age < 40), lambda d: (d.y == 0) & (d.age < 40))]
for kk in ["YA", "Br40f", "Bl56f", "EA", "A", "Bl57d", "B"]:
    CMP.append((f"kernel {kk} 內", (lambda d, kk=kk: (d.y == 1) & (d.kernel == kk)), (lambda d, kk=kk: (d.y == 0) & (d.kernel == kk))))
rows = []
for nm, pf, nf in CMP:
    p_, n_ = tr[pf(tr)], tr[nf(tr)]; dp_, dn_ = dv[pf(dv)], dv[nf(dv)]
    r = {"比較": nm, "n陽性": len(p_), "n陰性": len(n_), "現行": pa(p_, n_, "s"), "定量 GBM": pa(p_, n_, "qg"), "融合": pa(p_, n_, "fu")}
    if len(dp_) >= 15 and len(dn_) >= 15:
        r.update({"dev n陽性": len(dp_), "dev 現行": pa(dp_, dn_, "s"), "dev 融合": pa(dp_, dn_, "fu")})
    rows.append(r)
Q8s = pd.DataFrame(rows); Q8s.to_csv(T + "q8_fusion_strata.csv", index=False); print(Q8s.round(3).to_string(), flush=True)

# ---- unmentioned negatives that look like positives on quant (descriptive only)
thr = np.median(tr[tr.y == 1].qg)
rows = []
for nm, g in [("陽性", pos), ("整體正常句", ng[ng.neg_type == "absent_整體正常句"]), ("unmentioned 無其他肺病", ng[(ng.neg_type == "unmentioned") & iso(ng)]),
              ("unmentioned 合併支擴", ng[ng.y_bronchiectasis == 1]), ("unmentioned 合併肺氣腫", ng[ng.y_emphysema == 1]),
              ("unmentioned 有樹芽／細支氣管炎字眼", ng[ng.c_tib_any | ng.c_bronchitis_any]),
              ("unmentioned 有 peribronchial 浸潤字眼", ng[ng.c_peri_infilt_any])]:
    rows.append({"組": nm, "n": len(g), "定量分數 ≥ 陽性中位數": (g.qg >= thr).mean(), "現行分數 ≥ 陽性中位數": (g.s >= np.median(pos.s)).mean(),
                 "年齡中位數": g.age.median()})
Q8u = pd.DataFrame(rows); Q8u.to_csv(T + "q8_share_above_pos_median.csv", index=False); print(Q8u.round(3).to_string(), flush=True)
pd.DataFrame({"qg": np.r_[oa, oda], "fu": np.r_[FU, P["融合：現行＋定量 GBM（logistic）"][1]]},
             index=list(tr.index) + list(dv.index)).to_pickle(FA + "/work/quant_scores.pkl")
json.dump(OUT, open(FA + "/work/quant_out.json", "w"), indent=1)
print(OUT)
