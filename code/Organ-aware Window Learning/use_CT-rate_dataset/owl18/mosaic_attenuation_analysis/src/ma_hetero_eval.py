"""Q5c + Q6: (a) inspiration level: how much of the mosaic score / label is explained by lung volume and global density
(7,402 nodule_feats subset): AUROC within lung-volume tertiles, lung-volume-matched AUROC (like age-matched), a 'no-pattern'
proxy GBM on age + sex + lung volume + global density only.
(b) lobular-scale heterogeneity features from ma_hetero.py (work/hetero/*.npz; case-control subset = all positives/uncertain
of the 7,402 subset + random negatives; AUROC is prevalence-free so it stays unbiased): single-feature AUROC (age-matched,
lung-volume-matched, vs emphysema negatives), GBM, cross-fitted fusion with the current best score.
train OOF folds for everything; dev only for direction.  Writes tables/q6_*.csv"""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_attenuation_analysis/src")
from ma_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
M["gg"] = (M.y_lung_opacity == 1) & M.op_pattern.isin(["ground_glass", "mixed"])
QK = pd.read_pickle(FA + "/work/quant.pkl"); X = QK["X"]
gbm = lambda: HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=.05, min_samples_leaf=30, l2_regularization=2.0, random_state=0)
lrf = lambda: LogisticRegression(C=1.0, max_iter=3000)


def cv(fn, Xt, y, fo, Xd):
    o = np.full(len(y), np.nan)
    for k in sorted(np.unique(fo)):
        m = fo == k
        o[m] = fn().fit(Xt[~m], y[~m]).predict_proba(Xt[m])[:, 1]
    return o, fn().fit(Xt, y).predict_proba(Xd)[:, 1]


def matched_on(y, p, v, tol):
    return matched_auc(y, p, v, tol)


# ---------------- (a) inspiration level on the 7,402 subset
D = M.loc[X.index]; D = D[D.y.notna()]
t = D[D.split == "train"]; d = D[D.split == "dev"]
vol_t = X.loc[t.index, "q_lung_ml"].values; vol_d = X.loc[d.index, "q_lung_ml"].values
rows = []
for nm, col in [("現行最佳", "s")]:
    y = t.y.values; s = t[col].values
    rows.append({"項目": "全部（子集）", "n": len(t), "陽性": int(y.sum()), "OOF": auroc(y, s), "dev": auroc(d.y.values, d[col].values)})
    rows.append({"項目": "肺容積配對（每個陽性只和 ±150 mL 內的陰性比）", "OOF": matched_on(y, s, vol_t, 150),
                 "dev": matched_on(d.y.values, d[col].values, vol_d, 150)})
    rows.append({"項目": "年齡配對（±2 歲）", "OOF": matched_auc(y, s, t.age.values), "dev": matched_auc(d.y.values, d[col].values, d.age.values)})
    # age AND volume matched: positives vs negatives within ±5 y and ±250 mL
    yy, ss = y, s; pos, neg = np.where(yy == 1)[0], np.where(yy == 0)[0]
    near = (np.abs(t.age.values[pos][:, None] - t.age.values[neg][None]) <= 5) & (np.abs(vol_t[pos][:, None] - vol_t[neg][None]) <= 250)
    dd_ = ss[pos][:, None] - ss[neg][None]
    rows.append({"項目": "年齡（±5 歲）＋肺容積（±250 mL）同時配對", "OOF": (((dd_ > 0) + .5 * (dd_ == 0)) * near).sum() / near.sum()})
    tert = np.quantile(vol_t[y == 0], [1 / 3, 2 / 3])
    for lo, hi, ln in [(0, tert[0], "肺容積下三分位（陰性切點）"), (tert[0], tert[1], "中三分位"), (tert[1], 1e9, "上三分位")]:
        m = (vol_t >= lo) & (vol_t < hi); md = (vol_d >= lo) & (vol_d < hi)
        rows.append({"項目": ln, "n": int(m.sum()), "陽性": int(y[m].sum()), "陽性率": y[m].mean(), "OOF": auroc(y[m], s[m]),
                     "OOF 年齡配對": matched_auc(y[m], s[m], t.age.values[m]), "dev": auroc(d.y.values[md], d[col].values[md])})
QA = pd.DataFrame(rows); QA.to_csv(T + "q6_inspiration_level.csv", index=False); print(QA.to_string(), flush=True)
# proxy: age + sex + lung volume + global density (no pattern information)
demo = lambda z: np.c_[(z.age.fillna(50).values - 50) / 15, (z.sex == "F").values, z.sex.isna().values]
G = ["q_lung_ml", "q_lung_mean", "q_lung_p15", "q_lung_p50", "q_laa856", "q_laa950", "q_haa"]
rows = []
y = t.y.values.astype(int); yd = d.y.values.astype(int); fo = t.fold.values
for nm, Xt, Xd in [("年齡＋性別", demo(t), demo(d)),
                   ("肺容積＋全肺密度（7 個數）", X.loc[t.index, G].values, X.loc[d.index, G].values),
                   ("年齡＋性別＋肺容積＋全肺密度", np.c_[demo(t), X.loc[t.index, G].values], np.c_[demo(d), X.loc[d.index, G].values])]:
    o, od = cv(gbm, Xt, y, fo, Xd)
    rows.append({"不看圖樣的代理模型": nm, "OOF": auroc(y, o), "OOF 年齡配對": matched_auc(y, o, t.age.values), "dev": auroc(yd, od)})
    if nm.startswith("年齡＋性別＋肺"):
        Z = np.c_[logit(t.s.values), logit(np.clip(o, 1e-4, 1 - 1e-4))]; Zd = np.c_[logit(d.s.values), logit(np.clip(od, 1e-4, 1 - 1e-4))]
        of, odf = cv(lrf, Z, y, fo, Zd)
        rows.append({"不看圖樣的代理模型": "融合：現行＋上列代理", "OOF": auroc(y, of), "OOF 年齡配對": matched_auc(y, of, t.age.values), "dev": auroc(yd, odf)})
rows.append({"不看圖樣的代理模型": "現行最佳（子集）", "OOF": auroc(y, t.s.values), "OOF 年齡配對": matched_auc(y, t.s.values, t.age.values), "dev": auroc(yd, d.s.values)})
pd.DataFrame(rows).to_csv(T + "q6_inspiration_proxy.csv", index=False); print(pd.DataFrame(rows).to_string(), flush=True)
# medians by group & sex
grp = np.select([t.y == 1, t.neg_type == "absent_整體正常句", (t.y == 0) & (t.y_emphysema == 1), t.y == 0], ["陽性", "整體正常句", "陰性：肺氣腫", "陰性：其他"], "")
sx = np.where(t.sex == "F", "女", "男")
Gm = X.loc[t.index, ["q_lung_ml", "q_lung_p50", "q_laa856"]].assign(age=t.age.values).groupby([grp, sx]).median()
Gm["n"] = pd.Series(grp).groupby([grp, sx]).size().values
Gm.to_csv(T + "q6_lungvol_by_group_sex.csv"); print(Gm.to_string(), flush=True)

# ---------------- (b) lobular heterogeneity features
HD = FA + "/work/hetero"
rows = []
for fn in os.listdir(HD):
    try:
        f = json.loads(str(np.load(f"{HD}/{fn}")["f"]))
    except Exception:
        continue
    f["id"] = fn[:-4]; rows.append(f)
H = pd.DataFrame(rows).set_index("id")
H = H[H.index.isin(M.index)]
H["R_lo_minus_hi30"] = H.R_lo30 - H.R_hi30
lobes = ["LUL", "LLL", "RUL", "RML", "RLL"]
H["R_lobe_max_sd"] = H[[f"R_{l}_sd" for l in lobes]].max(1)
H["R_lobe_max_lo50"] = H[[f"R_{l}_lo50" for l in lobes]].max(1)
H["par_lobe_range"] = H[[f"par_{l}_mean" for l in lobes]].max(1) - H[[f"par_{l}_mean" for l in lobes]].min(1)
H["R_sd_over_parsd"] = H.R_sd / H.par_sd
feats = [c for c in H.columns if c not in ("zx", "zz")]
Dh = M.loc[H.index]; Dh = Dh[Dh.y.notna()]
th = Dh[Dh.split == "train"]; dh = Dh[Dh.split == "dev"]
print("hetero subset train", len(th), int(th.y.sum()), "dev", len(dh), int(dh.y.sum()), flush=True)
volh = X.reindex(th.index).q_lung_ml.values
rows = []
for c in feats:
    v = H.loc[th.index, c].values.astype(float); ok = ~np.isnan(v)
    if ok.mean() < .8:
        continue
    yy = th.y.values
    a = auroc(yy[ok], v[ok]); sg = 1 if a >= .5 else -1
    me = ok & ((th.y == 1) | (th.y_emphysema == 1)).values
    mg = ok & ((th.y == 1) | ((th.y == 0) & th.gg)).values
    neg = ok & (yy == 0)
    rows.append({"特徵": c, "n": int(ok.sum()), "AUROC（方向校正）": max(a, 1 - a), "方向": "高→陽性" if sg > 0 else "低→陽性",
                 "年齡配對": matched_auc(yy[ok], sg * v[ok], th.age.values[ok]),
                 "肺容積配對（±150 mL）": matched_auc(yy[ok & ~np.isnan(volh)], sg * v[ok & ~np.isnan(volh)], volh[ok & ~np.isnan(volh)], 150),
                 "陽性 對 肺氣腫陰性": auroc(yy[me], sg * v[me]), "陽性 對 毛玻璃陰性": auroc(yy[mg], sg * v[mg]),
                 "陰性中與年齡 Spearman": pd.Series(v[neg]).corr(pd.Series(th.age.values[neg]), method="spearman"),
                 "陰性中與現行分數 Spearman": pd.Series(v[neg]).corr(pd.Series(th.s.values[neg]), method="spearman"),
                 "dev": auroc(dh.y.values, sg * H.loc[dh.index, c].values)})
S1 = pd.DataFrame(rows).sort_values("年齡配對", ascending=False); S1.to_csv(T + "q6_single_feature_auc_hetero.csv", index=False)
print(S1.head(30).to_string(), flush=True)
# models
y = th.y.values.astype(int); yd = dh.y.values.astype(int); fo = th.fold.values
Xh = H.loc[th.index, feats].values; Xhd = H.loc[dh.index, feats].values
Xq = X.reindex(th.index).values; Xqd = X.reindex(dh.index).values
s0 = logit(th.s.values); s0d = logit(dh.s.values)
rows = []
def rec(nm, o, od):
    rows.append({"模型": nm, "OOF": auroc(y, o), "OOF 年齡配對": matched_auc(y, o, th.age.values),
                 "OOF 肺容積配對": matched_auc(y[~np.isnan(volh)], o[~np.isnan(volh)], volh[~np.isnan(volh)], 150),
                 "OOF 陽性對肺氣腫陰性": auroc(y[((th.y == 1) | (th.y_emphysema == 1)).values], o[((th.y == 1) | (th.y_emphysema == 1)).values]),
                 "dev": auroc(yd, od), "dev 年齡配對": matched_auc(yd, od, dh.age.values), "n_train": len(y), "npos_train": int(y.sum()),
                 "n_dev": len(yd), "npos_dev": int(yd.sum())})
rec("現行最佳（子集）", s0, s0d)
oh, ohd = cv(gbm, Xh, y, fo, Xhd); rec("異質性 GBM", oh, ohd)
oq, oqd = cv(gbm, Xq, y, fo, Xqd); rec("既有定量 GBM", oq, oqd)
ohq, ohqd = cv(gbm, np.c_[Xh, Xq], y, fo, np.c_[Xhd, Xqd]); rec("異質性＋既有定量 GBM", ohq, ohqd)
for nm, o, od in [("異質性", oh, ohd), ("異質性＋既有定量", ohq, ohqd), ("既有定量", oq, oqd)]:
    Z = np.c_[s0, logit(np.clip(o, 1e-4, 1 - 1e-4))]; Zd = np.c_[s0d, logit(np.clip(od, 1e-4, 1 - 1e-4))]
    of, odf = cv(lrf, Z, y, fo, Zd); rec(f"融合：現行＋{nm} GBM 分數（logistic）", of, odf)
o2, od2 = cv(gbm, np.c_[s0, Xh], y, fo, np.c_[s0d, Xhd]); rec("GBM：現行 logit＋異質性特徵", o2, od2)
Q6 = pd.DataFrame(rows); Q6.to_csv(T + "q6_models_hetero.csv", index=False); print(Q6.to_string(), flush=True)
# descriptive medians
key = ["R_sd", "R_lo50", "R_hi50", "L_sd", "S8_bimod", "R_lobe_max_sd", "par_sd", "par_p50", "lung_ml", "ap_slope", "R_sd_over_parsd"]
grp = np.select([th.y == 1, th.neg_type == "absent_整體正常句", (th.y == 0) & (th.y_emphysema == 1), (th.y == 0) & th.gg, th.y == 0],
                ["陽性", "整體正常句", "陰性：肺氣腫", "陰性：毛玻璃", "陰性：其他"], "")
Gh = H.loc[th.index, key].groupby(grp).median().T; Gh.to_csv(T + "q6_hetero_medians_by_group.csv"); print(Gh.to_string())
