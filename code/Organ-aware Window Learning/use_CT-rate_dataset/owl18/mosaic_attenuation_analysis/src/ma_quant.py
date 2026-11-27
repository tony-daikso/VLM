"""Q5a: existing image quantitative features for 馬賽克衰減 on the 7,402-case nodule_feats subset (train/dev):
densitometry per region (lung / side / zone / lobe: mean, sd, LAA-950, LAA-856, HAA, p15..p95, volume) + airway features,
read from the already-parsed fibrosis_analysis/work/quant_raw.pkl (read-only), plus mosaic-oriented derived features
(inspiration level, HU spread, inter-lobar / inter-zone heterogeneity) and the fibrosis_analysis subpleural shell
histograms (work/shell, 2,520 random cases; read-only) turned into inter-regional heterogeneity features.
Single-feature AUROC (direction-corrected), age-matched, within-sex, negative-subgroup AUROC; small HistGradientBoosting on
the subset; cross-fitted fusion with the current best score.  Labels never changed.  Writes tables/q5_*.csv"""
import sys, os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_attenuation_analysis/src")
from ma_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
LUNGO = [f for f in LUNG10 if f != F]
M["n_other_lung"] = sum((M["y_" + f] == 1).astype(int) for f in LUNGO)
M["gg"] = (M.y_lung_opacity == 1) & M.op_pattern.isin(["ground_glass", "mixed"])
Q = pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl")
Q = Q[Q.index.isin(M.index)]
X = pd.DataFrame(index=Q.index)
LOBES = ["LUL", "LLL", "RUL", "RML", "RLL"]
# inspiration level / global density
X["q_lung_ml"] = Q.d_lung_vol_ml
X["q_lung_mean"] = Q.d_lung_mean
X["q_lung_p15"] = Q.d_lung_p15; X["q_lung_p50"] = Q.d_lung_p50
X["q_laa950"] = Q.d_lung_laa950; X["q_laa856"] = Q.d_lung_laa856; X["q_haa"] = Q.d_lung_haa
X["q_lung_sd"] = Q.d_lung_sd
X["q_spread_p85_p15"] = Q.d_lung_p85 - Q.d_lung_p15
X["q_spread_p50_p15"] = Q.d_lung_p50 - Q.d_lung_p15
# heterogeneity across lobes / zones / sides
for s in ["mean", "p15", "p50", "laa856", "laa950", "sd"]:
    lob = Q[[f"d_{l}_{s}" for l in LOBES]]
    X[f"q_lobe_range_{s}"] = lob.max(1) - lob.min(1); X[f"q_lobe_sd_{s}"] = lob.std(1)
    zon = Q[[f"d_{a}_{b}_{s}" for a in "LR" for b in ["zlow", "zmid", "zup"]]]
    X[f"q_6zone_range_{s}"] = zon.max(1) - zon.min(1); X[f"q_6zone_sd_{s}"] = zon.std(1)
    X[f"q_up_minus_low_{s}"] = Q[f"d_zup_{s}"] - Q[f"d_zlow_{s}"]
    X[f"q_LR_absdiff_{s}"] = (Q[f"d_left_{s}"] - Q[f"d_right_{s}"]).abs()
X["q_lower_laa856"] = Q.d_lower_laa856; X["q_lower_p15"] = Q.d_lower_p15
X["q_lower_mean"] = Q.d_lower_mean
# airway features as-is
for c in Q.columns:
    if c.startswith("a_"):
        X[c] = Q[c]
X["r_awwall_aw_inlung"] = Q.a_awwall_inlung_ml / (Q.a_aw_inlung_ml + 1e-6)
X["r_end_per_L"] = Q.a_aw_end_n / (Q.d_lung_vol_ml / 1000 + 1e-6)
X = X.replace([np.inf, -np.inf], np.nan)

# shell (fibrosis_analysis/work/shell, read-only): inter-regional heterogeneity of parenchymal density
SH = O + "/fibrosis_analysis/work/shell"
HMIN, BW, NB = -1100, 25, 65
hu = HMIN + BW * np.arange(NB) + BW / 2
par = (hu > -1000) & (hu < -500)       # parenchyma-ish bins (exclude vessels / dense)
rows = []
for fn in os.listdir(SH):
    i = fn[:-4]
    if i not in M.index:
        continue
    z = np.load(f"{SH}/{fn}"); H = z["H"].reshape(2, 3, 4, 2, NB).astype(float)   # side, zone(low,mid,up), band, ap(P,A)
    Hp = H[..., par]; hp = hu[par]
    n = Hp.sum(-1); mu = (Hp * hp).sum(-1) / np.maximum(n, 1)                    # 2,3,4,2 regional parenchymal mean
    ok = n > 200
    r = {"id": i}
    m = np.where(ok, mu, np.nan)
    # remove AP (dependent) difference by comparing within ap-half; heterogeneity across side x zone x band
    for ap, nm in [(0, "post"), (1, "ant")]:
        v = m[..., ap].reshape(-1); r[f"sh_sd_{nm}"] = np.nanstd(v); r[f"sh_range_{nm}"] = np.nanmax(v) - np.nanmin(v)
    r["sh_ap_diff"] = np.nanmean(m[..., 0] - m[..., 1])                         # posterior - anterior (gravity / inspiration)
    core = m[:, :, 3, :]                                                          # >20 mm from pleura
    r["sh_core_6zone_sd"] = np.nanstd(np.nanmean(core, -1)); r["sh_core_6zone_range"] = np.nanmax(np.nanmean(core, -1)) - np.nanmin(np.nanmean(core, -1))
    r["sh_core_LR_absdiff"] = abs(np.nanmean(core[0]) - np.nanmean(core[1]))
    tot = Hp.sum((0, 1, 2, 3)); c = np.cumsum(tot) / tot.sum()
    r["sh_par_p10"] = hp[np.searchsorted(c, .10)]; r["sh_par_p50"] = hp[np.searchsorted(c, .50)]; r["sh_par_p90"] = hp[np.searchsorted(c, .90)]
    r["sh_par_spread"] = r["sh_par_p90"] - r["sh_par_p10"]
    rows.append(r)
SHX = pd.DataFrame(rows).set_index("id")
print("quant", X.shape, "shell", SHX.shape, flush=True)

D = M.loc[X.index]
tr = D[D.split == "train"]; dv = D[D.split == "dev"]
trl = tr[tr.y.notna()]; dvl = dv[dv.y.notna()]
print("subset train", len(trl), int(trl.y.sum()), "dev", len(dvl), int(dvl.y.sum()), flush=True)


def single(Xf, t, d):
    rows = []
    y = t.y.values; age = t.age.values
    neg = t[t.y == 0]
    for c in Xf.columns:
        v = Xf.loc[t.index, c].values
        if np.isnan(v).mean() > .2:
            continue
        ok = ~np.isnan(v)
        a = auroc(y[ok], v[ok]); sg = 1 if a >= .5 else -1
        P = (t.y == 1).values
        def sub(negm):
            m = ok & (P | negm)
            return auroc(P[m].astype(float), sg * v[m])
        rows.append({"特徵": c, "n": int(ok.sum()), "AUROC（方向校正）": max(a, 1 - a), "方向": "高→陽性" if sg > 0 else "低→陽性",
                     "年齡配對": matched_auc(y[ok], sg * v[ok], age[ok]),
                     "女性內": auroc(y[ok & (t.sex == "F").values], sg * v[ok & (t.sex == "F").values]),
                     "男性內": auroc(y[ok & (t.sex == "M").values], sg * v[ok & (t.sex == "M").values]),
                     "陽性 對 肺氣腫陰性": sub(((t.y == 0) & (t.y_emphysema == 1)).values),
                     "陽性 對 毛玻璃陰性": sub(((t.y == 0) & t.gg).values),
                     "陰性中與年齡 Spearman": pd.Series(Xf.loc[neg.index, c].values).corr(pd.Series(neg.age.values), method="spearman"),
                     "陰性中與現行分數 Spearman": pd.Series(Xf.loc[neg.index, c].values).corr(pd.Series(neg.s.values), method="spearman"),
                     "dev": (lambda dd: auroc(dd.y.values, sg * Xf.loc[dd.index, c].values))(d)})
    return pd.DataFrame(rows).sort_values("年齡配對", ascending=False)


S1 = single(X, trl, dvl); S1.to_csv(T + "q5_single_feature_auc_quant.csv", index=False)
print(S1.head(25).to_string(), flush=True)
sh_t = trl[trl.index.isin(SHX.index)]; sh_d = dvl[dvl.index.isin(SHX.index)]
S2 = single(SHX, sh_t, sh_d); S2.to_csv(T + "q5_single_feature_auc_shell.csv", index=False)
print("shell subset", len(sh_t), int(sh_t.y.sum())); print(S2.to_string(), flush=True)

# models on the subset
gbm = lambda: HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=.05, min_samples_leaf=40, l2_regularization=2.0, random_state=0)
lrf = lambda: LogisticRegression(C=1.0, max_iter=3000)


def cv(fn, Xt, y, fo, Xd):
    o = np.full(len(y), np.nan)
    for k in sorted(np.unique(fo)):
        m = fo == k
        o[m] = fn().fit(Xt[~m], y[~m]).predict_proba(Xt[m])[:, 1]
    return o, fn().fit(Xt, y).predict_proba(Xd)[:, 1]


rows = []


def run_models(t, d, Xf, tag):
    y = t.y.values.astype(int); yd = d.y.values.astype(int); fo = t.fold.values
    Xa = Xf.loc[t.index].values; Xad = Xf.loc[d.index].values
    s0 = logit(t.s.values); s0d = logit(d.s.values)
    demo = lambda z: np.c_[(z.age.fillna(50).values - 50) / 15, (z.sex == "F").values, z.sex.isna().values]

    def rec(name, o, od):
        rows.append({"子集": tag, "模型": name, "OOF": auroc(y, o), "OOF 年齡配對": matched_auc(y, o, t.age.values),
                     "OOF ≥60 歲內": auroc(y[(t.age >= 60).values], o[(t.age >= 60).values]),
                     "OOF 陽性對肺氣腫陰性": auroc(y[((t.y == 1) | (t.y_emphysema == 1)).values], o[((t.y == 1) | (t.y_emphysema == 1)).values]),
                     "dev": auroc(yd, od), "dev 年齡配對": matched_auc(yd, od, d.age.values),
                     "n_train": len(y), "npos_train": int(y.sum()), "n_dev": len(yd), "npos_dev": int(yd.sum())})
    rec("現行最佳（子集）", s0, s0d)
    og, odg = cv(gbm, Xa, y, fo, Xad); rec("定量 GBM", og, odg)
    og2, odg2 = cv(gbm, np.c_[Xa, demo(t)], y, fo, np.c_[Xad, demo(d)]); rec("定量 GBM＋年齡性別", og2, odg2)
    Z = np.c_[s0, logit(np.clip(og, 1e-4, 1 - 1e-4))]; Zd = np.c_[s0d, logit(np.clip(odg, 1e-4, 1 - 1e-4))]
    of, odf = cv(lrf, Z, y, fo, Zd); rec("融合：現行＋定量 GBM 分數（logistic）", of, odf)
    o2, od2 = cv(gbm, np.c_[s0, Xa], y, fo, np.c_[s0d, Xad]); rec("GBM：現行 logit＋定量特徵", o2, od2)
    L = logit(t[["s_" + g for g in FINDINGS if g != F]].values); Ld = logit(d[["s_" + g for g in FINDINGS if g != F]].values)
    o3, od3 = cv(gbm, np.c_[s0, L, Xa], y, fo, np.c_[s0d, Ld, Xad]); rec("GBM：18 類 logit＋定量特徵", o3, od3)
    o4, od4 = cv(gbm, np.c_[s0, L], y, fo, np.c_[s0d, Ld]); rec("GBM：18 類 logit（對照）", o4, od4)
    return og, odg


og, odg = run_models(trl, dvl, X, "定量 7,402 例子集")
pd.to_pickle(dict(X=X, SHX=SHX, quant_gbm_oof=pd.Series(og, trl.index), quant_gbm_dev=pd.Series(odg, dvl.index)), FA + "/work/quant.pkl")
XS = pd.concat([X, SHX], axis=1).loc[SHX.index]
run_models(sh_t, sh_d, XS, "定量＋殼層 2,520 例子集")
Q5 = pd.DataFrame(rows); Q5.to_csv(T + "q5_models_quant.csv", index=False); print(Q5.to_string(), flush=True)

# descriptive medians of key features by group (train subset)
key = ["q_lung_ml", "q_lung_mean", "q_lung_p15", "q_laa856", "q_laa950", "q_lung_sd", "q_spread_p85_p15", "q_lobe_range_mean",
       "q_6zone_sd_mean", "q_lobe_range_laa856", "q_up_minus_low_mean", "a_aw_end_n", "r_awwall_aw_inlung"]
key = [k for k in key if k in X.columns]
grp = np.select([trl.y == 1, trl.neg_type == "absent_整體正常句", (trl.y == 0) & (trl.y_emphysema == 1), (trl.y == 0) & trl.gg, trl.y == 0],
                ["陽性", "整體正常句", "陰性：肺氣腫", "陰性：毛玻璃", "陰性：其他"], "")
G = X.loc[trl.index, key].groupby(grp).median().T
sx = np.where(trl.sex == "F", "F", "M")
G2 = X.loc[trl.index, ["q_lung_ml", "q_lung_mean"]].groupby([grp, sx]).median()
G.to_csv(T + "q5_feature_medians_by_group.csv"); G2.to_csv(T + "q5_lungvol_by_group_sex.csv")
print(G.to_string()); print(G2.to_string())
