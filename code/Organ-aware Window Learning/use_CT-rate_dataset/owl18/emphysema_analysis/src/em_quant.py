"""Q6 肺氣腫: image quantitative features (nodule_feats densitometry + airway, 7,402 train/dev cases; read-only copy in
fibrosis_analysis/work/quant_raw.pkl).  LAA-950 / Perc15 / lung volume, scanner-kernel confound, kernel-normalised features
(label-free within-kernel percentile rank), single-feature AUROC, small GBM (sklearn HistGB; xgboost not installed) OOF,
fusion with the current best score (+ patient-bootstrap CI of the gain), quant-vs-report localisation (upper vs lower),
and a descriptive look at negatives with high LAA (possible under-reporting).  Labels are never changed.
Writes tables/q6_*.csv, tables/q5_quant_zone.csv, work/quant_scores.pkl"""
import sys, time, json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/emphysema_analysis/src")
from em_common import *

t0 = time.time()
M = pd.read_pickle(FA + "/work/master.pkl")
Q = pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl")
Q = Q[Q.index.isin(M.index)]
W = M.loc[Q.index].copy()
print("subset", W.shape, W.split.value_counts().to_dict(), flush=True)
LOB = ["LUL", "LLL", "RUL", "RML", "RLL"]
# derived emphysema features
D = pd.DataFrame(index=Q.index)
for s in ["laa950", "p15", "mean", "laa856"]:
    D[f"x_up_minus_low_{s}"] = Q[f"d_zup_{s}"] - Q[f"d_zlow_{s}"]
    D[f"x_upper_minus_lower_{s}"] = Q[f"d_upper_{s}"] - Q[f"d_lower_{s}"]
    D[f"x_LR_absdiff_{s}"] = (Q[f"d_left_{s}"] - Q[f"d_right_{s}"]).abs()
    lob = Q[[f"d_{l}_{s}" for l in LOB]]
    D[f"x_lobe_max_{s}"] = lob.max(1) if s != "p15" else lob.min(1)
    D[f"x_lobe_range_{s}"] = lob.max(1) - lob.min(1)
D["x_lung_vol_l"] = Q.d_lung_vol_ml / 1000
D["x_vol_per_age"] = Q.d_lung_vol_ml  # placeholder (kept raw; age handled in matching)
D["x_awwall_per_aw"] = Q.a_awwall_ml / Q.a_aw_ml
Xq = pd.concat([Q, D], axis=1).replace([np.inf, -np.inf], np.nan)

# scanner: kernel groups (merge rare)
kg = W.kernel.where(W.kernel.map(W.kernel.value_counts()) >= 100, "其他")
W["kg"] = kg
# label-free kernel normalisation: percentile rank of each feature within kernel group (all subset cases, no labels)
KEYF = ["d_lung_laa950", "d_lung_p15", "d_lung_mean", "d_upper_laa950", "d_zup_laa950", "d_lower_laa950", "x_lobe_max_laa950",
        "x_up_minus_low_laa950", "d_lung_laa856", "d_lung_sd", "x_lung_vol_l", "d_lung_vol_ml"]
KN = pd.DataFrame(index=Q.index)
for f in KEYF:
    KN["kn_" + f] = Xq[f].groupby(W.kg).rank(pct=True)
tr = (W.split == "train").values; dv = (W.split == "dev").values
y = W.y.values; lab = ~np.isnan(y)
fold = W.fold.values; folds = sorted(set(fold[tr]))
age = W.age.values

# ---- kernel confound table: LAA950 among NEGATIVES (blanket normal + unmentioned <50) and positives by kernel group
rows = []
for g, x in W.groupby("kg"):
    m = x.index
    neg_clean = (x.y == 0) & (x.age < 50)
    rows.append({"kernel": g, "銳利": bool(x.kern_sharp.iloc[0]), "n": len(x), "陽性率": x.y.mean(),
                 "陰性<50歲 LAA950 中位數%": 100 * Xq.loc[m[neg_clean.values], "d_lung_laa950"].median(),
                 "陽性 LAA950 中位數%": 100 * Xq.loc[m[(x.y == 1).values], "d_lung_laa950"].median(),
                 "陰性<50歲 Perc15 中位數": Xq.loc[m[neg_clean.values], "d_lung_p15"].median(),
                 "陽性 Perc15 中位數": Xq.loc[m[(x.y == 1).values], "d_lung_p15"].median(),
                 "kernel 內 LAA950 AUROC": auroc(x.y.values, Xq.loc[m, "d_lung_laa950"].values),
                 "kernel 內 現行分數 AUROC": auroc(x.y.values, x.s.values)})
KT = pd.DataFrame(rows).sort_values("n", ascending=False); KT.to_csv(FA + "/tables/q6_kernel_confound.csv", index=False)
print(md_table(KT), flush=True)


def single_auc(X, sel):
    rows = []
    yy = y[sel]; ok = ~np.isnan(yy)
    bl = W.neg_type.values[sel] == "absent_整體正常句"
    for c in X.columns:
        v = X[c].values[sel]
        m = ok & ~np.isnan(v)
        if m.sum() < 200:
            continue
        a = auroc(yy[m], v[m]); sgn = 1 if a >= .5 else -1
        old = m & (age[sel] >= 60)
        mb = m & ((yy == 1) | bl)
        rows.append({"特徵": c, "n": int(m.sum()), "AUROC（方向校正）": max(a, 1 - a), "方向": "高→陽性" if sgn > 0 else "低→陽性",
                     "年齡配對": matched_auc(yy[m], sgn * v[m], age[sel][m]), "≥60 歲內": auroc(yy[old], sgn * v[old]),
                     "銳利 kernel 內": auroc(yy[m & W.kern_sharp.values[sel]], sgn * v[m & W.kern_sharp.values[sel]]),
                     "標準 kernel 內": auroc(yy[m & ~W.kern_sharp.values[sel]], sgn * v[m & ~W.kern_sharp.values[sel]]),
                     "陽性 對 整體正常句": auroc(yy[mb], sgn * v[mb]),
                     "與年齡 Spearman（陰性）": pd.Series(v[m & (yy == 0)]).corr(pd.Series(age[sel][m & (yy == 0)]), method="spearman")})
    return pd.DataFrame(rows).sort_values("AUROC（方向校正）", ascending=False)


A1 = single_auc(pd.concat([Xq, KN], axis=1), tr); A1.to_csv(FA + "/tables/q6_single_feature_auc.csv", index=False)
print(md_table(A1.head(30)), flush=True)

# ---- models
KOH = pd.get_dummies(W.kg, prefix="k").astype(float)
SCAN = pd.concat([KOH, W[["zsp", "ctdi"]].astype(float), W.kern_sharp.astype(float).rename("sharp")], axis=1)


def gbm_oof(X, extra=None, mask=None, seed=0):
    X = X.values.astype(np.float32) if hasattr(X, "values") else X
    if extra is not None:
        X = np.c_[X, extra]
    mask = np.ones(len(y), bool) if mask is None else mask
    p = np.full(len(y), np.nan)
    for k in folds + ["dev"]:
        a = tr & lab & mask & ((fold != k) if k != "dev" else True)
        b = (tr & mask & (fold == k)) if k != "dev" else (dv & mask)
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=.05, max_iter=300, min_samples_leaf=40,
                                           l2_regularization=1.0, random_state=seed).fit(X[a], y[a])
        p[b] = m.predict_proba(X[b])[:, 1]
    return p


def lr_fuse(cols, C=1.0):
    X = np.column_stack(cols)
    X = np.where(np.isnan(X), np.nanmedian(X[tr], 0), X)
    p = np.full(len(y), np.nan)
    for k in folds + ["dev"]:
        a = tr & lab & ((fold != k) if k != "dev" else True)
        b = (tr & (fold == k)) if k != "dev" else dv
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[a], y[a]); p[b] = m.predict_proba(X[b])[:, 1]
    return p


ls = logit(W.s.values); agef = np.nan_to_num(age, nan=np.nanmedian(age))
P = pd.DataFrame(index=W.index)
P["現行最佳"] = W.s.values
P["Q 定量 GBM（全部 291+衍生）"] = gbm_oof(Xq)
P["Q 定量 GBM＋kernel 正規化＋掃描參數"] = gbm_oof(pd.concat([Xq, KN, SCAN], axis=1))
P["Q 只用 LAA950／Perc15／平均 HU（全肺＋分區＋肺葉）＋掃描參數 GBM"] = gbm_oof(
    pd.concat([Xq[[c for c in Xq.columns if any(k in c for k in ["laa950", "p15", "_mean", "vol_ml"]) and c.startswith(("d_", "x_"))]], KN, SCAN], axis=1))
P["Q GBM＋kernel＋年齡"] = gbm_oof(pd.concat([Xq, KN, SCAN], axis=1), agef[:, None])
print("gbm done", time.time() - t0, flush=True)
P["融合：現行＋Q GBM 分數（logistic）"] = lr_fuse([ls, logit(P["Q 定量 GBM＋kernel 正規化＋掃描參數"].values)])
P["融合：現行＋kernel 正規化 LAA950／Perc15（logistic）"] = lr_fuse([ls, KN["kn_d_lung_laa950"].values, KN["kn_d_lung_p15"].values,
                                                             KN["kn_d_upper_laa950"].values, KN["kn_x_lobe_max_laa950"].values])
P["融合：現行＋原始 LAA950／Perc15（logistic）"] = lr_fuse([ls, Xq.d_lung_laa950.values, Xq.d_lung_p15.values, Xq.d_upper_laa950.values,
                                                       Xq.x_lobe_max_laa950.values])
P["融合：現行 logit＋Q＋kernel（GBM）"] = gbm_oof(pd.concat([Xq, KN, SCAN], axis=1), ls[:, None])
OTH = np.c_[[logit(W["s_" + f].values) for f in FINDINGS if f != F]].T
P["融合：現行＋其他 17 類分數（logistic）"] = lr_fuse([ls] + [OTH[:, j] for j in range(OTH.shape[1])], C=.1)
P.to_pickle(FA + "/work/quant_scores.pkl")
print("fusion done", time.time() - t0, flush=True)

marked = ((W.y == 1) & ((W.sev == "中重度字眼") | W.grp.isin(["panlob", "bullous", "mixed"]))).values
mildp = ((W.y == 1) & (W.sev == "輕度字眼")).values
Wtr = boot_counts(W.patient_id.values[tr], 1000, 0)


def evalrow(col):
    r = {"分數": col}
    for nm, sel in [("OOF", tr), ("dev", dv)]:
        m = sel & lab & ~np.isnan(P[col].values)
        r[f"{nm} n"] = int(m.sum())
        r[f"{nm} AUROC"] = auroc(y[m], P[col].values[m])
        r[f"{nm} 年齡配對"] = matched_auc(y[m], P[col].values[m], age[m])
        mm = m & ((y == 0) | marked); r[f"{nm} 明顯肺氣腫 對 全部陰性"] = auroc(y[mm], P[col].values[mm])
        mi = m & ((y == 0) | mildp); r[f"{nm} 輕度字眼陽性 對 全部陰性"] = auroc(y[mi], P[col].values[mi])
        ms = m & W.kern_sharp.values; r[f"{nm} 銳利 kernel 內"] = auroc(y[ms], P[col].values[ms])
        ms = m & ~W.kern_sharp.values; r[f"{nm} 標準 kernel 內"] = auroc(y[ms], P[col].values[ms])
    if col != "現行最佳":
        # patient-bootstrap CI of the OOF gain over current best (same rows)
        m = lab[tr]
        yy = y[tr][m]; a = P[col].values[tr][m]; b = P["現行最佳"].values[tr][m]
        ok = ~np.isnan(a)
        g = np.array([auroc(yy[ok], a[ok], w[m][ok]) - auroc(yy[ok], b[ok], w[m][ok]) for w in Wtr[:200]])
        r["OOF 增益"] = auroc(yy[ok], a[ok]) - auroc(yy[ok], b[ok])
        r["OOF 增益 95% CI（200 次 bootstrap）"] = f"[{fmt(np.percentile(g, 2.5))}, {fmt(np.percentile(g, 97.5))}]"
    return r


R = pd.DataFrame([evalrow(c) for c in P.columns]); R.to_csv(FA + "/tables/q6_models.csv", index=False)
print(md_table(R), flush=True)

# ---- full 1,000-bootstrap CI for the main fusion gain
best_fuse = "融合：現行＋Q GBM 分數（logistic）"
m = lab[tr]; yy = y[tr][m]
a = P[best_fuse].values[tr][m]; b = P["現行最佳"].values[tr][m]
g = np.array([auroc(yy, a, w[m]) - auroc(yy, b, w[m]) for w in Wtr])
OUT = {"main_fusion": best_fuse, "gain": auroc(yy, a) - auroc(yy, b), "gain_ci1000": list(np.percentile(g, [2.5, 97.5])),
       "p_gain_le0": float((g <= 0).mean())}
md = dv & lab
OUT["dev_gain"] = auroc(y[md], P[best_fuse].values[md]) - auroc(y[md], P["現行最佳"].values[md])
Wdv = boot_counts(W.patient_id.values[dv], 1000, 1)
yd = y[dv][lab[dv]]; ad = P[best_fuse].values[dv][lab[dv]]; bd = P["現行最佳"].values[dv][lab[dv]]
gd = np.array([auroc(yd, ad, w[lab[dv]]) - auroc(yd, bd, w[lab[dv]]) for w in Wdv])
OUT["dev_gain_ci1000"] = list(np.percentile(gd, [2.5, 97.5]))

# ---- LAA950 by positive subgroup / severity (train subset)
rows = []
ZHG = {"panlob": "全小葉型", "bullous": "肺大泡型", "mixed": "混合型", "centri": "小葉中心型", "parasep": "隔旁型",
       "aeration": "通氣增加句", "generic": "泛稱", "other": "其他"}
for nm, mm in ([(ZHG[g], (W.y == 1) & (W.grp == g)) for g in ZHG] +
               [("輕度字眼", (W.y == 1) & (W.sev == "輕度字眼")), ("無程度字眼", (W.y == 1) & (W.sev == "無程度字眼")),
                ("中重度字眼", (W.y == 1) & (W.sev == "中重度字眼")),
                ("absent 整體正常句", W.neg_type == "absent_整體正常句"), ("unmentioned <50", (W.neg_type == "unmentioned") & (W.age < 50)),
                ("unmentioned ≥50", (W.neg_type == "unmentioned") & (W.age >= 50)), ("灰區字句陰性", (W.y == 0) & ((W.rep_cyst != "") | (W.rep_hyperinf != "") | (W.rep_airtrap != "")))]):
    mm = mm.values & tr
    rows.append({"組": nm, "n": int(mm.sum()), "LAA950 中位數%": 100 * np.nanmedian(Xq.d_lung_laa950.values[mm]),
                 "kernel 正規化 LAA950 中位數（百分位）": np.nanmedian(KN.kn_d_lung_laa950.values[mm]),
                 "上區−下區 LAA950 中位數（百分點）": 100 * np.nanmedian(Xq.x_up_minus_low_laa950.values[mm]),
                 "肺容積中位數 L": np.nanmedian(Xq.x_lung_vol_l.values[mm]),
                 "現行分數中位數": np.nanmedian(W.s.values[mm]),
                 "kernel 正規化 LAA950 AUROC 對全部陰性": auroc(np.r_[np.ones(mm.sum()), np.zeros((tr & (y == 0)).sum())],
                                                           np.r_[KN.kn_d_lung_laa950.values[mm], KN.kn_d_lung_laa950.values[tr & (y == 0)]]) if (W.y.values[mm] == 1).all() and mm.sum() >= 10 else np.nan})
pd.DataFrame(rows).to_csv(FA + "/tables/q6_laa_by_group.csv", index=False)
print(md_table(pd.DataFrame(rows)), flush=True)

# ---- quant localisation vs report wording (Q5 support): upper-only vs lower-only wording among positives
rows = []
for nm, sel in [("train", tr), ("dev", dv)]:
    up = sel & (W.zone.values == "只寫上葉／肺尖"); lo = sel & (W.zone.values == "只寫下葉／基底")
    m = up | lo
    for f in ["x_up_minus_low_laa950", "x_upper_minus_lower_laa950", "x_up_minus_low_p15", "x_up_minus_low_mean"]:
        v = Xq[f].values
        rows.append({"資料": nm, "特徵": f, "只寫上葉 n": int(up.sum()), "只寫下葉 n": int(lo.sum()),
                     "AUROC（上葉字眼 對 下葉字眼）": auroc(up[m].astype(float), v[m] * (-1 if "p15" in f or "mean" in f else 1))})
    # reference: all negatives vs upper-only positives for the up-minus-low gradient
    mN = sel & (y == 0)
    rows.append({"資料": nm, "特徵": "x_up_minus_low_laa950：只寫上葉陽性 對 全部陰性", "只寫上葉 n": int(up.sum()),
                 "AUROC（上葉字眼 對 下葉字眼）": auroc(np.r_[np.ones(up.sum()), np.zeros(mN.sum())],
                                                 np.r_[Xq.x_up_minus_low_laa950.values[up], Xq.x_up_minus_low_laa950.values[mN]])})
pd.DataFrame(rows).to_csv(FA + "/tables/q5_quant_zone.csv", index=False)
print(md_table(pd.DataFrame(rows)), flush=True)

# ---- possible under-reporting: negatives >=50 y with kernel-normalised LAA950 in the top decile AND low current score?
old = tr & (age >= 50)
pm = np.nanmedian(KN.kn_d_lung_laa950.values[old & (y == 1)])
desc = {"kn_laa950_pos_median_ge50": float(pm)}
for nm, mm in [("陽性 ≥50", old & (y == 1)), ("unmentioned ≥50", old & (W.neg_type.values == "unmentioned")),
               ("absent 整體正常句 ≥50", old & (W.neg_type.values == "absent_整體正常句"))]:
    desc[nm] = {"n": int(mm.sum()), "frac_ge_pos_median": float(np.nanmean(KN.kn_d_lung_laa950.values[mm] >= pm)),
                "frac_top_decile_kernel": float(np.nanmean(KN.kn_d_lung_laa950.values[mm] >= .9))}
top = W[old & (y == 0) & (KN.kn_d_lung_laa950.values >= .95)]
desc["neg_ge50_top5pct_n"] = int(len(top))
desc["neg_ge50_top5pct_with_hyperinf_or_cyst_or_bulla_words"] = float(((top.rep_hyperinf != "") | (top.rep_cyst != "") | (top.rep_bulla != "")).mean())
desc["neg_ge50_top5pct_mean_score"] = float(top.s.mean())
desc["pos_ge50_mean_score"] = float(W.s.values[old & (y == 1)].mean())
top.assign(laa=100 * Xq.loc[top.index, "d_lung_laa950"], kn=KN.loc[top.index, "kn_d_lung_laa950"])[
    ["status", "age", "kernel", "laa", "kn", "s", "findings"]].sort_values("kn", ascending=False).to_csv(FA + "/work/neg_high_laa_audit.csv")
OUT["underreport"] = desc
json.dump(OUT, open(FA + "/work/quant_out.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(OUT, ensure_ascii=False, indent=1, default=float))
print("done", time.time() - t0)
