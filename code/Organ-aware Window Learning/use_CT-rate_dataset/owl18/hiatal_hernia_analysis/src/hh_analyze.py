"""Q1 label composition / Q2 age-sex / Q3 FOV-coverage (OWL patch geometry) / Q3b reporting-style clusters / Q4a geometry
features for 食道裂孔疝氣.  train 5-fold OOF = main evidence, dev = direction only.  Labels never changed.  Writes tables/q*.csv"""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import MiniBatchKMeans
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_analysis/src")
from hh_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
M["female"] = (M.sex == "F").astype(float)
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()
Wtr = boot_counts(tr.patient_id.values, 1000, 0); Wdv = boot_counts(dv.patient_id.values, 1000, 1)


def row(D, mask_pos, mask_neg=None, s="s", W=None):
    """AUROC of positives in mask_pos vs negatives (mask_neg or all y==0)."""
    mneg = (D.y == 0) if mask_neg is None else mask_neg
    sel = (mask_pos & (D.y == 1)) | mneg
    E = D[sel]
    if E.y.sum() < 5 or (E.y == 0).sum() < 5:
        return np.nan, np.nan
    return auroc(E.y, E[s]), matched_auc(E.y, E[s], E.age)


# ---------------- Q1 positive groups
ZS = {"small": "小／輕度（small／mild／minimal／slight）", "nosize": "未寫大小", "moderate": "中度", "large": "大／明顯（large／prominent／significant）"}
ZT = {"sliding": "滑動型（sliding）", "parae": "混合型／食道旁（mixed／paraesophageal）", "notype": "未寫型態"}
rows = []
P = tr[tr.y == 1]
for col, Z in [("sizeg", ZS), ("typeg", ZT)]:
    for k, zh in Z.items():
        m = tr[col] == k
        n = int((m & (tr.y == 1)).sum())
        if n == 0:
            continue
        a, am = row(tr, m)
        md = dv[col] == k
        ad, amd = row(dv, md)
        rows.append({"分層": "大小" if col == "sizeg" else "型態", "子群": zh, "n": n, "佔陽性": n / len(P),
                     "年齡中位數": tr[m].age.median(), "女性比例": tr[m].female.mean(),
                     "分數中位數": tr[m].s.median(), "AUROC 對全部陰性": a, "年齡配對": am,
                     "dev n": int((md & (dv.y == 1)).sum()), "dev AUROC": ad, "dev 年齡配對": amd})
# combined size x type key groups
tr["combo"] = tr.sizeg.fillna("") + "|" + tr.typeg.fillna(""); dv["combo"] = dv.sizeg.fillna("") + "|" + dv.typeg.fillna("")
for k in ["small|sliding", "nosize|sliding", "small|notype", "nosize|notype", "nosize|parae"]:
    m = tr.combo == k; n = int((m & (tr.y == 1)).sum())
    a, am = row(tr, m); ad, amd = row(dv, dv.combo == k)
    rows.append({"分層": "大小×型態", "子群": k.replace("|", " × "), "n": n, "佔陽性": n / len(P), "年齡中位數": tr[m].age.median(),
                 "女性比例": tr[m].female.mean(), "分數中位數": tr[m].s.median(), "AUROC 對全部陰性": a, "年齡配對": am,
                 "dev n": int(((dv.combo == k) & (dv.y == 1)).sum()), "dev AUROC": ad, "dev 年齡配對": amd})
a, am = row(tr, tr.y == 1); ad, amd = row(dv, dv.y == 1)
rows.append({"分層": "全部", "子群": "全部陽性", "n": len(P), "佔陽性": 1.0, "年齡中位數": P.age.median(), "女性比例": P.female.mean(),
             "分數中位數": P.s.median(), "AUROC 對全部陰性": a, "年齡配對": am, "dev n": int(dv.y.sum()), "dev AUROC": ad, "dev 年齡配對": amd})
Q1 = pd.DataFrame(rows); Q1.to_csv(T + "q1_positive_groups.csv", index=False)
print(md_table(Q1), flush=True)
Nn = tr[tr.y == 0]
print("negatives median age", Nn.age.median(), "female", Nn.female.mean(), "neg score median", Nn.s.median())

# ---------------- Q2 negatives
rows = []
for k in ["absent_明確否認", "absent_其他否認句", "unmentioned"]:
    D = tr[tr.neg_type == k]
    rows.append({"陰性類型": k, "n": len(D), "佔陰性": len(D) / len(Nn), "年齡中位數": D.age.median(), "分數中位數": D.s.median(),
                 "AUROC（全部陽性對此類）": row(tr, tr.y == 1, tr.neg_type == k)[0] if len(D) >= 5 else np.nan})
Q2 = pd.DataFrame(rows); Q2.to_csv(T + "q2_negative_groups.csv", index=False)
print(md_table(Q2), flush=True)

# ---------------- Q2b age / sex
rows = []
def lr_oof(D, cols, Dd):
    X = D[cols].fillna(D[cols].median()).values; Xd = Dd[cols].fillna(D[cols].median()).values
    mu, sd = X.mean(0), X.std(0) + 1e-9; X = (X - mu) / sd; Xd = (Xd - mu) / sd
    y = D.y.values.astype(int); oof = np.zeros(len(D))
    for k in sorted(D.fold.unique()):
        m = (D.fold == k).values
        oof[m] = LogisticRegression(C=1.0, max_iter=2000).fit(X[~m], y[~m]).predict_proba(X[m])[:, 1]
    return oof, LogisticRegression(C=1.0, max_iter=2000).fit(X, y).predict_proba(Xd)[:, 1]

tr["age2"] = (tr.age - 60) ** 2; dv["age2"] = (dv.age - 60) ** 2
for name, cols in [("只用年齡", ["age", "age2"]), ("只用性別", ["female"]), ("年齡＋性別", ["age", "age2", "female"])]:
    o, d = lr_oof(tr, cols, dv)
    rows.append({"模型": name, "OOF AUROC": auroc(tr.y, o), "OOF 年齡配對": matched_auc(tr.y, o, tr.age),
                 "dev AUROC": auroc(dv.y, d), "dev 年齡配對": matched_auc(dv.y, d, dv.age)})
    tr["p_" + name] = o; dv["p_" + name] = d
rows.append({"模型": "現行最佳", "OOF AUROC": auroc(tr.y, tr.s), "OOF 年齡配對": matched_auc(tr.y, tr.s, tr.age),
             "dev AUROC": auroc(dv.y, dv.s), "dev 年齡配對": matched_auc(dv.y, dv.s, dv.age)})
rows.append({"模型": "現行最佳（5 歲層內加權）", "OOF AUROC": strat_auc(tr.y, tr.s, tr.age), "dev AUROC": strat_auc(dv.y, dv.s, dv.age)})
# age+sex matched (within sex)
for D, tag in [(tr, "OOF"), (dv, "dev")]:
    num = den = 0
    for sx in ["F", "M"]:
        E = D[D.sex == sx]; n = E.y.sum()
        num += matched_auc(E.y, E.s, E.age) * n; den += n
    rows[-1][f"{tag} 年齡＋性別配對"] = num / den
Q2b = pd.DataFrame(rows); Q2b.to_csv(T + "q2b_age_sex_models.csv", index=False)
print(md_table(Q2b), flush=True)
rows = []
for lab, lo, hi in zip(AGE_LAB, AGE_BINS[:-1], AGE_BINS[1:]):
    for sx in ["全部", "F", "M"]:
        D = tr[(tr.age >= lo) & (tr.age < hi)]; Dd = dv[(dv.age >= lo) & (dv.age < hi)]
        if sx != "全部":
            D = D[D.sex == sx]; Dd = Dd[Dd.sex == sx]
        rows.append({"年齡層": lab, "性別": {"全部": "全部", "F": "女", "M": "男"}[sx], "n": len(D), "陽性": int(D.y.sum()),
                     "盛行率": D.y.mean(), "AUROC": auroc(D.y, D.s), "年齡配對": matched_auc(D.y, D.s, D.age),
                     "dev 陽性": int(Dd.y.sum()), "dev AUROC": auroc(Dd.y, Dd.s) if Dd.y.sum() >= 5 else np.nan})
Q2c = pd.DataFrame(rows); Q2c.to_csv(T + "q2c_age_sex_strata.csv", index=False)
print(md_table(Q2c), flush=True)

# ---------------- Q3 FOV / coverage from OWL patch geometry (3 mm grid, z index 0 = most caudal slice)
for D in (tr, dv, M):
    D["lungbase"] = D[["g_lung_lower_lobe_left_z0", "g_lung_lower_lobe_right_z0"]].min(1)
    D["below_lung_mm"] = D.lungbase * 3.0
    D["eso_cut"] = D.g_esophagus_z0 <= 0
    D["sto_cut"] = D.g_stomach_z0 <= 0
    D["sto_ml"] = D.g_stomach_vox * 0.027
    D["eso_ml"] = D.g_esophagus_vox * 0.027
    D["below_eso_mm"] = D.g_esophagus_z0 * 3.0          # scan length below the lowest oesophagus voxel
    D["sto_top_rel_heart_mm"] = (D.g_stomach_z1 - D.g_heart_z0) * 3.0
    D["sto_top_rel_lungbase_mm"] = (D.g_stomach_z1 - D.lungbase) * 3.0
    D["eso_bot_rel_heart_mm"] = (D.g_esophagus_z0 - D.g_heart_z0) * 3.0
    D["sto_over_eso_mm"] = (D.g_stomach_z1 - D.g_esophagus_z0) * 3.0
    D["eso_len_mm"] = (D.g_esophagus_z1 - D.g_esophagus_z0) * 3.0
    D["sto_ext_mm"] = (D.g_stomach_z1 - D.g_stomach_z0) * 3.0
    # FT lung crop (TS lobes bbox + 10 mm): does its caudal edge reach the oesophagus bottom / stomach top?
    lb_all = D[["g_lung_lower_lobe_left_z0", "g_lung_lower_lobe_right_z0", "g_lung_upper_lobe_left_z0", "g_lung_upper_lobe_right_z0"]].min(1)
    D["lungcrop_has_eso_bottom"] = (D.g_esophagus_z0 >= lb_all - 10 / 3.0)
    D["lungcrop_mm_below_eso"] = (D.g_esophagus_z0 - (lb_all - 10 / 3.0)) * 3.0
cov = tr
print("coverage: eso present", cov.g_esophagus_pres.mean(), "sto present", cov.g_stomach_pres.mean(),
      "eso cut", cov.eso_cut.mean(), "sto cut", cov.sto_cut.mean(), "lung crop contains eso bottom", cov.lungcrop_has_eso_bottom.mean(), flush=True)
print(cov[["below_lung_mm", "below_eso_mm", "sto_ml", "eso_ml", "lungcrop_mm_below_eso", "zlen_mm"]].describe().round(1).to_string())

rows = []
def strata(name, mtr, mdv):
    D = tr[mtr]; Dd = dv[mdv]
    r = {"分層": name, "n": len(D), "佔 train": len(D) / len(tr), "陽性": int(D.y.sum()), "盛行率": D.y.mean(),
         "年齡中位數": D.age.median(), "AUROC": auroc(D.y, D.s) if D.y.sum() >= 5 else np.nan,
         "年齡配對": matched_auc(D.y, D.s, D.age) if D.y.sum() >= 5 else np.nan}
    for b in ["b_radar_lin", "b_owl_E2"]:
        r[b.replace("b_", "") + " AUROC"] = auroc(D.y, D[b]) if D.y.sum() >= 5 else np.nan
    r["dev 陽性"] = int(Dd.y.sum()); r["dev AUROC"] = auroc(Dd.y, Dd.s) if Dd.y.sum() >= 5 else np.nan
    rows.append(r)

strata("全部", tr.y.notna(), dv.y.notna())
strata("region_combo＝只有胸部（TS 沒看到腹部器官）", tr.region_combo == "胸部", dv.region_combo == "胸部")
strata("食道下端被掃描範圍切到（esophagus 最低點＝最後一張）", tr.eso_cut, dv.eso_cut)
strata("胃被掃描範圍切到（stomach 最低點＝最後一張）", tr.sto_cut, dv.sto_cut)
strata("胃沒偵測到（<100 voxel）", ~tr.g_stomach_pres.astype(bool), ~dv.g_stomach_pres.astype(bool))
for lo, hi in [(-1, 30), (30, 60), (60, 90), (90, 1e9)]:
    strata(f"食道最低點以下的掃描長度 {lo + 1 if lo >= 0 else 0}–{hi if hi < 1e8 else '∞'} mm",
           (tr.below_eso_mm > lo) & (tr.below_eso_mm <= hi), (dv.below_eso_mm > lo) & (dv.below_eso_mm <= hi))
for lo, hi in [(-1, 30), (30, 60), (60, 1e9)]:
    strata(f"肺底以下的掃描長度 {lo + 1 if lo >= 0 else 0}–{hi if hi < 1e8 else '∞'} mm",
           (tr.below_lung_mm > lo) & (tr.below_lung_mm <= hi), (dv.below_lung_mm > lo) & (dv.below_lung_mm <= hi))
qs = tr.sto_ml.quantile([.25, .5, .75]).values
for lo, hi, nm in [(-1, qs[0], "Q1"), (qs[0], qs[1], "Q2"), (qs[1], qs[2], "Q3"), (qs[2], 1e9, "Q4")]:
    strata(f"TS 胃體積 {nm}（{lo:.0f}–{hi:.0f} ml）" if hi < 1e8 else f"TS 胃體積 {nm}（>{lo:.0f} ml）",
           (tr.sto_ml > lo) & (tr.sto_ml <= hi), (dv.sto_ml > lo) & (dv.sto_ml <= hi))
strata("FT 肺 crop（肺葉 bbox＋10 mm）涵蓋食道最低點", tr.lungcrop_has_eso_bottom, dv.lungcrop_has_eso_bottom)
strata("FT 肺 crop 沒涵蓋食道最低點", ~tr.lungcrop_has_eso_bottom, ~dv.lungcrop_has_eso_bottom)
Q3 = pd.DataFrame(rows); Q3.to_csv(T + "q3_fov_strata.csv", index=False)
print(md_table(Q3), flush=True)

# ---------------- Q3b reporting style: TF-IDF clusters of the findings text with hernia / oesophagus words removed
import re
clean = (M.findings.fillna("")).str.lower().map(lambda t: re.sub(r"[^.]*(hiat|hernia|esophag|oesophag)[^.]*\.?", " ", t))
vec = TfidfVectorizer(ngram_range=(2, 3), min_df=20, max_features=30000, sublinear_tf=True)
Xt = vec.fit_transform(clean)
km = MiniBatchKMeans(n_clusters=12, random_state=0, n_init=5, batch_size=4096).fit(Xt)
M["rstyle"] = km.labels_
tr["rstyle"] = M.loc[tr.index, "rstyle"]; dv["rstyle"] = M.loc[dv.index, "rstyle"]
terms = np.array(vec.get_feature_names_out())
# expected prevalence from age+sex model
rows = []
for c in range(12):
    D = tr[tr.rstyle == c]
    Nn_c = D[D.y == 0]
    top = ", ".join(terms[np.argsort(-km.cluster_centers_[c])[:4]])
    rows.append({"文字風格群": c, "n": len(D), "年齡中位數": D.age.median(), "女性": D.female.mean(), "陽性": int(D.y.sum()),
                 "報告盛行率": D.y.mean(), "年齡性別預期盛行率": D["p_年齡＋性別"].mean(),
                 "觀察／預期": D.y.mean() / D["p_年齡＋性別"].mean(),
                 "陰性分數平均": Nn_c.s.mean(), "陰性分數 > 陽性中位數 比例": (Nn_c.s > P.s.median()).mean(),
                 "群內 AUROC": auroc(D.y, D.s) if D.y.sum() >= 10 else np.nan,
                 "群內年齡配對": matched_auc(D.y, D.s, D.age) if D.y.sum() >= 10 else np.nan,
                 "報告提到食道": D.findings.str.contains("esophag", case=False).mean(),
                 "代表詞": top})
Q3b = pd.DataFrame(rows).sort_values("觀察／預期"); Q3b.to_csv(T + "q3b_report_style_clusters.csv", index=False)
print(md_table(Q3b), flush=True)
print("spearman obs/exp vs neg score high-share:", Q3b[["觀察／預期", "陰性分數 > 陽性中位數 比例"]].corr(method="spearman").iloc[0, 1])
# oesophagus mentioned at all in the report (radiologist looked at it)
for D in (tr, dv):
    D["eso_mentioned"] = (D.findings + " " + D.impression).str.contains(r"esophag|oesophag", case=False)
rows = []
for k, nm in [(True, "報告有提到食道（任何句子）"), (False, "報告完全沒提食道")]:
    D = tr[tr.eso_mentioned == k]; Dd = dv[dv.eso_mentioned == k]
    rows.append({"分層": nm, "n": len(D), "陽性": int(D.y.sum()), "盛行率": D.y.mean(), "年齡中位數": D.age.median(),
                 "AUROC": auroc(D.y, D.s), "年齡配對": matched_auc(D.y, D.s, D.age), "dev AUROC": auroc(Dd.y, Dd.s)})
# positives vs negatives restricted to high-reporting styles
hi_styles = Q3b[Q3b["觀察／預期"] >= 1.0].文字風格群.tolist(); lo_styles = Q3b[Q3b["觀察／預期"] < 0.7].文字風格群.tolist()
for st_, nm in [(hi_styles, "高通報風格群（觀察／預期 ≥1）"), (lo_styles, "低通報風格群（觀察／預期 <0.7）")]:
    D = tr[tr.rstyle.isin(st_)]; Dd = dv[dv.rstyle.isin(st_)]
    rows.append({"分層": nm, "n": len(D), "陽性": int(D.y.sum()), "盛行率": D.y.mean(), "年齡中位數": D.age.median(),
                 "AUROC": auroc(D.y, D.s), "年齡配對": matched_auc(D.y, D.s, D.age), "dev AUROC": auroc(Dd.y, Dd.s)})
Q3c = pd.DataFrame(rows); Q3c.to_csv(T + "q3c_reporting_strata.csv", index=False)
print(md_table(Q3c), flush=True)

# ---------------- Q4a geometry features (all 23,868 cases, from patch json; free)
GF = ["sto_top_rel_heart_mm", "sto_top_rel_lungbase_mm", "eso_bot_rel_heart_mm", "sto_over_eso_mm", "sto_ml", "eso_ml",
      "eso_len_mm", "sto_ext_mm", "below_eso_mm", "below_lung_mm", "g_heart_vox"]
rows = []
Nneg = tr[tr.y == 0]
for c in GF:
    v = tr[c].values.astype(float); a = auroc(tr.y, v); sg = 1 if a >= .5 else -1
    rows.append({"特徵": c, "AUROC": max(a, 1 - a), "方向": "高→陽性" if sg > 0 else "低→陽性",
                 "年齡配對": matched_auc(tr.y, sg * v, tr.age), "陰性中與年齡 Spearman": Nneg[c].corr(Nneg.age, method="spearman"),
                 "與現行分數 Spearman": tr[c].corr(tr.s, method="spearman"), "dev": auroc(dv.y, sg * dv[c].values.astype(float))})
Q4a = pd.DataFrame(rows).sort_values("年齡配對", ascending=False); Q4a.to_csv(T + "q4a_geometry_single_auc.csv", index=False)
print(md_table(Q4a), flush=True)


def fuse(cols, name, gbm=False):
    base = ["ls"]
    for D in (tr, dv):
        D["ls"] = logit(D.s)
    X = tr[base + cols].astype(float); Xd = dv[base + cols].astype(float)
    med = X.median(); X = X.fillna(med).values; Xd = Xd.fillna(med).values
    mu, sd = X.mean(0), X.std(0) + 1e-9; X = (X - mu) / sd; Xd = (Xd - mu) / sd
    y = tr.y.values.astype(int); oof = np.zeros(len(tr))
    mk = (lambda: HistGradientBoostingClassifier(max_iter=200, max_depth=3, learning_rate=.05, min_samples_leaf=50, random_state=0)) if gbm \
        else (lambda: LogisticRegression(C=1.0, max_iter=3000))
    for k in sorted(tr.fold.unique()):
        m = (tr.fold == k).values
        oof[m] = mk().fit(X[~m], y[~m]).predict_proba(X[m])[:, 1]
    pd_ = mk().fit(X, y).predict_proba(Xd)[:, 1]
    d0 = np.array([auroc(tr.y.values, oof, w) - auroc(tr.y.values, tr.s.values, w) for w in Wtr[:300]])
    dd = np.array([auroc(dv.y.values, pd_, w) - auroc(dv.y.values, dv.s.values, w) for w in Wdv[:300]])
    r = {"模型": name, "OOF": auroc(tr.y, oof), "ΔOOF": auroc(tr.y, oof) - auroc(tr.y, tr.s),
         "ΔOOF 95% CI": f"[{fmt(np.percentile(d0, 2.5))}, {fmt(np.percentile(d0, 97.5))}]",
         "OOF 年齡配對": matched_auc(tr.y, oof, tr.age), "Δ年齡配對": matched_auc(tr.y, oof, tr.age) - matched_auc(tr.y, tr.s, tr.age),
         "dev": auroc(dv.y, pd_), "Δdev": auroc(dv.y, pd_) - auroc(dv.y, dv.s),
         "Δdev 95% CI": f"[{fmt(np.percentile(dd, 2.5))}, {fmt(np.percentile(dd, 97.5))}]",
         "dev 年齡配對": matched_auc(dv.y, pd_, dv.age), "Δdev 年齡配對": matched_auc(dv.y, pd_, dv.age) - matched_auc(dv.y, dv.s, dv.age)}
    return r, oof, pd_


rows = []
rows.append(fuse([], "現行分數重新校準（對照）")[0])
rows.append(fuse(["female"], "＋性別")[0])
rows.append(fuse(GF, "＋幾何特徵 11 個（LR）")[0])
rows.append(fuse(GF + ["female"], "＋幾何特徵＋性別（LR）")[0])
rows.append(fuse(GF + ["female", "age"], "＋幾何特徵＋性別＋年齡（GBM）", gbm=True)[0])
Q4b = pd.DataFrame(rows); Q4b.to_csv(T + "q4b_geometry_fusion.csv", index=False)
print(md_table(Q4b), flush=True)

keep = ["rstyle", "lungbase", "below_lung_mm", "eso_cut", "sto_cut", "sto_ml", "eso_ml", "below_eso_mm", "sto_top_rel_heart_mm",
        "sto_top_rel_lungbase_mm", "eso_bot_rel_heart_mm", "sto_over_eso_mm", "eso_len_mm", "sto_ext_mm", "lungcrop_has_eso_bottom",
        "lungcrop_mm_below_eso", "female", "p_年齡＋性別"]
pd.concat([tr, dv])[keep].to_pickle(FA + "/work/derived.pkl")
print("done")
