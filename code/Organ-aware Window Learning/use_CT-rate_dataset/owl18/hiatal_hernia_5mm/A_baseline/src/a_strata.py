"""Part A: label stratification for 食道裂孔疝氣 with the pure 5 mm score (work/master5.pkl from a_build.py).
Report-text rules = hiatal_hernia_analysis/src/hh_build.py + hh_analyze.py (Q1 / Q2 / Q2b / Q3b / Q3c); only the score column is
the 5 mm one.  No geometry / quant / CNN (those were thin lineage).  train 5-fold OOF = main, dev = direction only.
Writes tables/s*.csv and work/strata_cols.csv"""
import re, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import MiniBatchKMeans
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm/A_baseline/src")
from a_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master5.pkl")
M["female"] = (M.sex == "F").astype(float)
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()
Wtr = boot_counts(tr.patient_id.values, 1000, 0)


def row(D, mask_pos, mask_neg=None, s="s"):
    mneg = (D.y == 0) if mask_neg is None else (mask_neg & (D.y == 0))
    sel = (mask_pos & (D.y == 1)) | mneg
    E = D[sel]
    if E.y.sum() < 5 or (E.y == 0).sum() < 5:
        return np.nan, np.nan, None
    return auroc(E.y, E[s]), matched_auc(E.y, E[s], E.age), sel


def ci(D, sel, W):
    y = D.y.values.astype(float).copy(); y[~sel.values] = np.nan
    return "[{}, {}]".format(*[fmt(x) for x in boot_ci(y, D.s.values, W[:500])])


# ---------------- S1 positives: requested 3-tier + original size / type / size x type
def tier(r):
    if r.y != 1:
        return None
    if r.sizeg == "large" or r.typeg == "parae":
        return "T1_大型或混合／食道旁"
    if r.sizeg == "small":
        return "T3_小型／輕度"
    if r.sizeg == "moderate":
        return "T2b_中度"
    return "T2_滑動型或未寫大小"


for D in (M, tr, dv):
    D["tier"] = D.apply(tier, axis=1)
    D["combo"] = D.sizeg.fillna("") + "|" + D.typeg.fillna("")
ZS = {"small": "小／輕度（small／mild／minimal／slight）", "nosize": "未寫大小", "moderate": "中度", "large": "大／明顯（large／prominent／significant）"}
ZT = {"sliding": "滑動型（sliding）", "parae": "混合型／食道旁（mixed／paraesophageal）", "notype": "未寫型態"}
ZTI = {"T1_大型或混合／食道旁": "大型或混合／食道旁", "T2_滑動型或未寫大小": "滑動型或未寫大小", "T2b_中度": "中度", "T3_小型／輕度": "小型／輕度"}
P = tr[tr.y == 1]
rows = []
for col, Z, lab in [("tier", ZTI, "三層（要求分層）"), ("sizeg", ZS, "大小"), ("typeg", ZT, "型態"),
                    ("combo", {"small|sliding": "小 × 滑動", "nosize|sliding": "未寫大小 × 滑動", "small|notype": "小 × 未寫型態",
                               "nosize|notype": "未寫大小 × 未寫型態", "nosize|parae": "未寫大小 × 混合／食道旁"}, "大小×型態")]:
    for k, zh in Z.items():
        m = tr[col] == k; n = int((m & (tr.y == 1)).sum())
        if n == 0:
            continue
        a, am, sel = row(tr, m)
        ad, amd, _ = row(dv, dv[col] == k)
        rows.append({"分層": lab, "子群": zh, "n": n, "佔陽性": n / len(P), "年齡中位數": tr[m].age.median(), "女性比例": tr[m].female.mean(),
                     "分數中位數": tr[m].s.median(), "AUROC 對全部陰性": a, "95% CI": ci(tr, sel, Wtr) if sel is not None and n >= 15 else "–",
                     "年齡配對": am, "dev n": int(((dv[col] == k) & (dv.y == 1)).sum()), "dev AUROC": ad, "dev 年齡配對": amd})
a, am, sel = row(tr, tr.y == 1); ad, amd, _ = row(dv, dv.y == 1)
rows.append({"分層": "全部", "子群": "全部陽性", "n": len(P), "佔陽性": 1.0, "年齡中位數": P.age.median(), "女性比例": P.female.mean(),
             "分數中位數": P.s.median(), "AUROC 對全部陰性": a, "95% CI": ci(tr, sel, Wtr), "年齡配對": am, "dev n": int(dv.y.sum()),
             "dev AUROC": ad, "dev 年齡配對": amd})
S1 = pd.DataFrame(rows); S1.to_csv(T + "s1_positive_groups.csv", index=False)
print(md_table(S1), flush=True)
Nn = tr[tr.y == 0]
print("negatives n", len(Nn), "median age", Nn.age.median(), "female", Nn.female.mean(), "neg score median", Nn.s.median())

# ---------------- S2 negatives by report wording
rows = []
for k, zh, mk in [("absent_明確否認", "明確否認（引句含 hiatal／hernia）", tr.neg_type == "absent_明確否認"),
                  ("absent_其他否認句", "其他否認句（absent 但引句未提疝氣）", tr.neg_type == "absent_其他否認句"),
                  ("unmentioned", "報告根本沒提（unmentioned）", tr.neg_type == "unmentioned"),
                  ("unm_eso", "沒提疝氣，但報告有提食道", (tr.neg_type == "unmentioned") & tr.eso_mentioned),
                  ("unm_noeso", "沒提疝氣，報告也完全沒提食道", (tr.neg_type == "unmentioned") & ~tr.eso_mentioned)]:
    D = tr[mk & (tr.y == 0)]
    r = {"陰性類型": zh, "n": len(D), "佔陰性": len(D) / len(Nn), "年齡中位數": D.age.median(), "分數中位數": D.s.median(),
         "分數 > 陽性中位數 比例": (D.s > P.s.median()).mean() if len(D) else np.nan}
    if len(D) >= 5:
        a, am, sel = row(tr, tr.y == 1, mk)
        r.update({"AUROC（全部陽性對此類）": a, "年齡配對": am})
        dk = {"absent_明確否認": dv.neg_type == "absent_明確否認", "absent_其他否認句": dv.neg_type == "absent_其他否認句",
              "unmentioned": dv.neg_type == "unmentioned", "unm_eso": (dv.neg_type == "unmentioned") & dv.eso_mentioned,
              "unm_noeso": (dv.neg_type == "unmentioned") & ~dv.eso_mentioned}[k]
        ad, amd, _ = row(dv, dv.y == 1, dk)
        r.update({"dev 陰性 n": int((dk & (dv.y == 0)).sum()), "dev AUROC": ad, "dev 年齡配對": amd})
    rows.append(r)
S2 = pd.DataFrame(rows); S2.to_csv(T + "s2_negative_groups.csv", index=False)
print(md_table(S2), flush=True)
print("uncertain (masked) train:", int((tr.status == "uncertain").sum()))


# ---------------- S2b age / sex reference models (no image)
def lr_oof(D, cols, Dd):
    X = D[cols].fillna(D[cols].median()).values; Xd = Dd[cols].fillna(D[cols].median()).values
    mu, sd = X.mean(0), X.std(0) + 1e-9; X = (X - mu) / sd; Xd = (Xd - mu) / sd
    ok = D.y.notna().values; y = D.y.values; oof = np.zeros(len(D))
    for k in sorted(D.fold.unique()):
        m = (D.fold == k).values
        oof[m] = LogisticRegression(C=1.0, max_iter=2000).fit(X[~m & ok], y[~m & ok].astype(int)).predict_proba(X[m])[:, 1]
    return oof, LogisticRegression(C=1.0, max_iter=2000).fit(X[ok], y[ok].astype(int)).predict_proba(Xd)[:, 1]


for D in (tr, dv):
    D["age2"] = (D.age - 60) ** 2
rows = []
for name, cols in [("只用年齡", ["age", "age2"]), ("只用性別", ["female"]), ("年齡＋性別", ["age", "age2", "female"])]:
    o, d = lr_oof(tr, cols, dv); tr["p_" + name] = o; dv["p_" + name] = d
    rows.append({"模型": name, "OOF AUROC": auroc(tr.y, o), "OOF 年齡配對": matched_auc(tr.y, o, tr.age),
                 "dev AUROC": auroc(dv.y, d), "dev 年齡配對": matched_auc(dv.y, d, dv.age)})
rows.append({"模型": "現行 5 mm", "OOF AUROC": auroc(tr.y, tr.s), "OOF 年齡配對": matched_auc(tr.y, tr.s, tr.age),
             "dev AUROC": auroc(dv.y, dv.s), "dev 年齡配對": matched_auc(dv.y, dv.s, dv.age)})
for D, tag in [(tr, "OOF"), (dv, "dev")]:
    num = den = 0
    for sx in ["F", "M"]:
        E = D[D.sex == sx]; n = E.y.sum()
        num += matched_auc(E.y, E.s, E.age) * n; den += n
    rows[-1][f"{tag} 年齡＋性別配對"] = num / den
S2b = pd.DataFrame(rows); S2b.to_csv(T + "s2b_age_sex_models.csv", index=False)
print(md_table(S2b), flush=True)
rows = []
for lab, lo, hi in zip(AGE_LAB, AGE_BINS[:-1], AGE_BINS[1:]):
    D = tr[(tr.age >= lo) & (tr.age < hi)]; Dd = dv[(dv.age >= lo) & (dv.age < hi)]
    rows.append({"年齡層": lab, "n": len(D), "陽性": int(D.y.sum()), "盛行率": D.y.mean(), "AUROC": auroc(D.y, D.s),
                 "年齡配對": matched_auc(D.y, D.s, D.age), "dev 陽性": int(Dd.y.sum()), "dev AUROC": auroc(Dd.y, Dd.s) if Dd.y.sum() >= 5 else np.nan})
pd.DataFrame(rows).to_csv(T + "s2c_age_strata.csv", index=False)
print(md_table(pd.DataFrame(rows)), flush=True)

# ---------------- S3 reporting-style clusters (same TF-IDF + KMeans recipe / seed as hh_analyze Q3b)
clean = (M.findings.fillna("")).str.lower().map(lambda t: re.sub(r"[^.]*(hiat|hernia|esophag|oesophag)[^.]*\.?", " ", t))
vec = TfidfVectorizer(ngram_range=(2, 3), min_df=20, max_features=30000, sublinear_tf=True)
Xt = vec.fit_transform(clean)
km = MiniBatchKMeans(n_clusters=12, random_state=0, n_init=5, batch_size=4096).fit(Xt)
M["rstyle"] = km.labels_
tr["rstyle"] = M.loc[tr.index, "rstyle"]; dv["rstyle"] = M.loc[dv.index, "rstyle"]
terms = np.array(vec.get_feature_names_out())
rows = []
for c in range(12):
    D = tr[tr.rstyle == c]; Nc = D[D.y == 0]
    rows.append({"文字風格群": c, "n": len(D), "年齡中位數": D.age.median(), "女性": D.female.mean(), "陽性": int(D.y.sum()),
                 "報告盛行率": D.y.mean(), "年齡性別預期盛行率": D["p_年齡＋性別"].mean(), "觀察／預期": D.y.mean() / D["p_年齡＋性別"].mean(),
                 "預期陽性數": D["p_年齡＋性別"].sum(),
                 "陰性分數平均": Nc.s.mean(), "陰性分數 > 陽性中位數 比例": (Nc.s > P.s.median()).mean(),
                 "群內 AUROC": auroc(D.y, D.s) if D.y.sum() >= 10 else np.nan,
                 "群內年齡配對": matched_auc(D.y, D.s, D.age) if D.y.sum() >= 10 else np.nan,
                 "報告提到食道": D.eso_mentioned.mean(), "代表詞": ", ".join(terms[np.argsort(-km.cluster_centers_[c])[:4]])})
S3 = pd.DataFrame(rows).sort_values("觀察／預期"); S3.to_csv(T + "s3_report_style_clusters.csv", index=False)
print(md_table(S3), flush=True)
rho = S3[["觀察／預期", "陰性分數 > 陽性中位數 比例"]].corr(method="spearman").iloc[0, 1]
print("spearman obs/exp vs neg high-score share (5 mm):", rho)
# rough hidden-positive estimate: clusters reporting below age/sex expectation, scaled to the max-reporting cluster
ref = S3["觀察／預期"].max()
hid_lo = float(((S3["預期陽性數"] - S3["陽性"]).clip(lower=0)).sum())
hid_hi = float(((S3["預期陽性數"] * ref - S3["陽性"]).clip(lower=0)).sum())
print(f"hidden positive estimate {hid_lo:.0f}–{hid_hi:.0f} of {len(Nn)} negatives")

hi_styles = S3[S3["觀察／預期"] >= 1.0].文字風格群.tolist(); lo_styles = S3[S3["觀察／預期"] < 0.7].文字風格群.tolist()
rows = []
for name, mt, md_ in [("報告有提到食道（任何句子）", tr.eso_mentioned, dv.eso_mentioned), ("報告完全沒提食道", ~tr.eso_mentioned, ~dv.eso_mentioned),
                      ("高通報風格群（觀察／預期 ≥1）", tr.rstyle.isin(hi_styles), dv.rstyle.isin(hi_styles)),
                      ("低通報風格群（觀察／預期 <0.7）", tr.rstyle.isin(lo_styles), dv.rstyle.isin(lo_styles))]:
    D = tr[mt]; Dd = dv[md_]
    rows.append({"分層": name, "n": len(D), "陽性": int(D.y.sum()), "盛行率": D.y.mean(), "年齡中位數": D.age.median(),
                 "AUROC": auroc(D.y, D.s), "年齡配對": matched_auc(D.y, D.s, D.age), "dev 陽性": int(Dd.y.sum()),
                 "dev AUROC": auroc(Dd.y, Dd.s), "dev 年齡配對": matched_auc(Dd.y, Dd.s, Dd.age)})
# cleanest contrast available in labels: large/mixed positives vs negatives in high-reporting styles
for name, mp in [("大型或混合 對 高通報風格群陰性", "T1_大型或混合／食道旁"), ("小型 對 高通報風格群陰性", "T3_小型／輕度"),
                 ("全部陽性 對 高通報風格群陰性", None)]:
    a, am, _ = row(tr, (tr.tier == mp) if mp else (tr.y == 1), tr.rstyle.isin(hi_styles))
    ad, amd, _ = row(dv, (dv.tier == mp) if mp else (dv.y == 1), dv.rstyle.isin(hi_styles))
    rows.append({"分層": name, "n": int((((tr.tier == mp) if mp else (tr.y == 1)) & (tr.y == 1)).sum()), "AUROC": a, "年齡配對": am,
                 "dev AUROC": ad, "dev 年齡配對": amd})
S3c = pd.DataFrame(rows); S3c.to_csv(T + "s3c_reporting_strata.csv", index=False)
print(md_table(S3c), flush=True)
pd.Series({"spearman_obsexp_vs_neg_highscore": rho, "hidden_lo": hid_lo, "hidden_hi": hid_hi, "n_neg": len(Nn),
           "hi_styles": str(hi_styles), "lo_styles": str(lo_styles)}).to_csv(T + "s3_summary.csv")
M[["tier", "sizeg", "typeg", "neg_type", "eso_mentioned", "rstyle"]].to_csv(FA + "/work/strata_cols.csv")
print("DONE")
