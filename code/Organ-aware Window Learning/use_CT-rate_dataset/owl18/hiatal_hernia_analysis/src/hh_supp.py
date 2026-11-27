"""Supplementary: gap decomposition by positive group, under-reporting (report-style clusters) -> hidden-positive estimate and
label ceiling, FN / FP case lists with report quotes and error types.  Uses work/master.pkl + work/derived.pkl (+ quant if present).
Labels are never changed.  Writes tables/q1b_*, q3d_*, q5_* csv"""
import sys, re, os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_analysis/src")
from hh_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl").join(pd.read_pickle(FA + "/work/derived.pkl"))
if os.path.exists(FA + "/work/quant_all.pkl"):
    Q = pd.read_pickle(FA + "/work/quant_all.pkl"); M = M.join(Q[[c for c in Q.columns if c.startswith("q_")]])
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()
P = tr[tr.y == 1]; N = tr[tr.y == 0]

# ---------- Q1b gap decomposition: share of mis-ordered (pos, neg) pairs per positive group
sN = np.sort(N.s.values)
def misorder(s):  # number of negatives scoring >= s (ties half)
    lo = np.searchsorted(sN, s, "left"); hi = np.searchsorted(sN, s, "right")
    return (len(sN) - hi) + .5 * (hi - lo)
P = P.assign(mis=misorder(P.s.values) / len(sN))
tot = P.mis.sum()
rows = []
for col, nm in [("sizeg", "大小"), ("typeg", "型態")]:
    for k, g in P.groupby(col):
        rows.append({"分層": nm, "子群": k, "n": len(g), "佔陽性": len(g) / len(P), "平均錯排率": g.mis.mean(), "佔缺口": g.mis.sum() / tot})
G = pd.DataFrame(rows); G.to_csv(T + "q1b_gap_decomposition.csv", index=False)
print(md_table(G), flush=True)
# what if small×sliding were perfectly ranked / removed
for nm, m in [("移除 small×sliding", ~((P.sizeg == "small") & (P.typeg == "sliding"))),
              ("只留明確型（large／mixed／parae）", P.sizeg.eq("large") | P.typeg.eq("parae"))]:
    E = pd.concat([P[m], N]); print(nm, "AUROC", fmt(auroc(E.y, E.s)), "matched", fmt(matched_auc(E.y, E.s, E.age)))

# ---------- Q3d under-reporting: style clusters -> age-adjusted negative score, hidden-positive estimate, ceiling
# age-expected negative score: mean negative score per 5-y bin
for D in (tr, dv):
    D["ab"] = np.floor(D.age.fillna(50) / 5)
negmean = N.assign(ab=np.floor(N.age.fillna(50) / 5)).groupby("ab").s.mean()
tr["s_negexp"] = tr.ab.map(negmean)
cl = pd.read_csv(T + "q3b_report_style_clusters.csv")
rows = []
for _, c in cl.iterrows():
    D = tr[tr.rstyle == c.文字風格群]; Dn = D[D.y == 0]
    E = pd.concat([P, Dn])
    rows.append({"文字風格群": int(c.文字風格群), "n": len(D), "年齡中位數": D.age.median(), "報告盛行率": D.y.mean(),
                 "觀察／預期": c["觀察／預期"],
                 "陰性分數 − 同年齡陰性平均": (Dn.s - Dn.s_negexp).mean(),
                 "全部陽性 對 此群陰性 AUROC": auroc(E.y, E.s), "年齡配對": matched_auc(E.y, E.s, E.age)})
S3 = pd.DataFrame(rows).sort_values("觀察／預期"); S3.to_csv(T + "q3d_style_negatives.csv", index=False)
print(md_table(S3), flush=True)
print("spearman obs/exp vs age-adjusted neg score:", S3[["觀察／預期", "陰性分數 − 同年齡陰性平均"]].corr(method="spearman").iloc[0, 1])
print("spearman obs/exp vs AUROC(all pos vs cluster neg) matched:", S3[["觀察／預期", "年齡配對"]].corr(method="spearman").iloc[0, 1])

# hidden-positive estimate: true prevalence model = age+sex LR fitted on high-reporting clusters (obs/exp >= 1)
hi = cl[cl["觀察／預期"] >= 1.0].文字風格群.tolist()
H = tr[tr.rstyle.isin(hi)]
X = lambda D: np.c_[(D.age.fillna(50) - 60) / 15, ((D.age.fillna(50) - 60) / 15) ** 2, D.female]
lr = LogisticRegression(max_iter=2000).fit(X(H), H.y.astype(int))
tr["p_true"] = lr.predict_proba(X(tr))[:, 1]
rows = []
for scen, ref in [("保守：真盛行率＝高通報群（觀察／預期≥1）年齡性別模型", 1.0), ("中間：高通報群模型 ×1.2", 1.2), ("樂觀上限：最高通報群（觀察／預期 2.7）", 2.7 / cl[cl["觀察／預期"] >= 1.0]["觀察／預期"].mean())]:
    exp_true = (tr.p_true * ref).clip(0, 1)
    hidden = np.maximum(exp_true.groupby(tr.rstyle).sum() - tr.groupby("rstyle").y.sum(), 0).sum()
    h = hidden / len(N)
    rows.append({"情境": scen, "估計真盛行率": exp_true.mean(), "報告盛行率": tr.y.mean(), "估計漏標陽性數": hidden,
                 "佔陰性 h": h, "完美偵測器在現有標籤下的 AUROC 上限 ≈ 1 − h/2": 1 - h / 2,
                 "若模型對漏標者與報告陽性同等，乾淨 AUROC ≈ (A − .5h)/(1 − h)": (auroc(tr.y, tr.s) - .5 * h) / (1 - h)})
HP = pd.DataFrame(rows); HP.to_csv(T + "q3e_hidden_positive_estimate.csv", index=False)
print(md_table(HP), flush=True)

# ---------- Q5 FN / FP case lists
NEGW = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural|naturally)\b"


def etype_fp(r):
    t = " ".join(x for x in re.split(r"(?<=[.;])\s+", (r.findings + " " + r.impression).lower()) if not re.search(NEGW, x))
    if re.search(r"esophagectom|gastric pull|gastric tube|fundoplication|nissen|gastrectom|anastomo|gastric transposition|interposition", t):
        return "術後（食道／胃切除、胃上拉、胃底折疊）"
    if re.search(r"(esophag\w*)[^.]{0,80}(mass|tumou?r|malignan|neoplas|carcinoma|lesion)|(mass|tumou?r|carcinoma|lesion)[^.]{0,60}esophag", t):
        return "食道腫瘤／占位"
    if re.search(r"achalasia|(esophag\w*)[^.]{0,60}(dilat|ectasi|enlarg|widen|distend|fluid|air[- ]fluid|thicken)|(dilat|ectasi|thicken)\w*[^.]{0,40}esophag", t):
        return "食道擴張／增厚（非疝氣）"
    if re.search(r"diaphragmatic hernia|bochdalek|morgagni|eventration|diaphragm[^.]{0,40}(elevat|high)|elevat[^.]{0,40}diaphragm", t):
        return "其他橫膈疝氣／橫膈抬高"
    if re.search(r"nasogastric|ng tube|ng probe|feeding tube|gastrostomy", t):
        return "鼻胃管等管路"
    if re.search(r"hiat", t):
        return "報告提到 hiatus（非陽性）"
    return "報告完全沒提（可能漏報）"


def etype_fn(r):
    if r.typeg == "parae" or r.sizeg == "large":
        return "大／混合型仍漏抓"
    if r.sizeg == "small":
        return "小／輕度字眼"
    if r.typeg == "sliding":
        return "滑動型（未寫大小）"
    return "泛稱（未寫型態大小）"


pp = tr[tr.y == 1].sort_values("s").head(40).copy(); pp["錯誤類型"] = pp.apply(etype_fn, axis=1)
nn = tr[tr.y == 0].sort_values("s", ascending=False).head(60).copy(); nn["錯誤類型"] = nn.apply(etype_fp, axis=1)
qcols = [c for c in ["q_eso_distal_max_mm2", "q_eso_distal_ratio"] if c in tr]
# percentile of quant among negatives for context
for c in qcols:
    ref = np.sort(N[c].dropna().values)
    for D in (pp, nn):
        D[c + "_陰性百分位"] = np.searchsorted(ref, D[c].values) / len(ref)
cols = ["age", "sex", "s"] + qcols + [c + "_陰性百分位" for c in qcols] + ["錯誤類型", "quotes", "rep_hh_neg", "rep_eso", "impression"]
pp[[c for c in cols if c in pp]].to_csv(T + "q5_fn_cases.csv")
nn[[c for c in cols if c in nn]].to_csv(T + "q5_fp_cases.csv")
# error-type rates over larger sets: top-5% negatives and bottom-20% positives
topneg = tr[(tr.y == 0) & (tr.s >= tr[tr.y == 0].s.quantile(.95))].copy(); topneg["t"] = topneg.apply(etype_fp, axis=1)
allneg = tr[tr.y == 0].copy(); allneg["t"] = allneg.apply(etype_fp, axis=1)
botpos = tr[(tr.y == 1) & (tr.s <= tr[tr.y == 1].s.quantile(.2))].copy(); botpos["t"] = botpos.apply(etype_fn, axis=1)
allpos = tr[tr.y == 1].copy(); allpos["t"] = allpos.apply(etype_fn, axis=1)
R = pd.concat([
    pd.DataFrame({"集合": "FP：分數前 5% 陰性", "類型": topneg.t.value_counts().index, "n": topneg.t.value_counts().values,
                  "比例": topneg.t.value_counts(normalize=True).values,
                  "全部陰性中比例": allneg.t.value_counts(normalize=True).reindex(topneg.t.value_counts().index).values,
                  "年齡中位數": topneg.groupby("t").age.median().reindex(topneg.t.value_counts().index).values}),
    pd.DataFrame({"集合": "FN：分數後 20% 陽性", "類型": botpos.t.value_counts().index, "n": botpos.t.value_counts().values,
                  "比例": botpos.t.value_counts(normalize=True).values,
                  "全部陰性中比例": allpos.t.value_counts(normalize=True).reindex(botpos.t.value_counts().index).values,
                  "年齡中位數": botpos.groupby("t").age.median().reindex(botpos.t.value_counts().index).values})])
R = R.rename(columns={"全部陰性中比例": "在全體同標籤中的比例"})
R.to_csv(T + "q5_error_types.csv", index=False)
print(md_table(R), flush=True)
print("top-5% negatives: median age", topneg.age.median(), "style low-reporting share", topneg.rstyle.isin(cl[cl["觀察／預期"] < .7].文字風格群).mean(),
      "vs all negatives", N.rstyle.isin(cl[cl["觀察／預期"] < .7].文字風格群).mean())
if qcols:
    print("top-5% neg eso_distal_max median", topneg.q_eso_distal_max_mm2.median(), "all neg", N.q_eso_distal_max_mm2.median(), "pos", P.q_eso_distal_max_mm2.median())
    print("bottom-20% pos eso_distal_max median", botpos.q_eso_distal_max_mm2.median())
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 160)
print(pp[["age", "s", "錯誤類型", "quotes"] + qcols].head(15).to_string())
print(nn[["age", "s", "錯誤類型", "rep_hh_neg", "rep_eso"] + qcols].head(25).to_string())
