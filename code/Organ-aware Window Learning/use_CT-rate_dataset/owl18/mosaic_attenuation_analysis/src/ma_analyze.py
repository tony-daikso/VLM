"""Q0-Q4 for 馬賽克衰減: ranking check, label composition (positives / negatives / grey zone), co-occurrence, age shortcut,
clean-definition AUROC with patient bootstrap CI, gap decomposition.  train 5-fold OOF = main evidence, dev = direction only.
Reads work/master.pkl (+ opt6 v6 per-finding scores for the ranking).  Writes tables/q*.csv, work/analyze_out.json
(adapted from fibrosis_analysis/src/fa_analyze.py)"""
import sys, json, re
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_attenuation_analysis/src")
from ma_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
OUT = {}

# ---------------- word groups for positives (mutually exclusive, priority order)
q = M.quotes.str.lower()
M["kw_aw"] = q.str.contains(r"small airway|airway disease|air[- ]?trap|trapping|bronchiol")
M["kw_vasc"] = q.str.contains(r"perfusion|vessel|vascular")
M["kw_dd"] = q.str.contains(r"density differ|aeration differ|mosaic densit|attenuation differ")
M["kw_hedge"] = q.str.contains(r"\?")
M["grp2"] = np.where(M.y != 1, None, np.select([M.kw_aw, M.kw_vasc, M.kw_dd, q.str.contains("mosaic")],
                                                ["aw", "vasc", "dd", "std"], "other"))
ZHG = {"aw": "附小氣道／空氣滯留字眼（small airway?、air trapping）", "vasc": "附灌注／小血管字眼（mosaic perfusion、small vessel?）",
       "dd": "「密度差異」措辭（mosaic density differences）", "std": "標準句「mosaic attenuation (pattern)」", "other": "其他"}
ORDER = ["aw", "vasc", "dd", "std", "other"]
LUNGO = [f for f in LUNG10 if f != F]
M["n_other_lung"] = sum((M["y_" + f] == 1).astype(int) for f in LUNGO)
M["gg"] = (M.y_lung_opacity == 1) & M.op_pattern.isin(["ground_glass", "mixed"])
M["airway_dz"] = (M.y_peribronchial_thickening == 1) | (M.y_bronchiectasis == 1)
txt = (M.findings + " " + M.impression).str.lower()
M["rep_aw_words"] = txt.str.contains(r"small airway|bronchiolit|air[- ]?trap")
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()


def thr_f1(y, s):
    o = np.argsort(-s); ys = y[o]; tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    f1 = 2 * tp / (tp + fp + ys.sum()); return s[o][int(np.argmax(f1))]


lab = tr.y.notna()
TF1 = thr_f1(tr.y[lab].values, tr.s[lab].values); OUT["t_f1"] = float(TF1)
neg_all = lambda D: (D.y == 0)
neg_bl = lambda D: D.neg_type == "absent_整體正常句"
neg_un = lambda D: D.neg_type == "unmentioned"


def sub_auc(D, posmask, negmask, col="s", matched=False):
    m = posmask | negmask
    if posmask.sum() < 10 or negmask.sum() < 10:
        return np.nan
    y = posmask[m].astype(float).values; s = D.loc[m, col].values
    return matched_auc(y, s, D.loc[m, "age"].values) if matched else auroc(y, s)


def age_desc(a):
    a = a.dropna()
    return f"{a.median():.0f} [{a.quantile(.25):.0f}–{a.quantile(.75):.0f}]" if len(a) else "–"


# ---------------- Q0 ranking (opt6 final v6 calibrated, all 18), with bootstrap for 8th vs neighbours
S = pd.concat([pd.read_csv(BK + "/opt6/final/v6/calibrated/scores_train_oof_prob.csv", index_col="volume"),
               pd.read_csv(BK + "/opt6/final/v6/calibrated/scores_dev_prob.csv", index_col="volume")])
Wtr = boot_counts(tr.patient_id.values, 1000, 0); Wdv = boot_counts(dv.patient_id.values, 1000, 1)
lab18 = pd.read_csv(O + "/labels_disease18.csv", index_col="volume")
rows = []; BOOT = {}
for f in FINDINGS:
    r = {"finding": f, "疾病": ZH[f]}
    for D, W, tag in [(tr, Wtr, "OOF"), (dv, Wdv, "dev")]:
        y = lab18.loc[D.index, f].values; s = S.loc[D.index, f].values; ok = ~np.isnan(y)
        r[tag] = auroc(y[ok], s[ok]); r[tag + " 年齡配對"] = matched_auc(y[ok], s[ok], D.age.values[ok])
        r[tag + " n陽性"] = int(np.nansum(y))
        if f in ("hiatal_hernia", F, "interlobular_septal_thickening", "lung_opacity"):
            BOOT[(tag, f)] = np.array([auroc(y[ok], s[ok], w[ok]) for w in W])
    rows.append(r)
Q0 = pd.DataFrame(rows)
for tag in ["OOF", "dev", "OOF 年齡配對"]:
    Q0[tag + " 名次"] = Q0[tag].rank().astype(int)
Q0 = Q0.sort_values("OOF"); Q0.to_csv(T + "q0_ranking.csv", index=False)
rows = []
for tag in ["OOF", "dev"]:
    for f in ["hiatal_hernia", "interlobular_septal_thickening", "lung_opacity"]:
        d = BOOT[(tag, F)] - BOOT[(tag, f)]
        rows.append({"set": tag, "比較": f"馬賽克衰減 − {ZH[f]}", "差": float(np.mean(d)), "lo": np.percentile(d, 2.5),
                     "hi": np.percentile(d, 97.5), "馬賽克較低的比例": float((d < 0).mean())})
    b = np.stack([BOOT[(tag, f)] for f in ["hiatal_hernia", F, "interlobular_septal_thickening", "lung_opacity"]])
    rows.append({"set": tag, "比較": "bootstrap 中馬賽克在這四者裡排第 2 低（即全體第 8）的比例",
                 "差": float((np.argsort(np.argsort(b, 0), 0)[1] == 1).mean())})
pd.DataFrame(rows).to_csv(T + "q0_eighth_place_bootstrap.csv", index=False)

# ---------------- Q1 positive composition
rows = []
for g in ORDER + ["__all"]:
    P = (tr.y == 1) & ((tr.grp2 == g) if g != "__all" else True)
    if P.sum() == 0:
        continue
    x = tr[P]; Pd = (dv.y == 1) & ((dv.grp2 == g) if g != "__all" else True)
    rows.append({"子群": ZHG.get(g, "全部陽性"), "key": g, "n": int(P.sum()), "佔陽性%": 100 * P.sum() / (tr.y == 1).sum(),
                 "年齡中位數[IQR]": age_desc(x.age), "<40歲%": 100 * (x.age < 40).mean(), "≥60歲%": 100 * (x.age >= 60).mean(),
                 "雙側%": 100 * (x.side == "bilateral").mean(), "下葉/基底字眼%": 100 * x.loc_lower.mean(),
                 "輕度/局部字眼%": 100 * (x.sev == "輕度／局部字眼").mean(), "瀰漫/重度字眼%": 100 * (x.sev == "瀰漫／重度字眼").mean(),
                 "附問號%": 100 * x.kw_hedge.mean(), "合併毛玻璃%": 100 * x.gg.mean(), "合併氣道病變%": 100 * x.airway_dz.mean(),
                 "敏感度@t_f1": (x.s >= TF1).mean(),
                 "AUROC 對全部陰性": sub_auc(tr, P, neg_all(tr)), "AUROC 對整體正常句": sub_auc(tr, P, neg_bl(tr)),
                 "AUROC 對 unmentioned": sub_auc(tr, P, neg_un(tr)), "年齡配對 對全部陰性": sub_auc(tr, P, neg_all(tr), matched=True),
                 "dev n": int(Pd.sum()), "dev AUROC 對全部陰性": sub_auc(dv, Pd, neg_all(dv)) if Pd.sum() >= 15 else np.nan})
pd.DataFrame(rows).to_csv(T + "q1_positive_groups.csv", index=False)

for D in (tr, dv):
    D["loc"] = np.where(D.loc_lower & ~D.loc_upper & ~D.loc_middle, "只寫下葉／基底", np.where(D.loc_upper | D.loc_middle, "有寫上／中葉", "未寫位置"))
    D["iso"] = np.where(D.n_other_lung == 0, "無其他肺部病變", np.where(D.n_other_lung == 1, "1 種其他肺部病變", "≥2 種其他肺部病變"))
    D["gg_s"] = np.where(D.gg, "合併毛玻璃／混合型浸潤", np.where(D.y_lung_opacity == 1, "合併其他型浸潤", "無肺浸潤"))
    D["aw_s"] = np.where(D.airway_dz, "合併支氣管周圍增厚或支擴", "無")
    D["covid_s"] = np.where(D.rep_covid, "報告提到 COVID／病毒性肺炎", "未提到")
    D["mf"] = D.manufacturer.replace({"SIEMENS": "Siemens（舊）", "Siemens Healthineers": "Siemens Healthineers"})
    D["age_s"] = pd.cut(D.age, AGE_BINS, right=False, labels=AGE_LAB).astype(str)


def strat_rows(col, vals, names):
    rr = []
    for v, nm in zip(vals, names):
        P = (tr.y == 1) & (tr[col] == v); x = tr[P]; Pd = (dv.y == 1) & (dv[col] == v)
        rr.append({"分層": f"{col}={nm}", "n": int(P.sum()), "年齡中位數": x.age.median(), "敏感度@t_f1": (x.s >= TF1).mean(),
                   "AUROC 對全部陰性": sub_auc(tr, P, neg_all(tr)), "AUROC 對整體正常句": sub_auc(tr, P, neg_bl(tr)),
                   "年齡配對 對全部陰性": sub_auc(tr, P, neg_all(tr), matched=True),
                   "dev n": int(Pd.sum()), "dev AUROC 對全部陰性": sub_auc(dv, Pd, neg_all(dv)) if Pd.sum() >= 15 else np.nan})
    return rr


rr = strat_rows("sev", ["輕度／局部字眼", "無程度字眼", "瀰漫／重度字眼", "兩者皆有"], ["輕度／局部字眼", "無程度字眼", "瀰漫／重度字眼", "兩者皆有"])
rr += strat_rows("side", ["bilateral", "right", "left", "not_stated"], ["雙側", "右", "左", "未寫"])
rr += strat_rows("loc", ["只寫下葉／基底", "有寫上／中葉", "未寫位置"], ["只寫下葉／基底", "有寫上／中葉", "未寫位置"])
rr += strat_rows("kw_hedge", [True, False], ["附問號（small airway? small vessel?）", "無問號"])
rr += strat_rows("iso", ["無其他肺部病變", "1 種其他肺部病變", "≥2 種其他肺部病變"], ["無其他肺部病變", "1 種", "≥2 種"])
rr += strat_rows("gg_s", ["合併毛玻璃／混合型浸潤", "合併其他型浸潤", "無肺浸潤"], ["合併毛玻璃／混合型浸潤", "合併其他型浸潤", "無肺浸潤"])
rr += strat_rows("aw_s", ["合併支氣管周圍增厚或支擴", "無"], ["合併支氣管周圍增厚或支擴", "無氣道病變"])
rr += strat_rows("covid_s", ["報告提到 COVID／病毒性肺炎", "未提到"], ["提到 COVID／病毒性肺炎", "未提到"])
rr += strat_rows("mf", ["Philips", "Siemens Healthineers", "Siemens（舊）", "PNMS"], ["Philips", "Siemens Healthineers", "Siemens（舊）", "PNMS"])
rr += strat_rows("age_s", AGE_LAB, AGE_LAB)
pd.DataFrame(rr).to_csv(T + "q1_positive_strata.csv", index=False)

# co-occurrence table (true labels) + proxy: predict mosaic from the other 17 TRUE labels (no image)
rows = []
for nm, m in [("陽性", tr.y == 1), ("absent 整體正常句", neg_bl(tr)), ("unmentioned", neg_un(tr)), ("uncertain（遮罩）", tr.status == "uncertain")]:
    x = tr[m]
    r = {"組": nm, "n": int(m.sum()), "年齡中位數[IQR]": age_desc(x.age), "女性%": 100 * (x.sex == "F").mean()}
    for f in LUNGO + ["arterial_wall_calcification", "cardiomegaly"]:
        r[ZH[f] + "%"] = 100 * (x["y_" + f] == 1).mean()
    r["毛玻璃／混合浸潤%"] = 100 * x.gg.mean(); r["報告提到 COVID%"] = 100 * x.rep_covid.mean()
    r["報告有小氣道字眼%"] = 100 * x.rep_aw_words.mean()
    r["其他肺部病變數"] = x.n_other_lung.mean(); r["平均分數"] = x.s.mean(); r["≥t_f1%"] = 100 * (x.s >= TF1).mean()
    rows.append(r)
pd.DataFrame(rows).to_csv(T + "q1_cooccurrence.csv", index=False)

d = tr[lab].copy(); dd = dv[dv.y.notna()].copy()
Xl = lambda D: np.c_[np.nan_to_num(D[["y_" + f for f in FINDINGS if f != F]].values, nan=0.5), D.rep_covid.values,
                     (D.age.fillna(50).values - 50) / 15]
Xs = lambda D: logit(D[["s_" + f for f in FINDINGS if f != F]].values)
gbm = lambda: HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=.05, min_samples_leaf=40, l2_regularization=2.0, random_state=0)


def cvp(fn, X, Xd):
    p = np.zeros(len(d))
    for k in sorted(d.fold.unique()):
        te = (d.fold == k).values
        p[te] = fn().fit(X[~te], d.y.values[~te]).predict_proba(X[te])[:, 1]
    return p, fn().fit(X, d.y.values).predict_proba(Xd)[:, 1]


rows = []
for nm, X, Xd in [("其他 17 類真實標籤＋COVID 字眼＋年齡（不看影像）", Xl(d), Xl(dd)),
                  ("其他 17 類現行預測分數", Xs(d), Xs(dd)),
                  ("其他 17 類預測分數＋馬賽克現行分數", np.c_[Xs(d), logit(d.s.values)], np.c_[Xs(dd), logit(dd.s.values)])]:
    p, pd_ = cvp(gbm, X, Xd)
    rows.append({"代理模型": nm, "OOF": auroc(d.y, p), "OOF 年齡配對": matched_auc(d.y.values, p, d.age.values),
                 "dev": auroc(dd.y, pd_)})
rows.append({"代理模型": "現行最佳（參考）", "OOF": auroc(d.y, d.s), "OOF 年齡配對": matched_auc(d.y.values, d.s.values, d.age.values),
             "dev": auroc(dd.y, dd.s)})
pd.DataFrame(rows).to_csv(T + "q1_proxy_models.csv", index=False)

# ---------------- Q2 negatives / grey zone / missed labels
U = tr[(tr.y == 0) & (tr.rep_kw != "")]
s_ = U.rep_kw.str.lower()
cat = np.select([s_.str.contains(r"mosaic|air[- ]?trap|trapping|perfusion|attenuation differ|density differ|hyperlucen"),
                 s_.str.contains(r"small airway|bronchiolit"),
                 s_.str.contains(r"parenchyma.{0,30}heterogen|lung.{0,30}heterogen|heterogen.{0,30}(lung|parenchym)|aeration")],
                ["可能漏標（mosaic／air trapping／灌注／密度差異字眼）", "小氣道疾病／細支氣管炎字眼（灰區）", "肺實質異質字眼（灰區）"], "其他器官（異質、低密度）")
U = U.assign(kwcat=cat)
U[["status", "age", "s", "kwcat", "rep_kw"]].sort_values("kwcat").to_csv(FA + "/work/neg_kw_sentences.csv")
OUT["unreported_kw"] = {"n_neg_with_kw": int(len(U)), "by_cat": U.kwcat.value_counts().to_dict(),
                        "mean_score_by_cat": U.groupby("kwcat").s.mean().to_dict(),
                        "ge_tf1_by_cat": U.groupby("kwcat").s.apply(lambda v: float((v >= TF1).mean())).to_dict()}
neg = tr[tr.y == 0]
NG = {
    "absent 整體正常句": neg_bl(tr),
    "absent 明確否認": tr.neg_type == "absent_明確否認",
    "unmentioned 無任何肺部病變": neg_un(tr) & (tr.n_other_lung == 0),
    "unmentioned 合併毛玻璃／混合浸潤": neg_un(tr) & tr.gg,
    "unmentioned 合併氣道病變（無毛玻璃）": neg_un(tr) & ~tr.gg & tr.airway_dz,
    "unmentioned 報告有小氣道／細支氣管炎字眼": neg_un(tr) & tr.rep_aw_words,
    "unmentioned 合併肺氣腫（無上兩項）": neg_un(tr) & ~tr.gg & ~tr.airway_dz & (tr.y_emphysema == 1),
    "unmentioned 其他肺部病變": neg_un(tr) & ~tr.gg & ~tr.airway_dz & (tr.y_emphysema != 1) & (tr.n_other_lung > 0),
    "unmentioned 全部": neg_un(tr),
}
rows = []
a0 = sub_auc(tr, tr.y == 1, neg_all(tr)); Nn = neg_all(tr).sum()
for nm, Nm in NG.items():
    x = tr[Nm]
    a = sub_auc(tr, tr.y == 1, Nm)
    rows.append({"陰性組": nm, "n": int(Nm.sum()), "佔陰性%": 100 * Nm.sum() / Nn, "年齡中位數": x.age.median(),
                 "平均分數": x.s.mean(), "≥t_f1%": 100 * (x.s >= TF1).mean(),
                 "AUROC（全部陽性對此組）": a, "年齡配對": sub_auc(tr, tr.y == 1, Nm, matched=True),
                 "佔缺口%": 100 * Nm.sum() * (1 - a) / (Nn * (1 - a0)) if np.isfinite(a) else np.nan,
                 "dev AUROC": sub_auc(dv, dv.y == 1, {"absent 整體正常句": neg_bl(dv), "unmentioned 全部": neg_un(dv)}.get(nm, pd.Series(False, dv.index)))})
x = tr[tr.status == "uncertain"]
rows.append({"陰性組": "uncertain（air trapping 等，訓練遮罩）", "n": len(x), "年齡中位數": x.age.median(), "平均分數": x.s.mean(),
             "≥t_f1%": 100 * (x.s >= TF1).mean(), "AUROC（全部陽性對此組）": sub_auc(tr, tr.y == 1, tr.status == "uncertain")})
for c in U.kwcat.unique():
    Nm = tr.index.isin(U.index[U.kwcat == c]); Nm = pd.Series(Nm, tr.index)
    rows.append({"陰性組": "報告字眼：" + c, "n": int(Nm.sum()), "平均分數": tr.s[Nm].mean(), "≥t_f1%": 100 * (tr.s[Nm] >= TF1).mean(),
                 "AUROC（全部陽性對此組）": sub_auc(tr, tr.y == 1, Nm)})
pd.DataFrame(rows).to_csv(T + "q2_negative_groups.csv", index=False)
# false positives at t_f1 and at 90% specificity: what are they?
t90 = np.quantile(neg.s, .9)
rows = []
for nm, t in [("t_f1", TF1), ("特異度 90%", t90)]:
    fp = neg[neg.s >= t]; tp = tr[(tr.y == 1) & (tr.s >= t)]
    rows.append({"門檻": nm, "門檻值": t, "FP n": len(fp), "TP n": len(tp), "敏感度": len(tp) / (tr.y == 1).sum(),
                 "FP 年齡中位數": fp.age.median(), "FP 整體正常句%": 100 * (fp.neg_type == "absent_整體正常句").mean(),
                 "FP 毛玻璃／混合浸潤%": 100 * fp.gg.mean(), "FP 任何肺浸潤%": 100 * (fp.y_lung_opacity == 1).mean(),
                 "FP 氣道病變%": 100 * fp.airway_dz.mean(), "FP 肺氣腫%": 100 * (fp.y_emphysema == 1).mean(),
                 "FP 報告提到 COVID%": 100 * fp.rep_covid.mean(), "FP 無肺部病變%": 100 * (fp.n_other_lung == 0).mean(),
                 "全部陰性 毛玻璃%": 100 * neg.gg.mean(), "全部陰性 COVID%": 100 * neg.rep_covid.mean()})
pd.DataFrame(rows).to_csv(T + "q2_false_positive_profile.csv", index=False)

# ---------------- Q3 age shortcut
d = tr[lab].copy()
rows = []
for nm, col in [("現行最佳（opt6 v6）", "s"), ("參照 stack_radar5_owl3", "s_ref")]:
    rows.append({"分數": nm, "層": "全部", "n": len(d), "陽性": int(d.y.sum()), "陽性率": d.y.mean(), "AUROC": auroc(d.y, d[col]),
                 "年齡配對（±2 歲）": matched_auc(d.y.values, d[col].values, d.age.values),
                 "5 歲層內加權": strat_auc(d.y.values, d[col].values, d.age.values), "dev AUROC": auroc(dv.y.dropna(), dv.loc[dv.y.notna(), col])})
    for lo, hi, ln in zip(AGE_BINS[:-1], AGE_BINS[1:], AGE_LAB):
        x = d[(d.age >= lo) & (d.age < hi)]; xd = dv[(dv.age >= lo) & (dv.age < hi) & dv.y.notna()]
        rows.append({"分數": nm, "層": ln, "n": len(x), "陽性": int(x.y.sum()), "陽性率": x.y.mean(), "AUROC": auroc(x.y, x[col]),
                     "年齡配對（±2 歲）": matched_auc(x.y.values, x[col].values, x.age.values), "dev AUROC": auroc(xd.y, xd[col]),
                     "AUROC 對整體正常句": sub_auc(x, x.y == 1, x.neg_type == "absent_整體正常句", col),
                     "AUROC 對 unmentioned": sub_auc(x, x.y == 1, x.neg_type == "unmentioned", col)})
pd.DataFrame(rows).to_csv(T + "q3_age_strata.csv", index=False)
d["sexM"] = (d.sex == "M").astype(float); d["sexNA"] = d.sex.isna().astype(float); d["agef"] = d.age.fillna(d.age.median())
SA = SplineTransformer(n_knots=6, degree=3).fit_transform(d[["agef"]])


def oof_lr(X, C=1.0):
    p = np.zeros(len(d))
    for k in sorted(d.fold.unique()):
        te = (d.fold == k).values
        p[te] = LogisticRegression(C=C, max_iter=2000).fit(X[~te], d.y.values[~te]).predict_proba(X[te])[:, 1]
    return p


p_age = oof_lr(SA); p_agesex = oof_lr(np.c_[SA, d[["sexM", "sexNA"]].values])
p_sa_s = oof_lr(np.c_[SA, d[["sexM", "sexNA"]].values, logit(d.s.values)])
negm = d.y == 0
res_s = logit(d.s.values) - np.poly1d(np.polyfit(d.agef[negm], logit(d.s[negm]), 3))(d.agef)
OUT["age"] = {
    "auc_age_only": auroc(d.y, p_age), "auc_age_sex": auroc(d.y, p_agesex), "auc_raw_age": auroc(d.y, d.age),
    "auc_score": auroc(d.y, d.s), "auc_score_age_sex": auroc(d.y, p_sa_s),
    "matched_score": matched_auc(d.y.values, d.s.values, d.age.values), "strat5_score": strat_auc(d.y.values, d.s.values, d.age.values),
    "matched_ref": matched_auc(d.y.values, d.s_ref.values, d.age.values),
    "dev_matched": matched_auc(dv.y.dropna().values, dv.loc[dv.y.notna(), "s"].values, dv.loc[dv.y.notna(), "age"].values),
    "auc_score_resid_age": auroc(d.y, res_s), "matched_resid": matched_auc(d.y.values, res_s, d.age.values),
    "spearman_score_age_neg": spearmanr(d.s[negm], d.age[negm], nan_policy="omit")[0],
    "spearman_score_age_pos": spearmanr(d.s[~negm], d.age[~negm], nan_policy="omit")[0],
    "age_median_pos": float(d.age[~negm].median()), "age_median_neg": float(d.age[negm].median()),
    "sex_F_pos": float((d.sex[~negm] == "F").mean()), "sex_F_neg": float((d.sex[negm] == "F").mean()),
}
yv, sv, av = d.y.values, d.s.values, d.age.values
pos, ng = np.where(yv == 1)[0], np.where(yv == 0)[0]
num = {"near": 0., "older_pos": 0., "younger_pos": 0.}; den = {k: 0. for k in num}
for i in range(0, len(pos), 256):
    c = pos[i:i + 256]
    da = av[c][:, None] - av[ng][None]; ds = sv[c][:, None] - sv[ng][None]
    win = (ds > 0) + 0.5 * (ds == 0)
    for k, m in [("near", np.abs(da) <= 2), ("older_pos", da > 2), ("younger_pos", da < -2)]:
        num[k] += (win * m).sum(); den[k] += m.sum()
tot = sum(den.values())
OUT["pairs"] = {k: {"frac": den[k] / tot, "auc": num[k] / den[k], "gap_share": den[k] * (1 - num[k] / den[k]) / sum(den[j] * (1 - num[j] / den[j]) for j in den)} for k in num}
a0_, am = OUT["age"]["auc_score"], OUT["age"]["matched_score"]
OUT["age"]["share_of_auc_above_half_from_age"] = (a0_ - am) / (a0_ - .5)
rows = []
for nm, m in [(ZHG.get(g, g), (tr.y == 1) & (tr.grp2 == g)) for g in ORDER] + [("全部陽性", tr.y == 1),
        ("absent 整體正常句", neg_bl(tr)), ("unmentioned", neg_un(tr)), ("uncertain", tr.status == "uncertain")]:
    x = tr[m].age
    rows.append({"組": nm, "n": int(m.sum()), "平均": x.mean(), "中位數": x.median(), "IQR": f"{x.quantile(.25):.0f}–{x.quantile(.75):.0f}",
                 **{ln + "%": 100 * ((x >= lo) & (x < hi)).mean() for lo, hi, ln in zip(AGE_BINS[:-1], AGE_BINS[1:], AGE_LAB)}})
pd.DataFrame(rows).to_csv(T + "q3_age_by_group.csv", index=False)

# ---------------- Q4 clean definitions with bootstrap CI
look = lambda D: neg_un(D) & (D.gg | D.airway_dz | D.rep_aw_words)
DEF = [
    ("D0 目前標籤（陽性 對 absent＋unmentioned）", lambda D: D.y == 1, neg_all),
    ("D1b 陽性 對 整體正常句", lambda D: D.y == 1, neg_bl),
    ("D1c 陽性 對 unmentioned", lambda D: D.y == 1, neg_un),
    ("D1d 陽性 對 unmentioned 無任何肺部病變", lambda D: D.y == 1, lambda D: neg_un(D) & (D.n_other_lung == 0)),
    ("D2 排除輕度／局部字眼陽性 對 全部陰性", lambda D: (D.y == 1) & (D.sev != "輕度／局部字眼"), neg_all),
    ("D2b 瀰漫／重度字眼陽性 對 全部陰性", lambda D: (D.y == 1) & (D.sev == "瀰漫／重度字眼"), neg_all),
    ("D3 無問號、標準句陽性 對 全部陰性", lambda D: (D.y == 1) & ~D.kw_hedge & (D.grp2 == "std"), neg_all),
    ("D4 單純馬賽克（無其他肺部病變）對 全部陰性", lambda D: (D.y == 1) & (D.n_other_lung == 0), neg_all),
    ("D4b 單純馬賽克 對 unmentioned 無任何肺部病變＋整體正常句", lambda D: (D.y == 1) & (D.n_other_lung == 0),
     lambda D: neg_bl(D) | (neg_un(D) & (D.n_other_lung == 0))),
    ("D5 陽性 對 陰性去掉毛玻璃／氣道病變／小氣道字眼例", lambda D: D.y == 1, lambda D: neg_all(D) & ~look(D)),
    ("D5b 陽性 對 只有這類相似病變的陰性", lambda D: D.y == 1, look),
    ("D6 陽性（無毛玻璃）對 全部陰性", lambda D: (D.y == 1) & ~D.gg, neg_all),
    ("D6b 陽性（合併毛玻璃）對 全部陰性", lambda D: (D.y == 1) & D.gg, neg_all),
    ("D7 合併定義：陽性＋uncertain（air trapping）對 全部陰性", lambda D: (D.y == 1) | (D.status == "uncertain"), neg_all),
    ("D8 Siemens Healthineers 掃描內（D0）", lambda D: (D.y == 1) & (D.manufacturer == "Siemens Healthineers"),
     lambda D: neg_all(D) & (D.manufacturer == "Siemens Healthineers")),
    ("D8b Philips 掃描內（D0）", lambda D: (D.y == 1) & (D.manufacturer == "Philips"), lambda D: neg_all(D) & (D.manufacturer == "Philips")),
]
rows = []
for nm, pf, nf in DEF:
    r = {"定義": nm}
    for D, W, tag in [(tr, Wtr, "OOF"), (dv, Wdv, "dev")]:
        P, N = pf(D), nf(D); m = (P | N).values
        y_ = P[m].astype(float).values
        r[f"{tag} n陽性/n陰性"] = f"{int(P.sum())}/{int(N.sum())}"
        if P.sum() < 10 or N.sum() < 10:
            continue
        for col, cn in [("s", "最佳"), ("s_ref", "參照")]:
            r[f"{tag} {cn}"] = auroc(y_, D[col].values[m])
        lo, hi = boot_ci(y_, D.s.values[m], W[:, m])
        r[f"{tag} 最佳 CI"] = f"[{fmt(lo)}, {fmt(hi)}]"
        r[f"{tag} 最佳 年齡配對"] = matched_auc(y_, D.s.values[m], D.age.values[m])
    rows.append(r)
pd.DataFrame(rows).to_csv(T + "q4_clean_definitions.csv", index=False)

# gap decomposition over positive sub-groups / strata (vs all negatives)
rows = []
N = neg_all(tr); npos = (tr.y == 1).sum()
def gap_row(nm, P):
    a = sub_auc(tr, P, N)
    return {"子群": nm, "n": int(P.sum()), "佔陽性%": 100 * P.sum() / npos, "子群 AUROC": a, "年齡配對": sub_auc(tr, P, N, matched=True),
            "佔缺口%": 100 * P.sum() * (1 - a) / (npos * (1 - a0)), "D0 若此子群 AUROC=1": a0 + P.sum() * (1 - a) / npos}
for g in ORDER:
    P = (tr.y == 1) & (tr.grp2 == g)
    if P.sum() >= 10:
        rows.append(gap_row("措辭：" + ZHG[g], P))
for col, vals in [("sev", ["輕度／局部字眼", "無程度字眼", "瀰漫／重度字眼"]), ("iso", ["無其他肺部病變", "1 種其他肺部病變", "≥2 種其他肺部病變"]),
                  ("gg_s", ["合併毛玻璃／混合型浸潤", "合併其他型浸潤", "無肺浸潤"]), ("age_s", AGE_LAB), ("covid_s", ["報告提到 COVID／病毒性肺炎", "未提到"])]:
    for v in vals:
        rows.append(gap_row(f"{col}：{v}", (tr.y == 1) & (tr[col] == v)))
pd.DataFrame(rows).to_csv(T + "q4_gap_decomposition.csv", index=False)

json.dump(OUT, open(FA + "/work/analyze_out.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(OUT, ensure_ascii=False, indent=1, default=float)[:6000])
for nm in ["q0_ranking", "q0_eighth_place_bootstrap", "q1_positive_groups", "q1_positive_strata", "q1_cooccurrence", "q1_proxy_models",
           "q2_negative_groups", "q2_false_positive_profile", "q3_age_by_group", "q3_age_strata", "q4_clean_definitions", "q4_gap_decomposition"]:
    print("\n##", nm); print(md_table(pd.read_csv(T + nm + ".csv")))
