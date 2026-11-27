"""Q1-Q4 + label part of Q5: composition, negatives, age shortcut, clean-definition AUROC (train OOF main, dev direction).
Reads work/master.pkl.  Writes tables/q*.csv and work/analyze_out.json"""
import sys, json, re
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/fibrosis_analysis/src")
from fa_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
M["grp2"] = M.grp.replace({"fibrocalc": "other"})
ZHG = {"ild": "間質性纖維化（UIP／NSIP／蜂巢／牽引性支擴）", "postinf": "感染／結核／放射後", "distort": "架構扭曲／容積減少",
       "pleuropar": "胸膜實質（recession／pleuroparenchymal）", "fibroatel": "纖維性肺塌陷（fibroatelectasis）",
       "band": "條帶／線狀（band／strand／linear）", "scar": "疤痕（scar）", "sequela": "「sequela」泛稱",
       "fibrosis": "fibrotic change 泛稱", "other": "其他"}
ORDER = ["ild", "postinf", "distort", "pleuropar", "fibroatel", "band", "scar", "sequela", "fibrosis", "other"]
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()
OUT = {}


def thr_f1(y, s):
    o = np.argsort(-s); ys = y[o]; tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    f1 = 2 * tp / (tp + fp + ys.sum()); return s[o][int(np.argmax(f1))]


lab = tr.y.notna()
TF1 = thr_f1(tr.y[lab].values, tr.s[lab].values)
OUT["t_f1"] = float(TF1)
neg_all = lambda D: (D.y == 0)
neg_bl = lambda D: D.neg_type == "absent_整體正常句"
neg_un = lambda D: D.neg_type == "unmentioned"


def sub_auc(D, posmask, negmask, col="s", matched=False):
    m = posmask | negmask
    y = posmask[m].astype(float).values; s = D.loc[m, col].values
    if posmask.sum() < 10 or negmask.sum() < 10:
        return np.nan
    return matched_auc(y, s, D.loc[m, "age"].values) if matched else auroc(y, s)


def age_desc(a):
    a = a.dropna()
    return f"{a.median():.0f} [{a.quantile(.25):.0f}–{a.quantile(.75):.0f}]" if len(a) else "–"


# ---------------- Q1 positive composition
rows = []
for g in ORDER + ["__all"]:
    for D, nm in [(tr, "train")]:
        P = (D.y == 1) & ((D.grp2 == g) if g != "__all" else True)
        if P.sum() == 0:
            continue
        x = D[P]
        Pd = (dv.y == 1) & ((dv.grp2 == g) if g != "__all" else True)
        lobes = pd.Series([l for s in x.lobes for l in s.split(",") if l]).value_counts()
        rows.append({"子群": ZHG.get(g, "全部陽性"), "key": g, "n": int(P.sum()), "佔陽性%": 100 * P.sum() / (D.y == 1).sum(),
                     "年齡中位數[IQR]": age_desc(x.age), "<40歲%": 100 * (x.age < 40).mean(), "≥60歲%": 100 * (x.age >= 60).mean(),
                     "雙側%": 100 * (x.side == "bilateral").mean(), "單側%": 100 * x.side.isin(["left", "right"]).mean(),
                     "上葉/肺尖字眼%": 100 * x.loc_upper.mean(), "下葉/基底字眼%": 100 * x.loc_lower.mean(),
                     "胸膜下字眼%": 100 * x.loc_subpl.mean(), "輕度字眼%": 100 * (x.sev == "輕度字眼").mean(),
                     "常見肺葉": ", ".join(f"{k} {v}" for k, v in lobes.head(3).items()),
                     "敏感度@t_f1": (x.s >= TF1).mean(),
                     "AUROC 對全部陰性": sub_auc(D, P, neg_all(D)), "AUROC 對整體正常句": sub_auc(D, P, neg_bl(D)),
                     "AUROC 對 unmentioned": sub_auc(D, P, neg_un(D)),
                     "年齡配對 對全部陰性": sub_auc(D, P, neg_all(D), matched=True),
                     "年齡配對 對整體正常句": sub_auc(D, P, neg_bl(D), matched=True),
                     "dev n": int(Pd.sum()), "dev AUROC 對全部陰性": sub_auc(dv, Pd, neg_all(dv)) if Pd.sum() >= 15 else np.nan})
Q1 = pd.DataFrame(rows); Q1.to_csv(T + "q1_positive_groups.csv", index=False)


def strat_rows(col, vals, names):
    rr = []
    for v, nm in zip(vals, names):
        P = (tr.y == 1) & (tr[col] == v); x = tr[P]
        Pd = (dv.y == 1) & (dv[col] == v)
        rr.append({"分層": f"{col}={nm}", "n": int(P.sum()), "年齡中位數": x.age.median(), "<40歲%": 100 * (x.age < 40).mean(),
                   "敏感度@t_f1": (x.s >= TF1).mean(), "AUROC 對全部陰性": sub_auc(tr, P, neg_all(tr)),
                   "AUROC 對整體正常句": sub_auc(tr, P, neg_bl(tr)), "年齡配對 對全部陰性": sub_auc(tr, P, neg_all(tr), matched=True),
                   "dev n": int(Pd.sum()), "dev AUROC 對全部陰性": sub_auc(dv, Pd, neg_all(dv)) if Pd.sum() >= 15 else np.nan})
    return rr


tr["nl"] = tr.nlobes.clip(0, 3); dv["nl"] = dv.nlobes.clip(0, 3)
rr = strat_rows("sev", ["輕度字眼", "無程度字眼", "重度字眼", "兩者皆有"], ["輕度字眼", "無程度字眼", "重度字眼", "輕重皆有"])
rr += strat_rows("side", ["bilateral", "right", "left", "not_stated"], ["雙側", "右", "左", "未寫"])
rr += strat_rows("dtype", ["scar_or_band", "interstitial_fibrosis", "not_stated"], ["scar_or_band", "interstitial_fibrosis", "not_stated"])
rr += strat_rows("nl", [0, 1, 2, 3], ["0 葉（未寫）", "1 葉", "2 葉", "≥3 葉"])
tr["upper_only"] = np.where(tr.loc_upper & ~tr.loc_lower & ~tr.loc_middle, "只寫上葉／肺尖",
                            np.where(tr.loc_lower & ~tr.loc_upper, "只寫下葉／基底", "其他／未寫"))
dv["upper_only"] = np.where(dv.loc_upper & ~dv.loc_lower & ~dv.loc_middle, "只寫上葉／肺尖",
                            np.where(dv.loc_lower & ~dv.loc_upper, "只寫下葉／基底", "其他／未寫"))
rr += strat_rows("upper_only", ["只寫上葉／肺尖", "只寫下葉／基底", "其他／未寫"], ["只寫上葉／肺尖", "只寫下葉／基底", "其他／未寫"])
Q1b = pd.DataFrame(rr); Q1b.to_csv(T + "q1_positive_strata.csv", index=False)

# lobe frequencies
P = tr[tr.y == 1]
lob = pd.Series([l for s in P.lobes for l in s.split(",") if l]).value_counts()
OUT["lobe_counts"] = lob.to_dict(); OUT["n_pos_with_lobes"] = int((P.nlobes > 0).sum())
OUT["loc_kw"] = {"upper": float(P.loc_upper.mean()), "lower": float(P.loc_lower.mean()), "middle": float(P.loc_middle.mean()),
                 "subpleural": float(P.loc_subpl.mean())}
pd.DataFrame({"肺葉": lob.index, "陽性例數": lob.values, "佔有寫肺葉陽性%": 100 * lob.values / max((P.nlobes > 0).sum(), 1)}).to_csv(
    T + "q5_lobe_counts.csv", index=False)

# ---------------- Q2 negatives
rows = []
for nm, m in [("全部陽性", tr.y == 1), ("absent 明確否認", tr.neg_type == "absent_明確否認"),
              ("absent 整體正常句", tr.neg_type == "absent_整體正常句"), ("unmentioned", tr.neg_type == "unmentioned"),
              ("unmentioned <60", (tr.neg_type == "unmentioned") & (tr.age < 60)), ("unmentioned ≥60", (tr.neg_type == "unmentioned") & (tr.age >= 60)),
              ("uncertain（遮罩）", tr.status == "uncertain")]:
    x = tr[m]
    r = {"組": nm, "n": int(m.sum()), "年齡平均": x.age.mean(), "年齡中位數[IQR]": age_desc(x.age), "<40歲%": 100 * (x.age < 40).mean(),
         "≥60歲%": 100 * (x.age >= 60).mean(), "≥75歲%": 100 * (x.age >= 75).mean(), "男性%": 100 * (x.sex == "M").mean(),
         "平均分數": x.s.mean(), "≥t_f1%": 100 * (x.s >= TF1).mean()}
    for f in LUNG10 + ["arterial_wall_calcification", "coronary_artery_wall_calcification"]:
        r[ZH[f] + "%"] = 100 * (x["y_" + f] == 1).mean()
    r["其他肺部病變數（10 類）"] = sum((x["y_" + f] == 1).astype(int) for f in LUNG10).mean()
    r["任一肺部病變%"] = 100 * (sum((x["y_" + f] == 1).astype(int) for f in LUNG10) > 0).mean()
    r["報告有未否定纖維化字句%"] = 100 * (x.rep_kw != "").mean()
    rows.append(r)
Q2 = pd.DataFrame(rows); Q2.to_csv(T + "q2_negative_groups.csv", index=False)

# blanket sentence types
bl = tr[tr.neg_type == "absent_整體正常句"].quotes.str.lower()
bt = np.select([bl.str.contains(r"aeration|ventilat|parenchyma is normal|lungs? (are|is) normal|natural"),
                bl.str.contains(r"mass|nodul|infiltrat|pneumon|consolid")], ["通氣／肺實質正常句", "只否認腫塊／結節／浸潤"], "其他")
OUT["blanket_types"] = pd.Series(bt).value_counts().to_dict()

# unmentioned age distribution by bin, vs positives
ab = pd.cut(tr.age, AGE_BINS, right=False, labels=AGE_LAB)
OUT["age_bin_by_group"] = pd.crosstab(tr.neg_type.where(tr.y != 1, "陽性"), ab, normalize="index").round(3).to_dict()

# unreported keyword sentences in negatives
U = tr[(tr.y == 0) & (tr.rep_kw != "")]
s = U.rep_kw.str.lower()
cat = np.select([s.str.contains(r"calcif|granulom") & ~s.str.contains(r"fibro|scar|band|recession"),
                 s.str.contains(r"pleura") & ~s.str.contains(r"parenchym|fibro|scar|band|recession"),
                 s.str.contains(r"liver|hepat|kidney|renal|breast|thyroid|bone|vertebra|muscle|soft tissue|chest wall|spleen|pancrea|mediast|lymph"),
                 s.str.contains(r"reticul") & ~s.str.contains(r"fibro|scar|recession"),
                 s.str.contains(r"fibro|scar|recession|honeycomb|parenchymal band|distortion|traction")],
                ["鈣化性 sequela（定義排除）", "只有胸膜", "其他器官／胸壁", "網狀（定義 uncertain）", "可能漏標（含 fibro／scar／recession 等）"], "其他 sequela／band 字句")
U = U.assign(kwcat=cat)
OUT["unreported_kw"] = {"n_neg_with_kw": int(len(U)), "by_status": U.status.value_counts().to_dict(), "by_cat": U.kwcat.value_counts().to_dict()}
U[["status", "age", "s", "kwcat", "rep_kw"]].sort_values("kwcat").to_csv(FA + "/work/neg_kw_sentences.csv")
U[U.kwcat == "可能漏標（含 fibro／scar／recession 等）"].sample(min(40, (U.kwcat == "可能漏標（含 fibro／scar／recession 等）").sum()),
                                                       random_state=20261117)[["status", "age", "rep_kw", "quotes"]].to_csv(FA + "/work/audit_missed_kw.csv")

# uncertain
Uc = tr[tr.status == "uncertain"]
Q2u = Uc.groupby("unc_type").agg(n=("age", "size"), 年齡中位數=("age", "median"), 平均分數=("s", "mean"),
                                 **{"≥t_f1%": ("s", lambda v: 100 * (v >= TF1).mean())}).reset_index()
Q2u.to_csv(T + "q2_uncertain_types.csv", index=False)

# ---------------- Q3 age shortcut
y = tr.y; L = y.notna()
d = tr[L].copy()
rows = []
for nm, col in [("現行最佳（opt6 v6）", "s"), ("參照 stack_radar5_owl3", "s_ref")]:
    rows.append({"分數": nm, "層": "全部", "n": len(d), "陽性": int(d.y.sum()), "陽性率": d.y.mean(), "AUROC": auroc(d.y, d[col]),
                 "年齡配對（±2 歲）": matched_auc(d.y.values, d[col].values, d.age.values),
                 "5 歲層內加權": strat_auc(d.y.values, d[col].values, d.age.values)})
    for lo, hi, ln in zip(AGE_BINS[:-1], AGE_BINS[1:], AGE_LAB):
        x = d[(d.age >= lo) & (d.age < hi)]
        xd = dv[(dv.age >= lo) & (dv.age < hi) & dv.y.notna()]
        rows.append({"分數": nm, "層": ln, "n": len(x), "陽性": int(x.y.sum()), "陽性率": x.y.mean(), "AUROC": auroc(x.y, x[col]),
                     "年齡配對（±2 歲）": matched_auc(x.y.values, x[col].values, x.age.values),
                     "dev AUROC": auroc(xd.y, xd[col]),
                     "AUROC 對整體正常句": sub_auc(x, x.y == 1, x.neg_type == "absent_整體正常句", col),
                     "AUROC 對 unmentioned": sub_auc(x, x.y == 1, x.neg_type == "unmentioned", col)})
Q3 = pd.DataFrame(rows); Q3.to_csv(T + "q3_age_strata.csv", index=False)

# age-only / age+sex OOF (train folds), and score+age
d["sexM"] = (d.sex == "M").astype(float); d["sexNA"] = d.sex.isna().astype(float)
d["agef"] = d.age.fillna(d.age.median())
spl = SplineTransformer(n_knots=6, degree=3)


def oof_lr(Xf, C=1.0):
    p = np.zeros(len(d))
    for k in sorted(d.fold.unique()):
        te = (d.fold == k).values
        X = Xf(d); m = LogisticRegression(C=C, max_iter=2000).fit(X[~te], d.y.values[~te]); p[te] = m.predict_proba(X[te])[:, 1]
    return p


SA = spl.fit_transform(d[["agef"]])
p_age = oof_lr(lambda D: SA)
p_agesex = oof_lr(lambda D: np.c_[SA, D[["sexM", "sexNA"]].values])
p_sa_s = oof_lr(lambda D: np.c_[SA, D[["sexM", "sexNA"]].values, logit(D.s.values)])
negm = d.y == 0
res_s = logit(d.s.values) - np.poly1d(np.polyfit(d.agef[negm], logit(d.s[negm]), 3))(d.agef)
OUT["age"] = {
    "auc_age_only": auroc(d.y, p_age), "auc_age_sex": auroc(d.y, p_agesex), "auc_raw_age": auroc(d.y, d.age),
    "auc_score": auroc(d.y, d.s), "auc_score_age_sex": auroc(d.y, p_sa_s),
    "matched_score": matched_auc(d.y.values, d.s.values, d.age.values), "strat5_score": strat_auc(d.y.values, d.s.values, d.age.values),
    "matched_ref": matched_auc(d.y.values, d.s_ref.values, d.age.values),
    "auc_score_resid_age": auroc(d.y, res_s), "matched_resid": matched_auc(d.y.values, res_s, d.age.values),
    "spearman_score_age_neg": spearmanr(d.s[negm], d.age[negm], nan_policy="omit")[0],
    "spearman_score_age_pos": spearmanr(d.s[~negm], d.age[~negm], nan_policy="omit")[0],
    "spearman_score_age_unm": spearmanr(d.s[d.neg_type == "unmentioned"], d.age[d.neg_type == "unmentioned"], nan_policy="omit")[0],
    "spearman_score_age_blanket": spearmanr(d.s[d.neg_type == "absent_整體正常句"], d.age[d.neg_type == "absent_整體正常句"], nan_policy="omit")[0],
}
# pair decomposition: within-age (|Δ|<=2) vs cross-age pairs
yv, sv, av = d.y.values, d.s.values, d.age.values
pos, neg = np.where(yv == 1)[0], np.where(yv == 0)[0]
num = {"near": 0., "older_pos": 0., "younger_pos": 0.}; den = {k: 0. for k in num}
for i in range(0, len(pos), 256):
    c = pos[i:i + 256]
    da = av[c][:, None] - av[neg][None]
    dd = sv[c][:, None] - sv[neg][None]
    win = (dd > 0) + 0.5 * (dd == 0)
    for k, m in [("near", np.abs(da) <= 2), ("older_pos", da > 2), ("younger_pos", da < -2)]:
        num[k] += (win * m).sum(); den[k] += m.sum()
tot = sum(den.values())
OUT["pairs"] = {k: {"frac": den[k] / tot, "auc": num[k] / den[k]} for k in num}
# AUROC if cross-age pairs were ranked at the within-age level
OUT["pairs"]["auc_if_cross_at_near"] = OUT["pairs"]["near"]["auc"]
# age shares
a0, am = OUT["age"]["auc_score"], OUT["age"]["matched_score"]
OUT["age"]["share_of_auc_above_half_from_age"] = (a0 - am) / (a0 - .5)

# Age distribution per group table (Q3a)
rows = []
for nm, m in [(ZHG.get(g, g), (tr.y == 1) & (tr.grp2 == g)) for g in ORDER] + [
        ("absent 明確否認", tr.neg_type == "absent_明確否認"), ("absent 整體正常句", tr.neg_type == "absent_整體正常句"),
        ("unmentioned", tr.neg_type == "unmentioned"), ("uncertain", tr.status == "uncertain")]:
    x = tr[m].age
    rows.append({"組": nm, "n": int(m.sum()), "平均": x.mean(), "中位數": x.median(), "IQR": f"{x.quantile(.25):.0f}–{x.quantile(.75):.0f}",
                 **{ln + "%": 100 * ((x >= lo) & (x < hi)).mean() for lo, hi, ln in zip(AGE_BINS[:-1], AGE_BINS[1:], AGE_LAB)}})
pd.DataFrame(rows).to_csv(T + "q3_age_by_group.csv", index=False)

# ---------------- Q4 clean definitions with bootstrap CI
Wtr = boot_counts(tr.patient_id.values, 1000, 0); Wdv = boot_counts(dv.patient_id.values, 1000, 1)
mild = lambda D: D.sev == "輕度字眼"
marked = lambda D: (D.grp2.isin(["ild", "distort"]) | (D.sev == "重度字眼") | (D.nlobes >= 3)) & (D.y == 1)
DEF = [
    ("D0 目前標籤（陽性 對 absent＋unmentioned）", lambda D: D.y == 1, neg_all),
    ("D1 陽性 對 absent（全部）", lambda D: D.y == 1, lambda D: D.status == "absent"),
    ("D1b 陽性 對 整體正常句", lambda D: D.y == 1, neg_bl),
    ("D1c 陽性 對 unmentioned", lambda D: D.y == 1, neg_un),
    ("D2 間質性纖維化群 對 全部陰性", lambda D: (D.y == 1) & (D.grp2 == "ild"), neg_all),
    ("D2b 間質性纖維化群 對 整體正常句", lambda D: (D.y == 1) & (D.grp2 == "ild"), neg_bl),
    ("D3 疤痕或條帶（detail scar_or_band）對 全部陰性", lambda D: (D.y == 1) & (D.dtype == "scar_or_band"), neg_all),
    ("D3b 疤痕或條帶 對 整體正常句", lambda D: (D.y == 1) & (D.dtype == "scar_or_band"), neg_bl),
    ("D4 排除輕度字眼陽性 對 全部陰性", lambda D: (D.y == 1) & ~mild(D), neg_all),
    ("D4b 排除輕度字眼陽性 對 整體正常句", lambda D: (D.y == 1) & ~mild(D), neg_bl),
    ("D5 明顯纖維化（ILD／扭曲／重度字眼／≥3 葉）對 全部陰性", marked, neg_all),
    ("D5b 明顯纖維化 對 整體正常句", marked, neg_bl),
    ("D6 雙側陽性 對 全部陰性", lambda D: (D.y == 1) & (D.side == "bilateral"), neg_all),
    ("D7 單側陽性 對 全部陰性", lambda D: (D.y == 1) & D.side.isin(["left", "right"]), neg_all),
    ("D7b 單側陽性 對 整體正常句", lambda D: (D.y == 1) & D.side.isin(["left", "right"]), neg_bl),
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
            a = auroc(y_, D[col].values[m]); r[f"{tag} {cn}"] = a
        lo, hi = boot_ci(y_, D.s.values[m], W[:, m])
        r[f"{tag} 最佳 CI"] = f"[{fmt(lo)}, {fmt(hi)}]"
        r[f"{tag} 最佳 年齡配對"] = matched_auc(y_, D.s.values[m], D.age.values[m])
    rows.append(r)
Q4 = pd.DataFrame(rows); Q4.to_csv(T + "q4_clean_definitions.csv", index=False)

# gap decomposition over positive groups (vs all negatives, train)
rows = []
N = neg_all(tr); a0 = sub_auc(tr, tr.y == 1, N); npos = (tr.y == 1).sum()
for g in ORDER:
    P = (tr.y == 1) & (tr.grp2 == g)
    if P.sum() == 0:
        continue
    a = sub_auc(tr, P, N) if P.sum() >= 10 else auroc(np.r_[np.ones(P.sum()), np.zeros(N.sum())], np.r_[tr.s[P], tr.s[N]])
    rows.append({"子群": ZHG[g], "n": int(P.sum()), "佔陽性%": 100 * P.sum() / npos, "子群 AUROC": a,
                 "佔缺口%": 100 * P.sum() * (1 - a) / (npos * (1 - a0))})
for nm, P in [("輕度字眼", (tr.y == 1) & (tr.sev == "輕度字眼")), ("非輕度", (tr.y == 1) & (tr.sev != "輕度字眼")),
              ("單側", (tr.y == 1) & tr.side.isin(["left", "right"])), ("雙側", (tr.y == 1) & (tr.side == "bilateral")),
              ("側別未寫", (tr.y == 1) & (tr.side == "not_stated")),
              ("<40 歲陽性", (tr.y == 1) & (tr.age < 40)), ("≥40 歲陽性", (tr.y == 1) & (tr.age >= 40))]:
    a = sub_auc(tr, P, N)
    rows.append({"子群": nm, "n": int(P.sum()), "佔陽性%": 100 * P.sum() / npos, "子群 AUROC": a,
                 "佔缺口%": 100 * P.sum() * (1 - a) / (npos * (1 - a0))})
pd.DataFrame(rows).to_csv(T + "q4_gap_decomposition.csv", index=False)
# negatives-side decomposition (AUROC is also a weighted mean over negatives)
rows = []
for nm, Nm in [("absent 整體正常句", neg_bl(tr)), ("absent 明確否認", tr.neg_type == "absent_明確否認"), ("unmentioned <60", neg_un(tr) & (tr.age < 60)),
               ("unmentioned ≥60", neg_un(tr) & (tr.age >= 60)), ("unmentioned 全部", neg_un(tr))]:
    a = sub_auc(tr, tr.y == 1, Nm)
    rows.append({"陰性組": nm, "n": int(Nm.sum()), "佔陰性%": 100 * Nm.sum() / N.sum(), "AUROC（全部陽性對此組）": a,
                 "年齡配對": sub_auc(tr, tr.y == 1, Nm, matched=True), "佔缺口%": 100 * Nm.sum() * (1 - a) / (N.sum() * (1 - a0))})
pd.DataFrame(rows).to_csv(T + "q4_gap_by_negative_group.csv", index=False)

json.dump(OUT, open(FA + "/work/analyze_out.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(OUT, ensure_ascii=False, indent=1, default=float)[:6000])
for nm in ["q1_positive_groups", "q1_positive_strata", "q2_negative_groups", "q2_uncertain_types", "q3_age_by_group", "q3_age_strata",
           "q4_clean_definitions", "q4_gap_decomposition", "q4_gap_by_negative_group"]:
    print("\n##", nm); print(md_table(pd.read_csv(T + nm + ".csv")))
