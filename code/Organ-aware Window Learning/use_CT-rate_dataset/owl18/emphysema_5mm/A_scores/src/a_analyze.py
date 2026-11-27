"""PART A 5 mm: = emphysema_analysis/src/em_analyze.py with master5.pkl (pure 5 mm opt6 final scores; reference = 5 mm
stack_radar5_owl3).  Logic unchanged.  Original doc: Q1-Q4 for 肺氣腫: composition, negatives, age / sex / smoking-proxy shortcut, clean-definition AUROC (train OOF main, dev direction).
Adapted from fibrosis_analysis/fa_analyze.py.  Reads work/master.pkl.  Writes tables/q*.csv and work/analyze_out.json"""
import sys, json, re
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/emphysema_5mm/A_scores/src")
from a_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master5.pkl")
ZHG = {"panlob": "全小葉型（panlobular）", "bullous": "肺大泡型（bullous／bulla）", "mixed": "混合型（小葉中心＋隔旁）",
       "centri": "小葉中心型（centrilobular）", "parasep": "隔旁型（paraseptal）", "aeration": "「emphysematous aeration increase」句",
       "generic": "「emphysema／emphysematous changes」泛稱", "other": "其他（拼字錯誤／bull 等）"}
ORDER = ["panlob", "bullous", "mixed", "centri", "parasep", "aeration", "generic", "other"]
M["grey"] = (M.y == 0) & ((M.rep_cyst != "") | (M.rep_hyperinf != "") | (M.rep_airtrap != "") | (M.rep_bulla != ""))
M["typed"] = M.grp.isin(["panlob", "bullous", "mixed", "centri", "parasep"])
M["sexM"] = (M.sex == "M").astype(float); M.loc[M.sex.isna(), "sexM"] = np.nan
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


def matched_age_sex(y, s, age, sex, tol=2.0):
    """each positive vs negatives within ±tol years AND same sex (cases with missing sex dropped)."""
    ok = ~np.isnan(sex)
    num = den = 0.0
    for v in [0.0, 1.0]:
        m = ok & (sex == v)
        a = matched_auc(y[m], s[m], age[m], tol)
        npos = (y[m] == 1).sum(); nn = (y[m] == 0).sum()
        if np.isfinite(a):
            # weight by number of matched pairs approx = positives
            num += a * npos; den += npos
    return num / den if den else np.nan


def age_desc(a):
    a = a.dropna()
    return f"{a.median():.0f} [{a.quantile(.25):.0f}–{a.quantile(.75):.0f}]" if len(a) else "–"


# ---------------- Q1 positive composition
rows = []
for g in ORDER + ["__all"]:
    D = tr
    P = (D.y == 1) & ((D.grp == g) if g != "__all" else True)
    if P.sum() == 0:
        continue
    x = D[P]
    Pd = (dv.y == 1) & ((dv.grp == g) if g != "__all" else True)
    rows.append({"子群": ZHG.get(g, "全部陽性"), "key": g, "n": int(P.sum()), "佔陽性%": 100 * P.sum() / (D.y == 1).sum(),
                 "年齡中位數[IQR]": age_desc(x.age), "<50歲%": 100 * (x.age < 50).mean(), "≥60歲%": 100 * (x.age >= 60).mean(),
                 "男性%（有性別者）": 100 * x.sexM.mean(),
                 "雙側%": 100 * (x.side == "bilateral").mean(), "上葉/肺尖字眼%": 100 * x.loc_upper.mean(),
                 "下葉/基底字眼%": 100 * x.loc_lower.mean(), "輕度字眼%": 100 * (x.sev == "輕度字眼").mean(),
                 "中重度字眼%": 100 * (x.sev == "中重度字眼").mean(),
                 "敏感度@t_f1": (x.s >= TF1).mean(), "分數中位數": x.s.median(),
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
        rr.append({"分層": f"{col}={nm}", "n": int(P.sum()), "年齡中位數": x.age.median(), "<50歲%": 100 * (x.age < 50).mean(),
                   "敏感度@t_f1": (x.s >= TF1).mean(), "AUROC 對全部陰性": sub_auc(tr, P, neg_all(tr)),
                   "AUROC 對整體正常句": sub_auc(tr, P, neg_bl(tr)), "年齡配對 對全部陰性": sub_auc(tr, P, neg_all(tr), matched=True),
                   "dev n": int(Pd.sum()), "dev AUROC 對全部陰性": sub_auc(dv, Pd, neg_all(dv)) if Pd.sum() >= 15 else np.nan})
    return rr


rr = strat_rows("sev", ["輕度字眼", "無程度字眼", "中重度字眼", "兩者皆有"], ["輕度字眼", "無程度字眼", "中重度字眼", "輕重皆有"])
rr += strat_rows("side", ["bilateral", "right", "left", "not_stated"], ["雙側", "右", "左", "未寫"])
rr += strat_rows("dtype", ["centrilobular", "paraseptal", "mixed", "panlobular", "bullous", "not_stated"],
                 ["centrilobular", "paraseptal", "mixed", "panlobular", "bullous", "not_stated"])
rr += strat_rows("zone", ["只寫上葉／肺尖", "只寫下葉／基底", "上下葉都寫", "未寫區域"], ["只寫上葉／肺尖", "只寫下葉／基底", "上下葉都寫", "未寫區域"])
rr += strat_rows("loc_subpl", [True], ["寫了胸膜下／周邊／paraseptal"])
Q1b = pd.DataFrame(rr); Q1b.to_csv(T + "q1_positive_strata.csv", index=False)

# lobe frequencies (from quotes)
P = tr[tr.y == 1]
lob = pd.Series([l for s in P.lobes for l in s.split(",") if l]).value_counts()
OUT["lobe_counts"] = lob.to_dict(); OUT["n_pos_with_lobes"] = int((P.nlobes > 0).sum())
OUT["loc_kw"] = {"upper": float(P.loc_upper.mean()), "lower": float(P.loc_lower.mean()), "middle": float(P.loc_middle.mean()),
                 "subpleural": float(P.loc_subpl.mean()), "both_lungs_words": float(P.loc_both.mean())}
pd.DataFrame({"肺葉": lob.index, "陽性例數": lob.values, "佔有寫肺葉陽性%": 100 * lob.values / max((P.nlobes > 0).sum(), 1)}).to_csv(
    T + "q5_lobe_counts.csv", index=False)

# ---------------- Q2 negatives
SMK = ["coronary_artery_wall_calcification", "arterial_wall_calcification", "peribronchial_thickening", "lung_nodule"]
rows = []
for nm, m in [("全部陽性", tr.y == 1), ("absent 明確否認", tr.neg_type == "absent_明確否認"),
              ("absent 整體正常句", tr.neg_type == "absent_整體正常句"), ("unmentioned", tr.neg_type == "unmentioned"),
              ("unmentioned <60", (tr.neg_type == "unmentioned") & (tr.age < 60)), ("unmentioned ≥60", (tr.neg_type == "unmentioned") & (tr.age >= 60)),
              ("灰區陰性（air cyst／通氣增加／air trapping／bulla 字句）", tr.grey),
              ("uncertain（遮罩）", tr.status == "uncertain")]:
    x = tr[m]
    r = {"組": nm, "n": int(m.sum()), "年齡中位數[IQR]": age_desc(x.age), "<50歲%": 100 * (x.age < 50).mean(),
         "≥60歲%": 100 * (x.age >= 60).mean(), "男性%": 100 * x.sexM.mean(),
         "平均分數": x.s.mean(), "≥t_f1%": 100 * (x.s >= TF1).mean(), "銳利 kernel%": 100 * x.kern_sharp.mean()}
    for f in LUNG10 + ["arterial_wall_calcification", "coronary_artery_wall_calcification"]:
        if f == F:
            continue
        r[ZH[f] + "%"] = 100 * (x["y_" + f] == 1).mean()
    r["其他肺部病變數（9 類）"] = sum((x["y_" + f] == 1).astype(int) for f in LUNG10 if f != F).mean()
    r["任一其他肺部病變%"] = 100 * (sum((x["y_" + f] == 1).astype(int) for f in LUNG10 if f != F) > 0).mean()
    rows.append(r)
Q2 = pd.DataFrame(rows); Q2.to_csv(T + "q2_negative_groups.csv", index=False)

# blanket sentence types
bl = tr[tr.neg_type == "absent_整體正常句"].quotes.str.lower()
bt = np.select([bl.str.contains(r"aeration|ventilat|parenchyma is normal|lungs? (are|is) normal|natural"),
                bl.str.contains(r"mass|nodul|infiltrat|pneumon|consolid")], ["通氣／肺實質正常句", "只否認腫塊／結節／浸潤（依提示詞不該涵蓋肺氣腫）"], "其他")
OUT["blanket_types"] = pd.Series(bt).value_counts().to_dict()
OUT["age_bin_by_group"] = pd.crosstab(tr.neg_type.where(tr.y != 1, "陽性"), pd.cut(tr.age, [0, 40, 50, 60, 75, 200], right=False).astype(str),
                                      normalize="index").round(3).to_dict()

# grey-zone / unreported keyword sentences among negatives (and positives for comparison)
rows = []
for k, nm in [("emph", "非否定的 emphysema 字句（可能漏標）"), ("subcut", "皮下／縱膈氣腫（定義排除）"), ("bulla", "bulla／bleb"),
              ("cyst", "肺內 air cyst"), ("hyperinf", "通氣增加／hyperaeration"), ("airtrap", "air trapping"), ("mosaic", "mosaic 字句")]:
    c = "rep_" + k
    for D, tag in [(tr, "train")]:
        mN = (D.y == 0) & (D[c] != ""); mP = (D.y == 1) & (D[c] != "")
        rows.append({"字句類型": nm, "陰性 n": int(mN.sum()), "陰性中 unmentioned": int((mN & (D.status == "unmentioned")).sum()),
                     "陰性年齡中位數": D.age[mN].median(), "陰性平均分數": D.s[mN].mean(), "陰性 ≥t_f1%": 100 * (D.s[mN] >= TF1).mean(),
                     "陽性 n（同時有此字句）": int(mP.sum()), "uncertain n": int(((D.status == "uncertain") & (D[c] != "")).sum()),
                     "全部陽性 對 此組陰性 AUROC": sub_auc(D, D.y == 1, mN) if mN.sum() >= 10 else np.nan})
Q2k = pd.DataFrame(rows); Q2k.to_csv(T + "q2_negative_keyword_groups.csv", index=False)
tr[(tr.y == 0) & ((tr.rep_emph != "") | (tr.rep_bulla != "") | (tr.rep_hyperinf != ""))][
    ["status", "age", "s", "rep_emph", "rep_bulla", "rep_hyperinf"]].to_csv(FA + "/work/neg_kw_sentences.csv")

# uncertain quote types
def unc_type(t):
    t = t.lower()
    if re.search(r"bleb|bull|blep", t): return "bleb／bulla（未稱 emphysema）"
    if re.search(r"air (en)?trap", t): return "air trapping"
    if re.search(r"cyst", t): return "air cyst"
    if re.search(r"aerat|hyperinf|lucen", t): return "通氣增加"
    if re.search(r"emphys", t): return "含 emphysema 字眼但被判不確定"
    return "其他"
Uc = tr[tr.status == "uncertain"].assign(ut=lambda d: d.quotes.map(unc_type))
Uc.groupby("ut").agg(n=("age", "size"), 年齡中位數=("age", "median"), 平均分數=("s", "mean"),
                     **{"≥t_f1%": ("s", lambda v: 100 * (v >= TF1).mean())}).reset_index().to_csv(T + "q2_uncertain_types.csv", index=False)

# ---------------- Q3 age / sex / smoking-proxy shortcut
d = tr[lab].copy()
rows = []
for nm, col in [("opt6 final 5 mm", "s"), ("stack_radar5_owl3 5 mm", "s_ref")]:
    rows.append({"分數": nm, "層": "全部", "n": len(d), "陽性": int(d.y.sum()), "陽性率": d.y.mean(), "AUROC": auroc(d.y, d[col]),
                 "年齡配對（±2 歲）": matched_auc(d.y.values, d[col].values, d.age.values),
                 "5 歲層內加權": strat_auc(d.y.values, d[col].values, d.age.values)})
    for lo, hi, ln in zip([0, 40, 50, 60, 75], [40, 50, 60, 75, 200], ["<40", "40–49", "50–59", "60–74", "≥75"]):
        x = d[(d.age >= lo) & (d.age < hi)]
        xd = dv[(dv.age >= lo) & (dv.age < hi) & dv.y.notna()]
        rows.append({"分數": nm, "層": ln, "n": len(x), "陽性": int(x.y.sum()), "陽性率": x.y.mean(), "AUROC": auroc(x.y, x[col]),
                     "年齡配對（±2 歲）": matched_auc(x.y.values, x[col].values, x.age.values),
                     "dev AUROC": auroc(xd.y, xd[col]),
                     "AUROC 對整體正常句": sub_auc(x, x.y == 1, x.neg_type == "absent_整體正常句", col),
                     "AUROC 對 unmentioned": sub_auc(x, x.y == 1, x.neg_type == "unmentioned", col)})
    for sx, sn in [(1.0, "男"), (0.0, "女")]:
        x = d[d.sexM == sx]
        rows.append({"分數": nm, "層": f"性別={sn}", "n": len(x), "陽性": int(x.y.sum()), "陽性率": x.y.mean(), "AUROC": auroc(x.y, x[col]),
                     "年齡配對（±2 歲）": matched_auc(x.y.values, x[col].values, x.age.values),
                     "dev AUROC": auroc(dv[(dv.sexM == sx)].y.dropna(), dv[(dv.sexM == sx) & dv.y.notna()][col])})
    for cv, cn in [(1, "有冠狀動脈鈣化"), (0, "無冠狀動脈鈣化")]:
        x = d[d.y_coronary_artery_wall_calcification == cv]
        rows.append({"分數": nm, "層": cn, "n": len(x), "陽性": int(x.y.sum()), "陽性率": x.y.mean(), "AUROC": auroc(x.y, x[col]),
                     "年齡配對（±2 歲）": matched_auc(x.y.values, x[col].values, x.age.values)})
    for kv, kn in [(True, "銳利 kernel"), (False, "標準／軟 kernel")]:
        x = d[d.kern_sharp == kv]; xd = dv[(dv.kern_sharp == kv) & dv.y.notna()]
        rows.append({"分數": nm, "層": kn, "n": len(x), "陽性": int(x.y.sum()), "陽性率": x.y.mean(), "AUROC": auroc(x.y, x[col]),
                     "年齡配對（±2 歲）": matched_auc(x.y.values, x[col].values, x.age.values), "dev AUROC": auroc(xd.y, xd[col])})
Q3 = pd.DataFrame(rows); Q3.to_csv(T + "q3_age_strata.csv", index=False)

d["sexM0"] = d.sexM.fillna(.5); d["sexNA"] = d.sexM.isna().astype(float)
d["agef"] = d.age.fillna(d.age.median())
spl = SplineTransformer(n_knots=6, degree=3)
SA = spl.fit_transform(d[["agef"]])


def oof_lr(X, C=1.0):
    p = np.zeros(len(d))
    for k in sorted(d.fold.unique()):
        te = (d.fold == k).values
        m = LogisticRegression(C=C, max_iter=3000).fit(X[~te], d.y.values[~te]); p[te] = m.predict_proba(X[te])[:, 1]
    return p


DEM = np.c_[SA, d[["sexM0", "sexNA"]].values]
OTH_Y = np.c_[[d["y_" + f].fillna(0).values for f in FINDINGS if f != F]].T
OTH_S = np.c_[[logit(d["s_" + f].values) for f in FINDINGS if f != F]].T
p_age = oof_lr(SA); p_agesex = oof_lr(DEM)
p_sa_s = oof_lr(np.c_[DEM, logit(d.s.values)])
p_othy = oof_lr(np.c_[DEM, OTH_Y]); p_oths = oof_lr(np.c_[DEM, OTH_S])
p_s_othy = oof_lr(np.c_[DEM, OTH_Y, logit(d.s.values)])
negm = (d.y == 0).values
res_s = logit(d.s.values) - np.poly1d(np.polyfit(d.agef[negm], logit(d.s[negm]), 3))(d.agef)
yv, sv, av = d.y.values, d.s.values, d.age.values
OUT["age"] = {
    "auc_age_only": auroc(yv, p_age), "auc_age_sex": auroc(yv, p_agesex), "auc_raw_age": auroc(yv, av),
    "auc_score": auroc(yv, sv), "auc_score_age_sex": auroc(yv, p_sa_s),
    "auc_demo_plus_other17_true_labels": auroc(yv, p_othy), "matched_demo_plus_other17_true_labels": matched_auc(yv, p_othy, av),
    "auc_demo_plus_other17_scores": auroc(yv, p_oths), "matched_demo_plus_other17_scores": matched_auc(yv, p_oths, av),
    "auc_score_plus_other17_true_labels": auroc(yv, p_s_othy),
    "matched_score": matched_auc(yv, sv, av), "strat5_score": strat_auc(yv, sv, av),
    "matched_age_sex_score": matched_age_sex(yv, sv, av, d.sexM.values),
    "matched_ref": matched_auc(yv, d.s_ref.values, av),
    "auc_score_resid_age": auroc(yv, res_s), "matched_resid": matched_auc(yv, res_s, av),
    "male_frac_pos": float(d.sexM[d.y == 1].mean()), "male_frac_neg": float(d.sexM[d.y == 0].mean()),
    "sex_missing_frac": float(d.sexM.isna().mean()),
    "auc_sex_only": auroc(yv[~np.isnan(d.sexM.values)], d.sexM.values[~np.isnan(d.sexM.values)]),
    "spearman_score_age_neg": spearmanr(sv[negm], av[negm], nan_policy="omit")[0],
    "spearman_score_age_pos": spearmanr(sv[~negm], av[~negm], nan_policy="omit")[0],
}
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
OUT["pairs"] = {k: {"frac": den[k] / tot, "auc": num[k] / den[k], "gap_share": den[k] * (1 - num[k] / den[k]) / sum(den[j] * (1 - num[j] / den[j]) for j in num)} for k in num}
a0, am = OUT["age"]["auc_score"], OUT["age"]["matched_score"]
OUT["age"]["share_of_auc_above_half_from_age"] = (a0 - am) / (a0 - .5)

rows = []
for nm, m in [(ZHG.get(g, g), (tr.y == 1) & (tr.grp == g)) for g in ORDER] + [
        ("全部陽性", tr.y == 1), ("absent 整體正常句", tr.neg_type == "absent_整體正常句"),
        ("unmentioned", tr.neg_type == "unmentioned"), ("uncertain", tr.status == "uncertain")]:
    x = tr[m].age
    rows.append({"組": nm, "n": int(m.sum()), "平均": x.mean(), "中位數": x.median(), "IQR": f"{x.quantile(.25):.0f}–{x.quantile(.75):.0f}",
                 **{ln + "%": 100 * ((x >= lo) & (x < hi)).mean() for lo, hi, ln in zip([0, 40, 50, 60, 75], [40, 50, 60, 75, 200], ["<40", "40–49", "50–59", "60–74", "≥75"])},
                 "男性%": 100 * tr[m].sexM.mean()})
pd.DataFrame(rows).to_csv(T + "q3_age_by_group.csv", index=False)

# ---------------- Q4 clean definitions with bootstrap CI
Wtr = boot_counts(tr.patient_id.values, 1000, 0); Wdv = boot_counts(dv.patient_id.values, 1000, 1)
mild = lambda D: D.sev == "輕度字眼"
marked = lambda D: (D.y == 1) & ((D.sev == "中重度字眼") | D.grp.isin(["panlob", "bullous", "mixed"]))
neg_ng = lambda D: (D.y == 0) & ~D.grey
DEF = [
    ("D0 目前標籤（陽性 對 absent＋unmentioned）", lambda D: D.y == 1, neg_all),
    ("D1b 陽性 對 整體正常句", lambda D: D.y == 1, neg_bl),
    ("D1c 陽性 對 unmentioned", lambda D: D.y == 1, neg_un),
    ("D2 有寫型態（小葉中心／隔旁／全小葉／肺大泡／混合）對 全部陰性", lambda D: (D.y == 1) & D.typed, neg_all),
    ("D2b 有寫型態 對 整體正常句", lambda D: (D.y == 1) & D.typed, neg_bl),
    ("D3 小葉中心＋全小葉＋混合 對 全部陰性", lambda D: (D.y == 1) & D.grp.isin(["centri", "panlob", "mixed"]), neg_all),
    ("D3p 只有隔旁型 對 全部陰性", lambda D: (D.y == 1) & (D.grp == "parasep"), neg_all),
    ("D4 排除輕度字眼陽性 對 全部陰性", lambda D: (D.y == 1) & ~mild(D), neg_all),
    ("D4b 排除輕度字眼陽性 對 整體正常句", lambda D: (D.y == 1) & ~mild(D), neg_bl),
    ("D5 明顯肺氣腫（中重度字眼／全小葉／肺大泡／混合）對 全部陰性", marked, neg_all),
    ("D5b 明顯肺氣腫 對 整體正常句", marked, neg_bl),
    ("D6 只有輕度字眼陽性 對 全部陰性", lambda D: (D.y == 1) & mild(D), neg_all),
    ("D7 單側陽性 對 全部陰性", lambda D: (D.y == 1) & D.side.isin(["left", "right"]), neg_all),
    ("D8 全部陽性 對 陰性去掉灰區字句例", lambda D: D.y == 1, neg_ng),
    ("D8b 全部陽性 對 只有灰區字句的陰性", lambda D: D.y == 1, lambda D: D.grey),
    ("D11 明顯肺氣腫 對 D8 陰性", marked, neg_ng),
    ("D12 ≥50 歲：陽性 對 陰性", lambda D: (D.y == 1) & (D.age >= 50), lambda D: (D.y == 0) & (D.age >= 50)),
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
    print(nm, flush=True)
Q4 = pd.DataFrame(rows); Q4.to_csv(T + "q4_clean_definitions.csv", index=False)

# gap decomposition over positive groups (vs all negatives, train)
rows = []
N = neg_all(tr); a0 = sub_auc(tr, tr.y == 1, N); npos = (tr.y == 1).sum()
for g in ORDER:
    P = (tr.y == 1) & (tr.grp == g)
    if P.sum() < 10:
        continue
    a = sub_auc(tr, P, N)
    rows.append({"子群": ZHG[g], "n": int(P.sum()), "佔陽性%": 100 * P.sum() / npos, "子群 AUROC": a,
                 "佔缺口%": 100 * P.sum() * (1 - a) / (npos * (1 - a0))})
for nm, P in [("輕度字眼", (tr.y == 1) & (tr.sev == "輕度字眼")), ("無程度字眼", (tr.y == 1) & (tr.sev == "無程度字眼")),
              ("中重度字眼", (tr.y == 1) & (tr.sev == "中重度字眼")),
              ("<50 歲陽性", (tr.y == 1) & (tr.age < 50)), ("50–64 歲陽性", (tr.y == 1) & (tr.age >= 50) & (tr.age < 65)),
              ("≥65 歲陽性", (tr.y == 1) & (tr.age >= 65)),
              ("銳利 kernel 陽性", (tr.y == 1) & tr.kern_sharp), ("標準 kernel 陽性", (tr.y == 1) & ~tr.kern_sharp)]:
    a = sub_auc(tr, P, N)
    rows.append({"子群": nm, "n": int(P.sum()), "佔陽性%": 100 * P.sum() / npos, "子群 AUROC": a,
                 "佔缺口%": 100 * P.sum() * (1 - a) / (npos * (1 - a0))})
pd.DataFrame(rows).to_csv(T + "q4_gap_decomposition.csv", index=False)
rows = []
for nm, Nm in [("absent 整體正常句", neg_bl(tr)), ("unmentioned <50", neg_un(tr) & (tr.age < 50)),
               ("unmentioned 50–64", neg_un(tr) & (tr.age >= 50) & (tr.age < 65)), ("unmentioned ≥65", neg_un(tr) & (tr.age >= 65)),
               ("unmentioned 有其他肺部病變", neg_un(tr) & (sum((tr["y_" + f] == 1).astype(int) for f in LUNG10 if f != F) > 0)),
               ("unmentioned 無其他肺部病變", neg_un(tr) & (sum((tr["y_" + f] == 1).astype(int) for f in LUNG10 if f != F) == 0)),
               ("unmentioned 有支氣管周圍增厚", neg_un(tr) & (tr.y_peribronchial_thickening == 1)),
               ("unmentioned 有馬賽克衰減", neg_un(tr) & (tr.y_mosaic_attenuation_pattern == 1)),
               ("灰區字句陰性", tr.grey), ("unmentioned 全部", neg_un(tr))]:
    a = sub_auc(tr, tr.y == 1, Nm)
    rows.append({"陰性組": nm, "n": int(Nm.sum()), "佔陰性%": 100 * Nm.sum() / N.sum(), "AUROC（全部陽性對此組）": a,
                 "年齡配對": sub_auc(tr, tr.y == 1, Nm, matched=True), "此組平均分數": tr.s[Nm].mean(),
                 "佔缺口%": 100 * Nm.sum() * (1 - a) / (N.sum() * (1 - a0))})
pd.DataFrame(rows).to_csv(T + "q4_gap_by_negative_group.csv", index=False)

json.dump(OUT, open(FA + "/work/analyze_out.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(OUT, ensure_ascii=False, indent=1, default=float)[:6000])
for nm in ["q1_positive_groups", "q1_positive_strata", "q2_negative_groups", "q2_negative_keyword_groups", "q2_uncertain_types",
           "q3_age_by_group", "q3_age_strata", "q4_clean_definitions", "q4_gap_decomposition", "q4_gap_by_negative_group"]:
    print("\n##", nm); print(md_table(pd.read_csv(T + nm + ".csv")))
