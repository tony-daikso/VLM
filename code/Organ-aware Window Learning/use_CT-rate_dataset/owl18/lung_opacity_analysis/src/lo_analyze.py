"""Q0–Q7 of the 肺浸潤 (lung_opacity) analysis on work/master.pkl (train OOF main, dev direction only).  Labels are never changed."""
import sys, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/lung_opacity_analysis/src")
from lo_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()
OUT = {}
OTHER_LUNG = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]
iso_cols = ["y_" + f for f in OTHER_LUNG]
NB_ = 1000


def am(d, ycol="y", s="s"):
    d = d[d[ycol].notna()]
    return matched_auc(d[ycol].values, d[s].values, d.age.values)


def A(d, ycol="y", s="s"):
    d = d[d[ycol].notna()]
    return auroc(d[ycol].values, d[s].values)


def sub_auc(pos, neg, s="s"):
    d = pd.concat([pos, neg]); return auroc(d.y.values, d[s].values)


def sub_am(pos, neg, s="s"):
    d = pd.concat([pos, neg]); return matched_auc(d.y.values, d[s].values, d.age.values)


# ---------------- Q0 ranking (all 18) + bootstrap of the #8–#11 neighbourhood
rows = []
for f in FINDINGS:
    rows.append(dict(finding=f, zh=ZH[f], oof=A(tr, "y_" + f, "s_" + f), dev=A(dv, "y_" + f, "s_" + f),
                     oof_agem=am(tr, "y_" + f, "s_" + f), dev_agem=am(dv, "y_" + f, "s_" + f),
                     prev_train=tr["y_" + f].mean(), npos_train=int(tr["y_" + f].sum()), npos_dev=int(dv["y_" + f].sum())))
R = pd.DataFrame(rows).sort_values("dev")
R["rank_dev"] = R.dev.rank().astype(int); R["rank_oof"] = R.oof.rank().astype(int); R["rank_oof_agem"] = R.oof_agem.rank().astype(int)
R.to_csv(T + "q0_ranking.csv", index=False)
print(R.to_string(), flush=True)

NEIGH = ["mosaic_attenuation_pattern", "interlobular_septal_thickening", F, "pericardial_effusion", "lymphadenopathy"]
ci_rows = []
for nm, d in (("OOF", tr), ("dev", dv)):
    W = boot_counts(d.patient_id.values, NB_, seed=1)
    vals = {}
    for f in NEIGH:
        ok = d["y_" + f].notna().values
        vals[f] = np.array([auroc(d["y_" + f].values[ok], d["s_" + f].values[ok], w[ok]) for w in W])
        ci_rows.append(dict(set=nm, comparison=ZH[f], auc=A(d, "y_" + f, "s_" + f), lo=np.percentile(vals[f], 2.5),
                            hi=np.percentile(vals[f], 97.5)))
    for a, b in ((F, "interlobular_septal_thickening"), (F, "mosaic_attenuation_pattern"), (F, "pericardial_effusion")):
        dd = vals[a] - vals[b]
        ci_rows.append(dict(set=nm, comparison=f"{ZH[a]} − {ZH[b]}", auc=A(d, "y_" + a, "s_" + a) - A(d, "y_" + b, "s_" + b),
                            lo=np.percentile(dd, 2.5), hi=np.percentile(dd, 97.5), p_a_lower=float((dd < 0).mean())))
    # share of bootstrap draws in which lung_opacity is exactly 10th on this set (all 18 would be costly -> neighbourhood ranks)
CI = pd.DataFrame(ci_rows); CI.to_csv(T + "q0_tenth_place_bootstrap.csv", index=False)
print(CI.to_string(), flush=True)

# ---------------- Q1 positive composition
pos = tr[tr.y == 1]; dpos = dv[dv.y == 1]
neg_all = tr[tr.y == 0]; dneg = dv[dv.y == 0]
expl = tr[tr.status == "absent"]
ZHG = {"covid": "COVID／病毒性肺炎字眼", "crazy": "crazy paving", "consol": "含實質化（consolidation）", "tib": "樹芽／小葉中心（細支氣管炎型）",
       "nodular": "結節狀浸潤／毛玻璃（nodular）", "ggo": "毛玻璃（GGO，無實質化）", "pneumon": "浸潤／肺炎泛稱（infiltration）",
       "density": "密度增加／opacity 泛稱", "other": "其他"}


def prow(name, g, dg):
    a = g.age
    return {"子群": name, "n": len(g), "佔陽性": len(g) / len(pos), "年齡中位數": a.median(), "IQR": f"{a.quantile(.25):.0f}–{a.quantile(.75):.0f}",
            "<40歲": (a < 40).mean(), "雙側": (g.side == "bilateral").mean(), "≥3葉": (g.nlobes >= 3).mean(), "輕度字眼": g.mild.mean(),
            "合併實質化標籤": g.y_consolidation.mean(), "合併肋膜積液": g.y_pleural_effusion.mean(), "合併結節標籤": g.y_lung_nodule.mean(),
            "review_flag": g.review_flag.mean(), "AUROC_對全部陰性": sub_auc(g, neg_all), "AUROC_對absent": sub_auc(g, expl),
            "年齡配對_對全部陰性": sub_am(g, neg_all), "dev_n": len(dg), "dev_AUROC": sub_auc(dg, dneg) if len(dg) >= 20 else np.nan}


rows = [prow(ZHG[k], pos[pos.grp == k], dpos[dpos.grp == k]) for k in ZHG if (pos.grp == k).sum() > 0]
rows.append(prow("全部陽性", pos, dpos))
Q1 = pd.DataFrame(rows); Q1.to_csv(T + "q1_positive_groups.csv", index=False)
print(Q1.to_string(), flush=True)


def masks(d):
    return {"1 葉": d.nlobes == 1, "2 葉": d.nlobes == 2, "≥3 葉": d.nlobes >= 3, "未寫葉": d.nlobes == 0,
            "只寫下葉／基底／背側": d.loc_lower & ~d.loc_upper & ~d.loc_middle, "只寫上葉": d.loc_upper & ~d.loc_lower,
            "寫中葉／舌葉": d.loc_middle, "寫胸膜下／周邊": d.loc_periph, "背側／重力側字眼": d.dependent,
            "消退中字眼（regress／decrease／sequel）": d.regress, "引句含保留字眼（?／possible／compatible）": d.hedge_q,
            "只寫在 Impression": d.imp_only, "review_flag": d.review_flag, "無 review_flag": ~d.review_flag,
            "報告疑似機器翻譯否定丟失": d.mtneg, "v6.1 重判改為陰性或遮罩": d.v61_src.ne("") & (d.y61 != 1),
            "報告有未否定的 COVID／病毒性肺炎字句": d.covid_rep, "合併實質化標籤": d.y_consolidation == 1, "無實質化標籤": d.y_consolidation == 0,
            "合併結節標籤": d.y_lung_nodule == 1, "合併肋膜積液": d.y_pleural_effusion == 1, "合併肺塌陷": d.y_atelectasis == 1,
            "無任何其他肺部病變": d[iso_cols].fillna(0).sum(1) == 0}


strata = []
for col in ("pattern", "sev", "side"):
    for v in pos[col].value_counts().index:
        g = pos[pos[col] == v]; dg = dpos[dpos[col] == v]
        strata.append({"變項": col, "值": v, "n": len(g), "佔陽性": len(g) / len(pos), "AUROC": sub_auc(g, neg_all), "年齡配對": sub_am(g, neg_all),
                       "年齡中位數": g.age.median(), "dev_n": len(dg), "dev_AUROC": sub_auc(dg, dneg) if len(dg) >= 20 else np.nan})
mp, mdp = masks(pos), masks(dpos)
for k in mp:
    g = pos[mp[k]]; dg = dpos[mdp[k]]
    if len(g) == 0:
        continue
    strata.append({"變項": "範圍／位置／其他", "值": k, "n": len(g), "佔陽性": len(g) / len(pos), "AUROC": sub_auc(g, neg_all), "年齡配對": sub_am(g, neg_all),
                   "年齡中位數": g.age.median(), "dev_n": len(dg), "dev_AUROC": sub_auc(dg, dneg) if len(dg) >= 20 else np.nan})
Q1s = pd.DataFrame(strata); Q1s.to_csv(T + "q1_positive_strata.csv", index=False)
print(Q1s.to_string(), flush=True)
lob = pd.Series([l for s in pos.lobes for l in s.split(",") if l]).value_counts()
lob.to_csv(T + "q1_lobe_counts.csv"); print(lob, flush=True)
# pattern x group crosstab
pd.crosstab(pos.grp.map(ZHG), pos.pattern).to_csv(T + "q1_group_x_pattern.csv")


# ---------------- Q2 negative composition + co-findings
def co_row(name, g):
    r = {"組": name, "n": len(g), "年齡中位數": g.age.median(), "<40歲": (g.age < 40).mean(), "≥60歲": (g.age >= 60).mean()}
    for f in OTHER_LUNG:
        r[ZH[f]] = g["y_" + f].mean()
    r["心臟肥大"] = g.y_cardiomegaly.mean(); r["淋巴結腫大"] = g.y_lymphadenopathy.mean()
    r["任一其他肺部病變"] = (g[iso_cols].fillna(0).sum(1) > 0).mean()
    r["平均其他肺部病變數"] = g[iso_cols].fillna(0).sum(1).mean()
    r["平均分數"] = g.s.mean(); r["分數≥.5比例"] = (g.s >= .5).mean()
    return r


NT = ["absent_腫塊或浸潤合併否認句", "absent_明確否認浸潤", "absent_整體正常句", "absent_已消退"]
rows = [co_row("陽性", pos)] + [co_row(k, tr[tr.neg_type == k]) for k in NT] + \
       [co_row("unmentioned <60", tr[(tr.neg_type == "unmentioned") & (tr.age < 60)]),
        co_row("unmentioned ≥60", tr[(tr.neg_type == "unmentioned") & (tr.age >= 60)]), co_row("uncertain", tr[tr.status == "uncertain"])]
Q2 = pd.DataFrame(rows); Q2.to_csv(T + "q2_negative_groups.csv", index=False)
print(Q2.to_string(), flush=True)
for k in NT + ["unmentioned"]:
    print(k, "\n", tr[tr.neg_type == k].quotes.str.lower().value_counts().head(8), flush=True)
unc = tr[tr.status == "uncertain"].groupby("unc_type").agg(n=("s", "size"), 平均分數=("s", "mean"), 年齡中位數=("age", "median"),
                                                              v61改陽性=("y61", lambda x: (x == 1).mean()))
unc.to_csv(T + "q2_uncertain_types.csv"); print(unc, flush=True)
# negatives with non-negated opacity keywords in report text: categorise
kn = tr[(tr.y == 0) & (tr.rep_kw != "")].copy()


def kw_cat(r):
    t = r.rep_kw.lower()
    if r.mtneg:
        return "機器翻譯否定丟失句型（A or B is detected）"
    if re.search(r"nodul", t) and not re.search(r"ground|infiltrat|consolid", t):
        return "結節相關 opacity（nodular density 等）"
    if re.search(r"sequel|fibro|band|linear|scar", t):
        return "後遺症／條帶密度"
    if re.search(r"atelect", t):
        return "肺塌陷相關"
    if re.search(r"pneumon|infiltrat|ground|glass|consolid|crazy|frosted", t):
        return "浸潤／毛玻璃字眼（可能漏標或歷史）"
    if re.search(r"pleura|mediast|liver|breast|bone|thyroid|abdom|kidney", t):
        return "其他器官的 density／opacity"
    return "其他 opacity／density 字眼"


import re
kn["cat"] = kn.apply(kw_cat, axis=1)
kc = kn.groupby("cat").agg(n=("s", "size"), 平均分數=("s", "mean"), 年齡中位數=("age", "median"),
                           v61改陽性=("y61", lambda x: (x == 1).mean())).sort_values("n", ascending=False)
kc.to_csv(T + "q2_negative_keyword_categories.csv"); print(kc, flush=True)
kn[["cat", "rep_kw", "quotes", "status", "s", "age", "y61"]].to_csv(FA + "/work/neg_kw_sentences.csv")
OUT["neg_kw_n"] = len(kn); OUT["neg_n"] = len(neg_all); OUT["pos_n"] = len(pos)

# ---------------- Q3 co-occurrence and proxy AUROCs
rows = []
for f in FINDINGS:
    if f == F:
        continue
    a = pos["y_" + f].mean(); b = neg_all["y_" + f].mean()
    orr = (a / (1 - a)) / (b / (1 - b)) if 0 < a < 1 and 0 < b < 1 else np.nan
    w1 = tr[tr["y_" + f] == 1]; w0 = tr[tr["y_" + f] == 0]
    rows.append({"其他疾病": ZH[f], "陽性中盛行率": a, "陰性中盛行率": b, "勝算比": orr,
                 "該病分數預測肺浸潤_AUROC": A(tr, "y", "s_" + f), "該病標籤預測肺浸潤_AUROC": A(tr.assign(z=tr["y_" + f].fillna(0)), "y", "z"),
                 "肺浸潤AUROC_該病陽性內": A(w1), "肺浸潤AUROC_該病陰性內": A(w0), "n_該病陽性": len(w1), "肺浸潤陽性率_該病陽性內": w1.y.mean(),
                 "分數Spearman": tr[["s", "s_" + f]].corr("spearman").iloc[0, 1]})
Q3 = pd.DataFrame(rows).sort_values("勝算比", ascending=False); Q3.to_csv(T + "q3_cooccurrence.csv", index=False)
print(Q3.to_string(), flush=True)


def cv_fit(model_fn, X, y, folds, Xd):
    oof = np.full(len(y), np.nan)
    for k in sorted(np.unique(folds)):
        m = folds == k
        oof[m] = model_fn().fit(X[~m], y[~m]).predict_proba(X[m])[:, 1]
    return oof, model_fn().fit(X, y).predict_proba(Xd)[:, 1]


lr = lambda: LogisticRegression(C=1.0, max_iter=3000)
gbm = lambda: HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=.05, min_samples_leaf=40, l2_regularization=2.0, random_state=0)
trm = tr[tr.y.notna()].copy(); dvm = dv[dv.y.notna()].copy()
ylab = trm.y.values.astype(int); fold = trm.fold.values
oth = [f for f in FINDINGS if f != F]
res = []
Wtr = boot_counts(trm.patient_id.values, NB_, seed=3)
base_bs = np.array([auroc(ylab, trm.s.values, w) for w in Wtr])


def addres(name, o, d, delta=True):
    trm["_t"] = o; dvm["_t"] = d
    r = {"模型": name, "OOF": A(trm, "y", "_t"), "OOF年齡配對": am(trm, "y", "_t"), "dev": A(dvm, "y", "_t"), "dev年齡配對": am(dvm, "y", "_t")}
    if delta:
        bs = np.array([auroc(ylab, o, w) for w in Wtr]) - base_bs
        r["ΔOOF"] = r["OOF"] - A(trm); r["ΔOOF_CI"] = f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]"
        r["Δdev"] = r["dev"] - A(dvm)
    res.append(r)


agez = lambda x: np.c_[(x.age.fillna(50).values - 50) / 15, ((x.age.fillna(50).values - 50) / 15) ** 2, (x.sex == "M").values]
Xl = trm[["y_" + f for f in oth]].fillna(0).values; Xld = dvm[["y_" + f for f in oth]].fillna(0).values
o, d = cv_fit(lr, Xl, ylab, fold, Xld); addres("其他 17 類『真實標籤』（無影像）", o, d, False)
o, d = cv_fit(lr, agez(trm), ylab, fold, agez(dvm)); addres("只用年齡＋性別", o, d, False)
Xs = logit(trm[["s_" + f for f in oth]].values); Xsd = logit(dvm[["s_" + f for f in oth]].values)
o, d = cv_fit(lr, Xs, ylab, fold, Xsd); addres("其他 17 類模型分數（不含本類分數）", o, d, False)
addres("現行最佳（opt6 v6 calibrated）", trm.s.values, dvm.s.values, False)
o, d = cv_fit(lr, np.c_[logit(trm.s.values), agez(trm)], ylab, fold, np.c_[logit(dvm.s.values), agez(dvm)]); addres("融合：現行＋年齡性別（logistic）", o, d)
o, d = cv_fit(lr, np.c_[logit(trm.s.values), Xs], ylab, fold, np.c_[logit(dvm.s.values), Xsd]); addres("融合：現行＋其他 17 類分數（logistic）", o, d)
o, d = cv_fit(gbm, np.c_[logit(trm.s.values), Xs, agez(trm)], ylab, fold, np.c_[logit(dvm.s.values), Xsd, agez(dvm)]); addres("融合：現行＋其他 17 類分數＋年齡（GBM）", o, d)
Q3b = pd.DataFrame(res); Q3b.to_csv(T + "q3_proxy_models.csv", index=False)
print(Q3b.to_string(), flush=True)
trm = trm.drop(columns="_t"); dvm = dvm.drop(columns="_t")

# within-comorbidity AUROC of the current score (does the model only see the co-disease?)
iso_pos = pos[pos[iso_cols].fillna(0).sum(1) == 0]; iso_neg = neg_all[neg_all[iso_cols].fillna(0).sum(1) == 0]
OUT.update(iso_pos_n=len(iso_pos), iso_neg_n=len(iso_neg), iso_auc=sub_auc(iso_pos, iso_neg), iso_am=sub_am(iso_pos, iso_neg),
           iso_vs_all=sub_auc(iso_pos, neg_all))
nc_pos = pos[pos.y_consolidation == 0]
OUT.update(nocons_pos_n=len(nc_pos), nocons_auc=sub_auc(nc_pos, neg_all), nocons_am=sub_am(nc_pos, neg_all))
OUT["cons_given_lo"] = pos.y_consolidation.mean(); OUT["lo_given_cons"] = tr[tr.y_consolidation == 1].y.mean()

# ---------------- Q4 age
rows = []
for nm, g in [("陽性", pos), ("COVID 群", pos[pos.grp == "covid"]), ("實質化群", pos[pos.grp == "consol"]), ("GGO 群", pos[pos.grp == "ggo"]),
              ("樹芽群", pos[pos.grp == "tib"]), ("結節狀群", pos[pos.grp == "nodular"])] + [(k, tr[tr.neg_type == k]) for k in NT] + \
             [("unmentioned", tr[tr.neg_type == "unmentioned"])]:
    rows.append({"組": nm, "n": len(g), "年齡中位數": g.age.median(), "IQR": f"{g.age.quantile(.25):.0f}–{g.age.quantile(.75):.0f}",
                 "<40歲": (g.age < 40).mean(), "≥75歲": (g.age >= 75).mean(), "男性": (g.sex == "M").mean()})
pd.DataFrame(rows).to_csv(T + "q4_age_by_group.csv", index=False); print(pd.DataFrame(rows).to_string(), flush=True)
rows = []
for lo, hi, lab_ in zip(AGE_BINS[:-1], AGE_BINS[1:], AGE_LAB):
    g = tr[(tr.age >= lo) & (tr.age < hi)]; gd = dv[(dv.age >= lo) & (dv.age < hi)]
    gp = g[g.y == 1]
    rows.append({"年齡層": lab_, "n": len(g), "陽性率": g.y.mean(), "AUROC": A(g), "dev_n": len(gd), "dev_AUROC": A(gd),
                 "陽性中GGO比例": (gp.pattern == "ground_glass").mean(), "陽性中輕度字眼": gp.mild.mean(),
                 "陰性unmentioned比例": (g[g.y == 0].neg_type == "unmentioned").mean(), "陰性平均分數": g[g.y == 0].s.mean()})
Q4 = pd.DataFrame(rows); Q4.to_csv(T + "q4_age_strata.csv", index=False); print(Q4.to_string(), flush=True)
OUT["age_only_auc"] = auroc(trm.y.values, trm.age.fillna(trm.age.median()).values)
OUT["oof"] = A(trm); OUT["oof_am"] = am(trm); OUT["oof_strat"] = strat_auc(trm.y.values, trm.s.values, trm.age.values)
OUT["dev"] = A(dvm); OUT["dev_am"] = am(dvm); OUT["dev_strat"] = strat_auc(dvm.y.values, dvm.s.values, dvm.age.values)
OUT["oof_ci"] = list(np.percentile(base_bs, [2.5, 97.5]))
Wd = boot_counts(dvm.patient_id.values, NB_, seed=4)
OUT["dev_ci"] = list(np.percentile([auroc(dvm.y.values, dvm.s.values, w) for w in Wd], [2.5, 97.5]))
OUT["spearman_score_age_neg"] = neg_all[["s", "age"]].corr("spearman").iloc[0, 1]
OUT["spearman_score_age_pos"] = pos[["s", "age"]].corr("spearman").iloc[0, 1]
# residualised score (age spline) – does removing age change anything?
from sklearn.preprocessing import SplineTransformer
spl = SplineTransformer(n_knots=6, degree=3).fit(trm[["age"]].fillna(50))
from sklearn.linear_model import LinearRegression
res_ = LinearRegression().fit(spl.transform(trm[["age"]].fillna(50))[ylab == 0], logit(trm.s.values)[ylab == 0])
trm["s_res"] = logit(trm.s.values) - res_.predict(spl.transform(trm[["age"]].fillna(50)))
OUT["resid_auc"] = A(trm, "y", "s_res"); OUT["resid_am"] = am(trm, "y", "s_res")
pa = pos.age.values; na_ = neg_all.age.values; ps = pos.s.values; ns = neg_all.s.values
cnt = {"older": [0, 0], "same": [0, 0], "younger": [0, 0]}
for i in range(0, len(pa), 200):
    d_ = pa[i:i + 200, None] - na_[None]; win = (ps[i:i + 200, None] > ns[None]) + .5 * (ps[i:i + 200, None] == ns[None])
    for k, m in (("older", d_ > 2), ("same", np.abs(d_) <= 2), ("younger", d_ < -2)):
        cnt[k][0] += win[m].sum(); cnt[k][1] += m.sum()
tot = sum(v[1] for v in cnt.values()); auc0 = OUT["oof"]
rows = []
for k, zh in (("older", "陽性比陰性老 >2 歲"), ("same", "同年齡（±2 歲）"), ("younger", "陽性比陰性年輕 >2 歲")):
    a = cnt[k][0] / cnt[k][1]
    rows.append({"配對類型": zh, "佔配對": cnt[k][1] / tot, "配對AUROC": a, "佔缺口": cnt[k][1] / tot * (1 - a) / (1 - auc0)})
pd.DataFrame(rows).to_csv(T + "q4_age_pair_decomposition.csv", index=False); print(pd.DataFrame(rows).to_string(), flush=True)

# ---------------- Q5 error analysis at the OOF max-F1 threshold
ths = np.quantile(trm.s, np.linspace(.05, .95, 181))
f1 = [2 * ((trm.s >= t) & (trm.y == 1)).sum() / ((trm.s >= t).sum() + (trm.y == 1).sum()) for t in ths]
tf1 = float(ths[int(np.argmax(f1))]); OUT["t_f1"] = tf1
tr["fn"] = (tr.y == 1) & (tr.s < tf1); tr["fp"] = (tr.y == 0) & (tr.s >= tf1)
pos = tr[tr.y == 1]; neg_all = tr[tr.y == 0]
OUT["sens_tf1"] = float((pos.s >= tf1).mean()); OUT["spec_tf1"] = float((neg_all.s < tf1).mean())
rows = []
for col in ["grp", "pattern", "sev", "side"]:
    for v, g in pos.groupby(col):
        rows.append({"變項": col, "值": ZHG.get(v, v), "n": len(g), "漏判率FN": g.fn.mean()})
mp = masks(pos)
for k, m in mp.items():
    rows.append({"變項": "陽性特徵", "值": k, "n": int(m.sum()), "漏判率FN": pos[m].fn.mean()})
for nm, m in [("陰性 <40", neg_all.age < 40), ("陰性 40–59", (neg_all.age >= 40) & (neg_all.age < 60)), ("陰性 ≥60", neg_all.age >= 60),
              ("陰性 ≥75", neg_all.age >= 75)] + [(k, neg_all.neg_type == k) for k in NT + ["unmentioned"]] + \
             [(f"陰性合併{ZH[f]}", neg_all["y_" + f] == 1) for f in ["consolidation", "pleural_effusion", "atelectasis", "interlobular_septal_thickening",
                                                                   "pulmonary_fibrotic_sequela", "lung_nodule", "emphysema", "mosaic_attenuation_pattern",
                                                                   "bronchiectasis", "peribronchial_thickening", "cardiomegaly"]] + \
             [("陰性無任何其他肺部病變", neg_all[iso_cols].fillna(0).sum(1) == 0), ("陰性報告有未否定浸潤字眼", neg_all.rep_kw != ""),
              ("陰性報告有肺塌陷字眼", neg_all.atel_kw), ("陰性報告有後遺症／條帶字眼", neg_all.seq_kw)]:
    rows.append({"變項": "陰性特徵", "值": nm, "n": int(m.sum()), "誤判率FP": neg_all[m].fp.mean(), "平均分數": neg_all[m].s.mean()})
Q5 = pd.DataFrame(rows); Q5.to_csv(T + "q5_error_rates.csv", index=False); print(Q5.to_string(), flush=True)
fp = neg_all[neg_all.fp]; fn = pos[pos.fn]; tp = pos[~pos.fn]; tn = neg_all[~neg_all.fp]
comp = {"FP_n": len(fp), "TN_n": len(tn), "FN_n": len(fn), "TP_n": len(tp),
        "FP_age_median": fp.age.median(), "TN_age_median": tn.age.median(), "FN_age_median": fn.age.median(), "TP_age_median": tp.age.median(),
        "FP_unmentioned": (fp.neg_type == "unmentioned").mean(), "TN_unmentioned": (tn.neg_type == "unmentioned").mean(),
        "FP_no_other_lung": (fp[iso_cols].fillna(0).sum(1) == 0).mean(), "TN_no_other_lung": (tn[iso_cols].fillna(0).sum(1) == 0).mean(),
        "FP_n_other": fp[iso_cols].fillna(0).sum(1).mean(), "TN_n_other": tn[iso_cols].fillna(0).sum(1).mean(),
        "FN_mild": fn.mild.mean(), "TP_mild": tp.mild.mean(), "FN_ggo": (fn.pattern == "ground_glass").mean(), "TP_ggo": (tp.pattern == "ground_glass").mean(),
        "FN_1lobe": (fn.nlobes == 1).mean(), "TP_1lobe": (tp.nlobes == 1).mean(), "FN_unilat": fn.side.isin(["left", "right"]).mean(),
        "TP_unilat": tp.side.isin(["left", "right"]).mean(), "FN_nodular_tib": fn.grp.isin(["nodular", "tib"]).mean(),
        "TP_nodular_tib": tp.grp.isin(["nodular", "tib"]).mean(), "FN_regress": fn.regress.mean(), "TP_regress": tp.regress.mean(),
        "FN_<40": (fn.age < 40).mean(), "TP_<40": (tp.age < 40).mean()}
for f in ["pleural_effusion", "atelectasis", "interlobular_septal_thickening", "consolidation", "cardiomegaly", "pulmonary_fibrotic_sequela"]:
    comp[f"FP_{f}"] = fp["y_" + f].mean(); comp[f"TN_{f}"] = tn["y_" + f].mean()
OUT.update(comp)
cols = ["status", "s", "age", "pattern", "grp", "quotes", "rep_kw", "c_quotes", "n_quotes", "review_flag", "v61_src", "y61", "kernel", "zsp",
        "findings", "impression"]
fp_top = neg_all.sort_values("s", ascending=False).head(30).assign(pool="FP_top30")
fn_bot = pos.sort_values("s").head(30).assign(pool="FN_bottom30")
rng = np.random.default_rng(20261118)
fp_rand = fp.drop(fp_top.index, errors="ignore").sample(20, random_state=1).assign(pool="FP_rand20")
fn_rand = fn.drop(fn_bot.index, errors="ignore").sample(20, random_state=1).assign(pool="FN_rand20")
AU = pd.concat([fp_top, fp_rand, fn_bot, fn_rand])[["pool"] + cols]
AU.to_csv(FA + "/work/audit_pool.csv")

# ---------------- Q6 scanner kernel / vendor / slice spacing (train OOF; dev direction)
rows = []


def krow(lbl, g, gd):
    gp = g[g.y == 1]
    return {"條件": lbl, "n": len(g), "陽性率": g.y.mean(), "AUROC": A(g), "年齡配對": am(g) if g.y.sum() >= 30 else np.nan,
            "年齡中位數": g.age.median(), "陽性中GGO比例": (gp.pattern == "ground_glass").mean(), "陽性中輕度字眼": gp.mild.mean(),
            "dev_n": len(gd), "dev_AUROC": A(gd) if gd.y.sum() >= 15 else np.nan}


for k, g in tr.groupby("kernel"):
    if len(g) < 300:
        continue
    rows.append({**krow(f"kernel {k}（{g.vendor.mode()[0]}）", g, dv[dv.kernel == k])})
for k, g in tr.groupby("vendor"):
    rows.append(krow("廠牌 " + k, g, dv[dv.vendor == k]))
zb = [0, 1.01, 1.3, 1.6, 10]; zl = ["≤1.0", "1.0–1.3", "1.3–1.6", ">1.6"]
tr["zbin"] = pd.cut(tr.zsp, zb, labels=zl); dv["zbin"] = pd.cut(dv.zsp, zb, labels=zl)
for k, g in tr.groupby("zbin", observed=True):
    rows.append(krow("z 間距 " + str(k) + " mm", g, dv[dv.zbin == k]))
xb = [0, .65, .75, .85, 5]; xl = ["<0.65", "0.65–0.75", "0.75–0.85", "≥0.85"]
tr["xbin"] = pd.cut(tr.xysp, xb, labels=xl); dv["xbin"] = pd.cut(dv.xysp, xb, labels=xl)
for k, g in tr.groupby("xbin", observed=True):
    rows.append(krow("平面解析度 " + str(k) + " mm", g, dv[dv.xbin == k]))
Q6k = pd.DataFrame(rows); Q6k.to_csv(T + "q6_by_kernel_slice.csv", index=False); print(Q6k.to_string(), flush=True)
# adjusted check: logistic of FN on kernel group + pattern + mild + age among positives
pp = tr[tr.y == 1].copy()
Xk = pd.get_dummies(pp[["kernel"]].where(pp.kernel.isin(["YA", "Br40f", "Bl56f", "EA", "A", "Bl57d", "B"]), "other"), drop_first=False).astype(float)
Xk = Xk.drop(columns=[c for c in Xk.columns if c.endswith("_YA")])
Xa = np.c_[Xk.values, (pp.pattern == "ground_glass").values, pp.mild.values, (pp.nlobes == 1).values, (pp.age.fillna(50) - 50) / 15]
lrk = LogisticRegression(C=10, max_iter=3000).fit(Xa, pp.fn.values)
OUT["fn_logit_coef"] = dict(zip(list(Xk.columns) + ["GGO", "mild", "1lobe", "age/15"], [round(float(c), 3) for c in lrk.coef_[0]]))

# ---------------- Q7 clean definitions + gap decomposition
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()


def defs(d):
    p = d.y == 1; n = d.y == 0; iso = d[iso_cols].fillna(0).sum(1) == 0
    ab = d.status == "absent"; un = d.status == "unmentioned"
    nonmild = p & ~(d.mild & ~d.severe)
    clean_p = p & ~d.review_flag & ~d.mtneg & ~d.regress & ~d.hedge_q
    clean_n = n & (d.rep_kw == "") & ~d.mtneg
    overt = p & ((d.side == "bilateral") | (d.nlobes >= 2) | d.severe | d.pattern.isin(["mixed", "consolidation"])) & ~(d.mild & ~d.severe)
    return {
        "D0 目前標籤（陽性 對 absent＋unmentioned）": (p, n),
        "D0b v6.1 重判標籤（既有，僅評估用）": (d.y61 == 1, d.y61 == 0),
        "D1 陽性 對 absent（明確否認，全部）": (p, ab),
        "D1b 陽性 對 unmentioned": (p, un),
        "D2 排除 review_flag／否定丟失／消退／保留字眼的陽性 對 全部陰性": (clean_p, n),
        "D2b 同上 對 報告無未否定浸潤字眼的陰性": (clean_p, clean_n),
        "D3 GGO 型（pattern=ground_glass）對 全部陰性": (p & (d.pattern == "ground_glass"), n),
        "D3b 含實質化（mixed／consolidation）對 全部陰性": (p & d.pattern.isin(["mixed", "consolidation"]), n),
        "D3c 無實質化標籤的陽性 對 全部陰性": (p & (d.y_consolidation == 0), n),
        "D4 排除輕度字眼陽性 對 全部陰性": (nonmild, n),
        "D4b 單側／1 葉陽性 對 全部陰性": (p & ((d.nlobes == 1) | d.side.isin(["left", "right"])), n),
        "D5 明顯浸潤（雙側或≥2 葉或重度或含實質化，且非輕度）對 全部陰性": (overt, n),
        "D5b 明顯浸潤 對 absent": (overt, ab),
        "D6 單純肺浸潤（無其他肺病）對 無其他肺病陰性": (p & iso, n & iso),
        "D7 陽性 對 無肋膜積液／肺塌陷的陰性": (p, n & (d.y_pleural_effusion == 0) & (d.y_atelectasis == 0)),
        "D7b 陽性 對 有肋膜積液或肺塌陷的陰性": (p, n & ((d.y_pleural_effusion == 1) | (d.y_atelectasis == 1))),
        "D8 排除結節狀／樹芽型陽性 對 全部陰性": (p & ~d.grp.isin(["nodular", "tib"]), n),
        "D9 組合乾淨定義（D2 陽性去結節狀／樹芽，對 D2b 陰性）": (clean_p & ~d.grp.isin(["nodular", "tib"]), clean_n),
    }


def sc_def(d, pm, nm, s="s"):
    dd = d[pm | nm]; y = pm[pm | nm].astype(int).values
    return auroc(y, dd[s].values), matched_auc(y, dd[s].values, dd.age.values), int(pm.sum()), int(nm.sum())


rows = []
Wt = boot_counts(tr.patient_id.values, NB_, seed=2)
Dt = defs(tr); Dd = defs(dv)
for k in Dt:
    a, b, npos, nneg = sc_def(tr, *Dt[k]); c, e, dp, dn = sc_def(dv, *Dd[k])
    pm, nm = Dt[k]; sel = (pm | nm).values; yy = pm[pm | nm].astype(int).values
    bs = np.array([auroc(yy, tr.s.values[sel], w[sel]) for w in Wt])
    rows.append({"定義": k, "OOF n（陽／陰）": f"{npos}／{nneg}", "OOF": a, "CI": f"[{fmt(np.percentile(bs, 2.5))}, {fmt(np.percentile(bs, 97.5))}]",
                 "OOF年齡配對": b, "dev n（陽／陰）": f"{dp}／{dn}", "dev": c, "dev年齡配對": e})
    print(rows[-1], flush=True)
Q7 = pd.DataFrame(rows); Q7.to_csv(T + "q7_clean_definitions.csv", index=False); print(Q7.to_string(), flush=True)

pos = tr[tr.y == 1]; neg_all = tr[tr.y == 0]; auc0 = A(tr)
rows = []
for col, lab_map in (("grp", ZHG), ("pattern", {})):
    for k, g in pos.groupby(col):
        a = sub_auc(g, neg_all); w = len(g) / len(pos)
        rows.append({"切法": "陽性子群（" + col + "）", "組": lab_map.get(k, k), "佔比": w, "子群AUROC": a, "佔缺口": w * (1 - a) / (1 - auc0)})
for k in ["輕度字眼", "重度字眼", "兩者皆有", "無程度字眼"]:
    g = pos[pos.sev == k]; a = sub_auc(g, neg_all); w = len(g) / len(pos)
    rows.append({"切法": "陽性子群（程度）", "組": k, "佔比": w, "子群AUROC": a, "佔缺口": w * (1 - a) / (1 - auc0)})
ngroups = [(k, neg_all[neg_all.neg_type == k]) for k in NT] + \
          [("unmentioned 無其他肺病", neg_all[(neg_all.neg_type == "unmentioned") & (neg_all[iso_cols].fillna(0).sum(1) == 0)]),
           ("unmentioned 有肋膜積液或肺塌陷", neg_all[(neg_all.neg_type == "unmentioned") & ((neg_all.y_pleural_effusion == 1) | (neg_all.y_atelectasis == 1))]),
           ("unmentioned 其他肺病", neg_all[(neg_all.neg_type == "unmentioned") & (neg_all[iso_cols].fillna(0).sum(1) > 0) & (neg_all.y_pleural_effusion == 0) & (neg_all.y_atelectasis == 0)])]
for nm, g in ngroups:
    a = sub_auc(pos, g); w = len(g) / len(neg_all)
    rows.append({"切法": "陰性組", "組": nm, "佔比": w, "子群AUROC": a, "佔缺口": w * (1 - a) / (1 - auc0)})
G = pd.DataFrame(rows); G.to_csv(T + "q7_gap_decomposition.csv", index=False); print(G.to_string(), flush=True)

json.dump({k: (float(v) if isinstance(v, (np.floating, float, int, np.integer)) else v) for k, v in OUT.items()},
          open(FA + "/work/analyze_out.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: (round(float(v), 4) if isinstance(v, (np.floating, float)) else v) for k, v in OUT.items()}, ensure_ascii=False, indent=1, default=str))
