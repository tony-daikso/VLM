"""Q0–Q7 of the 小葉間隔增厚 analysis on work/master.pkl (train OOF main, dev direction only).  Labels are never changed.
Adapted from bronchiectasis_analysis/ba_analyze.py."""
import sys, json, re
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/septal_thickening_analysis/src")
from st_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()
OUT = {}
OTHER_LUNG = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]
iso_cols = ["y_" + f for f in OTHER_LUNG]
OP, PE, CM = "y_lung_opacity", "y_pleural_effusion", "y_cardiomegaly"
ZHG = {"crazy": "crazy paving（碎石路徵）", "kerley": "Kerley 線", "nodular": "結節狀／不規則間隔增厚", "septal_ggo": "間隔增厚＋同句毛玻璃",
       "septal": "單純「interlobular septal thickening」敘述", "interst": "「interstitial」間質增厚（含 septal 以外字）", "other": "其他（subpleural lines、拼字錯誤等）"}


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


# ---------------- Q0: CI and difference vs neighbours
NB = [F, "mosaic_attenuation_pattern", "lung_opacity", "lymphadenopathy"]
ci_rows = []
for nm, d in (("OOF", tr), ("dev", dv)):
    W = boot_counts(d.patient_id.values, 1000, seed=1)
    vals = {}
    for f in NB:
        ok = d["y_" + f].notna().values
        vals[f] = np.array([auroc(d["y_" + f].values[ok], d["s_" + f].values[ok], w[ok]) for w in W])
    for f in NB:
        ci_rows.append(dict(set=nm, 比較=ZH[f], AUROC=A(d, "y_" + f, "s_" + f), lo=np.percentile(vals[f], 2.5), hi=np.percentile(vals[f], 97.5)))
    for b in NB[1:]:
        dd = vals[F] - vals[b]
        ci_rows.append(dict(set=nm, 比較=f"{ZH[F]} − {ZH[b]}", AUROC=A(d, "y", "s") - A(d, "y_" + b, "s_" + b),
                            lo=np.percentile(dd, 2.5), hi=np.percentile(dd, 97.5), p_低於=float((dd < 0).mean())))
    # CI of the gap to .90
    ok = d.y.notna().values
    OUT[f"{nm}_ci"] = [float(np.percentile(vals[F], 2.5)), float(np.percentile(vals[F], 97.5))]
CI = pd.DataFrame(ci_rows); CI.to_csv(T + "q0_bootstrap.csv", index=False); print(CI.to_string(), flush=True)

# ---------------- Q1 positive composition
pos = tr[tr.y == 1]; dpos = dv[dv.y == 1]
neg_all = tr[tr.y == 0]; dneg = dv[dv.y == 0]
blank = tr[tr.neg_type == "absent_整體正常句"]


def prow(name, g, dg):
    a = g.age
    return {"子群": name, "n": len(g), "佔陽性": len(g) / len(pos), "年齡中位數": a.median(),
            "雙側": (g.side == "bilateral").mean(), "輕度字眼": (g.mild & ~g.severe).mean(),
            "報告提 COVID／病毒性肺炎": g.ctx_covid.mean(), "報告提水腫／鬱血": g.ctx_edema.mean(), "報告提 ILD／網狀／蜂巢": g.ctx_ild.mean(),
            "合併肺浸潤": g[OP].mean(), "合併肋膜積液": g[PE].mean(), "合併心臟肥大": g[CM].mean(), "合併纖維化後遺症": g.y_pulmonary_fibrotic_sequela.mean(),
            "官方標籤也為陽性": g.y_official.mean(),
            "AUROC_對全部陰性": sub_auc(g, neg_all), "年齡配對": sub_am(g, neg_all), "AUROC_對整體正常句": sub_auc(g, blank),
            "dev_n": len(dg), "dev_AUROC": sub_auc(dg, dneg) if len(dg) >= 15 else np.nan}


rows = [prow(ZHG[k], pos[pos.grp == k], dpos[dpos.grp == k]) for k in ZHG if (pos.grp == k).sum() > 0]
rows.append(prow("全部陽性", pos, dpos))
Q1 = pd.DataFrame(rows); Q1.to_csv(T + "q1_positive_groups.csv", index=False)
print(Q1.to_string(), flush=True)


def strata_masks(p):
    return {
        ("程度", "輕度字眼"): p.mild & ~p.severe, ("程度", "中重度字眼"): p.severe & ~p.mild, ("程度", "無程度字眼"): ~p.mild & ~p.severe,
        ("側別", "雙側"): p.side == "bilateral", ("側別", "單側"): p.side.isin(["left", "right"]), ("側別", "未寫"): p.side == "not_stated",
        ("位置", "只寫下葉／基底／後側"): p.zone == "只寫下葉／基底／後側", ("位置", "只寫上葉"): p.zone == "只寫上葉",
        ("位置", "瀰漫／雙肺（未分區）"): p.zone == "瀰漫／雙肺（未分區）", ("位置", "未寫區域"): p.zone == "未寫區域",
        ("位置", "引句寫胸膜下／周邊"): p.loc_subpl,
        ("背景", "報告提 COVID／病毒性肺炎"): p.ctx_covid, ("背景", "未提 COVID／病毒性肺炎"): ~p.ctx_covid,
        ("背景", "報告提水腫／鬱血／心衰"): p.ctx_edema, ("背景", "報告提 ILD／網狀／蜂巢"): p.ctx_ild, ("背景", "報告提淋巴管擴散／癌性"): p.ctx_lymphang,
        ("背景", "報告有毛玻璃（未否定）"): p.ctx_ggo, ("背景", "報告無毛玻璃"): ~p.ctx_ggo,
        ("合併症", "合併肺浸潤"): p[OP] == 1, ("合併症", "無肺浸潤"): p[OP] == 0,
        ("合併症", "合併肋膜積液"): p[PE] == 1, ("合併症", "合併心臟肥大"): p[CM] == 1,
        ("合併症", "無肺浸潤也無肋膜積液"): (p[OP] == 0) & (p[PE] == 0),
        ("合併症", "單純間隔增厚（無其他肺部病變）"): p[iso_cols].fillna(0).sum(1) == 0,
        ("年齡", "<40"): p.age < 40, ("年齡", "40–59"): (p.age >= 40) & (p.age < 60), ("年齡", "≥60"): p.age >= 60,
        ("官方標籤", "官方也陽性"): p.y_official == 1, ("官方標籤", "官方陰性"): p.y_official == 0,
    }


strata = []
mt, md_ = strata_masks(pos), strata_masks(dpos)
for k in mt:
    g = pos[mt[k]]; dg = dpos[md_[k]]
    if len(g) < 10:
        continue
    strata.append({"變項": k[0], "值": k[1], "n": len(g), "佔陽性": len(g) / len(pos), "AUROC": sub_auc(g, neg_all), "年齡配對": sub_am(g, neg_all),
                   "年齡中位數": g.age.median(), "dev_n": len(dg), "dev_AUROC": sub_auc(dg, dneg) if len(dg) >= 15 else np.nan})
Q1s = pd.DataFrame(strata); Q1s.to_csv(T + "q1_positive_strata.csv", index=False)
print(Q1s.to_string(), flush=True)
# top phrasings
ph = pos.quotes.str.lower().str.replace(r"\s+", " ", regex=True).str.strip(" .").value_counts().head(30)
ph.rename("n").to_csv(T + "q1_top_quotes.csv"); print(ph, flush=True)


# ---------------- Q2 negative composition + co-findings + label noise
def co_row(name, g):
    r = {"組": name, "n": len(g), "年齡中位數": g.age.median(), "<40歲": (g.age < 40).mean(), "≥60歲": (g.age >= 60).mean()}
    for f in OTHER_LUNG + ["cardiomegaly"]:
        r[ZH[f]] = g["y_" + f].mean()
    r["報告提 COVID"] = g.ctx_covid.mean(); r["報告提水腫"] = g.ctx_edema.mean()
    r["任一其他肺部病變"] = (g[iso_cols].fillna(0).sum(1) > 0).mean()
    r["平均分數"] = g.s.mean(); r["分數≥陽性中位數比例"] = (g.s >= pos.s.median()).mean()
    return r


un = tr[tr.neg_type == "unmentioned"]
rows = [co_row("陽性", pos), co_row("absent 明確否認", tr[tr.neg_type == "absent_明確否認"]), co_row("absent 整體正常句", blank),
        co_row("unmentioned 有肺浸潤", un[un[OP] == 1]), co_row("unmentioned 無肺浸潤 <60", un[(un[OP] == 0) & (un.age < 60)]),
        co_row("unmentioned 無肺浸潤 ≥60", un[(un[OP] == 0) & (un.age >= 60)]), co_row("uncertain（遮罩）", tr[tr.status == "uncertain"]),
        co_row("陰性但報告有未否定相關字眼", neg_all[neg_all.rep_kw != ""])]
Q2 = pd.DataFrame(rows); Q2.to_csv(T + "q2_negative_groups.csv", index=False)
print(Q2.to_string(), flush=True)
kn = tr[(tr.y == 0) & (tr.rep_kw != "")][["rep_kw", "quotes", "status", "s", "age", OP]]
kn.to_csv(FA + "/work/neg_kw_sentences.csv")
OUT["neg_kw_n"] = len(kn); OUT["neg_n"] = int((tr.y == 0).sum()); OUT["neg_kw_auc_pos_vs_kw"] = sub_auc(pos, tr.loc[kn.index])
OUT["uncertain_n"] = int((tr.status == "uncertain").sum()); OUT["uncertain_mean_s"] = tr[tr.status == "uncertain"].s.mean()
OUT["uncertain_auc_vs_neg"] = auroc(np.r_[np.ones((tr.status == "uncertain").sum()), np.zeros(len(neg_all))],
                                    np.r_[tr[tr.status == "uncertain"].s.values, neg_all.s.values])
# agreement with official CT-RATE labels
ag = pd.crosstab(tr.y.fillna(-1).map({1: "v6 陽性", 0: "v6 陰性", -1: "v6 uncertain"}), tr.y_official.map({1: "官方陽性", 0: "官方陰性"}))
ag.to_csv(T + "q2_official_agreement.csv"); print(ag, flush=True)
OUT["official_auc_on_v6"] = A(tr.assign(z=tr.y_official), "y", "z")
# current score against the official label (as an alternative definition)
OUT["score_vs_official_auc"] = auroc(tr.y_official.values, tr.s.values)
OUT["dev_score_vs_official_auc"] = auroc(dv.y_official.values, dv.s.values)
off_no_crazy = tr[~((tr.y == 1) & (tr.grp == "crazy"))]
OUT["score_vs_official_auc_excl_crazy"] = auroc(off_no_crazy.y_official.values, off_no_crazy.s.values)

# ---------------- Q3 co-occurrence, within-stratum AUROC, proxy models
rows = []
for f in FINDINGS:
    if f == F:
        continue
    a = pos["y_" + f].mean(); b = neg_all["y_" + f].mean()
    orr = (a / (1 - a)) / (b / (1 - b)) if 0 < a < 1 and 0 < b < 1 else np.nan
    w1 = tr[tr["y_" + f] == 1]; w0 = tr[tr["y_" + f] == 0]
    d1 = dv[dv["y_" + f] == 1]; d0 = dv[dv["y_" + f] == 0]
    rows.append({"其他疾病": ZH[f], "陽性中盛行率": a, "陰性中盛行率": b, "勝算比": orr,
                 "該病分數預測間隔增厚_AUROC": A(tr, "y", "s_" + f), "該病標籤預測間隔增厚_AUROC": A(tr.assign(z=tr["y_" + f].fillna(0)), "y", "z"),
                 "間隔增厚AUROC_該病陽性內": A(w1), "n陽_該病陽性內": int(w1.y.sum()), "n_該病陽性內": int(w1.y.notna().sum()),
                 "間隔增厚AUROC_該病陰性內": A(w0), "n陽_該病陰性內": int(w0.y.sum()),
                 "dev_該病陽性內": A(d1) if d1.y.sum() >= 15 else np.nan, "dev_該病陰性內": A(d0) if d0.y.sum() >= 15 else np.nan})
Q3 = pd.DataFrame(rows).sort_values("勝算比", ascending=False); Q3.to_csv(T + "q3_cooccurrence.csv", index=False)
print(Q3.to_string(), flush=True)

# context strata (report-text based)
rows = []
for nm, m, md in (("報告提 COVID／病毒性肺炎", tr.ctx_covid, dv.ctx_covid), ("報告未提 COVID", ~tr.ctx_covid, ~dv.ctx_covid),
                  ("報告有毛玻璃（未否定）", tr.ctx_ggo, dv.ctx_ggo), ("報告無毛玻璃", ~tr.ctx_ggo, ~dv.ctx_ggo),
                  ("報告提水腫／鬱血", tr.ctx_edema, dv.ctx_edema), ("肺浸潤陽性且報告提 COVID", (tr[OP] == 1) & tr.ctx_covid, (dv[OP] == 1) & dv.ctx_covid),
                  ("肺浸潤陽性且未提 COVID", (tr[OP] == 1) & ~tr.ctx_covid, (dv[OP] == 1) & ~dv.ctx_covid),
                  ("肺浸潤陰性且肋膜積液陰性", (tr[OP] == 0) & (tr[PE] == 0), (dv[OP] == 0) & (dv[PE] == 0)),
                  ("肺浸潤陰性且肋膜積液陽性", (tr[OP] == 0) & (tr[PE] == 1), (dv[OP] == 0) & (dv[PE] == 1)),
                  ("無任何其他肺部病變", tr[iso_cols].fillna(0).sum(1) == 0, dv[iso_cols].fillna(0).sum(1) == 0),
                  ("有任一其他肺部病變", tr[iso_cols].fillna(0).sum(1) > 0, dv[iso_cols].fillna(0).sum(1) > 0)):
    g = tr[m]; gd = dv[md]
    rows.append({"分層": nm, "n": int(g.y.notna().sum()), "n陽性": int(g.y.sum()), "陽性率": g.y.mean(), "AUROC": A(g), "年齡配對": am(g),
                 "dev_n陽性": int(gd.y.sum()), "dev_AUROC": A(gd) if gd.y.sum() >= 15 else np.nan})
Q3c = pd.DataFrame(rows); Q3c.to_csv(T + "q3_context_strata.csv", index=False); print(Q3c.to_string(), flush=True)


def cv_lr(X, y, folds, Xd=None, C=1.0):
    oof = np.full(len(y), np.nan)
    for k in sorted(np.unique(folds)):
        m = folds == k
        lr = LogisticRegression(C=C, max_iter=3000).fit(X[~m], y[~m]); oof[m] = lr.predict_proba(X[m])[:, 1]
    lr = LogisticRegression(C=C, max_iter=3000).fit(X, y)
    return oof, (lr.predict_proba(Xd)[:, 1] if Xd is not None else None)


trm = tr[tr.y.notna()].copy(); dvm = dv[dv.y.notna()].copy()
ylab = trm.y.values.astype(int); fold = trm.fold.values
oth = [f for f in FINDINGS if f != F]
res = []


def addres(name, o, d):
    trm["_t"] = o; dvm["_t"] = d
    res.append({"模型": name, "OOF": A(trm, "y", "_t"), "OOF年齡配對": am(trm, "y", "_t"), "dev": A(dvm, "y", "_t"), "dev年齡配對": am(dvm, "y", "_t")})


Xl = trm[["y_" + f for f in oth]].fillna(0).values; Xld = dvm[["y_" + f for f in oth]].fillna(0).values
o, d = cv_lr(Xl, ylab, fold, Xld); addres("其他 17 類『真實標籤』（無影像）", o, d)
agez = lambda x: np.c_[(x.age.fillna(50).values - 50) / 15, ((x.age.fillna(50).values - 50) / 15) ** 2, (x.sex == "M").values]
ctxz = lambda x: x[["ctx_covid", "ctx_edema", "ctx_ild", "ctx_ggo"]].values.astype(float)
o, d = cv_lr(np.c_[Xl, agez(trm)], ylab, fold, np.c_[Xld, agez(dvm)]); addres("其他 17 類真實標籤＋年齡性別", o, d)
o, d = cv_lr(np.c_[Xl, agez(trm), ctxz(trm)], ylab, fold, np.c_[Xld, agez(dvm), ctxz(dvm)]); addres("其他 17 類真實標籤＋年齡性別＋報告背景字（COVID／水腫／ILD／毛玻璃；作弊上限）", o, d)
o, d = cv_lr(agez(trm), ylab, fold, agez(dvm)); addres("只用年齡＋性別", o, d)
addres("只用肺浸潤分數", trm.s_lung_opacity.values, dvm.s_lung_opacity.values)
Xs = logit(trm[["s_" + f for f in oth]].values); Xsd = logit(dvm[["s_" + f for f in oth]].values)
o, d = cv_lr(Xs, ylab, fold, Xsd); addres("其他 17 類模型分數（不含間隔增厚分數）", o, d)
o, d = cv_lr(np.c_[Xs, logit(trm.s.values)], ylab, fold, np.c_[Xsd, logit(dvm.s.values)]); addres("間隔增厚分數＋其他 17 類分數", o, d)
addres("現行最佳（間隔增厚分數）", trm.s.values, dvm.s.values)
Q3b = pd.DataFrame(res); Q3b.to_csv(T + "q3_proxy_models.csv", index=False)
print(Q3b.to_string(), flush=True)

iso_pos = pos[pos[iso_cols].fillna(0).sum(1) == 0]; iso_neg = neg_all[neg_all[iso_cols].fillna(0).sum(1) == 0]
OUT["iso_pos_n"] = len(iso_pos); OUT["iso_neg_n"] = len(iso_neg)
OUT["iso_auc"] = sub_auc(iso_pos, iso_neg); OUT["iso_vs_all_auc"] = sub_auc(iso_pos, neg_all)
OUT["op_given_st"] = pos[OP].mean(); OUT["st_given_op"] = tr[tr[OP] == 1].y.mean()
# key contrasts
op_neg = neg_all[neg_all[OP] == 1]; noop_neg = neg_all[neg_all[OP] == 0]
OUT["pos_vs_opneg"] = sub_auc(pos, op_neg); OUT["pos_vs_noopneg"] = sub_auc(pos, noop_neg)
OUT["crazy_vs_opneg"] = sub_auc(pos[pos.grp == "crazy"], op_neg); OUT["noncrazy_vs_opneg"] = sub_auc(pos[pos.grp != "crazy"], op_neg)
OUT["pos_noop_vs_noopneg"] = sub_auc(pos[pos[OP] == 0], noop_neg)
pe_neg = neg_all[neg_all[PE] == 1]; OUT["pos_vs_peneg"] = sub_auc(pos, pe_neg)
OUT["pos_vs_covidneg"] = sub_auc(pos, neg_all[neg_all.ctx_covid]); OUT["pos_vs_noncovidneg"] = sub_auc(pos, neg_all[~neg_all.ctx_covid])

# ---------------- Q4 age
rows = []
for nm, g in (("陽性", pos), ("crazy paving 陽性", pos[pos.grp == "crazy"]), ("非 crazy paving 陽性", pos[pos.grp != "crazy"]),
              ("absent 整體正常句", blank), ("unmentioned", un), ("unmentioned 有肺浸潤", un[un[OP] == 1])):
    rows.append({"組": nm, "n": len(g), "年齡中位數": g.age.median(), "IQR": f"{g.age.quantile(.25):.0f}–{g.age.quantile(.75):.0f}",
                 "<40歲": (g.age < 40).mean(), "≥75歲": (g.age >= 75).mean(), "男性": (g.sex == "M").mean()})
pd.DataFrame(rows).to_csv(T + "q4_age_by_group.csv", index=False); print(pd.DataFrame(rows).to_string(), flush=True)
rows = []
for lo, hi, lab_ in zip(AGE_BINS[:-1], AGE_BINS[1:], AGE_LAB):
    g = tr[(tr.age >= lo) & (tr.age < hi)]; gd = dv[(dv.age >= lo) & (dv.age < hi)]
    rows.append({"年齡層": lab_, "n": int(g.y.notna().sum()), "n陽性": int(g.y.sum()), "陽性率": g.y.mean(), "AUROC": A(g),
                 "dev_n陽性": int(gd.y.sum()), "dev_AUROC": A(gd)})
for sx in ["M", "F"]:
    g = tr[tr.sex == sx]; gd = dv[dv.sex == sx]
    rows.append({"年齡層": "性別 " + sx, "n": int(g.y.notna().sum()), "n陽性": int(g.y.sum()), "陽性率": g.y.mean(), "AUROC": A(g),
                 "dev_n陽性": int(gd.y.sum()), "dev_AUROC": A(gd)})
Q4 = pd.DataFrame(rows); Q4.to_csv(T + "q4_age_strata.csv", index=False); print(Q4.to_string(), flush=True)
OUT["age_only_auc"] = auroc(trm.y.values, trm.age.fillna(trm.age.median()).values)
OUT["oof"] = A(trm); OUT["oof_am"] = am(trm); OUT["oof_strat"] = strat_auc(trm.y.values, trm.s.values, trm.age.values)
OUT["dev"] = A(dvm); OUT["dev_am"] = am(dvm)
OUT["spearman_score_age_neg"] = neg_all[["s", "age"]].corr("spearman").iloc[0, 1]
OUT["spearman_score_age_pos"] = pos[["s", "age"]].corr("spearman").iloc[0, 1]
pa = pos.age.values; na_ = neg_all.age.values; ps = pos.s.values; ns = neg_all.s.values
okn = ~np.isnan(na_); na_ = na_[okn]; ns = ns[okn]; okp = ~np.isnan(pa); pa = pa[okp]; ps = ps[okp]
cnt = {"older": [0, 0], "same": [0, 0], "younger": [0, 0]}
for i in range(0, len(pa), 200):
    d = pa[i:i + 200, None] - na_[None]; win = (ps[i:i + 200, None] > ns[None]) + .5 * (ps[i:i + 200, None] == ns[None])
    for k, m in (("older", d > 2), ("same", np.abs(d) <= 2), ("younger", d < -2)):
        cnt[k][0] += win[m].sum(); cnt[k][1] += m.sum()
tot = sum(v[1] for v in cnt.values()); auc0 = OUT["oof"]
rows = []
for k, zh in (("older", "陽性比陰性老 >2 歲"), ("same", "同年齡（±2 歲）"), ("younger", "陽性比陰性年輕 >2 歲")):
    a = cnt[k][0] / cnt[k][1]
    rows.append({"配對類型": zh, "佔配對": cnt[k][1] / tot, "配對AUROC": a, "佔缺口": cnt[k][1] / tot * (1 - a) / (1 - auc0)})
pd.DataFrame(rows).to_csv(T + "q4_age_pair_decomposition.csv", index=False); print(pd.DataFrame(rows).to_string(), flush=True)

# ---------------- Q5 error analysis at specificity .80 and .90 (train OOF)
for spec in (.80, .90):
    t = np.quantile(neg_all.s, spec); OUT[f"t_spec{int(spec*100)}"] = float(t); OUT[f"sens_at_spec{int(spec*100)}"] = float((pos.s >= t).mean())
t80 = OUT["t_spec80"]
tr["fn"] = (tr.y == 1) & (tr.s < t80); tr["fp"] = (tr.y == 0) & (tr.s >= t80)
pos = tr[tr.y == 1]; neg_all = tr[tr.y == 0]
rows = []
for v, g in pos.groupby("grp"):
    rows.append({"變項": "陽性子群", "值": ZHG.get(v, v), "n": len(g), "漏判率FN": g.fn.mean()})
for k, m in strata_masks(pos).items():
    g = pos[m]
    if len(g) >= 10:
        rows.append({"變項": "陽性：" + k[0], "值": k[1], "n": len(g), "漏判率FN": g.fn.mean()})
for nm, g in (("absent 整體正常句", neg_all[neg_all.neg_type == "absent_整體正常句"]), ("unmentioned", neg_all[neg_all.neg_type == "unmentioned"]),
              ("陰性 <40", neg_all[neg_all.age < 40]), ("陰性 ≥60", neg_all[neg_all.age >= 60]),
              ("陰性合併肺浸潤", neg_all[neg_all[OP] == 1]), ("陰性無肺浸潤", neg_all[neg_all[OP] == 0]),
              ("陰性合併實質化", neg_all[neg_all.y_consolidation == 1]), ("陰性合併肋膜積液", neg_all[neg_all[PE] == 1]),
              ("陰性合併心臟肥大", neg_all[neg_all[CM] == 1]), ("陰性合併纖維化後遺症", neg_all[neg_all.y_pulmonary_fibrotic_sequela == 1]),
              ("陰性合併馬賽克", neg_all[neg_all.y_mosaic_attenuation_pattern == 1]), ("陰性合併肺氣腫", neg_all[neg_all.y_emphysema == 1]),
              ("陰性報告提 COVID", neg_all[neg_all.ctx_covid]), ("陰性報告提水腫", neg_all[neg_all.ctx_edema]),
              ("陰性無任何其他肺部病變", neg_all[neg_all[iso_cols].fillna(0).sum(1) == 0]), ("陰性報告有未否定相關字眼", neg_all[neg_all.rep_kw != ""])):
    rows.append({"變項": "陰性特徵", "值": nm, "n": len(g), "誤判率FP": g.fp.mean()})
Q5 = pd.DataFrame(rows); Q5.to_csv(T + "q5_error_rates.csv", index=False); print(Q5.to_string(), flush=True)
fp = neg_all[neg_all.fp]; fn = pos[pos.fn]
comp = {"FP_n": len(fp), "FP_age_median": fp.age.median(), "FP_opac": fp[OP].mean(), "FP_consol": fp.y_consolidation.mean(),
        "FP_pe": fp[PE].mean(), "FP_covid": fp.ctx_covid.mean(), "FP_no_other_lung": (fp[iso_cols].fillna(0).sum(1) == 0).mean(),
        "FP_unmentioned": (fp.neg_type == "unmentioned").mean(), "FP_patients": fp.patient_id.nunique(),
        "FN_n": len(fn), "FN_age_median": fn.age.median(), "FN_opac": fn[OP].mean(), "FN_covid": fn.ctx_covid.mean(), "FN_crazy": (fn.grp == "crazy").mean(),
        "FN_mild": (fn.mild & ~fn.severe).mean(), "FN_no_other_lung": (fn[iso_cols].fillna(0).sum(1) == 0).mean(),
        "TP_opac": pos[~pos.fn][OP].mean(), "TP_covid": pos[~pos.fn].ctx_covid.mean(), "TP_crazy": (pos[~pos.fn].grp == "crazy").mean(),
        "TP_age_median": pos[~pos.fn].age.median()}
OUT.update(comp)
rng = np.random.default_rng(20261118)


def samp(d, n):
    return d.iloc[rng.choice(len(d), min(n, len(d)), replace=False)] if len(d) else d


cols = ["status", "grp", "s", "s_lung_opacity", "age", "y_official", OP, PE, "quotes", "rep_kw", "findings", "impression"]
fp_top = neg_all.sort_values("s", ascending=False).head(15).assign(pool="FP_top15")
fp_rand = samp(fp.drop(fp_top.index, errors="ignore"), 15).assign(pool="FP_rand15")
fn_bot = pos.sort_values("s").head(15).assign(pool="FN_bottom15")
fn_rand = samp(fn.drop(fn_bot.index, errors="ignore"), 15).assign(pool="FN_rand15")
AU = pd.concat([fp_top, fp_rand, fn_bot, fn_rand])[["pool"] + cols]
AU.to_csv(FA + "/work/audit_pool.csv")

# ---------------- Q6 scanner kernel / slice spacing
rows = []
for k, g in tr.groupby("kernel"):
    if len(g) < 300:
        continue
    rows.append({"kernel": k, "vendor": g.vendor.mode()[0], "n": len(g), "陽性率": g.y.mean(), "AUROC": A(g), "年齡配對": am(g), "年齡中位數": g.age.median()})
tr["zbin"] = pd.cut(tr.zsp, [0, .8, 1.01, 1.3, 1.6, 10], labels=["≤0.8", "0.8–1.0", "1.0–1.3", "1.3–1.6", ">1.6"])
for k, g in tr.groupby("zbin", observed=True):
    rows.append({"kernel": "z 間距 " + str(k), "n": len(g), "陽性率": g.y.mean(), "AUROC": A(g), "年齡配對": am(g), "年齡中位數": g.age.median()})
Q6k = pd.DataFrame(rows); Q6k.to_csv(T + "q6_by_kernel_slice.csv", index=False); print(Q6k.to_string(), flush=True)

# ---------------- Q7 clean definitions + gap decomposition
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()


def defs(d):
    p = d.y == 1; n = d.y == 0; iso = d[iso_cols].fillna(0).sum(1) == 0
    cz = p & (d.grp == "crazy")
    return {
        "D0 目前標籤（陽性 對 absent＋unmentioned）": (p, n),
        "D1b 陽性 對 整體正常句": (p, d.neg_type == "absent_整體正常句"),
        "D1c 陽性 對 unmentioned": (p, d.neg_type == "unmentioned"),
        "D2 排除 crazy paving 陽性（crazy paving 移出、不當陰性）": (p & ~cz, n),
        "D2b 只有 crazy paving 陽性 對 全部陰性": (cz, n),
        "D3 排除輕度字眼陽性": (p & ~(d.mild & ~d.severe), n),
        "D4 官方標籤也同意的陽性 對 全部陰性": (p & (d.y_official == 1), n),
        "D5 陽性 對 無肺浸潤陰性": (p, n & (d[OP] == 0)),
        "D5b 陽性 對 有肺浸潤陰性": (p, n & (d[OP] == 1)),
        "D5c 無肺浸潤陽性 對 無肺浸潤陰性": (p & (d[OP] == 0), n & (d[OP] == 0)),
        "D6 陽性 對 報告未提 COVID 的陰性": (p, n & ~d.ctx_covid),
        "D7 單純間隔增厚 對 無其他肺病陰性": (p & iso, n & iso),
        "D8 陽性 uncertain 併入陽性": (p | (d.status == "uncertain"), n),
    }


def sc_def(d, pm, nm, s="s"):
    dd = d[pm | nm]; y = pm[pm | nm].astype(int).values
    return auroc(y, dd[s].values), matched_auc(y, dd[s].values, dd.age.values), int(pm.sum()), int(nm.sum())


rows = []
Wt = boot_counts(tr.patient_id.values, 300, seed=2)
Dt = defs(tr); Dd = defs(dv)
for k in Dt:
    a, b, npos, nneg = sc_def(tr, *Dt[k]); c, e, dp, dn = sc_def(dv, *Dd[k])
    pm, nm = Dt[k]; sel = (pm | nm).values; yy = pm[pm | nm].astype(int).values
    bs = np.array([auroc(yy, tr.s.values[sel], w[sel]) for w in Wt])
    rows.append({"定義": k, "OOF n（陽／陰）": f"{npos}／{nneg}", "OOF": a, "CI": f"[{fmt(np.percentile(bs, 2.5))}, {fmt(np.percentile(bs, 97.5))}]",
                 "OOF年齡配對": b, "dev n（陽／陰）": f"{dp}／{dn}", "dev": c, "dev年齡配對": e})
Q7 = pd.DataFrame(rows); Q7.to_csv(T + "q7_clean_definitions.csv", index=False); print(Q7.to_string(), flush=True)

pos = tr[tr.y == 1]; neg_all = tr[tr.y == 0]; auc0 = A(tr)
rows = []
for k in ZHG:
    g = pos[pos.grp == k]
    if len(g) == 0:
        continue
    a = sub_auc(g, neg_all); w = len(g) / len(pos)
    rows.append({"切法": "陽性子群", "組": ZHG[k], "佔比": w, "子群AUROC": a, "佔缺口": w * (1 - a) / (1 - auc0)})
for nm, m in (("陽性無肺浸潤", pos[OP] == 0), ("陽性合併肺浸潤", pos[OP] == 1)):
    g = pos[m]; a = sub_auc(g, neg_all); w = len(g) / len(pos)
    rows.append({"切法": "陽性：合併肺浸潤", "組": nm, "佔比": w, "子群AUROC": a, "佔缺口": w * (1 - a) / (1 - auc0)})
unm = neg_all.neg_type == "unmentioned"; iso = neg_all[iso_cols].fillna(0).sum(1) == 0
for nm, m in (("absent 整體正常句", neg_all.neg_type == "absent_整體正常句"),
              ("unmentioned 無其他肺病", unm & iso),
              ("unmentioned 有肺浸潤", unm & (neg_all[OP] == 1)),
              ("unmentioned 無肺浸潤、有肋膜積液", unm & (neg_all[OP] == 0) & (neg_all[PE] == 1)),
              ("unmentioned 其他肺病（無肺浸潤、無積液）", unm & ~iso & (neg_all[OP] == 0) & (neg_all[PE] == 0)),
              ("absent 明確否認", neg_all.neg_type == "absent_明確否認")):
    g = neg_all[m]
    if len(g) == 0:
        continue
    a = sub_auc(pos, g); w = len(g) / len(neg_all)
    rows.append({"切法": "陰性組", "組": nm, "佔比": w, "子群AUROC": a, "佔缺口": w * (1 - a) / (1 - auc0)})
G = pd.DataFrame(rows); G.to_csv(T + "q7_gap_decomposition.csv", index=False); print(G.to_string(), flush=True)

json.dump({k: (float(v) if isinstance(v, (np.floating, float, int, np.integer)) else v) for k, v in OUT.items()},
          open(FA + "/work/analyze_out.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: (round(float(v), 4) if isinstance(v, (np.floating, float)) else v) for k, v in OUT.items()}, ensure_ascii=False, indent=1))
