"""Q0–Q5, Q7 of the 支氣管擴張 analysis on work/master.pkl (train OOF main, dev direction only).  Labels are never changed."""
import sys, json, re
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/bronchiectasis_analysis/src")
from ba_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
P = "peribronchial_thickening"
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()
OUT = {}
OTHER_LUNG = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]


def am(d, ycol="y", s="s"):
    d = d[d[ycol].notna()]
    return matched_auc(d[ycol].values, d[s].values, d.age.values)


def A(d, ycol="y", s="s"):
    d = d[d[ycol].notna()]
    return auroc(d[ycol].values, d[s].values)

# ---------------- Q0 ranking (all 18), CI and bx−pbt difference
rows = []
for f in FINDINGS:
    rows.append(dict(finding=f, zh=ZH[f], oof=A(tr, "y_" + f, "s_" + f), dev=A(dv, "y_" + f, "s_" + f),
                     oof_agem=am(tr, "y_" + f, "s_" + f), dev_agem=am(dv, "y_" + f, "s_" + f),
                     oof_uncal=A(tr, "y_" + f, "u_" + f), dev_uncal=A(dv, "y_" + f, "u_" + f),
                     oof_ref=A(tr, "y_" + f, "r_" + f), dev_ref=A(dv, "y_" + f, "r_" + f),
                     prev_train=tr["y_" + f].mean(), npos_train=int(tr["y_" + f].sum()), npos_dev=int(dv["y_" + f].sum())))
R = pd.DataFrame(rows).sort_values("oof")
R["rank_oof"] = R.oof.rank().astype(int); R["rank_dev"] = R.dev.rank().astype(int)
R["rank_oof_agem"] = R.oof_agem.rank().astype(int)
R.to_csv(T + "q0_ranking.csv", index=False)
print(R.to_string(), flush=True)

TRIO = ["bronchiectasis", P, "atelectasis"]
ci_rows = []
for nm, d in (("OOF", tr), ("dev", dv)):
    W = boot_counts(d.patient_id.values, 1000, seed=1)
    vals = {}
    for f in TRIO:
        ok = d["y_" + f].notna().values
        vals[f] = np.array([auroc(d["y_" + f].values[ok], d["s_" + f].values[ok], w[ok]) for w in W])
    for f in TRIO:
        ci_rows.append(dict(set=nm, comparison=ZH[f], auc=A(d, "y_" + f, "s_" + f), lo=np.percentile(vals[f], 2.5),
                            hi=np.percentile(vals[f], 97.5)))
    for a, b in ((F, P), (F, "atelectasis")):
        dd = vals[a] - vals[b]
        ci_rows.append(dict(set=nm, comparison=f"{ZH[a]} − {ZH[b]}", auc=A(d, "y_" + a, "s_" + a) - A(d, "y_" + b, "s_" + b),
                            lo=np.percentile(dd, 2.5), hi=np.percentile(dd, 97.5), p_a_lower=float((dd < 0).mean())))
CI = pd.DataFrame(ci_rows); CI.to_csv(T + "q0_third_place_bootstrap.csv", index=False)
print(CI.to_string(), flush=True)

# ---------------- Q1 positive composition
neg_all = tr[tr.y == 0]; blank = tr[tr.neg_type == "absent_整體正常句"]
dneg = dv[dv.y == 0]


def sub_auc(pos, neg):
    d = pd.concat([pos, neg]); return auroc(d.y.values, d.s.values)


def sub_am(pos, neg):
    d = pd.concat([pos, neg]); return matched_auc(d.y.values, d.s.values, d.age.values)


ZHG = {"traction": "牽引性（traction）", "cystic": "囊狀／曲張（cystic／varicose）", "cyl": "圓柱狀（cylindrical）",
       "bronchiolect": "細支氣管擴張（bronchiolectasis）", "generic": "bronchiectasis／bronchiectatic 泛稱",
       "ectasia": "bronchial ectasia 慣用句（多為 diffuse mild）", "dilat": "支氣管擴大／ectatic 描述", "other": "其他"}
pos = tr[tr.y == 1]; dpos = dv[dv.y == 1]


def prow(name, g, dg):
    a = g.age
    return {"子群": name, "n": len(g), "佔陽性": len(g) / len(pos), "年齡中位數": a.median(), "IQR": f"{a.quantile(.25):.0f}–{a.quantile(.75):.0f}",
            "<40歲": (a < 40).mean(), "雙側": (g.side == "bilateral").mean(), "≥3葉": (g.nlobes >= 3).mean(),
            "輕度字眼": g.mild.mean(), "合併支氣管周圍增厚": g["y_" + P].mean(), "合併纖維化後遺症": g.y_pulmonary_fibrotic_sequela.mean(),
            "合併肺氣腫": g.y_emphysema.mean(), "AUROC_對全部陰性": sub_auc(g, neg_all), "AUROC_對整體正常句": sub_auc(g, blank),
            "年齡配對_對全部陰性": sub_am(g, neg_all), "dev_n": len(dg), "dev_AUROC": sub_auc(dg, dneg) if len(dg) >= 20 else np.nan}


rows = [prow(ZHG[k], pos[pos.grp == k], dpos[dpos.grp == k]) for k in ZHG if (pos.grp == k).sum() > 0]
rows.append(prow("全部陽性", pos, dpos))
Q1 = pd.DataFrame(rows); Q1.to_csv(T + "q1_positive_groups.csv", index=False)
print(Q1.to_string(), flush=True)

strata = []
for col, vals in (("sev", None), ("side", None), ("dtype", None)):
    for v in pos[col].value_counts().index:
        g = pos[pos[col] == v]; dg = dpos[dpos[col] == v]
        strata.append({"變項": col, "值": v, "n": len(g), "AUROC": sub_auc(g, neg_all), "年齡配對": sub_am(g, neg_all),
                       "年齡中位數": g.age.median(), "dev_n": len(dg), "dev_AUROC": sub_auc(dg, dneg) if len(dg) >= 20 else np.nan})
for lab_, m in (("1 葉", pos.nlobes == 1), ("2 葉", pos.nlobes == 2), ("≥3 葉", pos.nlobes >= 3), ("未寫葉", pos.nlobes == 0),
                ("只寫下葉／基底", pos.loc_lower & ~pos.loc_upper & ~pos.loc_middle), ("只寫上葉", pos.loc_upper & ~pos.loc_lower),
                ("寫中葉／舌葉", pos.loc_middle), ("報告提黏液栓／分泌物", pos.mucus), ("報告提樹芽／小葉中心", pos.tib)):
    g = pos[m]
    dm = {"1 葉": dpos.nlobes == 1, "2 葉": dpos.nlobes == 2, "≥3 葉": dpos.nlobes >= 3, "未寫葉": dpos.nlobes == 0,
          "只寫下葉／基底": dpos.loc_lower & ~dpos.loc_upper & ~dpos.loc_middle, "只寫上葉": dpos.loc_upper & ~dpos.loc_lower,
          "寫中葉／舌葉": dpos.loc_middle, "報告提黏液栓／分泌物": dpos.mucus, "報告提樹芽／小葉中心": dpos.tib}[lab_]
    dg = dpos[dm]
    strata.append({"變項": "範圍／位置", "值": lab_, "n": len(g), "AUROC": sub_auc(g, neg_all), "年齡配對": sub_am(g, neg_all),
                   "年齡中位數": g.age.median(), "dev_n": len(dg), "dev_AUROC": sub_auc(dg, dneg) if len(dg) >= 20 else np.nan})
Q1s = pd.DataFrame(strata); Q1s.to_csv(T + "q1_positive_strata.csv", index=False)
print(Q1s.to_string(), flush=True)
lob = pd.Series([l for s in pos.lobes for l in s.split(",") if l]).value_counts()
lob.to_csv(T + "q1_lobe_counts.csv")
print(lob, flush=True)

# ---------------- Q2 negative composition + co-findings
def co_row(name, g):
    r = {"組": name, "n": len(g), "年齡中位數": g.age.median(), "<40歲": (g.age < 40).mean(), "≥60歲": (g.age >= 60).mean()}
    for f in OTHER_LUNG:
        r[ZH[f]] = g["y_" + f].mean()
    r["任一其他肺部病變"] = (g[["y_" + f for f in OTHER_LUNG]].fillna(0).sum(1) > 0).mean()
    r["平均其他肺部病變數"] = g[["y_" + f for f in OTHER_LUNG]].fillna(0).sum(1).mean()
    r["平均分數"] = g.s.mean()
    return r


rows = [co_row("陽性", pos), co_row("absent 明確否認", tr[tr.neg_type == "absent_明確否認"]),
        co_row("absent 整體正常句", blank), co_row("unmentioned <60", tr[(tr.neg_type == "unmentioned") & (tr.age < 60)]),
        co_row("unmentioned ≥60", tr[(tr.neg_type == "unmentioned") & (tr.age >= 60)]), co_row("uncertain", tr[tr.status == "uncertain"])]
Q2 = pd.DataFrame(rows); Q2.to_csv(T + "q2_negative_groups.csv", index=False)
print(Q2.to_string(), flush=True)
ex = tr[tr.neg_type == "absent_明確否認"].quotes.value_counts().head(15)
print("explicit denial quotes:\n", ex, flush=True)
blank_q = blank.quotes.value_counts().head(10); print(blank_q, flush=True)
# keyword hits in negatives
kn = tr[(tr.y == 0) & (tr.rep_kw != "")][["rep_kw", "quotes", "status", "s", "age", "y_pulmonary_fibrotic_sequela", "y_" + P]]
kn.to_csv(FA + "/work/neg_kw_sentences.csv")
OUT["neg_kw_n"] = len(kn); OUT["neg_n"] = int((tr.y == 0).sum())
OUT["neg_kw_mean_score"] = kn.s.mean(); OUT["neg_mean_score"] = neg_all.s.mean(); OUT["pos_mean_score"] = pos.s.mean()
OUT["neg_kw_auc_pos_vs_kw"] = sub_auc(pos, tr.loc[kn.index])
print("neg with non-negated bx keyword:", len(kn), flush=True)

# ---------------- Q3 co-occurrence and proxy AUROCs
rows = []
iso_cols = ["y_" + f for f in OTHER_LUNG]
for f in FINDINGS:
    if f == F:
        continue
    yo = tr["y_" + f]
    a = pos["y_" + f].mean(); b = neg_all["y_" + f].mean()
    orr = (a / (1 - a)) / (b / (1 - b)) if 0 < a < 1 and 0 < b < 1 else np.nan
    w1 = tr[yo == 1]; w0 = tr[yo == 0]
    rows.append({"其他疾病": ZH[f], "陽性中盛行率": a, "陰性中盛行率": b, "整體正常句中盛行率": blank["y_" + f].mean(), "勝算比": orr,
                 "該病分數預測支擴_AUROC": A(tr, "y", "s_" + f), "該病標籤預測支擴_AUROC": A(tr.assign(z=tr["y_" + f].fillna(0)), "y", "z"),
                 "支擴AUROC_該病陽性內": A(w1), "支擴AUROC_該病陰性內": A(w0), "n_該病陽性": len(w1), "支擴陽性_該病陽性內": int(w1.y.sum())})
Q3 = pd.DataFrame(rows).sort_values("勝算比", ascending=False); Q3.to_csv(T + "q3_cooccurrence.csv", index=False)
print(Q3.to_string(), flush=True)

# label-only ceiling: other 17 TRUE labels (+age, sex) -> bx, CV by fold
def cv_lr(X, y, folds, Xd=None, C=1.0):
    oof = np.full(len(y), np.nan)
    for k in sorted(np.unique(folds)):
        m = folds == k
        lr = LogisticRegression(C=C, max_iter=2000).fit(X[~m], y[~m]); oof[m] = lr.predict_proba(X[m])[:, 1]
    lr = LogisticRegression(C=C, max_iter=2000).fit(X, y)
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
o, d = cv_lr(np.c_[Xl, agez(trm)], ylab, fold, np.c_[Xld, agez(dvm)]); addres("其他 17 類真實標籤＋年齡性別", o, d)
o, d = cv_lr(agez(trm), ylab, fold, agez(dvm)); addres("只用年齡＋性別", o, d)
Xs = logit(trm[["s_" + f for f in oth]].values); Xsd = logit(dvm[["s_" + f for f in oth]].values)
o, d = cv_lr(Xs, ylab, fold, Xsd); addres("其他 17 類模型分數（不含支擴分數）", o, d)
o, d = cv_lr(np.c_[Xs, logit(trm.s.values)], ylab, fold, np.c_[Xsd, logit(dvm.s.values)]); addres("支擴分數＋其他 17 類分數", o, d)
addres("現行最佳（支擴分數）", trm.s.values, dvm.s.values)
Q3b = pd.DataFrame(res); Q3b.to_csv(T + "q3_proxy_models.csv", index=False)
print(Q3b.to_string(), flush=True)

# isolated definitions
iso_pos = pos[pos[iso_cols].fillna(0).sum(1) == 0]; iso_neg = neg_all[neg_all[iso_cols].fillna(0).sum(1) == 0]
OUT["iso_pos_n"] = len(iso_pos); OUT["iso_neg_n"] = len(iso_neg)
OUT["iso_auc"] = sub_auc(iso_pos, iso_neg); OUT["iso_vs_all_auc"] = sub_auc(iso_pos, neg_all)
OUT["iso_am"] = sub_am(iso_pos, iso_neg)
OUT["pbt_given_bx"] = pos["y_" + P].mean(); OUT["bx_given_pbt"] = tr[tr["y_" + P] == 1].y.mean()

# ---------------- Q4 age
rows = []
for nm, g in (("陽性", pos), ("牽引性", pos[pos.grp == "traction"]), ("非牽引性陽性", pos[pos.grp != "traction"]),
              ("absent 整體正常句", blank), ("absent 明確否認", tr[tr.neg_type == "absent_明確否認"]), ("unmentioned", tr[tr.neg_type == "unmentioned"])):
    rows.append({"組": nm, "n": len(g), "年齡中位數": g.age.median(), "IQR": f"{g.age.quantile(.25):.0f}–{g.age.quantile(.75):.0f}",
                 "<40歲": (g.age < 40).mean(), "≥75歲": (g.age >= 75).mean(), "男性": (g.sex == "M").mean()})
pd.DataFrame(rows).to_csv(T + "q4_age_by_group.csv", index=False)
rows = []
for lo, hi, lab_ in zip(AGE_BINS[:-1], AGE_BINS[1:], AGE_LAB):
    g = tr[(tr.age >= lo) & (tr.age < hi)]; gd = dv[(dv.age >= lo) & (dv.age < hi)]
    rows.append({"年齡層": lab_, "n": len(g), "陽性率": g.y.mean(), "AUROC": A(g), "dev_n": len(gd), "dev_AUROC": A(gd)})
Q4 = pd.DataFrame(rows); Q4.to_csv(T + "q4_age_strata.csv", index=False); print(Q4.to_string(), flush=True)
OUT["age_only_auc"] = auroc(trm.y.values, trm.age.fillna(trm.age.median()).values)
OUT["oof"] = A(trm); OUT["oof_am"] = am(trm); OUT["oof_strat"] = strat_auc(trm.y.values, trm.s.values, trm.age.values)
OUT["dev"] = A(dvm); OUT["dev_am"] = am(dvm)
OUT["spearman_score_age_neg"] = neg_all[["s", "age"]].corr("spearman").iloc[0, 1]
OUT["spearman_score_age_pos"] = pos[["s", "age"]].corr("spearman").iloc[0, 1]
# pair decomposition by age difference
pa = pos.age.values; na_ = neg_all.age.values; ps = pos.s.values; ns = neg_all.s.values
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

# ---------------- Q5 error analysis at specificity .80 (train OOF)
t80 = np.quantile(neg_all.s, .80); OUT["t_spec80"] = float(t80); OUT["sens_at_spec80"] = float((pos.s >= t80).mean())
tr["fn"] = (tr.y == 1) & (tr.s < t80); tr["fp"] = (tr.y == 0) & (tr.s >= t80)
pos = tr[tr.y == 1]; neg_all = tr[tr.y == 0]
rows = []
for col in ["grp", "sev", "side", "neg_type"]:
    base = pos if col != "neg_type" else neg_all
    rate = "fn" if col != "neg_type" else "fp"
    for v, g in base.groupby(col):
        rows.append({"變項": col, "值": ZHG.get(v, v), "n": len(g), ("漏判率FN" if rate == "fn" else "誤判率FP"): g[rate].mean()})
for nm, g in (("1 葉", pos[pos.nlobes == 1]), ("≥3 葉", pos[pos.nlobes >= 3]), ("<40 歲陽性", pos[pos.age < 40]), ("≥60 歲陽性", pos[pos.age >= 60]),
              ("陽性合併支氣管周圍增厚", pos[pos["y_" + P] == 1]), ("陽性無支氣管周圍增厚", pos[pos["y_" + P] == 0]),
              ("陽性合併纖維化後遺症", pos[pos.y_pulmonary_fibrotic_sequela == 1]), ("陽性無任何其他肺部病變", iso_pos.assign(fn=tr.loc[iso_pos.index, "fn"]))):
    rows.append({"變項": "陽性特徵", "值": nm, "n": len(g), "漏判率FN": g.fn.mean()})
for nm, g in (("陰性 <40", neg_all[neg_all.age < 40]), ("陰性 ≥60", neg_all[neg_all.age >= 60]), ("陰性 ≥75", neg_all[neg_all.age >= 75]),
              ("陰性合併支氣管周圍增厚", neg_all[neg_all["y_" + P] == 1]), ("陰性合併纖維化後遺症", neg_all[neg_all.y_pulmonary_fibrotic_sequela == 1]),
              ("陰性合併肺氣腫", neg_all[neg_all.y_emphysema == 1]), ("陰性合併肺浸潤", neg_all[neg_all.y_lung_opacity == 1]),
              ("陰性合併肺塌陷", neg_all[neg_all.y_atelectasis == 1]), ("陰性合併馬賽克", neg_all[neg_all.y_mosaic_attenuation_pattern == 1]),
              ("陰性無任何其他肺部病變", neg_all[neg_all[iso_cols].fillna(0).sum(1) == 0]), ("陰性報告有未否定支擴字眼", neg_all[neg_all.rep_kw != ""])):
    rows.append({"變項": "陰性特徵", "值": nm, "n": len(g), "誤判率FP": g.fp.mean()})
Q5 = pd.DataFrame(rows); Q5.to_csv(T + "q5_error_rates.csv", index=False); print(Q5.to_string(), flush=True)
# FP composition
fp = neg_all[neg_all.fp]; fn = pos[pos.fn]
comp = {"FP_n": len(fp), "FP_age_median": fp.age.median(), "FP_≥60": (fp.age >= 60).mean(),
        "FP_pbt": fp["y_" + P].mean(), "FP_fib": fp.y_pulmonary_fibrotic_sequela.mean(), "FP_emph": fp.y_emphysema.mean(),
        "FP_opac": fp.y_lung_opacity.mean(), "FP_no_other_lung": (fp[iso_cols].fillna(0).sum(1) == 0).mean(),
        "FP_unmentioned": (fp.neg_type == "unmentioned").mean(), "FN_n": len(fn), "FN_age_median": fn.age.median(),
        "FN_<40": (fn.age < 40).mean(), "FN_mild": fn.mild.mean(), "FN_1lobe": (fn.nlobes == 1).mean(), "FN_no_other_lung": (fn[iso_cols].fillna(0).sum(1) == 0).mean(),
        "TP_age_median": pos[~pos.fn].age.median(), "TP_mild": pos[~pos.fn].mild.mean(), "TP_1lobe": (pos[~pos.fn].nlobes == 1).mean()}
OUT.update(comp)
# audit samples (seeded) for manual reading
rng = np.random.default_rng(20261118)
def samp(d, n):
    return d.iloc[rng.choice(len(d), min(n, len(d)), replace=False)] if len(d) else d
cols = ["status", "s", "age", "quotes", "rep_kw", "p_quotes", "kernel", "zsp", "findings", "impression"]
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
    rows.append({"kernel": k, "vendor": g.vendor.mode()[0], "n": len(g), "陽性率": g.y.mean(), "AUROC": A(g), "年齡配對": am(g),
                 "年齡中位數": g.age.median()})
tr["zbin"] = pd.cut(tr.zsp, [0, .8, 1.01, 1.3, 1.6, 10], labels=["≤0.8", "0.8–1.0", "1.0–1.3", "1.3–1.6", ">1.6"])
for k, g in tr.groupby("zbin", observed=True):
    rows.append({"kernel": "z 間距 " + str(k), "n": len(g), "陽性率": g.y.mean(), "AUROC": A(g), "年齡配對": am(g), "年齡中位數": g.age.median()})
Q6k = pd.DataFrame(rows); Q6k.to_csv(T + "q6_by_kernel_slice.csv", index=False); print(Q6k.to_string(), flush=True)

# ---------------- Q7 clean definitions + gap decomposition
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()
def defs(d):
    p = d.y == 1; n = d.y == 0; iso = d[iso_cols].fillna(0).sum(1) == 0
    nonmild = p & ~(d.mild & ~d.severe)
    clear = p & ((d.nlobes >= 2) | (d.side == "bilateral") | d.severe | d.grp.isin(["cystic", "traction"]))
    return {
        "D0 目前標籤（陽性 對 absent＋unmentioned）": (p, n),
        "D1 陽性 對 absent（全部）": (p, d.status == "absent"),
        "D1b 陽性 對 整體正常句": (p, d.neg_type == "absent_整體正常句"),
        "D1c 陽性 對 unmentioned": (p, d.neg_type == "unmentioned"),
        "D1d 陽性 對 明確否認支擴": (p, d.neg_type == "absent_明確否認"),
        "D2 非牽引性陽性 對 全部陰性": (p & (d.grp != "traction"), n),
        "D2b 牽引性陽性 對 全部陰性": (p & (d.grp == "traction"), n),
        "D3 排除輕度字眼陽性 對 全部陰性": (nonmild, n),
        "D4 明確支擴（≥2 葉／雙側／重度字眼／囊狀／牽引）對 全部陰性": (clear, n),
        "D4b 明確支擴 對 整體正常句": (clear, d.neg_type == "absent_整體正常句"),
        "D5 單純支擴（無其他肺病）對 無其他肺病陰性": (p & iso, n & iso),
        "D6 陽性 對 無支氣管周圍增厚的陰性": (p, n & (d["y_" + P] == 0)),
        "D6b 陽性 對 有支氣管周圍增厚的陰性": (p, n & (d["y_" + P] == 1)),
        "D7 陽性 對 無纖維化後遺症的陰性": (p, n & (d.y_pulmonary_fibrotic_sequela == 0)),
        "D8 支擴或支氣管周圍增厚（合併氣道病）對 兩者皆陰": (p | (d["y_" + P] == 1), n & (d["y_" + P] == 0)),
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
    if k.startswith("D8"):
        # D8 with the max of bx and pbt scores
        tr["_m"] = np.maximum(tr.s, tr["s_" + P]); dv["_m"] = np.maximum(dv.s, dv["s_" + P])
        a, b, _, _ = sc_def(tr, *Dt[k], s="_m"); c, e, _, _ = sc_def(dv, *Dd[k], s="_m")
        rows.append({"定義": k + "（分數取兩者最大）", "OOF n（陽／陰）": f"{npos}／{nneg}", "OOF": a, "CI": "", "OOF年齡配對": b,
                     "dev n（陽／陰）": f"{dp}／{dn}", "dev": c, "dev年齡配對": e})
Q7 = pd.DataFrame(rows); Q7.to_csv(T + "q7_clean_definitions.csv", index=False); print(Q7.to_string(), flush=True)

# gap decomposition by positive subgroup and by negative group
pos = tr[tr.y == 1]; neg_all = tr[tr.y == 0]; auc0 = A(tr)
rows = []
for k in ZHG:
    g = pos[pos.grp == k]
    if len(g) == 0:
        continue
    a = sub_auc(g, neg_all); w = len(g) / len(pos)
    rows.append({"切法": "陽性子群", "組": ZHG[k], "佔比": w, "子群AUROC": a, "佔缺口": w * (1 - a) / (1 - auc0)})
for nm, g in (("absent 整體正常句", neg_all[neg_all.neg_type == "absent_整體正常句"]), ("absent 明確否認", neg_all[neg_all.neg_type == "absent_明確否認"]),
              ("unmentioned 無其他肺病", neg_all[(neg_all.neg_type == "unmentioned") & (neg_all[iso_cols].fillna(0).sum(1) == 0)]),
              ("unmentioned 有支氣管周圍增厚", neg_all[(neg_all.neg_type == "unmentioned") & (neg_all["y_" + P] == 1)]),
              ("unmentioned 有纖維化（無支氣管周圍增厚）", neg_all[(neg_all.neg_type == "unmentioned") & (neg_all["y_" + P] == 0) & (neg_all.y_pulmonary_fibrotic_sequela == 1)]),
              ("unmentioned 其他肺病", neg_all[(neg_all.neg_type == "unmentioned") & (neg_all[iso_cols].fillna(0).sum(1) > 0) & (neg_all["y_" + P] == 0) & (neg_all.y_pulmonary_fibrotic_sequela == 0)])):
    a = sub_auc(pos, g); w = len(g) / len(neg_all)
    rows.append({"切法": "陰性組", "組": nm, "佔比": w, "子群AUROC": a, "佔缺口": w * (1 - a) / (1 - auc0)})
G = pd.DataFrame(rows); G.to_csv(T + "q7_gap_decomposition.csv", index=False); print(G.to_string(), flush=True)

json.dump({k: (float(v) if isinstance(v, (np.floating, float, int, np.integer)) else v) for k, v in OUT.items()},
          open(FA + "/work/analyze_out.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: (round(float(v), 4) if isinstance(v, (np.floating, float)) else v) for k, v in OUT.items()}, ensure_ascii=False, indent=1))
