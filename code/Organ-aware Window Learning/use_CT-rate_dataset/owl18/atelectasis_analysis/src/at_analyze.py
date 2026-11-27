"""Q0–Q7 (except quant) of the 肺塌陷 (atelectasis) analysis on work/master.pkl (train OOF main, dev direction only).
Labels are never changed.  Writes tables/q*.csv, work/analyze_out.json, work/audit_pool.csv, work/neg_kw_sentences.csv"""
import sys, json, re
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/src")
from at_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
PE = "pleural_effusion"; FIB = "pulmonary_fibrotic_sequela"
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()
OUT = {}
OTHER_LUNG = [f for f in LUNG10 + [FIB] if f != F]
iso_cols = ["y_" + f for f in OTHER_LUNG]


def am(d, ycol="y", s="s"):
    d = d[d[ycol].notna()]
    return matched_auc(d[ycol].values, d[s].values, d.age.values)


def A(d, ycol="y", s="s"):
    d = d[d[ycol].notna()]
    return auroc(d[ycol].values, d[s].values)

# ---------------- Q0 ranking (all 18) + age effect for every finding
rows = []
for f in FINDINGS:
    t = tr[tr["y_" + f].notna()]
    rows.append(dict(finding=f, zh=ZH[f], oof=A(tr, "y_" + f, "s_" + f), dev=A(dv, "y_" + f, "s_" + f),
                     oof_agem=am(tr, "y_" + f, "s_" + f), dev_agem=am(dv, "y_" + f, "s_" + f),
                     oof_uncal=A(tr, "y_" + f, "u_" + f), dev_uncal=A(dv, "y_" + f, "u_" + f),
                     oof_ref=A(tr, "y_" + f, "r_" + f), dev_ref=A(dv, "y_" + f, "r_" + f),
                     age_only_oof=auroc(t["y_" + f].values, t.age.fillna(t.age.median()).values),
                     age_med_pos=t[t["y_" + f] == 1].age.median(), age_med_neg=t[t["y_" + f] == 0].age.median(),
                     prev_train=tr["y_" + f].mean(), npos_train=int(tr["y_" + f].sum()), npos_dev=int(dv["y_" + f].sum())))
R = pd.DataFrame(rows).sort_values("oof")
R["drop_unmatched_to_matched"] = R.oof - R.oof_agem
R["age_share_of_signal"] = R.drop_unmatched_to_matched / (R.oof - .5)
R["rank_oof"] = R.oof.rank().astype(int); R["rank_dev"] = R.dev.rank().astype(int)
R["rank_oof_agem"] = R.oof_agem.rank().astype(int)
R.to_csv(T + "q0_ranking.csv", index=False)
print(R.to_string(), flush=True)

NB = ["bronchiectasis", F, "peribronchial_thickening", "emphysema"]
ci_rows = []
for nm, d in (("OOF", tr), ("dev", dv)):
    W = boot_counts(d.patient_id.values, 1000, seed=1)
    vals = {}; valsm = {}
    for f in NB:
        ok = d["y_" + f].notna().values
        vals[f] = np.array([auroc(d["y_" + f].values[ok], d["s_" + f].values[ok], w[ok]) for w in W])
    for f in NB:
        ci_rows.append(dict(set=nm, comparison=ZH[f], auc=A(d, "y_" + f, "s_" + f), lo=np.percentile(vals[f], 2.5),
                            hi=np.percentile(vals[f], 97.5)))
    for b in ("bronchiectasis", "peribronchial_thickening", "emphysema"):
        dd = vals[F] - vals[b]
        ci_rows.append(dict(set=nm, comparison=f"{ZH[F]} − {ZH[b]}", auc=A(d, "y_" + F, "s_" + F) - A(d, "y_" + b, "s_" + b),
                            lo=np.percentile(dd, 2.5), hi=np.percentile(dd, 97.5), p_a_lower=float((dd < 0).mean())))
CI = pd.DataFrame(ci_rows); CI.to_csv(T + "q0_fourth_place_bootstrap.csv", index=False)
print(CI.to_string(), flush=True)
# age-matched CI for atelectasis (patient bootstrap, 200 reps; matched_auc is slow)
rng = np.random.default_rng(3)
pids = tr.patient_id.unique(); trm_ = tr[tr.y.notna()]
g_idx = trm_.groupby("patient_id").indices
bs = []
for b in range(200):
    pick = rng.choice(pids, len(pids))
    ix = np.concatenate([g_idx[p] for p in pick if p in g_idx])
    dd = trm_.iloc[ix]; bs.append(matched_auc(dd.y.values, dd.s.values, dd.age.values))
OUT["oof_am_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
print("age-matched OOF CI", OUT["oof_am_ci"], flush=True)

# ---------------- Q1 positive composition
neg_all = tr[tr.y == 0]; blank = tr[tr.neg_type == "absent_整體正常句"]
dneg = dv[dv.y == 0]


def sub_auc(pos, neg, s="s"):
    d = pd.concat([pos, neg]); return auroc(d.y.values, d[s].values)


def sub_am(pos, neg, s="s"):
    d = pd.concat([pos, neg]); return matched_auc(d.y.values, d[s].values, d.age.values)


ZHG = {"lobar": "肺葉性／節段性塌陷", "obstruct": "阻塞性", "compress": "被動性／壓迫性", "fibroatel": "纖維性塌陷（fibroatelectatic／sequela）",
       "dependent": "重力依賴性／低通氣", "plate": "盤狀／板狀（plate／discoid／band）", "linear": "線狀（linear）",
       "subseg": "亞節段（subsegmental）", "generic": "「atelectasis／atelectatic changes」泛稱", "other": "其他"}
pos = tr[tr.y == 1]; dpos = dv[dv.y == 1]


def prow(name, g, dg):
    a = g.age
    return {"子群": name, "n": len(g), "佔陽性": len(g) / len(pos), "年齡中位數": a.median(), "IQR": f"{a.quantile(.25):.0f}–{a.quantile(.75):.0f}",
            "<40歲": (a < 40).mean(), "雙側": (g.side == "bilateral").mean(), "≥3葉": (g.nlobes >= 3).mean(),
            "輕度字眼": g.mild.mean(), "probable": (g.status == "probable").mean(), "合併肋膜積液": g["y_" + PE].mean(),
            "合併纖維化後遺症": g["y_" + FIB].mean(), "合併實質化": g.y_consolidation.mean(), "合併肺浸潤": g.y_lung_opacity.mean(),
            "AUROC_對全部陰性": sub_auc(g, neg_all), "AUROC_對整體正常句": sub_auc(g, blank),
            "年齡配對_對全部陰性": sub_am(g, neg_all), "dev_n": len(dg), "dev_AUROC": sub_auc(dg, dneg) if len(dg) >= 20 else np.nan}


rows = [prow(ZHG[k], pos[pos.grp == k], dpos[dpos.grp == k]) for k in ZHG if (pos.grp == k).sum() > 0]
rows.append(prow("全部陽性", pos, dpos))
Q1 = pd.DataFrame(rows); Q1.to_csv(T + "q1_positive_groups.csv", index=False)
print(Q1.to_string(), flush=True)

strata = []
for col in ("sev", "side", "dtype", "status"):
    for v in pos[col].value_counts().index:
        g = pos[pos[col] == v]; dg = dpos[dpos[col] == v]
        strata.append({"變項": col, "值": v, "n": len(g), "AUROC": sub_auc(g, neg_all), "年齡配對": sub_am(g, neg_all),
                       "年齡中位數": g.age.median(), "dev_n": len(dg), "dev_AUROC": sub_auc(dg, dneg) if len(dg) >= 20 else np.nan})


def masks(d):
    return {"1 葉": d.nlobes == 1, "2 葉": d.nlobes == 2, "≥3 葉": d.nlobes >= 3, "未寫葉": d.nlobes == 0,
            "只在下葉／基底": d.loc_lower & ~d.loc_upper & ~d.loc_middle, "只在上葉": d.loc_upper & ~d.loc_lower & ~d.loc_middle,
            "只在中葉／舌葉": d.lingula_rml_only, "合併肋膜積液": d["y_" + PE] == 1, "無肋膜積液": d["y_" + PE] == 0,
            "合併中量以上積液": d.pe_amount.isin(["moderate", "large"]), "合併實質化": d.y_consolidation == 1,
            "合併纖維化後遺症": d["y_" + FIB] == 1, "報告提腫瘤／惡性": d.rep_mass, "報告提術後": d.rep_postop,
            "報告提氣胸": d.rep_pneumothorax, "報告提橫膈上抬": d.rep_elevated_diaphragm,
            "單純肺塌陷（無其他肺病）": d[iso_cols].fillna(0).sum(1) == 0}


mp, md_ = masks(pos), masks(dpos)
for k in mp:
    g = pos[mp[k]]; dg = dpos[md_[k]]
    strata.append({"變項": "範圍／位置／脈絡", "值": k, "n": len(g), "AUROC": sub_auc(g, neg_all), "年齡配對": sub_am(g, neg_all) if len(g) > 30 else np.nan,
                   "年齡中位數": g.age.median(), "dev_n": len(dg), "dev_AUROC": sub_auc(dg, dneg) if len(dg) >= 20 else np.nan})
Q1s = pd.DataFrame(strata); Q1s.to_csv(T + "q1_positive_strata.csv", index=False)
print(Q1s.to_string(), flush=True)
lob = pd.Series([l for s in pos.lobes for l in s.split(",") if l]).value_counts()
lob.to_csv(T + "q1_lobe_counts.csv"); print(lob, flush=True)
OUT["lobe_pos_frac"] = {k: float(v / len(pos)) for k, v in lob.items()}

# ---------------- Q2 negative composition + subgroup AUROC on negatives
def co_row(name, g, posref=pos):
    r = {"組": name, "n": len(g), "年齡中位數": g.age.median(), "<40歲": (g.age < 40).mean(), "≥60歲": (g.age >= 60).mean()}
    for f in OTHER_LUNG:
        r[ZH[f]] = g["y_" + f].mean()
    r["任一其他肺部病變"] = (g[iso_cols].fillna(0).sum(1) > 0).mean()
    r["平均其他肺部病變數"] = g[iso_cols].fillna(0).sum(1).mean()
    r["平均分數"] = g.s.mean()
    if name != "陽性" and len(g) and g.y.notna().all() and (g.y == 0).all():
        r["全部陽性對此組_AUROC"] = sub_auc(posref, g)
        r["全部陽性對此組_年齡配對"] = sub_am(posref, g) if len(g) > 30 else np.nan
    return r


un = tr.neg_type == "unmentioned"; isoneg = tr[iso_cols].fillna(0).sum(1) == 0
rows = [co_row("陽性", pos), co_row("absent 明確否認", tr[tr.neg_type == "absent_明確否認"]),
        co_row("absent 整體正常句", blank), co_row("unmentioned <40", tr[un & (tr.age < 40)]),
        co_row("unmentioned 40–59", tr[un & (tr.age >= 40) & (tr.age < 60)]), co_row("unmentioned ≥60", tr[un & (tr.age >= 60)]),
        co_row("unmentioned 無其他肺病", tr[un & isoneg]), co_row("unmentioned 有肋膜積液", tr[un & (tr["y_" + PE] == 1)]),
        co_row("unmentioned 有纖維化後遺症", tr[un & (tr["y_" + FIB] == 1)]),
        co_row("unmentioned 有實質化", tr[un & (tr.y_consolidation == 1)]), co_row("unmentioned 有肺浸潤", tr[un & (tr.y_lung_opacity == 1)]),
        co_row("unmentioned 有肺氣腫", tr[un & (tr.y_emphysema == 1)]), co_row("unmentioned 有肺結節", tr[un & (tr.y_lung_nodule == 1)]),
        co_row("unmentioned 報告有灰區字眼（線狀／帶狀密度、低通氣、dependent）", tr[un & (tr.rep_grey != "")]),
        co_row("uncertain（標籤 NaN，不計分）", tr[tr.status == "uncertain"])]
Q2 = pd.DataFrame(rows); Q2.to_csv(T + "q2_negative_groups.csv", index=False)
print(Q2.to_string(), flush=True)
kn = tr[(tr.y == 0) & (tr.rep_kw != "")][["rep_kw", "quotes", "status", "s", "age", "findings", "impression"]]
kn.to_csv(FA + "/work/neg_kw_sentences.csv")
kg = tr[(tr.y == 0) & (tr.rep_grey != "")][["rep_grey", "f_quotes", "status", "s", "age", "y_" + FIB]]
kg.to_csv(FA + "/work/neg_grey_sentences.csv")
OUT["neg_kw_n"] = len(kn); OUT["neg_grey_n"] = len(kg); OUT["neg_n"] = int((tr.y == 0).sum())
OUT["neg_grey_fib_frac"] = float(kg["y_" + FIB].mean())
OUT["neg_grey_mean_score"] = float(kg.s.mean()); OUT["neg_mean_score"] = float(neg_all.s.mean()); OUT["pos_mean_score"] = float(pos.s.mean())
OUT["auc_pos_vs_grey"] = sub_auc(pos, tr.loc[kg.index])
OUT["uncertain_n"] = int((tr.status == "uncertain").sum()); OUT["probable_n"] = int((tr.status == "probable").sum())
OUT["uncertain_mean_score"] = float(tr[tr.status == "uncertain"].s.mean())
OUT["auc_uncertain_vs_neg"] = auroc(np.r_[np.ones((tr.status == "uncertain").sum()), np.zeros(len(neg_all))],
                                    np.r_[tr[tr.status == "uncertain"].s.values, neg_all.s.values])
OUT["auc_pos_vs_uncertain"] = auroc(np.r_[np.ones(len(pos)), np.zeros((tr.status == "uncertain").sum())],
                                    np.r_[pos.s.values, tr[tr.status == "uncertain"].s.values])
print("neg with non-negated atel kw:", len(kn), "grey:", len(kg), flush=True)

# ---------------- Q3 co-occurrence and proxy AUROCs
rows = []
for f in FINDINGS:
    if f == F:
        continue
    yo = tr["y_" + f]
    a = pos["y_" + f].mean(); b = neg_all["y_" + f].mean()
    orr = (a / (1 - a)) / (b / (1 - b)) if 0 < a < 1 and 0 < b < 1 else np.nan
    w1 = tr[yo == 1]; w0 = tr[yo == 0]
    rows.append({"其他疾病": ZH[f], "陽性中盛行率": a, "陰性中盛行率": b, "整體正常句中盛行率": blank["y_" + f].mean(), "勝算比": orr,
                 "該病分數預測肺塌陷_AUROC": A(tr, "y", "s_" + f), "該病標籤預測肺塌陷_AUROC": A(tr.assign(z=tr["y_" + f].fillna(0)), "y", "z"),
                 "肺塌陷AUROC_該病陽性內": A(w1), "肺塌陷AUROC_該病陰性內": A(w0), "n_該病陽性": len(w1), "肺塌陷陽性_該病陽性內": int(w1.y.sum())})
Q3 = pd.DataFrame(rows).sort_values("勝算比", ascending=False); Q3.to_csv(T + "q3_cooccurrence.csv", index=False)
print(Q3.to_string(), flush=True)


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
    return o, d


agez = lambda x: np.c_[(x.age.fillna(50).values - 50) / 15, ((x.age.fillna(50).values - 50) / 15) ** 2, (x.sex == "M").values]
Xl = trm[["y_" + f for f in oth]].fillna(0).values; Xld = dvm[["y_" + f for f in oth]].fillna(0).values
o, d = cv_lr(Xl, ylab, fold, Xld); addres("其他 17 類『真實標籤』（無影像）", o, d)
o, d = cv_lr(np.c_[Xl, agez(trm)], ylab, fold, np.c_[Xld, agez(dvm)]); addres("其他 17 類真實標籤＋年齡性別", o, d)
lungc = ["y_" + f for f in OTHER_LUNG]
o, d = cv_lr(trm[lungc].fillna(0).values, ylab, fold, dvm[lungc].fillna(0).values); addres("其他 10 種肺部真實標籤（無影像）", o, d)
o, d = cv_lr(agez(trm), ylab, fold, agez(dvm)); proxy_age = addres("只用年齡＋性別", o, d)
Xs = logit(trm[["s_" + f for f in oth]].values); Xsd = logit(dvm[["s_" + f for f in oth]].values)
o, d = cv_lr(Xs, ylab, fold, Xsd); addres("其他 17 類模型分數（不含肺塌陷分數）", o, d)
o, d = cv_lr(np.c_[Xs, logit(trm.s.values)], ylab, fold, np.c_[Xsd, logit(dvm.s.values)]); addres("肺塌陷分數＋其他 17 類分數", o, d)
o, d = cv_lr(np.c_[logit(trm.s.values), agez(trm)], ylab, fold, np.c_[logit(dvm.s.values), agez(dvm)]); addres("肺塌陷分數＋年齡性別", o, d)
o, d = cv_lr(np.c_[logit(trm.s.values), Xl], ylab, fold, np.c_[logit(dvm.s.values), Xld]); addres("肺塌陷分數＋其他 17 類真實標籤（oracle，非可部署）", o, d)
addres("現行最佳（肺塌陷分數）", trm.s.values, dvm.s.values)
Q3b = pd.DataFrame(res); Q3b.to_csv(T + "q3_proxy_models.csv", index=False)
print(Q3b.to_string(), flush=True)

# isolated / pairwise contrasts
iso_pos = pos[pos[iso_cols].fillna(0).sum(1) == 0]; iso_neg = neg_all[neg_all[iso_cols].fillna(0).sum(1) == 0]
rows = []
def crow(name, p, n, dp=None, dn=None):
    r = {"比較": name, "n陽": len(p), "n陰": len(n), "AUROC": sub_auc(p, n), "年齡配對": sub_am(p, n) if min(len(p), len(n)) > 30 else np.nan}
    if dp is not None:
        r["dev_n陽"] = len(dp); r["dev_AUROC"] = sub_auc(dp, dn) if len(dp) >= 15 and len(dn) >= 15 else np.nan
    return r


diso_pos = dpos[dpos[iso_cols].fillna(0).sum(1) == 0]; diso_neg = dneg[dneg[iso_cols].fillna(0).sum(1) == 0]
rows.append(crow("單純肺塌陷 對 無其他肺病陰性", iso_pos, iso_neg, diso_pos, diso_neg))
rows.append(crow("單純肺塌陷 對 全部陰性", iso_pos, neg_all, diso_pos, dneg))
rows.append(crow("單純肺塌陷 對 整體正常句", iso_pos, blank))
for f in (PE, FIB, "consolidation", "lung_opacity", "lung_nodule", "emphysema"):
    rows.append(crow(f"全部陽性 對 有{ZH[f]}的陰性", pos, neg_all[neg_all["y_" + f] == 1], dpos, dneg[dneg["y_" + f] == 1]))
    rows.append(crow(f"全部陽性 對 無{ZH[f]}的陰性", pos, neg_all[neg_all["y_" + f] == 0], dpos, dneg[dneg["y_" + f] == 0]))
    rows.append(crow(f"有{ZH[f]}的陽性 對 有{ZH[f]}的陰性", pos[pos["y_" + f] == 1], neg_all[neg_all["y_" + f] == 1],
                     dpos[dpos["y_" + f] == 1], dneg[dneg["y_" + f] == 1]))
    rows.append(crow(f"無{ZH[f]}的陽性 對 無{ZH[f]}的陰性", pos[pos["y_" + f] == 0], neg_all[neg_all["y_" + f] == 0],
                     dpos[dpos["y_" + f] == 0], dneg[dneg["y_" + f] == 0]))
Q3c = pd.DataFrame(rows); Q3c.to_csv(T + "q3_contrasts.csv", index=False); print(Q3c.to_string(), flush=True)
OUT["iso_pos_n"] = len(iso_pos); OUT["iso_neg_n"] = len(iso_neg)
t80 = np.quantile(neg_all.s, .80)
OUT["iso_fn_rate"] = float((iso_pos.s < t80).mean())

# ---------------- Q4 age (main question)
rows = []
for nm, g in (("陽性", pos), ("absent 整體正常句", blank), ("absent 明確否認", tr[tr.neg_type == "absent_明確否認"]),
              ("unmentioned", tr[un]), ("unmentioned 無其他肺病", tr[un & isoneg]), ("uncertain", tr[tr.status == "uncertain"])):
    rows.append({"組": nm, "n": len(g), "年齡中位數": g.age.median(), "IQR": f"{g.age.quantile(.25):.0f}–{g.age.quantile(.75):.0f}",
                 "<40歲": (g.age < 40).mean(), "≥75歲": (g.age >= 75).mean(), "男性": (g.sex == "M").mean(), "平均分數": g.s.mean()})
for k in ZHG:
    g = pos[pos.grp == k]
    if len(g) >= 30:
        rows.append({"組": "陽性：" + ZHG[k], "n": len(g), "年齡中位數": g.age.median(), "IQR": f"{g.age.quantile(.25):.0f}–{g.age.quantile(.75):.0f}",
                     "<40歲": (g.age < 40).mean(), "≥75歲": (g.age >= 75).mean(), "男性": (g.sex == "M").mean(), "平均分數": g.s.mean()})
pd.DataFrame(rows).to_csv(T + "q4_age_by_group.csv", index=False); print(pd.DataFrame(rows).to_string(), flush=True)
rows = []
BINS10 = [0, 30, 40, 50, 60, 70, 80, 200]; LAB10 = ["<30", "30–39", "40–49", "50–59", "60–69", "70–79", "≥80"]
for bins, labs in ((AGE_BINS, AGE_LAB), (BINS10, LAB10)):
    for lo, hi, lab_ in zip(bins[:-1], bins[1:], labs):
        g = trm[(trm.age >= lo) & (trm.age < hi)]; gd = dvm[(dvm.age >= lo) & (dvm.age < hi)]
        pg = g[g.y == 1]; ng = g[g.y == 0]
        rows.append({"分層": "4 層" if bins is AGE_BINS else "10 歲", "年齡層": lab_, "n": len(g), "陽性率": g.y.mean(), "AUROC": A(g),
                     "陽性平均分數": pg.s.mean(), "陰性平均分數": ng.s.mean(), "其他肺病陽性率_陰性": (ng[iso_cols].fillna(0).sum(1) > 0).mean(),
                     "肋膜積液_陽性中": pg["y_" + PE].mean(), "線狀／亞節段／盤狀_佔陽性": pg.grp.isin(["linear", "subseg", "plate"]).mean(),
                     "dev_n": len(gd), "dev_AUROC": A(gd)})
Q4 = pd.DataFrame(rows); Q4.to_csv(T + "q4_age_strata.csv", index=False); print(Q4.to_string(), flush=True)
OUT["age_only_auc"] = auroc(trm.y.values, trm.age.fillna(trm.age.median()).values)
OUT["age_only_auc_dev"] = auroc(dvm.y.values, dvm.age.fillna(dvm.age.median()).values)
OUT["oof"] = A(trm); OUT["oof_am"] = am(trm); OUT["oof_strat5"] = strat_auc(trm.y.values, trm.s.values, trm.age.values)
OUT["dev"] = A(dvm); OUT["dev_am"] = am(dvm); OUT["dev_strat5"] = strat_auc(dvm.y.values, dvm.s.values, dvm.age.values)
for tol in (1, 5, 10):
    OUT[f"oof_am_tol{tol}"] = matched_auc(trm.y.values, trm.s.values, trm.age.values, tol=tol)
OUT["spearman_score_age_neg"] = neg_all[["s", "age"]].corr("spearman").iloc[0, 1]
OUT["spearman_score_age_pos"] = pos[["s", "age"]].corr("spearman").iloc[0, 1]
# how strongly does the score encode age among negatives? (≥60 vs <40 negatives)
nn = neg_all[(neg_all.age >= 60) | (neg_all.age < 40)]
OUT["score_auc_old_vs_young_neg"] = auroc((nn.age >= 60).astype(int).values, nn.s.values)
nn = neg_all[((neg_all.age >= 60) | (neg_all.age < 40)) & (neg_all[iso_cols].fillna(0).sum(1) == 0)]
OUT["score_auc_old_vs_young_isoneg"] = auroc((nn.age >= 60).astype(int).values, nn.s.values)
OUT["n_isoneg_old_young"] = len(nn)
# age-residualised score: regress logit(s) on age spline in negatives (train folds), AUROC of residual
from sklearn.preprocessing import SplineTransformer
spl = SplineTransformer(n_knots=6, degree=3)
A_tr = spl.fit_transform(trm[["age"]].fillna(50)); A_dv = spl.transform(dvm[["age"]].fillna(50))
ls = logit(trm.s.values); lsd = logit(dvm.s.values)
neg_m = ylab == 0
coef = np.linalg.lstsq(np.c_[A_tr[neg_m], np.ones(neg_m.sum())], ls[neg_m], rcond=None)[0]
res_tr = ls - np.c_[A_tr, np.ones(len(ls))] @ coef; res_dv = lsd - np.c_[A_dv, np.ones(len(lsd))] @ coef
OUT["resid_oof"] = auroc(ylab, res_tr); OUT["resid_oof_am"] = matched_auc(ylab, res_tr, trm.age.values)
OUT["resid_dev"] = auroc(dvm.y.values, res_dv); OUT["resid_dev_am"] = matched_auc(dvm.y.values, res_dv, dvm.age.values)
OUT["agefit_r2_neg"] = float(1 - np.var(res_tr[neg_m]) / np.var(ls[neg_m]))
# the same for the proxy labels model (17 true labels): unmatched vs matched (already in q3); age-only matched
OUT["age_only_am"] = matched_auc(trm.y.values, trm.age.fillna(50).values + np.random.default_rng(0).normal(0, 1e-3, len(trm)), trm.age.values)
# pair decomposition by age difference (template) + finer
pa = pos.age.values; na_ = neg_all.age.values; ps = pos.s.values; ns = neg_all.s.values
edges = [(-200, -10), (-10, -2), (-2, 2.0001), (2.0001, 10), (10, 20), (20, 200)]
elab = ["陽性年輕 >10 歲", "陽性年輕 2–10 歲", "同年齡（±2 歲）", "陽性年長 2–10 歲", "陽性年長 10–20 歲", "陽性年長 >20 歲"]
cnt = {k: [0.0, 0.0] for k in elab}
for i in range(0, len(pa), 200):
    d = pa[i:i + 200, None] - na_[None]; win = (ps[i:i + 200, None] > ns[None]) + .5 * (ps[i:i + 200, None] == ns[None])
    for (lo, hi), k in zip(edges, elab):
        m = (d >= lo) & (d < hi) if k != "同年齡（±2 歲）" else (np.abs(d) <= 2)
        if k == "陽性年輕 2–10 歲":
            m = (d >= -10) & (d < -2)
        if k == "陽性年長 2–10 歲":
            m = (d > 2) & (d < 10)
        cnt[k][0] += win[m].sum(); cnt[k][1] += m.sum()
tot = sum(v[1] for v in cnt.values()); auc0 = OUT["oof"]
rows = []
for k in elab:
    a = cnt[k][0] / cnt[k][1]
    rows.append({"配對類型": k, "佔配對": cnt[k][1] / tot, "配對AUROC": a, "佔缺口": cnt[k][1] / tot * (1 - a) / (1 - auc0),
                 "對整體AUROC貢獻": cnt[k][1] / tot * a})
PD = pd.DataFrame(rows); PD.to_csv(T + "q4_age_pair_decomposition.csv", index=False); print(PD.to_string(), flush=True)
OUT["pair_check_sum"] = float(PD["對整體AUROC貢獻"].sum())
# counterfactual: if positives and negatives had the same age distribution but within-pair AUROCs unchanged
# (reweight pair types to the age-matched pairing implied by bin-wise matching) -> approx = matched AUROC; report share of the drop
OUT["drop_unm_to_m"] = OUT["oof"] - OUT["oof_am"]
OUT["age_share_of_signal"] = OUT["drop_unm_to_m"] / (OUT["oof"] - .5)
# age-matched AUROC per positive subgroup and per comorbidity contrast (the age-matched view of Q1/Q3)
rows = []
for k in ZHG:
    g = pos[pos.grp == k]
    if len(g) < 30:
        continue
    rows.append({"子群": ZHG[k], "n": len(g), "年齡中位數": g.age.median(), "AUROC": sub_auc(g, neg_all), "年齡配對": sub_am(g, neg_all),
                 "下降": sub_auc(g, neg_all) - sub_am(g, neg_all)})
for nm, g in (("單純肺塌陷", iso_pos), ("合併肋膜積液", pos[pos["y_" + PE] == 1]), ("無肋膜積液", pos[pos["y_" + PE] == 0]),
              ("<60 歲陽性", pos[pos.age < 60]), ("≥60 歲陽性", pos[pos.age >= 60])):
    rows.append({"子群": nm, "n": len(g), "年齡中位數": g.age.median(), "AUROC": sub_auc(g, neg_all), "年齡配對": sub_am(g, neg_all),
                 "下降": sub_auc(g, neg_all) - sub_am(g, neg_all)})
Q4c = pd.DataFrame(rows); Q4c.to_csv(T + "q4_age_matched_by_subgroup.csv", index=False); print(Q4c.to_string(), flush=True)

# ---------------- Q5 error analysis at specificity .80 (train OOF)
OUT["t_spec80"] = float(t80); OUT["sens_at_spec80"] = float((pos.s >= t80).mean())
tr["fn"] = (tr.y == 1) & (tr.s < t80); tr["fp"] = (tr.y == 0) & (tr.s >= t80)
pos = tr[tr.y == 1]; neg_all = tr[tr.y == 0]
iso_pos = pos[pos[iso_cols].fillna(0).sum(1) == 0]
rows = []
for col in ["grp", "sev", "side", "neg_type"]:
    base = pos if col != "neg_type" else neg_all
    rate = "fn" if col != "neg_type" else "fp"
    for v, g in base.groupby(col):
        rows.append({"變項": col, "值": ZHG.get(v, v), "n": len(g), ("漏判率FN" if rate == "fn" else "誤判率FP"): g[rate].mean()})
for nm, g in (("1 葉", pos[pos.nlobes == 1]), ("≥3 葉", pos[pos.nlobes >= 3]), ("<40 歲陽性", pos[pos.age < 40]), ("40–59 歲陽性", pos[(pos.age >= 40) & (pos.age < 60)]),
              ("≥60 歲陽性", pos[pos.age >= 60]), ("≥75 歲陽性", pos[pos.age >= 75]),
              ("陽性合併肋膜積液", pos[pos["y_" + PE] == 1]), ("陽性無肋膜積液", pos[pos["y_" + PE] == 0]),
              ("陽性合併纖維化後遺症", pos[pos["y_" + FIB] == 1]), ("陽性只在中葉／舌葉", pos[pos.lingula_rml_only]),
              ("陽性無任何其他肺部病變", iso_pos)):
    rows.append({"變項": "陽性特徵", "值": nm, "n": len(g), "漏判率FN": g.fn.mean()})
for nm, g in (("陰性 <40", neg_all[neg_all.age < 40]), ("陰性 40–59", neg_all[(neg_all.age >= 40) & (neg_all.age < 60)]), ("陰性 ≥60", neg_all[neg_all.age >= 60]),
              ("陰性 ≥75", neg_all[neg_all.age >= 75]),
              ("陰性合併肋膜積液", neg_all[neg_all["y_" + PE] == 1]), ("陰性合併纖維化後遺症", neg_all[neg_all["y_" + FIB] == 1]),
              ("陰性合併肺氣腫", neg_all[neg_all.y_emphysema == 1]), ("陰性合併肺浸潤", neg_all[neg_all.y_lung_opacity == 1]),
              ("陰性合併實質化", neg_all[neg_all.y_consolidation == 1]), ("陰性合併肺結節", neg_all[neg_all.y_lung_nodule == 1]),
              ("陰性無任何其他肺部病變", neg_all[neg_all[iso_cols].fillna(0).sum(1) == 0]),
              ("陰性報告有灰區字眼", neg_all[neg_all.rep_grey != ""]), ("陰性報告有未否定 atelect 字眼", neg_all[neg_all.rep_kw != ""])):
    rows.append({"變項": "陰性特徵", "值": nm, "n": len(g), "誤判率FP": g.fp.mean()})
Q5 = pd.DataFrame(rows); Q5.to_csv(T + "q5_error_rates.csv", index=False); print(Q5.to_string(), flush=True)
fp = neg_all[neg_all.fp]; fn = pos[pos.fn]
comp = {"FP_n": len(fp), "FP_age_median": fp.age.median(), "FP_≥60": (fp.age >= 60).mean(),
        "FP_pe": fp["y_" + PE].mean(), "FP_fib": fp["y_" + FIB].mean(), "FP_emph": fp.y_emphysema.mean(),
        "FP_opac": fp.y_lung_opacity.mean(), "FP_cons": fp.y_consolidation.mean(), "FP_no_other_lung": (fp[iso_cols].fillna(0).sum(1) == 0).mean(),
        "FP_unmentioned": (fp.neg_type == "unmentioned").mean(), "FP_grey": (fp.rep_grey != "").mean(),
        "FN_n": len(fn), "FN_age_median": fn.age.median(),
        "FN_<40": (fn.age < 40).mean(), "FN_mild": fn.mild.mean(), "FN_1lobe": (fn.nlobes == 1).mean(), "FN_no_other_lung": (fn[iso_cols].fillna(0).sum(1) == 0).mean(),
        "FN_linear_subseg_plate": fn.grp.isin(["linear", "subseg", "plate"]).mean(),
        "TP_age_median": pos[~pos.fn].age.median(), "TP_mild": pos[~pos.fn].mild.mean(), "TP_1lobe": (pos[~pos.fn].nlobes == 1).mean(),
        "TP_linear_subseg_plate": pos[~pos.fn].grp.isin(["linear", "subseg", "plate"]).mean()}
OUT.update(comp)
rng = np.random.default_rng(20261118)
def samp(d, n):
    return d.iloc[rng.choice(len(d), min(n, len(d)), replace=False)] if len(d) else d
cols = ["status", "s", "age", "grp", "quotes", "rep_kw", "rep_grey", "f_quotes", "kernel", "zsp", "findings", "impression"]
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
                 "年齡中位數": g.age.median(), "線狀／亞節段／盤狀_佔陽性": g[g.y == 1].grp.isin(["linear", "subseg", "plate"]).mean(),
                 "dev_n": int((dv.kernel == k).sum()), "dev_AUROC": A(dv[dv.kernel == k]) if (dv.kernel == k).sum() >= 100 else np.nan})
tr["zbin"] = pd.cut(tr.zsp, [0, .8, 1.01, 1.3, 1.6, 10], labels=["≤0.8", "0.8–1.0", "1.0–1.3", "1.3–1.6", ">1.6"])
dv["zbin"] = pd.cut(dv.zsp, [0, .8, 1.01, 1.3, 1.6, 10], labels=["≤0.8", "0.8–1.0", "1.0–1.3", "1.3–1.6", ">1.6"])
for k, g in tr.groupby("zbin", observed=True):
    rows.append({"kernel": "z 間距 " + str(k), "n": len(g), "陽性率": g.y.mean(), "AUROC": A(g), "年齡配對": am(g), "年齡中位數": g.age.median(),
                 "線狀／亞節段／盤狀_佔陽性": g[g.y == 1].grp.isin(["linear", "subseg", "plate"]).mean(),
                 "dev_n": int((dv.zbin == k).sum()), "dev_AUROC": A(dv[dv.zbin == k]) if (dv.zbin == k).sum() >= 100 else np.nan})
Q6k = pd.DataFrame(rows); Q6k.to_csv(T + "q6_by_kernel_slice.csv", index=False); print(Q6k.to_string(), flush=True)
# kernel-adjusted: weighted within-kernel AUROC
num = w = 0
for k, g in tr.groupby("kernel"):
    if g.y.nunique() == 2 and len(g) >= 300:
        n = g.y.sum(); num += A(g) * n; w += n
OUT["within_kernel_auc"] = num / w

# ---------------- Q7 clean definitions + gap decomposition
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()
def defs(d):
    p = d.y == 1; n = d.y == 0; iso = d[iso_cols].fillna(0).sum(1) == 0
    nonmild = p & ~(d.mild & ~d.severe)
    clear = p & (d.grp.isin(["lobar", "obstruct", "compress"]) | d.severe | (d.nlobes >= 3))
    small = p & d.grp.isin(["linear", "subseg", "plate", "dependent", "generic", "fibroatel", "other"]) & ~d.severe & (d.nlobes < 3)
    return {
        "D0 目前標籤（陽性 對 absent＋unmentioned）": (p, n),
        "D1b 陽性 對 整體正常句": (p, d.neg_type == "absent_整體正常句"),
        "D1c 陽性 對 unmentioned": (p, d.neg_type == "unmentioned"),
        "D2 排除纖維性塌陷陽性 對 全部陰性": (p & (d.grp != "fibroatel"), n),
        "D3 排除輕度字眼陽性 對 全部陰性": (nonmild, n),
        "D4 明確塌陷（肺葉性／壓迫性／重度字眼／≥3 葉）對 全部陰性": (clear, n),
        "D4b 明確塌陷 對 整體正常句": (clear, d.neg_type == "absent_整體正常句"),
        "D4c 小範圍塌陷（線狀／亞節段／盤狀等，非重度）對 全部陰性": (small, n),
        "D5 單純肺塌陷（無其他肺病）對 無其他肺病陰性": (p & iso, n & iso),
        "D6 陽性 對 無肋膜積液的陰性": (p, n & (d["y_" + PE] == 0)),
        "D6b 無肋膜積液陽性 對 無肋膜積液陰性": (p & (d["y_" + PE] == 0), n & (d["y_" + PE] == 0)),
        "D7 陽性 對 無纖維化後遺症的陰性": (p, n & (d["y_" + FIB] == 0)),
        "D8 陽性 對 無灰區字眼的陰性（排除線狀／帶狀密度、低通氣）": (p, n & (d.rep_grey == "")),
        "D9 陽性＋uncertain 對 全部陰性（uncertain 當陽性）": (p | (d.status == "uncertain"), n),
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
unN = neg_all.neg_type == "unmentioned"; isoN = neg_all[iso_cols].fillna(0).sum(1) == 0
for nm, g in (("absent 整體正常句", neg_all[neg_all.neg_type == "absent_整體正常句"]), ("absent 明確否認", neg_all[neg_all.neg_type == "absent_明確否認"]),
              ("unmentioned 無其他肺病 <60", neg_all[unN & isoN & (neg_all.age < 60)]),
              ("unmentioned 無其他肺病 ≥60", neg_all[unN & isoN & (neg_all.age >= 60)]),
              ("unmentioned 有肋膜積液", neg_all[unN & (neg_all["y_" + PE] == 1)]),
              ("unmentioned 有纖維化（無積液）", neg_all[unN & (neg_all["y_" + PE] == 0) & (neg_all["y_" + FIB] == 1)]),
              ("unmentioned 其他肺病", neg_all[unN & ~isoN & (neg_all["y_" + PE] == 0) & (neg_all["y_" + FIB] == 0)])):
    a = sub_auc(pos, g); w = len(g) / len(neg_all)
    rows.append({"切法": "陰性組", "組": nm, "佔比": w, "子群AUROC": a, "年齡配對": sub_am(pos, g) if len(g) > 30 else np.nan,
                 "年齡中位數": g.age.median(), "佔缺口": w * (1 - a) / (1 - auc0)})
G = pd.DataFrame(rows); G.to_csv(T + "q7_gap_decomposition.csv", index=False); print(G.to_string(), flush=True)

json.dump({k: (float(v) if isinstance(v, (np.floating, float, int, np.integer)) else v) for k, v in OUT.items()},
          open(FA + "/work/analyze_out.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: (round(float(v), 4) if isinstance(v, (np.floating, float)) else v) for k, v in OUT.items()}, ensure_ascii=False, indent=1))
