"""肺浸潤 5 mm deep-dive, agent A: label status / positive subgroups / negative types / comorbidity confusion / age / scanner /
clean definitions / gap decomposition / FP-FN audit.  Input work/master5.pkl (la_build.py; 5 mm scores only).
Analysis logic follows lung_opacity_analysis/src/lo_analyze.py + lo_supp2.py (text-only parts reused); every AUROC is recomputed on
5 mm scores.  No disease re-ranking, no fusion models (agents B/C).  train 5-fold OOF main (patient bootstrap 1,000), dev direction only.
Labels never changed.  CPU only.  Writes tables/A*.csv, work/A_audit_pool.csv, work/A_out.json"""
import sys, json, re
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import SplineTransformer
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/lung_opacity_5mm/A_labels/src")
from la_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master5.pkl")
assert not any(c.startswith(("u_", "r_")) for c in M.columns) and "s_ref" not in M.columns   # no thin scores carried
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()
tr["ri"] = np.arange(len(tr)); dv["ri"] = np.arange(len(dv))
W = boot_counts(tr.patient_id.values, 1000, seed=0)          # one patient bootstrap for every train table
OTHER_LUNG = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]
iso_cols = ["y_" + f for f in OTHER_LUNG]
OUT = {}
pos = tr[tr.y == 1]; neg = tr[tr.y == 0]; dpos = dv[dv.y == 1]; dneg = dv[dv.y == 0]
ZHG = {"covid": "COVID／病毒性肺炎字眼", "crazy": "crazy paving", "consol": "含實質化（consolidation）", "tib": "樹芽／小葉中心",
       "nodular": "結節狀浸潤", "ggo": "毛玻璃（GGO，無實質化字眼）", "pneumon": "浸潤／肺炎泛稱", "density": "密度增加／opacity 泛稱", "other": "其他"}
PAT = {"ground_glass": "毛玻璃", "mixed": "混合（GGO＋實質化）", "consolidation": "實質化", "other": "其他型態", "not_stated": "未寫"}


def pn(p, n, s="s"):
    d = pd.concat([p, n]); return d.y.values.astype(float), d[s].values, d


def A(p, n, s="s"):
    y, sc, _ = pn(p, n, s); return auroc(y, sc)


def AM(p, n, s="s"):
    y, sc, d = pn(p, n, s); return matched_auc(y, sc, d.age.values)


def ACI(p, n, s="s"):
    """train only: AUROC + patient-bootstrap CI string."""
    y, sc, d = pn(p, n, s)
    if len(p) == 0 or len(n) == 0:
        return np.nan, "–"
    return auroc(y, sc), ci_str(boot_auc(y, sc, W[:, d.ri.values]))


def row(name, p, n, dp=None, dn=None, extra=None, fam=True):
    a, ci = ACI(p, n)
    r = {"組": name, "n_陽": len(p), "n_陰": len(n), "OOF AUROC": a, "95% CI": ci, "年齡配對(±2y)": AM(p, n) if len(p) >= 10 else np.nan}
    if fam:
        r["RADAR5 家族"] = A(p, n, "s_radar5"); r["OWL5 家族"] = A(p, n, "s_owl5")
    if dp is not None:
        r["dev n_陽"] = len(dp); r["dev AUROC"] = A(dp, dn) if len(dp) >= 20 and len(dn) >= 20 else np.nan
    if extra:
        r.update(extra)
    return r


# ================= A1 overall + label status
a0, ci0 = ACI(pos, neg)
OUT.update(oof=a0, oof_ci=ci0, oof_am=AM(pos, neg), oof_strat=strat_auc(tr.y.values, tr.s.values, tr.age.values), dev=A(dpos, dneg),
           dev_am=AM(dpos, dneg), oof_radar5=A(pos, neg, "s_radar5"), oof_owl5=A(pos, neg, "s_owl5"), n_pos=len(pos), n_neg=len(neg))
rows = []
for st_ in ["present", "probable", "absent", "unmentioned", "uncertain"]:
    g = tr[tr.status == st_]; gd = dv[dv.status == st_]
    r = {"標籤狀態": st_, "二元標籤": {"present": 1, "probable": 1, "absent": 0, "unmentioned": 0, "uncertain": "遮罩(NaN)"}[st_],
         "train n": len(g), "佔 train": len(g) / len(tr), "dev n": len(gd), "年齡中位數": g.age.median(), "平均分數": g.s.mean(),
         "分數中位數": g.s.median(), "分數≥.5 比例": (g.s >= .5).mean()}
    if st_ in ("absent", "unmentioned", "uncertain"):
        a, ci = ACI(pos, g.assign(y=0))
        r.update({"全部陽性 對 此組 AUROC": a, "95% CI": ci, "年齡配對": AM(pos, g.assign(y=0)),
                  "dev AUROC": A(dpos, gd.assign(y=0)) if len(gd) >= 20 else np.nan})
    rows.append(r)
pd.DataFrame(rows).to_csv(T + "A1_label_status.csv", index=False); print(pd.DataFrame(rows).to_string(), flush=True)
# uncertain sub-types (score level only; masked in training/eval)
unc = tr[tr.status == "uncertain"].groupby("unc_type").agg(n=("s", "size"), 平均分數=("s", "mean"), 分數中位數=("s", "median"),
                                                              年齡中位數=("age", "median"), v61改陽性=("y61", lambda x: (x == 1).mean()))
unc.to_csv(T + "A1b_uncertain_types.csv"); print(unc, flush=True)

# ================= A2 positive subgroups
rows = []
for k in ZHG:
    g = pos[pos.grp == k]
    if len(g):
        gp = g
        rows.append(row("文字子群：" + ZHG[k], g, neg, dpos[dpos.grp == k], dneg,
                        {"佔陽性": len(g) / len(pos), "年齡中位數": g.age.median(), "雙側": (g.side == "bilateral").mean(), "≥3 葉": (g.nlobes >= 3).mean(),
                         "輕度字眼": (g.mild & ~g.severe).mean(), "合併實質化標籤": g.y_consolidation.mean(), "合併肋膜積液": g.y_pleural_effusion.mean()}))
for k, zh in PAT.items():
    g = pos[pos.pattern == k]
    if len(g):
        rows.append(row("v6 pattern：" + zh, g, neg, dpos[dpos.pattern == k], dneg, {"佔陽性": len(g) / len(pos), "年齡中位數": g.age.median()}))
for k in ["輕度字眼", "重度字眼", "兩者皆有", "無程度字眼"]:
    g = pos[pos.sev == k]
    rows.append(row("程度：" + k, g, neg, dpos[dpos.sev == k], dneg, {"佔陽性": len(g) / len(pos), "年齡中位數": g.age.median()}))
for k in ["雙側", "單側", "未寫"]:
    g = pos[pos.side2 == k]
    rows.append(row("側別：" + k, g, neg, dpos[dpos.side2 == k], dneg, {"佔陽性": len(g) / len(pos), "年齡中位數": g.age.median()}))
for nm, f in (("葉數：1 葉", lambda d: d.nlobes == 1), ("葉數：2 葉", lambda d: d.nlobes == 2), ("葉數：3–4 葉", lambda d: d.nlobes.between(3, 4)),
              ("葉數：5 葉", lambda d: d.nlobes >= 5), ("葉數：未寫", lambda d: d.nlobes == 0)):
    g = pos[f(pos)]
    rows.append(row(nm, g, neg, dpos[f(dpos)], dneg, {"佔陽性": len(g) / len(pos), "年齡中位數": g.age.median()}))


def masks(d):
    return {"只寫下葉／基底／背側": d.loc_lower & ~d.loc_upper & ~d.loc_middle, "只寫上葉": d.loc_upper & ~d.loc_lower,
            "寫胸膜下／周邊": d.loc_periph, "背側／重力側字眼": d.dependent, "消退中字眼（regress／decrease／sequel）": d.regress,
            "引句含保留字眼（?／possible／compatible）": d.hedge_q, "只寫在 Impression": d.imp_only, "v6 review_flag": d.review_flag,
            "報告疑似機器翻譯否定丟失": d.mtneg, "比較型追蹤報告": d.comparison, "追蹤掃描（非 _a_）": d.follow_scan,
            "報告有未否定的 COVID 字句": d.covid_rep, "合併實質化標籤": d.y_consolidation == 1, "無實質化標籤": d.y_consolidation == 0,
            "合併結節標籤": d.y_lung_nodule == 1, "合併肋膜積液": d.y_pleural_effusion == 1, "合併肺塌陷": d.y_atelectasis == 1,
            "無任何其他肺部病變": d[iso_cols].fillna(0).sum(1) == 0}


mp, mdp = masks(pos), masks(dpos)
for k in mp:
    g = pos[mp[k]]
    if len(g):
        rows.append(row("其他：" + k, g, neg, dpos[mdp[k]], dneg, {"佔陽性": len(g) / len(pos), "年齡中位數": g.age.median()}))
rows.append(row("全部陽性", pos, neg, dpos, dneg, {"佔陽性": 1.0, "年齡中位數": pos.age.median()}))
Q = pd.DataFrame(rows); Q.to_csv(T + "A2_positive_subgroups.csv", index=False); print(Q.to_string(), flush=True)
pd.crosstab(pos.grp.map(ZHG), pos.pattern.map(PAT)).to_csv(T + "A2b_group_x_pattern.csv")
pd.Series([l for s_ in pos.lobes for l in s_.split(",") if l]).value_counts().to_csv(T + "A2c_lobe_counts.csv")

# ================= A3 negative types (all positives vs each negative type)
NT = ["absent_腫塊或浸潤合併否認句", "absent_明確否認浸潤", "absent_整體正常句", "absent_已消退",
      "unmentioned_其餘", "unmentioned_比較型追蹤報告", "unmentioned_報告未描述肺實質"]
rows = []
for k in NT:
    g = neg[neg.neg_type2 == k]; gd = dneg[dneg.neg_type2 == k]
    rows.append(row("陰性類型：" + k, pos, g, dpos, gd, {"佔陰性": len(g) / len(neg), "年齡中位數": g.age.median(), "平均分數": g.s.mean(),
                                                     "任一其他肺病": (g[iso_cols].fillna(0).sum(1) > 0).mean(), "肋膜積液": g.y_pleural_effusion.mean(),
                                                     "肺塌陷": g.y_atelectasis.mean(), "報告有未否定浸潤字眼": (g.rep_kw != "").mean()}))
for nm, f in (("陰性 比較型報告（任一 previous／regress…）", lambda d: d.comparison), ("陰性 追蹤掃描（非 _a_）", lambda d: d.follow_scan),
              ("陰性 非追蹤掃描", lambda d: ~d.follow_scan), ("unmentioned <60 歲", lambda d: (d.status == "unmentioned") & (d.age < 60)),
              ("unmentioned ≥60 歲", lambda d: (d.status == "unmentioned") & (d.age >= 60)),
              ("陰性 報告有未否定浸潤字眼", lambda d: d.rep_kw != ""), ("陰性 報告無未否定浸潤字眼", lambda d: d.rep_kw == ""),
              ("陰性 機器翻譯否定丟失句型", lambda d: d.mtneg)):
    g = neg[f(neg)]; gd = dneg[f(dneg)]
    rows.append(row(nm, pos, g, dpos, gd, {"佔陰性": len(g) / len(neg), "年齡中位數": g.age.median(), "平均分數": g.s.mean()}))
Q = pd.DataFrame(rows); Q.to_csv(T + "A3_negative_types.csv", index=False); print(Q.to_string(), flush=True)
# negatives with non-negated opacity keywords: categorise (lo_analyze logic)


def kw_cat(r):
    t = r.rep_kw.lower()
    if r.mtneg:
        return "機器翻譯否定丟失句型（A or B is detected）"
    if re.search(r"nodul", t) and not re.search(r"ground|infiltrat|consolid", t):
        return "結節相關 opacity"
    if re.search(r"sequel|fibro|band|linear|scar", t):
        return "後遺症／條帶密度"
    if re.search(r"atelect", t):
        return "肺塌陷相關"
    if re.search(r"pneumon|infiltrat|ground|glass|consolid|crazy|frosted", t):
        return "浸潤／毛玻璃字眼（可能漏標或歷史）"
    if re.search(r"pleura|mediast|liver|breast|bone|thyroid|abdom|kidney", t):
        return "其他器官的 density／opacity"
    return "其他 opacity／density 字眼"


kn = neg[neg.rep_kw != ""].copy(); kn["cat"] = kn.apply(kw_cat, axis=1)
rows = []
for c, g in kn.groupby("cat"):
    a, ci = ACI(pos, g)
    rows.append({"類別": c, "n": len(g), "平均分數": g.s.mean(), "年齡中位數": g.age.median(), "v6.1 改陽性": (g.y61 == 1).mean(),
                 "全部陽性 對 此組 AUROC": a, "95% CI": ci})
pd.DataFrame(rows).sort_values("n", ascending=False).to_csv(T + "A3b_negative_keyword_categories.csv", index=False)
print(pd.DataFrame(rows).to_string(), flush=True)

# ================= A4 comorbidity confusion
rows = []
for f in FINDINGS:
    if f == F:
        continue
    a_ = pos["y_" + f].mean(); b_ = neg["y_" + f].mean()
    orr = (a_ / (1 - a_)) / (b_ / (1 - b_)) if 0 < a_ < 1 and 0 < b_ < 1 else np.nan
    g1 = neg[neg["y_" + f] == 1]; g0 = neg[neg["y_" + f] == 0]
    a1, c1 = ACI(pos, g1); a0_, c0_ = ACI(pos, g0)
    w1 = tr[tr["y_" + f] == 1]; w0 = tr[tr["y_" + f] == 0]
    rows.append({"其他疾病": ZH[f], "陽性中盛行率": a_, "陰性中盛行率": b_, "勝算比": orr, "n 陰性有此病": len(g1),
                 "全部陽性 對 有此病陰性": a1, "CI(有)": c1, "全部陽性 對 無此病陰性": a0_, "CI(無)": c0_,
                 "此病陰性的平均分數": g1.s.mean(), "此病陰性 FP@.5": (g1.s >= .5).mean(),
                 "肺浸潤AUROC_此病陽性者內": auroc(w1.y.values, w1.s.values) if w1.y.nunique() == 2 else np.nan,
                 "肺浸潤AUROC_此病陰性者內": auroc(w0.y.values, w0.s.values),
                 "此病 5mm 分數預測肺浸潤": auroc(tr.y.values, tr["s_" + f].values),
                 "分數 Spearman（肺浸潤 vs 此病）": tr[["s", "s_" + f]].corr("spearman").iloc[0, 1]})
Q = pd.DataFrame(rows).sort_values("全部陽性 對 有此病陰性"); Q.to_csv(T + "A4_comorbidity.csv", index=False); print(Q.to_string(), flush=True)
# focused panel: positive subtype x hard negative pools
HN = {"全部陰性": neg, "absent": neg[neg.status == "absent"], "unmentioned": neg[neg.status == "unmentioned"],
      "陰性有肋膜積液": neg[neg.y_pleural_effusion == 1], "陰性有肺塌陷": neg[neg.y_atelectasis == 1],
      "陰性有小葉間隔增厚": neg[neg.y_interlobular_septal_thickening == 1], "陰性有心臟肥大": neg[neg.y_cardiomegaly == 1],
      "陰性有纖維化後遺症": neg[neg.y_pulmonary_fibrotic_sequela == 1], "陰性有肺氣腫": neg[neg.y_emphysema == 1],
      "陰性 ≥60 歲": neg[neg.age >= 60], "陰性無其他肺病": neg[neg[iso_cols].fillna(0).sum(1) == 0]}
PG = {"全部陽性": pos, "毛玻璃型": pos[pos.pattern == "ground_glass"], "含實質化型": pos[pos.pattern.isin(["mixed", "consolidation"])],
      "輕度字眼": pos[pos.mild & ~pos.severe], "單側／1 葉": pos[(pos.nlobes == 1) | pos.side.isin(["left", "right"])],
      "結節狀／樹芽": pos[pos.grp.isin(["nodular", "tib"])], "<40 歲陽性": pos[pos.age < 40], "無其他肺病陽性": pos[pos[iso_cols].fillna(0).sum(1) == 0]}
rows = []
for pk, p in PG.items():
    r = {"陽性組": pk, "n": len(p)}
    for nk, n_ in HN.items():
        a, ci = ACI(p, n_); r[nk] = a; r[nk + " CI"] = ci
    rows.append(r)
Q = pd.DataFrame(rows); Q.to_csv(T + "A4b_pos_vs_hard_neg.csv", index=False); print(Q.to_string(), flush=True)
print({k: len(v) for k, v in HN.items()}, flush=True)
# label-only / age-only diagnostics (no image) – context, not fusion
trm = tr[tr.y.notna()]; ylab = trm.y.values.astype(int); fold = trm.fold.values


def cv(X):
    o = np.full(len(ylab), np.nan)
    for k in np.unique(fold):
        m = fold == k
        o[m] = LogisticRegression(C=1.0, max_iter=3000).fit(X[~m], ylab[~m]).predict_proba(X[m])[:, 1]
    return o


OUT["labels17_only_auc"] = auroc(ylab, cv(trm[["y_" + f for f in FINDINGS if f != F]].fillna(0).values))
OUT["age_only_auc"] = auroc(ylab, trm.age.fillna(trm.age.median()).values)
OUT["iso_auc"], OUT["iso_ci"] = ACI(pos[pos[iso_cols].fillna(0).sum(1) == 0], neg[neg[iso_cols].fillna(0).sum(1) == 0])
OUT["cons_given_lo"] = pos.y_consolidation.mean(); OUT["lo_given_cons"] = tr[tr.y_consolidation == 1].y.mean()

# ================= A5 age
rows = []
for lo, hi, lab_ in zip(AGE_BINS[:-1], AGE_BINS[1:], AGE_LAB):
    g = tr[(tr.age >= lo) & (tr.age < hi) & tr.y.notna()]; gd = dv[(dv.age >= lo) & (dv.age < hi) & dv.y.notna()]
    gp = g[g.y == 1]; gn = g[g.y == 0]
    a, ci = ACI(gp, gn)
    rows.append({"年齡層": lab_, "n": len(g), "陽性率": g.y.mean(), "AUROC（層內）": a, "95% CI": ci, "dev n": len(gd),
                 "dev AUROC": A(gd[gd.y == 1], gd[gd.y == 0]), "陽性中毛玻璃": (gp.pattern == "ground_glass").mean(),
                 "陽性中輕度字眼": (gp.mild & ~gp.severe).mean(), "陽性中 COVID 字眼": (gp.grp == "covid").mean(),
                 "陰性 unmentioned 比例": (gn.status == "unmentioned").mean(), "陰性平均分數": gn.s.mean(), "陽性平均分數": gp.s.mean(),
                 "陰性任一其他肺病": (gn[iso_cols].fillna(0).sum(1) > 0).mean()})
Q = pd.DataFrame(rows); Q.to_csv(T + "A5_age_strata.csv", index=False); print(Q.to_string(), flush=True)
rows = []
for nm, g in [("陽性", pos)] + [(ZHG[k], pos[pos.grp == k]) for k in ("covid", "consol", "ggo", "tib", "nodular", "crazy")] + \
             [(k, neg[neg.neg_type2 == k]) for k in NT]:
    rows.append({"組": nm, "n": len(g), "年齡中位數": g.age.median(), "IQR": f"{g.age.quantile(.25):.0f}–{g.age.quantile(.75):.0f}",
                 "<40歲": (g.age < 40).mean(), "≥75歲": (g.age >= 75).mean()})
pd.DataFrame(rows).to_csv(T + "A5b_age_by_group.csv", index=False)
# age pair decomposition
pa_, na_ = pos.age.values, neg.age.values; ps, ns = pos.s.values, neg.s.values
cnt = {"older": [0, 0], "same": [0, 0], "younger": [0, 0]}
for i in range(0, len(pa_), 200):
    d_ = pa_[i:i + 200, None] - na_[None]; win = (ps[i:i + 200, None] > ns[None]) + .5 * (ps[i:i + 200, None] == ns[None])
    for k, m in (("older", d_ > 2), ("same", np.abs(d_) <= 2), ("younger", d_ < -2)):
        cnt[k][0] += win[m].sum(); cnt[k][1] += m.sum()
tot = sum(v[1] for v in cnt.values()); rows = []
for k, zh in (("older", "陽性比陰性老 >2 歲"), ("same", "同年齡（±2 歲）"), ("younger", "陽性比陰性年輕 >2 歲")):
    a = cnt[k][0] / cnt[k][1]
    rows.append({"配對類型": zh, "佔配對": cnt[k][1] / tot, "配對AUROC": a, "佔缺口": cnt[k][1] / tot * (1 - a) / (1 - a0)})
for lab_, m in (("<40", pos.age < 40), ("40–59", (pos.age >= 40) & (pos.age < 60)), ("60–74", (pos.age >= 60) & (pos.age < 75)), ("≥75", pos.age >= 75)):
    g = pos[m]; a = A(g, neg); w = len(g) / len(pos)
    rows.append({"配對類型": f"陽性 {lab_} 對 全部陰性", "佔配對": w, "配對AUROC": a, "佔缺口": w * (1 - a) / (1 - a0)})
for lab_, m in (("<40", neg.age < 40), ("40–59", (neg.age >= 40) & (neg.age < 60)), ("60–74", (neg.age >= 60) & (neg.age < 75)), ("≥75", neg.age >= 75)):
    g = neg[m]; a = A(pos, g); w = len(g) / len(neg)
    rows.append({"配對類型": f"全部陽性 對 陰性 {lab_}", "佔配對": w, "配對AUROC": a, "佔缺口": w * (1 - a) / (1 - a0)})
Q = pd.DataFrame(rows); Q.to_csv(T + "A5c_age_pair_decomposition.csv", index=False); print(Q.to_string(), flush=True)
OUT["spearman_score_age_neg"] = neg[["s", "age"]].corr("spearman").iloc[0, 1]
OUT["spearman_score_age_pos"] = pos[["s", "age"]].corr("spearman").iloc[0, 1]
spl = SplineTransformer(n_knots=6, degree=3).fit(trm[["age"]].fillna(50))
res_ = LinearRegression().fit(spl.transform(trm[["age"]].fillna(50))[ylab == 0], logit(trm.s.values)[ylab == 0])
trm = trm.assign(s_res=logit(trm.s.values) - res_.predict(spl.transform(trm[["age"]].fillna(50))))
OUT["resid_auc"] = auroc(ylab, trm.s_res.values); OUT["resid_am"] = matched_auc(ylab, trm.s_res.values, trm.age.values)

# ================= A6 scanner: kernel / vendor / z-spacing / pixel / dose
rows = []


def krow(lbl, g, gd):
    gp, gn = g[g.y == 1], g[g.y == 0]
    a, ci = ACI(gp, gn) if len(gp) >= 10 else (np.nan, "–")
    return {"條件": lbl, "n": len(g), "陽性率": g.y.mean(), "AUROC": a, "95% CI": ci, "年齡配對": AM(gp, gn) if len(gp) >= 30 else np.nan,
            "年齡中位數": g.age.median(), "陽性中毛玻璃": (gp.pattern == "ground_glass").mean(), "陽性中輕度字眼": (gp.mild & ~gp.severe).mean(),
            "陰性平均分數": gn.s.mean(), "陽性平均分數": gp.s.mean(), "dev n": len(gd),
            "dev AUROC": A(gd[gd.y == 1], gd[gd.y == 0]) if (gd.y == 1).sum() >= 15 and (gd.y == 0).sum() >= 15 else np.nan}


trl = tr[tr.y.notna()].copy(); dvl = dv[dv.y.notna()].copy()
for k, g in trl.groupby("kernel"):
    if len(g) >= 300:
        rows.append(krow(f"kernel {k}（{g.vendor.mode()[0]}）", g, dvl[dvl.kernel == k]))
for k, g in trl.groupby("vendor"):
    rows.append(krow("廠牌 " + k, g, dvl[dvl.vendor == k]))
zb = [0, 1.01, 1.3, 1.6, 10]; zl = ["≤1.0", "1.0–1.3", "1.3–1.6", ">1.6"]
trl["zbin"] = pd.cut(trl.zsp, zb, labels=zl); dvl["zbin"] = pd.cut(dvl.zsp, zb, labels=zl)
for k, g in trl.groupby("zbin", observed=True):
    rows.append(krow("原始 z 間距 " + str(k) + " mm（模型只看 5 mm 模擬）", g, dvl[dvl.zbin == k]))
xb = [0, .65, .75, .85, 5]; xl = ["<0.65", "0.65–0.75", "0.75–0.85", "≥0.85"]
trl["xbin"] = pd.cut(trl.xysp, xb, labels=xl); dvl["xbin"] = pd.cut(dvl.xysp, xb, labels=xl)
for k, g in trl.groupby("xbin", observed=True):
    rows.append(krow("平面像素 " + str(k) + " mm", g, dvl[dvl.xbin == k]))
qs = trl.ctdi.quantile([0, .25, .5, .75, 1]).values.copy(); qs[0] -= 1e-6; qs[-1] += 1e-6
trl["cb"] = pd.cut(trl.ctdi, qs); dvl["cb"] = pd.cut(dvl.ctdi, qs)
for k, g in trl.groupby("cb", observed=True):
    rows.append(krow("CTDIvol " + str(k), g, dvl[dvl.cb == k]))
Q = pd.DataFrame(rows); Q.to_csv(T + "A6_scanner.csv", index=False); print(Q.to_string(), flush=True)
# kernel effect adjusted for case mix among positives (FN at t_f1 below) computed later

# ================= A7 clean definitions + gap decomposition


def defs(d):
    p = d.y == 1; n = d.y == 0; iso = d[iso_cols].fillna(0).sum(1) == 0
    ab = d.status == "absent"; un = d.status == "unmentioned"
    mildonly = d.mild & ~d.severe
    clean_p = p & ~d.review_flag & ~d.mtneg & ~d.regress & ~d.hedge_q
    clean_n = n & (d.rep_kw == "") & ~d.mtneg
    overt = p & ((d.side == "bilateral") | (d.nlobes >= 2) | d.severe | d.pattern.isin(["mixed", "consolidation"])) & ~mildonly
    clear_n = ab & (d.rep_kw == "") & ~d.mtneg & ~d.comparison
    return {
        "D0 目前標籤（陽性 對 absent＋unmentioned）": (p, n),
        "D0b v6.1 重判標籤（既有文字重判，僅評估用）": (d.y61 == 1, d.y61 == 0),
        "D1 陽性 對 absent（報告明確否認）": (p, ab),
        "D1b 陽性 對 unmentioned": (p, un),
        "D1c 陽性 對 unmentioned（排除比較型追蹤／未描述肺實質）": (p, un & ~d.comparison & ~d.no_lung_desc),
        "D2 乾淨陽性（排除 review_flag／否定丟失／消退／保留字眼）對 全部陰性": (clean_p, n),
        "D2b 乾淨陽性 對 乾淨陰性（報告無未否定浸潤字眼）": (clean_p, clean_n),
        "D3 毛玻璃型 對 全部陰性": (p & (d.pattern == "ground_glass"), n),
        "D3b 含實質化（mixed／consolidation）對 全部陰性": (p & d.pattern.isin(["mixed", "consolidation"]), n),
        "D3c 無實質化標籤的陽性 對 全部陰性": (p & (d.y_consolidation == 0), n),
        "D4 排除輕度字眼陽性 對 全部陰性": (p & ~mildonly, n),
        "D4b 只有輕度字眼陽性 對 全部陰性": (p & mildonly, n),
        "D4c 單側或 1 葉陽性 對 全部陰性": (p & ((d.nlobes == 1) | d.side.isin(["left", "right"])), n),
        "D5 明顯浸潤（雙側或≥2 葉或重度或含實質化，且非輕度）對 全部陰性": (overt, n),
        "D5b 明顯浸潤 對 absent": (overt, ab),
        "D5c 明顯浸潤 對 明確正常（absent、無未否定字眼、非比較型）": (overt, clear_n),
        "D6 單純肺浸潤（無其他肺病）對 無其他肺病陰性": (p & iso, n & iso),
        "D7 陽性 對 無肋膜積液／肺塌陷的陰性": (p, n & (d.y_pleural_effusion == 0) & (d.y_atelectasis == 0)),
        "D7b 陽性 對 有肋膜積液或肺塌陷的陰性": (p, n & ((d.y_pleural_effusion == 1) | (d.y_atelectasis == 1))),
        "D8 排除結節狀／樹芽型陽性 對 全部陰性": (p & ~d.grp.isin(["nodular", "tib"]), n),
        "D9 組合乾淨（D2 陽性去結節狀／樹芽 對 D2b 陰性）": (clean_p & ~d.grp.isin(["nodular", "tib"]), clean_n),
    }


rows = []
Dt, Dd = defs(tr), defs(dv)
for k in Dt:
    pm, nm = Dt[k]; sel = (pm | nm).values; yy = pm[pm | nm].astype(float).values; ss = tr.s.values[sel]
    bs = boot_auc(yy, ss, W[:, sel])
    pmd, nmd = Dd[k]; seld = (pmd | nmd).values; yd = pmd[pmd | nmd].astype(float).values
    r5 = auroc(yy, tr.s_radar5.values[sel]); o5 = auroc(yy, tr.s_owl5.values[sel])
    rows.append({"定義": k, "OOF n（陽／陰）": f"{int(pm.sum())}／{int(nm.sum())}", "OOF": auroc(yy, ss), "95% CI": ci_str(bs),
                 "OOF 年齡配對": matched_auc(yy, ss, tr.age.values[sel]), "RADAR5 家族": r5, "OWL5 家族": o5,
                 "dev n（陽／陰）": f"{int(pmd.sum())}／{int(nmd.sum())}", "dev": auroc(yd, dv.s.values[seld]),
                 "dev 年齡配對": matched_auc(yd, dv.s.values[seld], dv.age.values[seld])})
    print(rows[-1], flush=True)
Q = pd.DataFrame(rows); Q.to_csv(T + "A7_clean_definitions.csv", index=False)

rows = []
for col, lab_map in (("grp", ZHG), ("pattern", PAT), ("sev", {}), ("side2", {})):
    for k, g in pos.groupby(col):
        a = A(g, neg); w = len(g) / len(pos)
        rows.append({"切法": "陽性子群（" + col + "）", "組": lab_map.get(k, k), "佔比": w, "子群AUROC": a, "佔缺口": w * (1 - a) / (1 - a0)})
iso_neg = neg[iso_cols].fillna(0).sum(1) == 0; pe_at = (neg.y_pleural_effusion == 1) | (neg.y_atelectasis == 1)
ngroups = [(k, neg[neg.neg_type2 == k]) for k in NT if not k.startswith("unmentioned")] + \
          [("unmentioned 比較型追蹤／未描述肺實質", neg[neg.neg_type2.isin(["unmentioned_比較型追蹤報告", "unmentioned_報告未描述肺實質"])]),
           ("unmentioned 其餘 無其他肺病", neg[(neg.neg_type2 == "unmentioned_其餘") & iso_neg]),
           ("unmentioned 其餘 有肋膜積液或肺塌陷", neg[(neg.neg_type2 == "unmentioned_其餘") & pe_at]),
           ("unmentioned 其餘 其他肺病", neg[(neg.neg_type2 == "unmentioned_其餘") & ~iso_neg & ~pe_at])]
for nm, g in ngroups:
    a = A(pos, g); w = len(g) / len(neg)
    rows.append({"切法": "陰性組", "組": nm, "佔比": w, "子群AUROC": a, "佔缺口": w * (1 - a) / (1 - a0)})
G = pd.DataFrame(rows); G.to_csv(T + "A7b_gap_decomposition.csv", index=False); print(G.to_string(), flush=True)

# ================= A8 FP / FN at OOF max-F1 threshold + audit pool
ths = np.quantile(trm.s, np.linspace(.05, .95, 181))
f1 = [2 * ((trm.s >= t) & (trm.y == 1)).sum() / ((trm.s >= t).sum() + (trm.y == 1).sum()) for t in ths]
tf1 = float(ths[int(np.argmax(f1))]); OUT["t_f1"] = tf1; OUT["f1_max"] = float(max(f1))
tr["fn"] = (tr.y == 1) & (tr.s < tf1); tr["fp"] = (tr.y == 0) & (tr.s >= tf1)
pos = tr[tr.y == 1]; neg = tr[tr.y == 0]
OUT["sens_tf1"] = float((pos.s >= tf1).mean()); OUT["spec_tf1"] = float((neg.s < tf1).mean()); OUT["ppv_tf1"] = float(pos.fp.sum() if False else (pos.s >= tf1).sum() / (tr.s >= tf1)[tr.y.notna()].sum())
rows = []
for col, mp_ in (("grp", ZHG), ("pattern", PAT), ("sev", {}), ("side2", {})):
    for v, g in pos.groupby(col):
        rows.append({"變項": col, "值": mp_.get(v, v), "n": len(g), "漏判率FN": g.fn.mean(), "平均分數": g.s.mean()})
for k, m in masks(pos).items():
    rows.append({"變項": "陽性特徵", "值": k, "n": int(m.sum()), "漏判率FN": pos[m].fn.mean(), "平均分數": pos[m].s.mean()})
for nm, m in [("陰性 <40", neg.age < 40), ("陰性 40–59", (neg.age >= 40) & (neg.age < 60)), ("陰性 60–74", (neg.age >= 60) & (neg.age < 75)),
              ("陰性 ≥75", neg.age >= 75)] + [(k, neg.neg_type2 == k) for k in NT] + \
             [(f"陰性合併{ZH[f]}", neg["y_" + f] == 1) for f in ["consolidation", "pleural_effusion", "atelectasis", "interlobular_septal_thickening",
                                                              "pulmonary_fibrotic_sequela", "lung_nodule", "emphysema", "mosaic_attenuation_pattern",
                                                              "bronchiectasis", "peribronchial_thickening", "cardiomegaly"]] + \
             [("陰性無任何其他肺部病變", neg[iso_cols].fillna(0).sum(1) == 0), ("陰性報告有未否定浸潤字眼", neg.rep_kw != ""),
              ("陰性比較型報告", neg.comparison), ("陰性報告有肺塌陷字眼", neg.atel_kw), ("陰性報告有後遺症／條帶字眼", neg.seq_kw)]:
    rows.append({"變項": "陰性特徵", "值": nm, "n": int(m.sum()), "誤判率FP": neg[m].fp.mean(), "平均分數": neg[m].s.mean()})
Q = pd.DataFrame(rows); Q.to_csv(T + "A8_error_rates.csv", index=False); print(Q.to_string(), flush=True)
fp = neg[neg.fp]; fn = pos[pos.fn]; tp = pos[~pos.fn]; tn = neg[~neg.fp]
comp = []
for nm, f in (("年齡中位數", lambda g: g.age.median()), ("unmentioned 比例", lambda g: (g.status == "unmentioned").mean()),
              ("無其他肺病", lambda g: (g[iso_cols].fillna(0).sum(1) == 0).mean()), ("平均其他肺病數", lambda g: g[iso_cols].fillna(0).sum(1).mean()),
              ("肋膜積液", lambda g: g.y_pleural_effusion.mean()), ("肺塌陷", lambda g: g.y_atelectasis.mean()),
              ("小葉間隔增厚", lambda g: g.y_interlobular_septal_thickening.mean()), ("心臟肥大", lambda g: g.y_cardiomegaly.mean()),
              ("纖維化後遺症", lambda g: g.y_pulmonary_fibrotic_sequela.mean()), ("報告有未否定浸潤字眼", lambda g: (g.rep_kw != "").mean()),
              ("比較型報告", lambda g: g.comparison.mean()), ("輕度字眼", lambda g: (g.mild & ~g.severe).mean()),
              ("毛玻璃型", lambda g: (g.pattern == "ground_glass").mean()), ("1 葉", lambda g: (g.nlobes == 1).mean()),
              ("單側", lambda g: g.side.isin(["left", "right"]).mean()), ("結節狀／樹芽", lambda g: g.grp.isin(["nodular", "tib"]).mean()),
              ("消退字眼", lambda g: g.regress.mean()), ("保留字眼", lambda g: g.hedge_q.mean()), ("<40 歲", lambda g: (g.age < 40).mean()),
              ("kernel YA", lambda g: (g.kernel == "YA").mean())):
    comp.append({"特徵": nm, "FP": f(fp), "TN": f(tn), "FN": f(fn), "TP": f(tp)})
C = pd.DataFrame(comp); C.to_csv(T + "A8b_fp_fn_profile.csv", index=False); print(len(fp), len(tn), len(fn), len(tp)); print(C.to_string(), flush=True)
OUT.update(FP_n=len(fp), TN_n=len(tn), FN_n=len(fn), TP_n=len(tp))
# kernel-adjusted FN logistic among positives
pp = pos.copy()
Xk = pd.get_dummies(pp[["kernel"]].where(pp.kernel.isin(["YA", "Br40f", "Bl56f", "EA", "A", "Bl57d", "B"]), "other")).astype(float)
Xk = Xk.drop(columns=[c for c in Xk.columns if c.endswith("_YA")])
Xa = np.c_[Xk.values, (pp.pattern == "ground_glass").values, (pp.mild & ~pp.severe).values, (pp.nlobes == 1).values, (pp.age.fillna(50) - 50) / 15]
lrk = LogisticRegression(C=10, max_iter=3000).fit(Xa, pp.fn.values)
OUT["fn_logit_coef_vs_YA"] = dict(zip(list(Xk.columns) + ["GGO", "mild_only", "1lobe", "age/15"], [round(float(c), 3) for c in lrk.coef_[0]]))
cols = ["status", "neg_type2", "s", "age", "pattern", "grp", "sev", "side", "lobes", "quotes", "rep_kw", "c_quotes", "n_quotes", "review_flag",
        "y61", "kernel", "zsp", "comparison", "y_pleural_effusion", "y_atelectasis", "y_interlobular_septal_thickening", "y_consolidation",
        "y_lung_nodule", "y_pulmonary_fibrotic_sequela", "findings", "impression"]
fp_top = neg.sort_values("s", ascending=False).head(40).assign(pool="FP_top40")
fn_bot = pos.sort_values("s").head(40).assign(pool="FN_bottom40")
fp_rand = fp.drop(fp_top.index, errors="ignore").sample(30, random_state=1).assign(pool="FP_rand30")
fn_rand = fn.drop(fn_bot.index, errors="ignore").sample(30, random_state=1).assign(pool="FN_rand30")
AU = pd.concat([fp_top, fp_rand, fn_bot, fn_rand])[["pool"] + cols]
AU.to_csv(FA + "/work/A_audit_pool.csv")
# top-200 FP / bottom-200 FN text categories
top = neg.sort_values("s", ascending=False).head(200); bot = pos.sort_values("s").head(200)
OUT["top200FP"] = {"rep_kw非否定": float((top.rep_kw != "").mean()), "unmentioned": float((top.status == "unmentioned").mean()),
                   "比較型": float(top.comparison.mean()), "肋膜積液": float(top.y_pleural_effusion.mean()), "肺塌陷": float(top.y_atelectasis.mean()),
                   "任一其他肺病": float((top[iso_cols].fillna(0).sum(1) > 0).mean()), "mtneg": float(top.mtneg.mean()),
                   "v61改陽": float((top.y61 == 1).mean()), "年齡中位數": float(top.age.median())}
OUT["bot200FN"] = {"輕度only": float((bot.mild & ~bot.severe).mean()), "結節狀/樹芽": float(bot.grp.isin(["nodular", "tib"]).mean()),
                   "1葉": float((bot.nlobes == 1).mean()), "單側": float(bot.side.isin(["left", "right"]).mean()), "消退": float(bot.regress.mean()),
                   "保留": float(bot.hedge_q.mean()), "review_flag": float(bot.review_flag.mean()), "mtneg": float(bot.mtneg.mean()),
                   "v61改陰/遮罩": float((bot.y61 != 1).mean()), "毛玻璃": float((bot.pattern == "ground_glass").mean()),
                   "年齡中位數": float(bot.age.median())}
json.dump({k: (float(v) if isinstance(v, (np.floating, float, int, np.integer)) else v) for k, v in OUT.items()},
          open(FA + "/work/A_out.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: (round(float(v), 4) if isinstance(v, (np.floating, float)) else v) for k, v in OUT.items()}, ensure_ascii=False, indent=1, default=str))
