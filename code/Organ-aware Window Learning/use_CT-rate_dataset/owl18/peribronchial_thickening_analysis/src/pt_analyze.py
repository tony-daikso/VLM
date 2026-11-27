"""Q0–Q7 of the 支氣管周圍增厚 (peribronchial_thickening) analysis on work/master.pkl (train OOF main, dev direction only).
Labels are never changed; nothing is trained except small CPU diagnostics (age-only spline, proxy logistic).
Writes tables/q*_*.csv, work/neg_kw_sentences.csv, work/audit_pool.csv, work/analyze_out.json"""
import sys, json, re
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import SplineTransformer
from sklearn.pipeline import make_pipeline
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/src")
from pt_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
OUT = {}
OTH = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]
ZHG = {"peri": "「peribronchial thickening」字眼", "wall": "「bronchial wall thickening／thickness」字眼",
       "pbv": "「peribronchovascular（interstitium／sheath）」字眼", "cuff": "cuffing", "other": "其他寫法"}

# ---- positive quote type (does the quote actually describe wall thickening?)
q = M.quotes.str.lower()
thick = q.str.contains(r"thick|cuff|wall")
dil = q.str.contains(r"calib|ectas|ectat|enlarg|diamet|dilat|widen")
loc = q.str.contains(r"peribron|perbron|peribon|bronchovasc")
M["qtype"] = np.where(M.y != 1, "", np.where(thick, "增厚／cuffing 有寫", np.where(dil, "只寫支氣管口徑／擴大（非增厚）",
                      np.where(loc, "只有 peribronchial 位置詞（多為浸潤／實質化）", "其他（prominence 等）"))))
M["n_oth"] = M[["y_" + f for f in OTH]].fillna(0).sum(1)
M["iso"] = M.n_oth == 0
M["grey_infilt"] = M.c_peri_infilt_any & (M.y == 0)
M["grey_airway"] = (M.c_tib_any | M.c_bronchitis_any) & (M.y == 0)

tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()
pos = tr[tr.y == 1]; neg = tr[tr.y == 0]; dpos = dv[dv.y == 1]; dneg = dv[dv.y == 0]
blank = tr[tr.neg_type == "absent_整體正常句"]; dblank = dv[dv.neg_type == "absent_整體正常句"]


def A(d, ycol="y", s="s"):
    d = d[d[ycol].notna()]
    return auroc(d[ycol].values, d[s].values)


def am(d, ycol="y", s="s"):
    d = d[d[ycol].notna()]
    return matched_auc(d[ycol].values, d[s].values, d.age.values)


def pa(p, n, s="s"):
    d = pd.concat([p, n]); return auroc(d.y.values, d[s].values)


def pm(p, n, s="s"):
    d = pd.concat([p, n]); return matched_auc(d.y.values, d[s].values, d.age.values)


# ================= Q0 ranking (all 18) + bootstrap around 4th–6th place
rows = []
for f in FINDINGS:
    rows.append(dict(finding=f, zh=ZH[f], oof=A(tr, "y_" + f, "s_" + f), dev=A(dv, "y_" + f, "s_" + f),
                     oof_agem=am(tr, "y_" + f, "s_" + f), dev_agem=am(dv, "y_" + f, "s_" + f),
                     oof_ref=A(tr, "y_" + f, "r_" + f), dev_ref=A(dv, "y_" + f, "r_" + f),
                     prev_train=tr["y_" + f].mean(), npos_train=int(tr["y_" + f].sum()), npos_dev=int(dv["y_" + f].sum())))
R = pd.DataFrame(rows).sort_values("oof")
R["rank_oof"] = R.oof.rank().astype(int); R["rank_dev"] = R.dev.rank().astype(int); R["rank_oof_agem"] = R.oof_agem.rank().astype(int)
R.to_csv(T + "q0_ranking.csv", index=False); print(R.round(4).to_string(), flush=True)
GRP = ["bronchiectasis", "atelectasis", F, "emphysema"]
ci_rows = []
for nm, d in (("OOF", tr), ("dev", dv)):
    W = boot_counts(d.patient_id.values, 1000, seed=1)
    vals = {}
    for f in GRP:
        ok = d["y_" + f].notna().values
        vals[f] = np.array([auroc(d["y_" + f].values[ok], d["s_" + f].values[ok], w[ok]) for w in W])
        ci_rows.append(dict(set=nm, comparison=ZH[f], auc=A(d, "y_" + f, "s_" + f), lo=np.percentile(vals[f], 2.5), hi=np.percentile(vals[f], 97.5)))
    for b in ("atelectasis", "bronchiectasis", "emphysema"):
        dd = vals[F] - vals[b]
        ci_rows.append(dict(set=nm, comparison=f"{ZH[F]} − {ZH[b]}", auc=A(d, "y_" + F, "s_" + F) - A(d, "y_" + b, "s_" + b),
                            lo=np.percentile(dd, 2.5), hi=np.percentile(dd, 97.5), p_pbt_lower=float((dd < 0).mean())))
CI = pd.DataFrame(ci_rows); CI.to_csv(T + "q0_rank_bootstrap.csv", index=False); print(CI.round(4).to_string(), flush=True)
OUT["oof"] = A(tr); OUT["dev"] = A(dv); OUT["oof_agem"] = am(tr); OUT["dev_agem"] = am(dv)
OUT["oof_strat5"] = strat_auc(tr.y.values, tr.s.values, tr.age.values); OUT["dev_strat5"] = strat_auc(dv.y.values, dv.s.values, dv.age.values)
OUT["oof_ref"] = A(tr, s="s_ref"); OUT["dev_ref"] = A(dv, s="s_ref")
print(OUT, flush=True)

# ================= Q1 positive composition
def prow(name, g, dg):
    return {"子群": name, "n": len(g), "佔陽性": len(g) / len(pos), "年齡中位數": g.age.median(), "<40 歲": (g.age < 40).mean(),
            "雙側": (g.side == "bilateral").mean(), "輕度字眼": g.mild.mean(), "合併支擴": g.y_bronchiectasis.mean(),
            "合併肺浸潤": g.y_lung_opacity.mean(), "合併肺氣腫": g.y_emphysema.mean(), "合併馬賽克": g.y_mosaic_attenuation_pattern.mean(),
            "合併小葉間隔增厚": g.y_interlobular_septal_thickening.mean(),
            "AUROC_對全部陰性": pa(g, neg), "AUROC_對整體正常句": pa(g, blank), "年齡配對": pm(g, neg),
            "dev_n": len(dg), "dev_AUROC": pa(dg, dneg) if len(dg) >= 20 else np.nan}


rows = [prow(ZHG[k], pos[pos.grp == k], dpos[dpos.grp == k]) for k in ["peri", "wall", "pbv", "cuff", "other"]]
rows.append(prow("全部陽性", pos, dpos))
Q1 = pd.DataFrame(rows); Q1.to_csv(T + "q1_positive_groups.csv", index=False); print(Q1.round(3).to_string(), flush=True)

rows = [prow(k, pos[pos.qtype == k], dpos[dpos.qtype == k]) for k in pos.qtype.value_counts().index]
Q1q = pd.DataFrame(rows); Q1q.to_csv(T + "q1_positive_quote_type.csv", index=False); print(Q1q.round(3).to_string(), flush=True)

STR = [("程度", "輕度字眼", lambda d: d.sev == "輕度字眼"), ("程度", "無程度字眼", lambda d: d.sev == "無程度字眼"),
       ("程度", "重度／明顯字眼", lambda d: d.sev == "重度／明顯字眼"), ("程度", "兩者皆有", lambda d: d.sev == "兩者皆有"),
       ("範圍", "瀰漫／雙側字眼", lambda d: d.diffuse_kw), ("範圍", "無瀰漫字眼", lambda d: ~d.diffuse_kw),
       ("側別", "雙側", lambda d: d.side == "bilateral"), ("側別", "右", lambda d: d.side == "right"),
       ("側別", "左", lambda d: d.side == "left"), ("側別", "未寫", lambda d: d.side == "not_stated"),
       ("肺葉數", "未寫肺葉", lambda d: d.nlobes == 0), ("肺葉數", "1 葉", lambda d: d.nlobes == 1),
       ("肺葉數", "2 葉", lambda d: d.nlobes == 2), ("肺葉數", "≥3 葉", lambda d: d.nlobes >= 3),
       ("位置", "只寫下葉／基底", lambda d: d.loc_lower & ~d.loc_upper), ("位置", "只寫上葉", lambda d: d.loc_upper & ~d.loc_lower),
       ("合併", "合併支擴", lambda d: d.y_bronchiectasis == 1), ("合併", "無支擴", lambda d: d.y_bronchiectasis == 0),
       ("合併", "合併肺浸潤", lambda d: d.y_lung_opacity == 1), ("合併", "合併肺氣腫", lambda d: d.y_emphysema == 1),
       ("合併", "合併馬賽克", lambda d: d.y_mosaic_attenuation_pattern == 1),
       ("合併", "單純（無其他 10 類肺部病變）", lambda d: d.iso), ("合併", "其他肺病 ≥3 類", lambda d: d.n_oth >= 3),
       ("報告脈絡", "提到支氣管炎／細支氣管炎／小氣道病", lambda d: d.c_bronchitis_any), ("報告脈絡", "提到樹芽／小葉中心", lambda d: d.c_tib_any),
       ("報告脈絡", "提到感染／肺炎", lambda d: d.c_infect_any), ("報告脈絡", "提到黏液栓／分泌物", lambda d: d.c_mucus_any),
       ("報告脈絡", "同句或他句有 peribronchial 浸潤／實質化", lambda d: d.c_peri_infilt_any),
       ("年齡", "<40 歲", lambda d: d.age < 40), ("年齡", "40–59", lambda d: (d.age >= 40) & (d.age < 60)),
       ("年齡", "60–74", lambda d: (d.age >= 60) & (d.age < 75)), ("年齡", "≥75 歲", lambda d: d.age >= 75)]
rows = []
for cat, nm, fn in STR:
    g = pos[fn(pos)]; dg = dpos[fn(dpos)]
    rows.append({"面向": cat, "分層": nm, "n": len(g), "佔陽性": len(g) / len(pos), "年齡中位數": g.age.median(),
                 "AUROC_對全部陰性": pa(g, neg), "年齡配對": pm(g, neg), "dev_n": len(dg), "dev_AUROC": pa(dg, dneg) if len(dg) >= 20 else np.nan})
Q1s = pd.DataFrame(rows); Q1s.to_csv(T + "q1_positive_strata.csv", index=False); print(Q1s.round(3).to_string(), flush=True)
lob = pd.Series([l for s in pos.lobes for l in (s.split(",") if s else [])]).value_counts()
lob.to_csv(T + "q1_lobe_counts.csv"); print(lob.to_string(), flush=True)

# ================= Q2 negatives
NEG = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural|regress\w*)\b"
KW = r"(?:peri)?bronch\w*[^.;]{0,40}thick|thick\w*[^.;]{0,40}(?:peri)?bronch|cuffing|bronch\w*[^.;]{0,15}wall[^.;]{0,25}(?:thick|increas)"


def ks(t):
    out = []
    for s in re.split(r"(?<=[.;])\s+", str(t)):
        if re.search(KW, s, re.I) and not re.search(NEG, s, re.I) and not re.search(r"calcif|osteochondro|osteokond", s, re.I):
            out.append(s.strip())
    return " || ".join(out)


TXT = (M.findings + " " + M.impression)
M["kw2"] = TXT.map(ks)
M["kw2_septal_band"] = M.kw2.str.contains(r"septa|thick band|bands? of|thick-walled|pleura|fissur|interstiti|soft tissue|cavit", case=False)
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy(); neg = tr[tr.y == 0]; pos = tr[tr.y == 1]
nk = neg[neg.kw2.str.len() > 0][["age", "status", "s", "kw2", "kw2_septal_band", "quotes"]]
nk.to_csv(FA + "/work/neg_kw_sentences.csv")
OUT["neg_kw_hits"] = len(nk); OUT["neg_kw_hits_not_septal_band"] = int((~nk.kw2_septal_band).sum())
OUT["pos_kw_coverage"] = float((pos.kw2.str.len() > 0).mean())
print("neg kw hits", len(nk), "not septal/band", int((~nk.kw2_septal_band).sum()), flush=True)
for v, r in nk[~nk.kw2_septal_band].iterrows():
    print("  ", v, round(r.s, 3), r.kw2[:200])

thr_f1 = None
neg_groups = [
    ("absent：整體正常句", lambda d: d.neg_type == "absent_整體正常句"),
    ("absent：明確否認", lambda d: d.neg_type == "absent_明確否認"),
    ("unmentioned <60", lambda d: (d.neg_type == "unmentioned") & (d.age < 60)),
    ("unmentioned ≥60", lambda d: (d.neg_type == "unmentioned") & (d.age >= 60)),
    ("▸ 陰性合併支擴", lambda d: (d.y == 0) & (d.y_bronchiectasis == 1)),
    ("▸ 陰性有 peribronchial 浸潤／實質化字眼（定義屬肺浸潤）", lambda d: d.grey_infilt),
    ("▸ 陰性有樹芽／細支氣管炎／小氣道病字眼", lambda d: d.grey_airway),
    ("▸ 陰性合併肺氣腫", lambda d: (d.y == 0) & (d.y_emphysema == 1)),
    ("▸ 陰性合併肺浸潤", lambda d: (d.y == 0) & (d.y_lung_opacity == 1)),
    ("▸ 陰性合併馬賽克", lambda d: (d.y == 0) & (d.y_mosaic_attenuation_pattern == 1)),
    ("▸ 陰性合併小葉間隔增厚", lambda d: (d.y == 0) & (d.y_interlobular_septal_thickening == 1)),
    ("▸ 陰性無其他肺病", lambda d: (d.y == 0) & d.iso),
]
thr80 = np.quantile(neg.s, .80)
rows = []
for nm, fn in neg_groups:
    g = tr[fn(tr) & (tr.y == 0)]; dg = dv[fn(dv) & (dv.y == 0)]
    rows.append({"陰性組": nm, "n": len(g), "佔陰性": len(g) / len(neg), "年齡中位數": g.age.median(), "<40 歲": (g.age < 40).mean(),
                 "合併支擴": g.y_bronchiectasis.mean(), "合併肺浸潤": g.y_lung_opacity.mean(), "合併肺氣腫": g.y_emphysema.mean(),
                 "合併馬賽克": g.y_mosaic_attenuation_pattern.mean(), "任一肺部病變": (g.n_oth > 0).mean(), "平均其他肺病數": g.n_oth.mean(),
                 "平均分數": g.s.mean(), "誤判率_spec80": (g.s >= thr80).mean(),
                 "全部陽性對此組AUROC": pa(pos, g), "年齡配對": pm(pos, g), "dev_n": len(dg), "dev_AUROC": pa(dpos, dg) if len(dg) >= 20 else np.nan})
rows.append({"陰性組": "陽性（參照）", "n": len(pos), "年齡中位數": pos.age.median(), "<40 歲": (pos.age < 40).mean(),
             "合併支擴": pos.y_bronchiectasis.mean(), "合併肺浸潤": pos.y_lung_opacity.mean(), "合併肺氣腫": pos.y_emphysema.mean(),
             "合併馬賽克": pos.y_mosaic_attenuation_pattern.mean(), "任一肺部病變": (pos.n_oth > 0).mean(), "平均其他肺病數": pos.n_oth.mean(),
             "平均分數": pos.s.mean()})
Q2 = pd.DataFrame(rows); Q2.to_csv(T + "q2_negative_groups.csv", index=False); print(Q2.round(3).to_string(), flush=True)
OUT["thr_spec80"] = float(thr80)
# explicit denials list
tr[tr.neg_type == "absent_明確否認"][["age", "s", "quotes"]].to_csv(T + "q2_explicit_denials.csv")

# ================= Q3 co-occurrence + proxy models
rows = []
for f in FINDINGS:
    if f == F:
        continue
    a = tr[tr["y_" + f].notna() & tr.y.notna()]
    p11 = ((a.y == 1) & (a["y_" + f] == 1)).sum(); p10 = ((a.y == 1) & (a["y_" + f] == 0)).sum()
    p01 = ((a.y == 0) & (a["y_" + f] == 1)).sum(); p00 = ((a.y == 0) & (a["y_" + f] == 0)).sum()
    rows.append({"疾病": ZH[f], "陽性中比例": p11 / (p11 + p10), "陰性中比例": p01 / (p01 + p00),
                 "勝算比": (p11 + .5) * (p00 + .5) / ((p10 + .5) * (p01 + .5)),
                 "全部陽性對『有此病的陰性』AUROC": pa(pos, neg[neg["y_" + f] == 1]) if (neg["y_" + f] == 1).sum() > 30 else np.nan})
Q3 = pd.DataFrame(rows).sort_values("勝算比", ascending=False); Q3.to_csv(T + "q3_cooccurrence.csv", index=False)
print(Q3.round(3).to_string(), flush=True)

trm = tr[tr.y.notna()]; dvm = dv[dv.y.notna()]
y = trm.y.values.astype(int); fo = trm.fold.values; yd = dvm.y.values.astype(int)
oth = [f for f in FINDINGS if f != F]


def cv_lr(X, Xd, mk=lambda: LogisticRegression(max_iter=3000)):
    oof = np.full(len(y), np.nan)
    for k in sorted(np.unique(fo)):
        m = fo == k; oof[m] = mk().fit(X[~m], y[~m]).predict_proba(X[m])[:, 1]
    return oof, mk().fit(X, y).predict_proba(Xd)[:, 1]


rows = []


def rec(nm, o, od):
    rows.append({"模型": nm, "OOF": auroc(y, o), "OOF年齡配對": matched_auc(y, o, trm.age.values),
                 "dev": auroc(yd, od), "dev年齡配對": matched_auc(yd, od, dvm.age.values)})


agef = lambda d: np.c_[d.age.fillna(50).values]
sexf = lambda d: np.c_[(d.sex.astype(str).str.upper().str[0] == "M").astype(float)]
spl = lambda: make_pipeline(SplineTransformer(n_knots=6, degree=3), LogisticRegression(max_iter=3000))
o, od = cv_lr(agef(trm), agef(dvm), spl); rec("只用年齡（spline）", o, od); OUT["age_only_oof"] = auroc(y, o)
age_oof, age_dev = o, od
o, od = cv_lr(np.c_[agef(trm), sexf(trm)], np.c_[agef(dvm), sexf(dvm)], spl); rec("年齡＋性別", o, od)
Lt = trm[["y_" + f for f in oth]].fillna(0).values; Ld = dvm[["y_" + f for f in oth]].fillna(0).values
o, od = cv_lr(Lt, Ld); rec("其他 17 類真實標籤（不看影像）", o, od)
o, od = cv_lr(np.c_[Lt, agef(trm) / 50, sexf(trm)], np.c_[Ld, agef(dvm) / 50, sexf(dvm)]); rec("其他 17 類真實標籤＋年齡性別", o, od)
St = logit(trm[["s_" + f for f in oth]].values); Sd = logit(dvm[["s_" + f for f in oth]].values)
o, od = cv_lr(St, Sd); rec("其他 17 類模型分數（不含本類分數）", o, od)
o, od = cv_lr(np.c_[St, logit(trm.s.values)], np.c_[Sd, logit(dvm.s.values)]); rec("本類分數＋其他 17 類分數", o, od)
o, od = cv_lr(np.c_[logit(trm.s.values), Lt], np.c_[logit(dvm.s.values), Ld]); rec("本類分數＋其他 17 類真實標籤（上限參考）", o, od)
o, od = cv_lr(np.c_[logit(trm.s.values), agef(trm) / 50, sexf(trm)], np.c_[logit(dvm.s.values), agef(dvm) / 50, sexf(dvm)])
rec("本類分數＋年齡性別", o, od)
rec("現行最佳（本類分數）", trm.s.values, dvm.s.values)
Q3p = pd.DataFrame(rows); Q3p.to_csv(T + "q3_proxy_models.csv", index=False); print(Q3p.round(4).to_string(), flush=True)

rows = []
for nm, P_, N_, dP, dN in [
        ("單純陽性 對 無其他肺病陰性", pos[pos.iso], neg[neg.iso], dpos[dpos.iso], dneg[dneg.iso]),
        ("單純陽性 對 全部陰性", pos[pos.iso], neg, dpos[dpos.iso], dneg),
        ("全部陽性 對 有支擴的陰性", pos, neg[neg.y_bronchiectasis == 1], dpos, dneg[dneg.y_bronchiectasis == 1]),
        ("全部陽性 對 無支擴的陰性", pos, neg[neg.y_bronchiectasis == 0], dpos, dneg[dneg.y_bronchiectasis == 0]),
        ("無支擴陽性 對 有支擴陰性", pos[pos.y_bronchiectasis == 0], neg[neg.y_bronchiectasis == 1], dpos[dpos.y_bronchiectasis == 0], dneg[dneg.y_bronchiectasis == 1]),
        ("全部陽性 對 有肺浸潤的陰性", pos, neg[neg.y_lung_opacity == 1], dpos, dneg[dneg.y_lung_opacity == 1]),
        ("全部陽性 對 有肺氣腫的陰性", pos, neg[neg.y_emphysema == 1], dpos, dneg[dneg.y_emphysema == 1]),
        ("其他肺病 ≥3 類的陽性 對 其他肺病 ≥3 類的陰性", pos[pos.n_oth >= 3], neg[neg.n_oth >= 3], dpos[dpos.n_oth >= 3], dneg[dneg.n_oth >= 3]),
        ("其他肺病數相同的配對（加權，0–5+ 層）", None, None, None, None)]:
    if P_ is None:
        num = den = 0.; numd = dend = 0.
        for k in range(6):
            sel = (lambda d: (d.n_oth >= 5) if k == 5 else (d.n_oth == k))
            a_, b_ = pos[sel(pos)], neg[sel(neg)]
            if len(a_) > 5 and len(b_) > 5:
                num += pa(a_, b_) * len(a_); den += len(a_)
            a_, b_ = dpos[sel(dpos)], dneg[sel(dneg)]
            if len(a_) > 5 and len(b_) > 5:
                numd += pa(a_, b_) * len(a_); dend += len(a_)
        rows.append({"比較": nm, "n陽性": len(pos), "n陰性": len(neg), "AUROC": num / den, "年齡配對": np.nan, "dev": numd / dend})
        continue
    rows.append({"比較": nm, "n陽性": len(P_), "n陰性": len(N_), "AUROC": pa(P_, N_), "年齡配對": pm(P_, N_),
                 "dev": pa(dP, dN) if len(dP) >= 15 and len(dN) >= 15 else np.nan})
Q3b = pd.DataFrame(rows); Q3b.to_csv(T + "q3_comorbidity_contrasts.csv", index=False); print(Q3b.round(3).to_string(), flush=True)

# ================= Q4 age
rows = []
for nm, g in [("陽性", pos), ("整體正常句", blank), ("unmentioned", neg[neg.neg_type == "unmentioned"]),
              ("陽性：單純", pos[pos.iso]), ("陽性：合併支擴", pos[pos.y_bronchiectasis == 1]), ("陽性：輕度字眼", pos[pos.sev == "輕度字眼"])]:
    rows.append({"組": nm, "n": len(g), "年齡中位數": g.age.median(), "IQR": f"{g.age.quantile(.25):.0f}–{g.age.quantile(.75):.0f}",
                 "<40 歲": (g.age < 40).mean(), "≥75 歲": (g.age >= 75).mean(), "平均分數": g.s.mean()})
pd.DataFrame(rows).to_csv(T + "q4_age_by_group.csv", index=False); print(pd.DataFrame(rows).round(3).to_string())
rows = []
for lo, hi, lab_ in zip(AGE_BINS[:-1], AGE_BINS[1:], AGE_LAB):
    g = trm[(trm.age >= lo) & (trm.age < hi)]; gd = dvm[(dvm.age >= lo) & (dvm.age < hi)]
    gp = g[g.y == 1]; gn = g[g.y == 0]
    rows.append({"年齡層": lab_, "n": len(g), "陽性率": g.y.mean(), "AUROC": A(g), "dev_n": len(gd), "dev_AUROC": A(gd),
                 "陽性中合併支擴": gp.y_bronchiectasis.mean(), "陰性中有其他肺病": (gn.n_oth > 0).mean(), "陰性平均其他肺病數": gn.n_oth.mean(),
                 "漏判率_spec80": (gp.s < thr80).mean(), "誤判率_spec80": (gn.s >= thr80).mean()})
Q4s = pd.DataFrame(rows); Q4s.to_csv(T + "q4_age_strata.csv", index=False); print(Q4s.round(3).to_string(), flush=True)
# residualised score
spl_r = make_pipeline(SplineTransformer(n_knots=6, degree=3), LinearRegression()).fit(agef(trm), logit(trm.s.values))
res = logit(trm.s.values) - spl_r.predict(agef(trm)); resd = logit(dvm.s.values) - spl_r.predict(agef(dvm))
OUT["resid_oof"] = auroc(y, res); OUT["resid_oof_agem"] = matched_auc(y, res, trm.age.values); OUT["resid_dev"] = auroc(yd, resd)
OUT["spearman_neg"] = float(pd.Series(trm.s.values[y == 0]).corr(pd.Series(trm.age.values[y == 0]), method="spearman"))
OUT["spearman_pos"] = float(pd.Series(trm.s.values[y == 1]).corr(pd.Series(trm.age.values[y == 1]), method="spearman"))
OUT["age_share"] = (OUT["oof"] - OUT["oof_agem"]) / (OUT["oof"] - .5)
# pair decomposition by age difference
pp, nn = trm[trm.y == 1], trm[trm.y == 0]
sp_, sn_ = pp.s.values, nn.s.values; ap_, an_ = pp.age.values, nn.age.values
cnt = {k: [0., 0.] for k in ("older", "same", "younger")}
for i in range(0, len(sp_), 200):
    d = sp_[i:i + 200, None] - sn_[None]; win = (d > 0) + .5 * (d == 0)
    da = ap_[i:i + 200, None] - an_[None]
    for k, mk in (("older", da > 2), ("same", np.abs(da) <= 2), ("younger", da < -2)):
        cnt[k][0] += win[mk].sum(); cnt[k][1] += mk.sum()
tot = sum(c[1] for c in cnt.values()); gap = sum(c[1] - c[0] for c in cnt.values())
rows = [{"配對類型": {"older": "陽性比陰性老 >2 歲", "same": "同年齡（±2 歲）", "younger": "陽性比陰性年輕 >2 歲"}[k],
         "佔配對": c[1] / tot, "配對AUROC": c[0] / c[1], "佔缺口": (c[1] - c[0]) / gap} for k, c in cnt.items()]
Q4p = pd.DataFrame(rows); Q4p.to_csv(T + "q4_age_pair_decomposition.csv", index=False); print(Q4p.round(3).to_string(), flush=True)

# ================= Q5 errors at spec .80 (threshold from train OOF negatives)
OUT["sens_spec80"] = float((pos.s >= thr80).mean()); OUT["dev_sens_spec80"] = float((dpos.s >= thr80).mean())
OUT["dev_spec_at_thr"] = float((dneg.s < thr80).mean())
rows = []
for cat, nm, fn in STR + [("引句型態", k, (lambda d, k=k: d.qtype == k)) for k in pos.qtype.value_counts().index] + \
        [("寫法", ZHG[k], (lambda d, k=k: d.grp == k)) for k in ["peri", "wall", "pbv", "cuff", "other"]]:
    g = pos[fn(pos)]
    rows.append({"類": "FN 漏判率（陽性）", "面向": cat, "分層": nm, "n": len(g), "率": (g.s < thr80).mean()})
for nm, fn in neg_groups:
    g = neg[fn(neg) & (neg.y == 0)]
    rows.append({"類": "FP 誤判率（陰性）", "面向": "陰性組", "分層": nm, "n": len(g), "率": (g.s >= thr80).mean()})
for cat, nm, fn in [("年齡", "<40", lambda d: d.age < 40), ("年齡", "40–59", lambda d: (d.age >= 40) & (d.age < 60)),
                    ("年齡", "60–74", lambda d: (d.age >= 60) & (d.age < 75)), ("年齡", "≥75", lambda d: d.age >= 75)]:
    g = neg[fn(neg)]
    rows.append({"類": "FP 誤判率（陰性）", "面向": cat, "分層": nm, "n": len(g), "率": (g.s >= thr80).mean()})
Q5 = pd.DataFrame(rows); Q5.to_csv(T + "q5_error_rates.csv", index=False); print(Q5.round(3).to_string(), flush=True)
fn_ = pos[pos.s < thr80]; tp_ = pos[pos.s >= thr80]; fp_ = neg[neg.s >= thr80]; tn_ = neg[neg.s < thr80]
OUT["fn_age_med"] = fn_.age.median(); OUT["tp_age_med"] = tp_.age.median()
OUT["fp_unmentioned_share"] = float((fp_.neg_type == "unmentioned").mean()); OUT["fp_iso_share"] = float(fp_.iso.mean())
OUT["fp_age_med"] = fp_.age.median(); OUT["tn_age_med"] = tn_.age.median()
OUT["fp_bx_share"] = float((fp_.y_bronchiectasis == 1).mean()); OUT["fp_emph_share"] = float((fp_.y_emphysema == 1).mean())
OUT["fp_opac_share"] = float((fp_.y_lung_opacity == 1).mean()); OUT["fp_grey_infilt_share"] = float(fp_.grey_infilt.mean())
OUT["fp_grey_airway_share"] = float(fp_.grey_airway.mean())
OUT["fn_iso_share"] = float(fn_.iso.mean()); OUT["fn_mild_share"] = float((fn_.sev == "輕度字眼").mean())
rng = np.random.default_rng(20261118)
cols = ["age", "sex", "kernel", "s", "status", "grp", "qtype", "sev", "side", "lobes", "quotes", "n_oth", "impression", "findings"]
fns = fn_.loc[rng.choice(fn_.index, 30, replace=False), cols].assign(kind="FN")
fps = fp_.loc[rng.choice(fp_.index, 30, replace=False), cols].assign(kind="FP")
top = neg.sort_values("s", ascending=False).head(15)[cols].assign(kind="FP_top")
pd.concat([fns, fps, top]).to_csv(FA + "/work/audit_pool.csv")
OUT["fp_top15_patients"] = int(neg.sort_values("s", ascending=False).head(15).patient_id.nunique())

# ================= Q6 scanner parameters
rows = []
for col, nm in (("kernel", "kernel"), ("model", "機型"), ("vendor", "廠商")):
    for k, g in trm.groupby(col):
        if len(g) < 300:
            continue
        rows.append({"參數": nm, "值": k, "n": len(g), "盛行率": g.y.mean(), "平均分數_陰性": g[g.y == 0].s.mean(),
                     "平均分數_陽性": g[g.y == 1].s.mean(), "AUROC": A(g), "年齡配對": am(g), "年齡中位數": g.age.median(),
                     "陽性中輕度字眼": (g[g.y == 1].sev == "輕度字眼").mean()})
trm_ = trm.assign(zb=pd.cut(trm.zsp, [0, 1.0, 1.25, 1.5, 9], labels=["≤1.0", "1.0–1.25", "1.25–1.5", ">1.5"]))
for k, g in trm_.groupby("zb", observed=True):
    if len(g) < 300:
        continue
    rows.append({"參數": "z 間距 mm", "值": str(k), "n": len(g), "盛行率": g.y.mean(), "平均分數_陰性": g[g.y == 0].s.mean(),
                 "平均分數_陽性": g[g.y == 1].s.mean(), "AUROC": A(g), "年齡配對": am(g), "年齡中位數": g.age.median(),
                 "陽性中輕度字眼": (g[g.y == 1].sev == "輕度字眼").mean()})
Q6 = pd.DataFrame(rows); Q6.to_csv(T + "q6_by_scanner.csv", index=False); print(Q6.round(3).to_string(), flush=True)
# within-kernel weighted AUROC
num = den = 0.
for k, g in trm.groupby("kernel"):
    if g.y.nunique() == 2 and g.y.sum() >= 20:
        num += A(g) * g.y.sum(); den += g.y.sum()
OUT["within_kernel_auc"] = num / den
# kernel prevalence vs model: does the score track kernel-specific prevalence?
OUT["kernel_only_auc"] = auroc(y, trm.groupby("kernel").y.transform("mean").values)

# ================= Q7 clean definitions + gap decomposition
Wtr = boot_counts(tr.patient_id.values, 1000, 0); Wdv = boot_counts(dv.patient_id.values, 1000, 1)
thickq = lambda D: D.qtype == "增厚／cuffing 有寫"
clear = lambda D: (D.y == 1) & thickq(D) & (D.sev != "輕度字眼") & (D.diffuse_kw | (D.nlobes >= 2) | (D.sev == "重度／明顯字眼") | D.kw_cuff)
DEF = [
    ("D0 目前標籤", lambda D: D.y == 1, lambda D: D.y == 0),
    ("D1b 陽性 對 整體正常句", lambda D: D.y == 1, lambda D: D.neg_type == "absent_整體正常句"),
    ("D1c 陽性 對 unmentioned", lambda D: D.y == 1, lambda D: D.neg_type == "unmentioned"),
    ("D2 只留引句真的寫增厚的陽性（去掉位置詞／口徑描述）", lambda D: (D.y == 1) & thickq(D), lambda D: D.y == 0),
    ("D3 排除輕度字眼陽性", lambda D: (D.y == 1) & (D.sev != "輕度字眼"), lambda D: D.y == 0),
    ("D4 明確增厚（有寫增厚、非輕度、且瀰漫／雙側／≥2 葉／重度／cuffing）", clear, lambda D: D.y == 0),
    ("D4b 明確增厚 對 整體正常句", clear, lambda D: D.neg_type == "absent_整體正常句"),
    ("D5 陰性去掉灰區（peribronchial 浸潤字眼、樹芽／細支氣管炎）", lambda D: D.y == 1, lambda D: (D.y == 0) & ~D.grey_infilt & ~D.grey_airway),
    ("D6 陽性 對 無支擴的陰性", lambda D: D.y == 1, lambda D: (D.y == 0) & (D.y_bronchiectasis == 0)),
    ("D7 陽性 對 無肺氣腫的陰性", lambda D: D.y == 1, lambda D: (D.y == 0) & (D.y_emphysema == 0)),
    ("D8 D2 陽性 對 D5 陰性", lambda D: (D.y == 1) & thickq(D), lambda D: (D.y == 0) & ~D.grey_infilt & ~D.grey_airway),
    ("D9 明確增厚 對 D5 陰性", clear, lambda D: (D.y == 0) & ~D.grey_infilt & ~D.grey_airway),
    ("D10 合併氣道病（支擴或周圍增厚，取兩分數最大）對 兩者皆陰", None, None),
]
rows = []
for nm, pf, nf in DEF:
    r = {"定義": nm}
    for D, W, tag in [(tr, Wtr, "OOF"), (dv, Wdv, "dev")]:
        if pf is None:
            P = (D.y == 1) | (D.y_bronchiectasis == 1); N = (D.y == 0) & (D.y_bronchiectasis == 0)
            sc = np.maximum(D.s.values, D.s_bronchiectasis.values)
        else:
            P, N = pf(D), nf(D); sc = D.s.values
        m = (P | N).values; y_ = P[m].astype(float).values
        r[f"{tag} n陽性/n陰性"] = f"{int(P.sum())}/{int(N.sum())}"
        r[f"{tag}"] = auroc(y_, sc[m])
        if tag == "OOF":
            lo, hi = boot_ci(y_, sc[m], Wtr[:, m]); r["OOF CI"] = f"[{fmt(lo)}, {fmt(hi)}]"
        r[f"{tag} 年齡配對"] = matched_auc(y_, sc[m], D.age.values[m])
    rows.append(r); print(r, flush=True)
Q7 = pd.DataFrame(rows); Q7.to_csv(T + "q7_clean_definitions.csv", index=False)

# gap decomposition: positives by wording group / quote type; negatives by exclusive group
rows = []
gap0 = 1 - OUT["oof"]
for col, lab_ in (("grp", "陽性寫法"), ("qtype", "陽性引句型態"), ("sev", "陽性程度")):
    for k, g in pos.groupby(col):
        a = pa(g, neg); w = len(g) / len(pos)
        rows.append({"切法": lab_, "組": ZHG.get(k, k), "佔陽性或陰性": w, "AUROC": a, "佔缺口": w * (1 - a) / gap0})
ex = np.select([neg.neg_type != "unmentioned", neg.y_bronchiectasis == 1, neg.grey_infilt, neg.grey_airway,
                neg.y_emphysema == 1, neg.n_oth > 0], ["absent（整體正常句＋否認）", "unmentioned：合併支擴", "unmentioned：peribronchial 浸潤字眼",
                                                      "unmentioned：樹芽／細支氣管炎", "unmentioned：合併肺氣腫", "unmentioned：其他肺病"],
               "unmentioned：無其他肺病")
for k in pd.unique(ex):
    g = neg[ex == k]; a = pa(pos, g); w = len(g) / len(neg)
    rows.append({"切法": "陰性組（互斥，依序）", "組": k, "佔陽性或陰性": w, "AUROC": a, "年齡配對": pm(pos, g), "佔缺口": w * (1 - a) / gap0})
Q7g = pd.DataFrame(rows); Q7g.to_csv(T + "q7_gap_decomposition.csv", index=False); print(Q7g.round(3).to_string(), flush=True)

json.dump({k: (float(v) if isinstance(v, (np.floating, float, int, np.integer)) else v) for k, v in OUT.items()},
          open(FA + "/work/analyze_out.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: (round(float(v), 4) if isinstance(v, (np.floating, float)) else v) for k, v in OUT.items()}, ensure_ascii=False, indent=1))
