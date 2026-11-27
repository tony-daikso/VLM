"""Q4b: evaluate hiatus quant features (work/quant_all.pkl, all train+dev) -- single-feature AUROC (+ age-matched), cross-fitted
fusion with the current best score (train folds -> OOF; dev from the full-train fit), patient-bootstrap CI of the delta,
per-subgroup effect.  Labels never changed.  Writes tables/q4c_*, q4d_*, q4e_* csv + work/fused_scores.pkl"""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_analysis/src")
from hh_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl").join(pd.read_pickle(FA + "/work/derived.pkl"))
Q = pd.read_pickle(FA + "/work/quant_all.pkl")
print("quant rows", len(Q), "err", Q["err"].notna().sum() if "err" in Q else 0)
QF = [c for c in Q.columns if c.startswith("q_")]
M = M.join(Q[QF])
# size-normalised variants
M["q_eso_distal_max_per_heart"] = M.q_eso_distal_max_mm2 / M.q_heart_ml ** (2 / 3)
M["q_eso_distal_max_per_ap"] = M.q_eso_distal_max_mm2 / M.q_ap_mm ** 2
M["q_eso_distal_minus_mid"] = M.q_eso_distal_max_mm2 - M.q_eso_mid_med_mm2
QF = QF + ["q_eso_distal_max_per_heart", "q_eso_distal_max_per_ap", "q_eso_distal_minus_mid"]
QF = [c for c in QF if c != "q_heartbot_z"]
tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()
Wtr = boot_counts(tr.patient_id.values, 1000, 0); Wdv = boot_counts(dv.patient_id.values, 1000, 1)
N = tr[tr.y == 0]

ZH_F = {"q_eso_distal_max_mm2": "食道遠端 60 mm 內最大截面積（TS esophagus）", "q_eso_distal_mean_mm2": "食道遠端平均截面積",
        "q_eso_distal_ratio": "遠端最大／中段截面積比", "q_eso_distal_minus_mid": "遠端最大 − 中段截面積",
        "q_eso_distal_max_per_heart": "遠端最大截面積／心臟體積^(2/3)", "q_eso_distal_max_per_ap": "遠端最大截面積／胸廓前後徑²",
        "q_eso_ml_below_hb10": "心臟底部＋12 mm 以下的食道體積", "q_eso_ml": "食道總體積", "q_eso_mid_med_mm2": "食道中段截面積中位數",
        "q_eso_bot_rel_heart_mm": "食道最低點相對心臟底部高度", "q_eso_bot_rel_liver_mm": "食道最低點相對肝頂高度",
        "q_sto_top_rel_heart_mm": "胃頂相對心臟底部高度", "q_sto_top_rel_liver_mm": "胃頂相對肝頂高度",
        "q_sto_above_heartbot_ml": "心臟底部以上的胃體積", "q_sto_above_hb6_ml": "心臟底部 +6 mm 以上的胃體積",
        "q_sto_above_liver_ml": "肝頂以上的胃體積", "q_sto_med_above_liver_ml": "肝頂以上、食道軸 ±36 mm 內的胃體積",
        "q_sto_med_above_heartbot_ml": "心臟底部以上、食道軸 ±36 mm 內的胃體積", "q_sto_ml": "胃總體積（TS）",
        "q_union_hiatus_max_mm2": "裂孔窗（心底 −9～+45 mm）食道∪胃最大截面積", "q_union_hb_to_15_ml": "心底以上 45 mm 內食道∪胃體積",
        "q_retro_box_ml": "心後縱膈框體積", "q_retro_soft_ml": "心後縱膈軟組織（HU>−100）", "q_retro_fat_ml": "心後縱膈脂肪",
        "q_retro_air_ml": "心後縱膈非肺空氣（HU≤−400）", "q_eso_distal_air_frac": "遠端食道內空氣比例",
        "q_eso_distal_hu_med": "遠端食道 HU 中位數", "q_sto_above_hb_air_ml": "心底以上胃內空氣", "q_heart_ml": "心臟體積",
        "q_ap_mm": "心底層胸廓前後徑", "q_livertop_rel_heart_mm": "肝頂相對心臟底部"}

rows = []
for c in QF:
    v = tr[c].values.astype(float); ok = ~np.isnan(v)
    a = auroc(tr.y.values[ok], v[ok]); sg = 1 if a >= .5 else -1
    rows.append({"特徵": c, "說明": ZH_F.get(c, ""), "AUROC": max(a, 1 - a), "方向": "高→陽性" if sg > 0 else "低→陽性",
                 "年齡配對": matched_auc(tr.y.values, sg * v, tr.age.values),
                 "陰性中與年齡 Spearman": N[c].corr(N.age, method="spearman"), "與現行分數 Spearman": tr[c].corr(tr.s, method="spearman"),
                 "dev": auroc(dv.y.values, sg * dv[c].values.astype(float)),
                 "dev 年齡配對": matched_auc(dv.y.values, sg * dv[c].values.astype(float), dv.age.values)})
S1 = pd.DataFrame(rows).sort_values("年齡配對", ascending=False); S1.to_csv(T + "q4c_quant_single_auc.csv", index=False)
print(md_table(S1), flush=True)

for D in (tr, dv):
    D["ls"] = logit(D.s)
    for c in QF:
        D["log_" + c] = np.sign(D[c]) * np.log1p(np.abs(D[c]))


def fuse(cols, name, gbm=False, C=1.0):
    X = tr[["ls"] + cols].astype(float); Xd = dv[["ls"] + cols].astype(float)
    med = X.median(); X = X.fillna(med).values; Xd = Xd.fillna(med).values
    mu, sd = X.mean(0), X.std(0) + 1e-9; X = (X - mu) / sd; Xd = (Xd - mu) / sd
    y = tr.y.values.astype(int); oof = np.zeros(len(tr))
    mk = (lambda: HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=.04, min_samples_leaf=60,
                                                 l2_regularization=2.0, random_state=0)) if gbm \
        else (lambda: LogisticRegression(C=C, max_iter=5000))
    for k in sorted(tr.fold.unique()):
        m = (tr.fold == k).values
        oof[m] = mk().fit(X[~m], y[~m]).predict_proba(X[m])[:, 1]
    pdv = mk().fit(X, y).predict_proba(Xd)[:, 1]
    d0 = np.array([auroc(tr.y.values, oof, w) - auroc(tr.y.values, tr.s.values, w) for w in Wtr[:500]])
    dd = np.array([auroc(dv.y.values, pdv, w) - auroc(dv.y.values, dv.s.values, w) for w in Wdv[:500]])
    r = {"模型": name, "特徵數": len(cols), "OOF": auroc(tr.y, oof), "ΔOOF": auroc(tr.y, oof) - auroc(tr.y, tr.s),
         "ΔOOF 95% CI": f"[{fmt(np.percentile(d0, 2.5))}, {fmt(np.percentile(d0, 97.5))}]",
         "OOF 年齡配對": matched_auc(tr.y, oof, tr.age), "Δ年齡配對": matched_auc(tr.y, oof, tr.age) - matched_auc(tr.y, tr.s, tr.age),
         "dev": auroc(dv.y, pdv), "Δdev": auroc(dv.y, pdv) - auroc(dv.y, dv.s),
         "Δdev 95% CI": f"[{fmt(np.percentile(dd, 2.5))}, {fmt(np.percentile(dd, 97.5))}]",
         "dev 年齡配對": matched_auc(dv.y, pdv, dv.age), "Δdev 年齡配對": matched_auc(dv.y, pdv, dv.age) - matched_auc(dv.y, dv.s, dv.age)}
    print(r, flush=True)
    return r, oof, pdv


ESO = ["log_q_eso_distal_max_mm2", "log_q_eso_distal_mean_mm2", "q_eso_distal_ratio", "log_q_eso_ml_below_hb10", "log_q_eso_mid_med_mm2",
       "q_eso_bot_rel_heart_mm"]
ALLQ = ["log_" + c for c in QF]
GEO = ["sto_top_rel_heart_mm", "eso_ml", "sto_ml", "eso_len_mm"]
rows = []; keep = {}
r, o, d = fuse([], "現行分數重新校準（對照）"); rows.append(r)
r, o, d = fuse(["log_q_eso_distal_max_mm2"], "＋食道遠端最大截面積（1 個）"); rows.append(r); keep["one"] = (o, d)
r, o, d = fuse(ESO, "＋食道遠端特徵 6 個（LR）"); rows.append(r); keep["eso"] = (o, d)
r, o, d = fuse(ALLQ, f"＋全部 quant {len(ALLQ)} 個（LR）"); rows.append(r); keep["allq"] = (o, d)
r, o, d = fuse(ALLQ + GEO + ["age", "female"], "＋全部 quant＋幾何＋年齡性別（GBM）", gbm=True); rows.append(r); keep["gbm"] = (o, d)
# quant only (no current score) to see their standalone level
X = tr[ALLQ].astype(float); med = X.median()
oq = np.zeros(len(tr))
for k in sorted(tr.fold.unique()):
    m = (tr.fold == k).values
    mdl = HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=.04, min_samples_leaf=60, l2_regularization=2.0, random_state=0)
    oq[m] = mdl.fit(X.fillna(med).values[~m], tr.y.values[~m].astype(int)).predict_proba(X.fillna(med).values[m])[:, 1]
dq = HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=.04, min_samples_leaf=60, l2_regularization=2.0,
                                    random_state=0).fit(X.fillna(med).values, tr.y.values.astype(int)).predict_proba(dv[ALLQ].astype(float).fillna(med).values)[:, 1]
rows.append({"模型": "只用 quant（GBM，不含現行分數）", "特徵數": len(ALLQ), "OOF": auroc(tr.y, oq), "OOF 年齡配對": matched_auc(tr.y, oq, tr.age),
             "dev": auroc(dv.y, dq), "dev 年齡配對": matched_auc(dv.y, dq, dv.age)})
F4 = pd.DataFrame(rows); F4.to_csv(T + "q4d_quant_fusion.csv", index=False)
print(md_table(F4), flush=True)

# per-subgroup effect of the best LR fusion
best = "eso" if F4.loc[2, "ΔOOF"] >= F4.loc[3, "ΔOOF"] - .001 else "allq"
tr["s_fused"] = keep[best][0]; dv["s_fused"] = keep[best][1]
rows = []
def sub(nm, mt, md_=None):
    E = tr[mt | (tr.y == 0)]
    r = {"子群": nm, "n 陽性": int((mt & (tr.y == 1)).sum()), "現行 AUROC": auroc(E.y, E.s), "融合 AUROC": auroc(E.y, E.s_fused),
         "現行 年齡配對": matched_auc(E.y, E.s, E.age), "融合 年齡配對": matched_auc(E.y, E.s_fused, E.age)}
    r["Δ"] = r["融合 AUROC"] - r["現行 AUROC"]; r["Δ年齡配對"] = r["融合 年齡配對"] - r["現行 年齡配對"]
    rows.append(r)
sub("全部陽性", tr.y == 1)
for k in ["small", "nosize", "large"]:
    sub(f"大小：{k}", tr.sizeg == k)
for k in ["sliding", "parae", "notype"]:
    sub(f"型態：{k}", tr.typeg == k)
sub("small × sliding", (tr.sizeg == "small") & (tr.typeg == "sliding"))
for lab, lo, hi in zip(AGE_LAB, AGE_BINS[:-1], AGE_BINS[1:]):
    m = (tr.age >= lo) & (tr.age < hi)
    E = tr[m]
    r = {"子群": f"年齡層 {lab}（陽性與陰性都限此層）", "n 陽性": int(E.y.sum()), "現行 AUROC": auroc(E.y, E.s), "融合 AUROC": auroc(E.y, E.s_fused),
         "現行 年齡配對": matched_auc(E.y, E.s, E.age), "融合 年齡配對": matched_auc(E.y, E.s_fused, E.age)}
    r["Δ"] = r["融合 AUROC"] - r["現行 AUROC"]; r["Δ年齡配對"] = r["融合 年齡配對"] - r["現行 年齡配對"]; rows.append(r)
S5 = pd.DataFrame(rows); S5.to_csv(T + "q4e_fusion_by_subgroup.csv", index=False)
print("best fusion =", best); print(md_table(S5), flush=True)
pd.concat([tr[["s", "s_fused"]], dv[["s", "s_fused"]]]).to_pickle(FA + "/work/fused_scores.pkl")
# quantiles of the key feature by group (for the report)
tr["grp"] = np.where(tr.y == 0, "陰性", tr.sizeg.fillna("") + "|" + tr.typeg.fillna(""))
print(tr.groupby("grp").q_eso_distal_max_mm2.describe(percentiles=[.25, .5, .75]).round(0).to_string())
