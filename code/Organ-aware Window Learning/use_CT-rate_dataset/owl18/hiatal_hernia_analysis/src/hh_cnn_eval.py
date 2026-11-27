"""Evaluate the hiatus-crop CNN (work/cnn/scores_f*.pkl): CNN alone, CNN + current score, CNN + current + quant (cross-fitted LR on
train folds; dev from the fit on all train OOF).  Rows restricted to the folds that have CNN OOF.  Writes tables/q4f_cnn_fusion.csv"""
import sys, glob
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_analysis/src")
from hh_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
Q = pd.read_pickle(FA + "/work/quant_all.pkl"); QF = [c for c in Q.columns if c.startswith("q_") and c != "q_heartbot_z"]
for c in QF:
    M["log_" + c] = np.sign(Q[c]) * np.log1p(np.abs(Q[c]))
ALLQ = ["log_" + c for c in QF]
oof = pd.Series(np.nan, index=M.index); devs = []
for f in sorted(glob.glob(FA + "/work/cnn/scores_f*.pkl")):
    S = pd.read_pickle(f); oof = oof.fillna(S.oof)
    devs.append(S.dev)
    print(f, S.oof.notna().sum())
M["cnn"] = oof; M["cnn_dev"] = pd.concat(devs, axis=1).mean(1)
tr = M[(M.split == "train") & M.cnn.notna()].copy(); dv = M[M.split == "dev"].copy(); dv["cnn"] = dv.cnn_dev
folds = sorted(tr.fold.unique()); print("folds", folds, "rows", len(tr), "dev cnn models", len(devs))
dv = dv[dv.cnn.notna()]
for D in (tr, dv):
    D["ls"] = logit(D.s); D["lc"] = logit(D.cnn)
Wtr = boot_counts(tr.patient_id.values, 500, 0); Wdv = boot_counts(dv.patient_id.values, 500, 1)


def fuse(cols, name):
    X = tr[cols].astype(float); Xd = dv[cols].astype(float); med = X.median()
    X = X.fillna(med).values; Xd = Xd.fillna(med).values
    mu, sd = X.mean(0), X.std(0) + 1e-9; X = (X - mu) / sd; Xd = (Xd - mu) / sd
    y = tr.y.values.astype(int); o = np.zeros(len(tr))
    if len(folds) > 1:
        for k in folds:
            m = (tr.fold == k).values
            o[m] = LogisticRegression(max_iter=5000).fit(X[~m], y[~m]).predict_proba(X[m])[:, 1]
    else:  # single fold: 5-fold CV inside it (patient-grouped by patient_id hash)
        g = pd.util.hash_array(tr.patient_id.values.astype(str)) % 5
        for k in range(5):
            m = g == k
            o[m] = LogisticRegression(max_iter=5000).fit(X[~m], y[~m]).predict_proba(X[m])[:, 1]
    p = LogisticRegression(max_iter=5000).fit(X, y).predict_proba(Xd)[:, 1]
    d0 = np.array([auroc(tr.y.values, o, w) - auroc(tr.y.values, tr.s.values, w) for w in Wtr])
    dd = np.array([auroc(dv.y.values, p, w) - auroc(dv.y.values, dv.s.values, w) for w in Wdv])
    return {"模型": name, "OOF": auroc(tr.y, o), "ΔOOF vs 現行": auroc(tr.y, o) - auroc(tr.y, tr.s),
            "ΔOOF 95% CI": f"[{fmt(np.percentile(d0, 2.5))}, {fmt(np.percentile(d0, 97.5))}]",
            "OOF 年齡配對": matched_auc(tr.y, o, tr.age), "Δ年齡配對": matched_auc(tr.y, o, tr.age) - matched_auc(tr.y, tr.s, tr.age),
            "dev": auroc(dv.y, p), "Δdev": auroc(dv.y, p) - auroc(dv.y, dv.s),
            "Δdev 95% CI": f"[{fmt(np.percentile(dd, 2.5))}, {fmt(np.percentile(dd, 97.5))}]",
            "dev 年齡配對": matched_auc(dv.y, p, dv.age), "Δdev 年齡配對": matched_auc(dv.y, p, dv.age) - matched_auc(dv.y, dv.s, dv.age)}


rows = [{"模型": "現行最佳（同列）", "OOF": auroc(tr.y, tr.s), "OOF 年齡配對": matched_auc(tr.y, tr.s, tr.age),
         "dev": auroc(dv.y, dv.s), "dev 年齡配對": matched_auc(dv.y, dv.s, dv.age)},
        {"模型": "裂孔局部 CNN 單獨", "OOF": auroc(tr.y, tr.cnn), "ΔOOF vs 現行": auroc(tr.y, tr.cnn) - auroc(tr.y, tr.s),
         "OOF 年齡配對": matched_auc(tr.y, tr.cnn, tr.age), "dev": auroc(dv.y, dv.cnn), "Δdev": auroc(dv.y, dv.cnn) - auroc(dv.y, dv.s),
         "dev 年齡配對": matched_auc(dv.y, dv.cnn, dv.age)},
        fuse(["ls", "lc"], "現行＋CNN（LR）"),
        fuse(["ls"] + ALLQ, "現行＋quant（LR，同列對照）"),
        fuse(["ls", "lc"] + ALLQ, "現行＋CNN＋quant（LR）")]
R = pd.DataFrame(rows); tag = "".join(map(str, folds))
R.to_csv(T + f"q4f_cnn_fusion_folds{tag}.csv", index=False)
print(md_table(R))
# subgroup view for the best
tr["sub"] = np.where(tr.y == 0, "neg", tr.sizeg.fillna("") + "|" + tr.typeg.fillna(""))
for k in ["small|sliding", "nosize|sliding", "nosize|notype", "nosize|parae"]:
    E = tr[(tr["sub"] == k) | (tr.y == 0)]
    print(k, int(E.y.sum()), "current", fmt(auroc(E.y, E.s)), "cnn", fmt(auroc(E.y, E.cnn)))
