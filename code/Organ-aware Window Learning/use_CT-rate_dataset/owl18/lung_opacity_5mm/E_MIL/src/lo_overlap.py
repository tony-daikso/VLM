#!/usr/bin/env python3
"""肺浸潤 E_MIL：與既有融合的重疊檢查（OOF 主、dev 方向）。
  B_fusion ALL（pred_fusion.pkl preds['ALL']，logit，全 23,868 例）與 C_detector M5（preds.csv，rest_clean 15,420 train＋dev）。
  對每個參考分數 R：R 單獨、R＋MIL（fold 巢狀 logistic；dev = 全 OOF 擬合一次）、Δ 與病人 bootstrap CI、Spearman(MIL,R)。
usage: lo_overlap.py <TAG>  → tables/t5_overlap_<TAG>.csv"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lo_common import *  # noqa
install_guard()
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

tag = sys.argv[1]
SC = os.environ.get("LO_SC", SC); T = os.environ.get("LO_T", T)
L = pd.read_csv(LABELS, index_col="volume")
F_ = pd.read_csv(f"{SC}/fused_{tag}.csv", index_col=0)          # m = MIL logit (OOF train / dev), fused = s5+MIL
bf = pd.read_pickle(W + "/ext/pred_fusion.pkl")
ALL = pd.Series(bf["preds"]["ALL"], index=np.array(bf["vols"]))
cd = pd.read_csv(W + "/ext/preds.csv", index_col=0)
M5 = pd.Series(logit(cd["M5 s5＋nod5 log-prob＋統計（精簡）"].values), index=cd.index)
S5L = pd.Series(logit(L.s5.values), index=L.index)


def stack(D, cols):
    X = D[cols].values; y = D.y.values; f = D.fold.values
    tr = (D.split == "train").values; P = np.full(len(D), np.nan)
    for k in np.unique(f[tr]):
        fi = tr & (f != k); te = tr & (f == k)
        P[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[fi], y[fi]).decision_function(X[te])
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y[tr])
    if (~tr).any():
        P[~tr] = m.decision_function(X[~tr])
    return P


rows = []
for rname, R in (("B_fusion ALL", ALL), ("C_detector M5", M5)):
    D = F_[F_.y.notna()].copy()
    D = D[D.index.isin(R.index)]
    D["R"] = R.reindex(D.index).values; D["s5l"] = S5L.reindex(D.index).values
    D = D[D.R.notna()]
    D["fold"] = L.fold.reindex(D.index).values
    D["RM"] = stack(D, ["R", "m"])
    for sp_ in ("train", "dev"):
        X = D[D.split == sp_]
        if len(X) == 0:
            continue
        y = X.y.values; age = L.age.reindex(X.index).values
        W_ = boot_counts(L.patient_id.reindex(X.index).values, 1000, 0 if sp_ == "train" else 1)
        a_s5, a_R, a_RM, a_F = (boot_auc(y, X[c].values, W_) for c in ("s5l", "R", "RM", "fused"))
        rows.append({"參考": rname, "資料": "OOF" if sp_ == "train" else "dev", "n": len(X), "n 陽": int(y.sum()),
                     "s5": auroc(y, X.s5l.values), "參考單獨": auroc(y, X.R.values), "s5＋MIL": auroc(y, X.fused.values),
                     "參考＋MIL": auroc(y, X.RM.values), "Δ(參考＋MIL − 參考)": auroc(y, X.RM.values) - auroc(y, X.R.values),
                     "Δ CI": "[{:+.3f}, {:+.3f}]".format(*np.nanpercentile(a_RM - a_R, [2.5, 97.5])),
                     "參考 年齡配對": matched_auc(y, X.R.values, age), "參考＋MIL 年齡配對": matched_auc(y, X.RM.values, age),
                     "參考 增益 vs s5": auroc(y, X.R.values) - auroc(y, X.s5l.values),
                     "MIL 增益 vs s5": auroc(y, X.fused.values) - auroc(y, X.s5l.values),
                     "Spearman(MIL, 參考)": pd.Series(X.m.values).corr(pd.Series(X.R.values), method="spearman"),
                     "Spearman(MIL, s5)": pd.Series(X.m.values).corr(pd.Series(X.s5l.values), method="spearman")})
T5 = pd.DataFrame(rows)
T5.to_csv(f"{T}/t5_overlap_{tag}.csv", index=False)
pd.set_option("display.width", 250)
print(T5.to_string())
