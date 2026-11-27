"""Extra CPU checks (labels never changed; train 5-fold OOF cross-fitted, dev direction only):
(1) hierarchical use of the consolidation score (max / noisy-or / logistic);
(2) kernel-conditional recalibration (logistic: logit + kernel dummies + kernel x logit), cross-fitted;
(3) det5mm nodule-detector fusion + kernel terms on the det5mm subset;
(4) within-kernel AUROC restricted to GGO-type positives.  Writes tables/q11_extra.csv"""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/lung_opacity_analysis/src")
from lo_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
DC = O + "/det5mm/cls/"
a = pd.read_csv(DC + "pred_oof_main_v3.csv", index_col="volume")[["both_logp0", "both_logp1", "both_logp2"]]; a.columns = ["lp0", "lp1", "lp2"]
b = pd.read_csv(DC + "pred_dev_v3_both.csv", index_col="volume"); b.columns = ["lp0", "lp1", "lp2"]
M = M.join(pd.concat([a, b]))
KER = ["YA", "Br40f", "Bl56f", "EA", "A", "Bl57d", "B"]
M["kg"] = M.kernel.where(M.kernel.isin(KER), "other")
rows = []


def run(name, d, Xf, extra_cols=None):
    tr = d[(d.split == "train") & d.y.notna()]; dv = d[(d.split == "dev") & d.y.notna()]
    yt = tr.y.values.astype(int); yd = dv.y.values.astype(int); fo = tr.fold.values
    X = Xf(tr); Xd = Xf(dv)
    o = np.full(len(yt), np.nan)
    for k in sorted(np.unique(fo)):
        m = fo == k
        o[m] = LogisticRegression(C=1.0, max_iter=5000).fit(X[~m], yt[~m]).predict_proba(X[m])[:, 1]
    od = LogisticRegression(C=1.0, max_iter=5000).fit(X, yt).predict_proba(Xd)[:, 1]
    W = boot_counts(tr.patient_id.values, 1000, seed=11)
    base = np.array([auroc(yt, tr.s.values, w) for w in W]); new = np.array([auroc(yt, o, w) for w in W])
    dlt = new - base
    r = {"檢查": name, "n_train": len(yt), "現行 OOF": auroc(yt, tr.s.values), "新 OOF": auroc(yt, o),
         "ΔOOF": auroc(yt, o) - auroc(yt, tr.s.values), "ΔOOF_CI": f"[{np.percentile(dlt, 2.5):+.4f}, {np.percentile(dlt, 97.5):+.4f}]",
         "新 OOF 年齡配對": matched_auc(yt, o, tr.age.values), "現行 dev": auroc(yd, dv.s.values), "新 dev": auroc(yd, od)}
    rows.append(r); print(r, flush=True)


L = lambda d: logit(d.s.values)[:, None]
C = lambda d: logit(d.s_consolidation.values)[:, None]
run("max(肺浸潤, 實質化) 分數", M.assign(s2=np.maximum(M.s, M.s_consolidation)), lambda d: logit(d.s2.values)[:, None])
run("logistic：肺浸潤 logit＋實質化 logit", M, lambda d: np.c_[L(d), C(d)])
kd = lambda d: pd.get_dummies(d.kg).reindex(columns=KER[1:] + ["other"], fill_value=0).values.astype(float)
run("kernel 條件化再校正（logit＋kernel＋kernel×logit）", M, lambda d: np.c_[L(d), kd(d), kd(d) * L(d)])
D5 = M[M.lp0.notna()]
run("det5mm 子集：現行＋結節偵測 3 類", D5, lambda d: np.c_[L(d), d[["lp0", "lp1", "lp2"]].values])
run("det5mm 子集：現行＋結節偵測 3 類＋kernel 條件化", D5, lambda d: np.c_[L(d), d[["lp0", "lp1", "lp2"]].values, kd(d), kd(d) * L(d)])
run("det5mm 子集：現行＋結節偵測＋實質化 logit", D5, lambda d: np.c_[L(d), d[["lp0", "lp1", "lp2"]].values, C(d)])
R = pd.DataFrame(rows); R.to_csv(T + "q11_extra.csv", index=False); print(R.to_string())

tr = M[(M.split == "train") & M.y.notna()]
rows = []
for k in KER:
    g = tr[tr.kg == k]; gp = g[(g.y == 1) & (g.pattern == "ground_glass")]; gn = g[g.y == 0]
    d = pd.concat([gp, gn])
    rows.append({"kernel": k, "n": len(g), "GGO 陽性 n": len(gp), "GGO 型 AUROC（同 kernel 陰性）": auroc(d.y.values, d.s.values),
                 "GGO 年齡配對": matched_auc(d.y.values, d.s.values, d.age.values), "陰性平均分數": gn.s.mean(), "陰性年齡中位數": gn.age.median(),
                 "陽性中位分數": g[g.y == 1].s.median(), "z 間距中位數": g.zsp.median()})
K = pd.DataFrame(rows); K.to_csv(T + "q11_kernel_ggo.csv", index=False); print(K.to_string())
