"""Q8 肺氣腫: training-time label handling tested with a small logistic (OWL 5-lobe PCA features from em_owl.py + 18 current-best
logits), train 5-fold OOF / dev.  Adapted from fibrosis_analysis/fa_supp.py part (2).  Writes tables/q8_label_handling.csv"""
import sys, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/emphysema_analysis/src")
from em_common import *

t0 = time.time()
M = pd.read_pickle(FA + "/work/master.pkl")
M["grey"] = (M.y == 0) & ((M.rep_cyst != "") | (M.rep_hyperinf != "") | (M.rep_airtrap != "") | (M.rep_bulla != ""))
Z = np.load(FA + "/work/owl_Z.npy"); n = len(M)
LG = np.c_[[logit(M["s_" + f].values if f != F else M.s.values) for f in FINDINGS]].T
trm = (M.split == "train").values; dvm = (M.split == "dev").values
X = np.c_[Z.reshape(n, -1), LG]
X = StandardScaler().fit(X[trm]).transform(X)
y = M.y.values; lab = ~np.isnan(y); fold = M.fold.values; folds = sorted(set(fold[trm]))
age = M.age.values; abin = np.floor(np.nan_to_num(age, nan=50) / 5)


def age_bal(base):
    w = base.copy()
    for b in np.unique(abin):
        m = trm & lab & (abin == b)
        npos = (w[m & (y == 1)]).sum(); nneg = (w[m & (y == 0)]).sum()
        if npos > 0 and nneg > 0:
            w[m & (y == 0)] *= npos / nneg * ((w[trm & lab & (y == 0)]).sum() / max((w[trm & lab & (y == 1)]).sum(), 1))
        elif nneg > 0:
            w[m & (y == 0)] *= 0.1
    return w


one = np.ones(n)
unm = (M.neg_type == "unmentioned").values; mild = ((M.sev == "輕度字眼") & (M.y == 1)).values; grey = M.grey.values
marked = ((M.y == 1) & ((M.sev == "中重度字眼") | M.grp.isin(["panlob", "bullous", "mixed"]))).values
SCHEMES = {
    "T0 現行標籤": one,
    "T1 unmentioned 降權 0.5": np.where(unm, .5, 1.),
    "T1b ≥50 歲 unmentioned 降權 0.5（可能漏報）": np.where(unm & (np.nan_to_num(age) >= 50), .5, 1.),
    "T2 年齡平衡權重（每 5 歲層陰陽比相同）": age_bal(one),
    "T3 遮掉灰區字句陰性（air cyst／通氣增加／air trapping／bulla）": np.where(grey, 0., 1.),
    "T4 輕度字眼陽性降權 0.5": np.where(mild, .5, 1.),
    "T6 只用明顯肺氣腫當陽性（其餘陽性遮掉）": np.where((y == 1) & ~marked, 0., 1.),
}
EV = {"D0": (lambda D: D.y == 1, lambda D: D.y == 0),
      "D1b 對整體正常句": (lambda D: D.y == 1, lambda D: D.neg_type == "absent_整體正常句"),
      "D5 明顯肺氣腫": (lambda D: (D.y == 1) & ((D.sev == "中重度字眼") | D.grp.isin(["panlob", "bullous", "mixed"])), lambda D: D.y == 0),
      "D6 輕度字眼": (lambda D: (D.y == 1) & (D.sev == "輕度字眼"), lambda D: D.y == 0),
      "D8 陰性去灰區": (lambda D: D.y == 1, lambda D: (D.y == 0) & ~D.grey)}
rows = []
for nm, w in list(SCHEMES.items()) + [("參照：現行最佳分數（不重訓）", None)]:
    if w is None:
        p = M.s.values
    else:
        p = np.full(n, np.nan)
        for k in folds + ["dev"]:
            a = trm & lab & (w > 0) & ((fold != k) if k != "dev" else True)
            b = (trm & (fold == k)) if k != "dev" else dvm
            m = LogisticRegression(C=0.01, max_iter=3000).fit(X[a], y[a], sample_weight=w[a]); p[b] = m.decision_function(X[b])
    r = {"訓練方式": nm}
    for tag, sel in [("OOF", trm), ("dev", dvm)]:
        D = M[sel]; pp = p[sel]
        for en, (pf, nf) in EV.items():
            P_, N_ = pf(D).values, nf(D).values; mm = P_ | N_
            r[f"{tag} {en}"] = auroc(P_[mm].astype(float), pp[mm])
        mm = lab[sel]
        r[f"{tag} D0 年齡配對"] = matched_auc(y[sel][mm], pp[mm], age[sel][mm])
        neg = mm & (y[sel] == 0)
        r[f"{tag} 陰性分數-年齡 Spearman"] = pd.Series(pp[neg]).corr(pd.Series(age[sel][neg]), method="spearman")
    rows.append(r)
    print(nm, time.time() - t0, flush=True)
R = pd.DataFrame(rows); R.to_csv(FA + "/tables/q8_label_handling.csv", index=False)
print(md_table(R)); print("done", time.time() - t0)
