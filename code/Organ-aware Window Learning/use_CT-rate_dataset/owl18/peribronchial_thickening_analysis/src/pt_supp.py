"""Q9: training-time label handling tested with a small logistic (frozen OWL 5-lobe PCA features + 18 current-best logits),
same frame as fibrosis_analysis/src/fa_supp.py.  Diagnostic only (relative changes); labels on disk are never changed.
train 5-fold OOF / dev.  Writes tables/q9_label_handling.csv"""
import sys, time
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/src")
from pt_common import *

t0 = time.time()
M = pd.read_pickle(FA + "/work/master.pkl")
q = M.quotes.str.lower()
thick = q.str.contains(r"thick|cuff|wall")
M["thickq"] = (M.y == 1) & thick
OTH = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]
M["grey"] = (M.y == 0) & (M.c_peri_infilt_any | M.c_tib_any | M.c_bronchitis_any)
M["clear"] = M.thickq & (M.sev != "輕度字眼") & (M.diffuse_kw | (M.nlobes >= 2) | (M.sev == "重度／明顯字眼") | M.kw_cuff)

z = np.load(BK + "/owl_probe/full/cache/emb_matrix.npz")
pos_of = {v: i for i, v in enumerate(z["vol"])}
idx = np.array([pos_of[v] for v in M.index])
E = z["E"][idx][:, :5].astype(np.float32); del z
n = len(M); E = E.reshape(n, 5, -1)
trm = (M.split == "train").values; dvm = (M.split == "dev").values
mu = E[trm].reshape(-1, E.shape[2]).mean(0); sd = E[trm].reshape(-1, E.shape[2]).std(0) + 1e-6
E = (E - mu) / sd
pca = PCA(128, random_state=0).fit(E[trm][::3].reshape(-1, E.shape[2]))
Z = pca.transform(E.reshape(-1, E.shape[2])).reshape(n, -1).astype(np.float32); del E
LG = np.c_[[logit(M["s_" + f].values) for f in FINDINGS]].T
X = np.c_[Z, LG]
X = StandardScaler().fit(X[trm]).transform(X)
print("features", X.shape, time.time() - t0, flush=True)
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
unm = (M.neg_type == "unmentioned").values; mild = ((M.sev == "輕度字眼") & (M.y == 1)).values
grey = M.grey.values; nonthick = ((M.y == 1) & ~M.thickq).values; clear = M.clear.values
SCHEMES = {
    "T0 現行標籤": one,
    "T1 unmentioned 降權 0.5": np.where(unm, .5, 1.),
    "T2 年齡平衡權重": age_bal(one),
    "T3 遮掉灰區陰性（peribronchial 浸潤、樹芽／細支氣管炎字眼）": np.where(grey, 0., 1.),
    "T4 輕度字眼陽性降權 0.5": np.where(mild, .5, 1.),
    "T5 遮掉引句沒寫增厚的陽性": np.where(nonthick, 0., 1.),
    "T6 只用明確增厚當陽性（其餘陽性遮掉）": np.where((y == 1) & ~clear, 0., 1.),
    "T7 T3＋T5": np.where(grey | nonthick, 0., 1.),
}
EV = {"D0": (lambda D: D.y == 1, lambda D: D.y == 0),
      "D1b 對整體正常句": (lambda D: D.y == 1, lambda D: D.neg_type == "absent_整體正常句"),
      "D2 有寫增厚的陽性": (lambda D: D.thickq, lambda D: D.y == 0),
      "D4 明確增厚": (lambda D: D.clear, lambda D: D.y == 0),
      "D5 陰性去灰區": (lambda D: D.y == 1, lambda D: (D.y == 0) & ~D.grey)}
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
R = pd.DataFrame(rows); R.to_csv(FA + "/tables/q9_label_handling.csv", index=False)
print(R.round(3).to_string()); print("done", time.time() - t0)
