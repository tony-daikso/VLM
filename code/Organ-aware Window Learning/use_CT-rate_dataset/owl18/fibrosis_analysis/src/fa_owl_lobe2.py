"""Q5 supplement: prior-free lobe localisation of the OWL lobe-level model (same model as fa_owl.py A).
(a) per lobe j: among positives with stated lobes, AUROC of lobe-j score for 'j reported' vs 'j not reported'
(b) top-1 after centring each lobe score by its mean over negatives (removes the lobe prior)
(c) side: unilateral positives, AUROC of (mean left-lobe score - mean right-lobe score) for left vs right
(d) same as (c) with raw OWL lobe PCA features via a small logistic (OOF) trained on left-vs-right unilateral positives
Writes tables/q5_owl_lobe_priorfree.csv"""
import sys, time
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/fibrosis_analysis/src")
from fa_common import *

t0 = time.time()
M = pd.read_pickle(FA + "/work/master.pkl")
z = np.load(BK + "/owl_probe/full/cache/emb_matrix.npz")
vol = z["vol"]; P = z["P"]
pos_of = {v: i for i, v in enumerate(vol)}
idx = np.array([pos_of[v] for v in M.index])
E = z["E"][idx][:, :5].astype(np.float32); Pr = P[idx][:, :5]; del z
n = len(M); E = E.reshape(n, 5, -1)
LOB = ["LUL", "LLL", "RUL", "RML", "RLL"]
tr = (M.split == "train").values; dv = (M.split == "dev").values
mu = E[tr].reshape(-1, E.shape[2]).mean(0); sd = E[tr].reshape(-1, E.shape[2]).std(0) + 1e-6
E = (E - mu) / sd
pca = PCA(128, random_state=0).fit(E[tr][::3].reshape(-1, E.shape[2]))
Z = pca.transform(E.reshape(-1, E.shape[2])).reshape(n, 5, 128).astype(np.float32); del E
Z /= Z[tr].reshape(-1, 128).std(0)
y = M.y.values; fold = M.fold.values; folds = sorted(set(fold[tr]))
rep = np.zeros((n, 5), bool)
for i, s in enumerate(M.lobes.values):
    for j, l in enumerate(LOB):
        rep[i, j] = l in s.split(",")
ylob = np.where(y[:, None] == 1, np.where(rep, 1.0, np.nan), np.where(y[:, None] == 0, 0.0, np.nan))
Xl = np.concatenate([Z, np.broadcast_to(np.eye(5, dtype=np.float32), (n, 5, 5))], 2)
LS = np.full((n, 5), np.nan)
for k in folds + ["dev"]:
    a = tr & ((fold != k) if k != "dev" else True)
    b = (tr & (fold == k)) if k != "dev" else dv
    Xa = Xl[a].reshape(-1, Xl.shape[2]); ya = ylob[a].reshape(-1); ok = ~np.isnan(ya) & Pr[a].reshape(-1)
    m = LogisticRegression(C=0.01, max_iter=3000).fit(Xa[ok], ya[ok])
    LS[b] = m.decision_function(Xl[b].reshape(-1, Xl.shape[2])).reshape(-1, 5)
LS[~Pr] = np.nan
np.save(FA + "/work/owl_lobe_scores.npy", LS)
rows = []
for nm, sel in [("train OOF", tr), ("dev", dv)]:
    posl = sel & (y == 1) & (rep.sum(1) >= 1) & (rep.sum(1) <= 4) & Pr.all(1)
    for j, l in enumerate(LOB):
        rows.append({"資料": nm, "指標": f"(a) {l} 分數：報告含 {l} 對 不含（陽性內）", "n": int(posl.sum()),
                     "值": auroc(rep[posl, j].astype(float), LS[posl, j])})
    cen = LS - np.nanmean(LS[sel & (y == 0)], 0)
    one = sel & (y == 1) & (rep.sum(1) == 1) & Pr.all(1)
    rows.append({"資料": nm, "指標": "(b) 單一肺葉陽性：置中後報告肺葉排第 1 名比例（機率 .20）", "n": int(one.sum()),
                 "值": float((np.argmax(cen[one], 1) == np.argmax(rep[one], 1)).mean())})
    uni = sel & (y == 1) & M.side.isin(["left", "right"]).values & Pr.all(1)
    d = np.nanmean(cen[:, :2], 1) - np.nanmean(cen[:, 2:], 1)
    rows.append({"資料": nm, "指標": "(c) 單側陽性：左葉平均−右葉平均 分辨 左 對 右（AUROC）", "n": int(uni.sum()),
                 "值": auroc((M.side.values[uni] == "left").astype(float), d[uni])})
# (d) direct left-vs-right logistic on lobe features (unilateral positives only), OOF
uni_all = (y == 1) & M.side.isin(["left", "right"]).values & Pr.all(1)
X = np.c_[Z[:, :2].mean(1) - Z[:, 2:].mean(1), Z[:, 0] - Z[:, 2], Z[:, 1] - Z[:, 4]]
yl = (M.side.values == "left").astype(float)
p = np.full(n, np.nan)
for k in folds + ["dev"]:
    a = tr & uni_all & ((fold != k) if k != "dev" else True)
    b = (tr & uni_all & (fold == k)) if k != "dev" else (dv & uni_all)
    p[b] = LogisticRegression(C=0.01, max_iter=3000).fit(X[a], yl[a]).predict_proba(X[b])[:, 1]
for nm, sel in [("train OOF", tr), ("dev", dv)]:
    m = sel & uni_all
    rows.append({"資料": nm, "指標": "(d) 單側陽性：OWL 左右差特徵小 logistic 分辨 左 對 右（AUROC）", "n": int(m.sum()), "值": auroc(yl[m], p[m])})
R = pd.DataFrame(rows); R.to_csv(FA + "/tables/q5_owl_lobe_priorfree.csv", index=False)
print(md_table(R)); print("done", time.time() - t0)
