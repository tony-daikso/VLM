"""Q12: how training-label handling changes a small CPU proxy model (labels are only masked / re-weighted inside this proxy's training;
evaluation always on the unchanged v6 labels, plus clean definitions).  Proxy = logistic on frozen OWL 5-lobe PCA (640) + logits of the
other 17 opt6 scores.  It is weaker than the current best, so only relative changes matter.  train 5-fold OOF, dev from full-train fit.
Variants: T0 current; T1 mask unmentioned negatives with pleural effusion / atelectasis / septal thickening; T2 mask unmentioned negatives in
comparison-only follow-up reports and reports without lung description; T3 = T1+T2 + use the existing v6.1 re-judge labels for training;
T4 down-weight mild-wording positives 0.5; T5 mask nodular / tree-in-bud positives.  Writes tables/q12_label_handling.csv"""
import sys, time
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/lung_opacity_analysis/src")
from lo_common import *

t0 = time.time()
M = pd.read_pickle(FA + "/work/master.pkl")
fl = M.findings.str.lower()
M["no_lung_desc"] = ~fl.str.contains(r"lung|parenchym|aeration|ventilation|pulmonary (?:nodule|parench)", regex=True)
M["comparison"] = (M.findings + " " + M.impression).str.lower().str.contains(r"previous|compar|prior exam|in the current exam|regress|progress|no significant (?:change|difference)", regex=True)
z = np.load(BK + "/owl_probe/full/cache/emb_matrix.npz")
vol = z["vol"]; pos_of = {v: i for i, v in enumerate(vol)}
idx = np.array([pos_of[v] for v in M.index])
E = z["E"][idx][:, :5].astype(np.float32); del z
n = len(M); E = E.reshape(n, 5, -1)
tr = (M.split == "train").values; dv = (M.split == "dev").values
mu = E[tr].reshape(-1, E.shape[2]).mean(0); sd = E[tr].reshape(-1, E.shape[2]).std(0) + 1e-6
E = (E - mu) / sd
pca = PCA(128, random_state=0).fit(E[tr][::3].reshape(-1, E.shape[2]))
Z = pca.transform(E.reshape(-1, E.shape[2])).reshape(n, 640).astype(np.float32); del E
Z /= Z[tr].std(0)
oth = [f for f in FINDINGS if f != F]
X = np.c_[Z, logit(M[["s_" + f for f in oth]].values)]
print("features", X.shape, time.time() - t0, flush=True)
y = M.y.values; y61 = M.y61.values; fold = M.fold.values
un = (M.status == "unmentioned").values
gray_cd = un & ((M.y_pleural_effusion == 1) | (M.y_atelectasis == 1) | (M.y_interlobular_septal_thickening == 1)).values
gray_rep = un & (M.comparison | M.no_lung_desc).values
mild = ((M.y == 1) & M.mild & ~M.severe).values
nod = ((M.y == 1) & M.grp.isin(["nodular", "tib"])).values
print("gray_cd", int((gray_cd & tr).sum()), "gray_rep", int((gray_rep & tr).sum()), flush=True)
V = {"T0 現行標籤": (y, np.ones(n)),
     "T1 遮掉合併肋膜積液／肺塌陷／小葉間隔增厚的 unmentioned 陰性": (np.where(gray_cd, np.nan, y), np.ones(n)),
     "T2 遮掉比較型或沒描述肺實質報告的 unmentioned 陰性": (np.where(gray_rep, np.nan, y), np.ones(n)),
     "T3 T1＋T2＋用既有 v6.1 重判標籤訓練": (np.where(gray_cd | gray_rep, np.nan, y61), np.ones(n)),
     "T4 輕度字眼陽性降權 0.5": (y, np.where(mild, .5, 1.0)),
     "T5 遮掉結節狀／樹芽型陽性": (np.where(nod, np.nan, y), np.ones(n))}
p_ = M.y == 1; n_ = M.y == 0
overt = p_ & ((M.side == "bilateral") | (M.nlobes >= 2) | M.severe | M.pattern.isin(["mixed", "consolidation"])) & ~(M.mild & ~M.severe)
EV = {"D0": (p_, n_), "D0b v6.1": (M.y61 == 1, M.y61 == 0), "D3 GGO 型": (p_ & (M.pattern == "ground_glass"), n_),
      "D5 明顯浸潤": (overt, n_), "D7 對無積液／肺塌陷陰性": (p_, n_ & (M.y_pleural_effusion == 0) & (M.y_atelectasis == 0))}
rows = []
for name, (yt, wt) in V.items():
    p = np.full(n, np.nan)
    for k in sorted(set(fold[tr])):
        a = tr & (fold != k) & ~np.isnan(yt); b = tr & (fold == k)
        p[b] = LogisticRegression(C=0.003, max_iter=3000).fit(X[a], yt[a], sample_weight=wt[a]).predict_proba(X[b])[:, 1]
    a = tr & ~np.isnan(yt)
    p[dv] = LogisticRegression(C=0.003, max_iter=3000).fit(X[a], yt[a], sample_weight=wt[a]).predict_proba(X[dv])[:, 1]
    r = {"訓練方式": name, "訓練例數": int(a.sum())}
    for ek, (pm, nm) in EV.items():
        for sn, sel in (("OOF", tr), ("dev", dv)):
            m = sel & (pm | nm).values
            yy = pm.values[m].astype(int)
            r[f"{sn} {ek}"] = auroc(yy, p[m])
            if ek == "D0":
                r[f"{sn} D0 年齡配對"] = matched_auc(yy, p[m], M.age.values[m])
    negm = tr & (M.y == 0).values
    r["陰性分數-年齡 Spearman"] = pd.Series(p[negm]).corr(pd.Series(M.age.values[negm]), method="spearman")
    rows.append(r); print(r, time.time() - t0, flush=True)
R = pd.DataFrame(rows); R.to_csv(FA + "/tables/q12_label_handling.csv", index=False); print(R.to_string())
