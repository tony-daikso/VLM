"""Q5b: OWL per-lobe unit features (frozen; owl_probe/full/cache/emb_matrix.npz, units 0-4 = LUL LLL RUL RML RLL,
4 windows x 448) for 馬賽克衰減.  Mosaic is bilateral/diffuse in 92% of positives, so no lobe localisation; instead
case-level small logistic on (B0) mean-lobe PCA, (B1) 5-lobe concat, (B2) mean + inter-lobe dispersion (SD / range across
lobes = heterogeneity between lobes), (B3) per-window mean (which CT window carries the signal).
All OOF with split.csv folds (train); dev from the full-train fit (direction only).  Fusion with the current best score =
2-feature logistic cross-fitted on the same folds.  Writes tables/q5_owl_case_models.csv, work/owl_scores.pkl
(adapted from fibrosis_analysis/src/fa_owl.py part B)"""
import sys, time
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_attenuation_analysis/src")
from ma_common import *

t0 = time.time()
M = pd.read_pickle(FA + "/work/master.pkl")
z = np.load(BK + "/owl_probe/full/cache/emb_matrix.npz")
vol = z["vol"]; units = list(z["units"]); P = z["P"]
assert units[:5] == ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]
pos_of = {v: i for i, v in enumerate(vol)}
idx = np.array([pos_of[v] for v in M.index])
E = z["E"][idx][:, :5].astype(np.float32)          # n,5,4,448
Pr = P[idx][:, :5]
del z
n = len(M)
tr = (M.split == "train").values; dv = (M.split == "dev").values
y = M.y.values; fold = M.fold.values; lab = ~np.isnan(y); folds = sorted(set(fold[tr]))
# per-window case means (4 x 448) -> PCA 32 each
Ew = np.nanmean(np.where(Pr[..., None, None], E, np.nan), 1)          # n,4,448
Ew = np.nan_to_num(Ew)
E = E.reshape(n, 5, -1)
mu = E[tr].reshape(-1, E.shape[2]).mean(0); sd = E[tr].reshape(-1, E.shape[2]).std(0) + 1e-6
E = (E - mu) / sd
pca = PCA(128, random_state=0).fit(E[tr][::3].reshape(-1, E.shape[2]))
Z = pca.transform(E.reshape(-1, E.shape[2])).reshape(n, 5, 128).astype(np.float32)
Z /= Z[tr].reshape(-1, 128).std(0)
del E
print("pca var", pca.explained_variance_ratio_.sum(), time.time() - t0, flush=True)
Zm = np.where(Pr[..., None], Z, np.nan)
mean_l = np.nan_to_num(np.nanmean(Zm, 1)); disp = np.nan_to_num(np.nanstd(Zm, 1)); rng_ = np.nan_to_num(np.nanmax(Zm, 1) - np.nanmin(Zm, 1))
low_vs_up = np.nan_to_num((Zm[:, 1] + Zm[:, 4]) / 2 - (Zm[:, 0] + Zm[:, 2]) / 2)
Wp = []
for w in range(4):
    Xw = Ew[:, w]; Xw = (Xw - Xw[tr].mean(0)) / (Xw[tr].std(0) + 1e-6)
    Wp.append(PCA(32, random_state=0).fit(Xw[tr][::2]).transform(Xw))


def fit_pred(X, trm, tem, C):
    m = LogisticRegression(C=C, max_iter=3000).fit(X[trm], y[trm]); return m.predict_proba(X[tem])[:, 1]


def oof_case(X, C):
    p = np.full(n, np.nan)
    for k in folds:
        p[tr & (fold == k)] = fit_pred(X, tr & lab & (fold != k), tr & (fold == k), C)
    p[dv] = fit_pred(X, tr & lab, dv, C)
    return p


FS = {"B0 平均肺葉特徵（128）": mean_l, "B1 五葉串接（640）": Z.reshape(n, -1),
      "B2 平均＋葉間離散（SD／range／下葉−上葉，512）": np.c_[mean_l, disp, rng_, low_vs_up],
      "B2b 只有葉間離散（SD／range，256）": np.c_[disp, rng_]}
for w in range(4):
    FS[f"B3 只用第 {w} 個窗（PCA32）"] = Wp[w]
S = pd.DataFrame(index=M.index)
for nm, X in FS.items():
    for C in [0.003, 0.03]:
        S[f"{nm}|C={C}"] = oof_case(X.astype(np.float32), C)
    print(nm, time.time() - t0, flush=True)


def fuse(col):
    X = np.c_[logit(M.s.values), logit(np.clip(S[col].values, 1e-6, 1 - 1e-6))]
    p = np.full(n, np.nan)
    for k in folds:
        a = tr & lab & (fold != k); b = tr & (fold == k)
        p[b] = LogisticRegression(C=1.0).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
    p[dv] = LogisticRegression(C=1.0).fit(X[tr & lab], y[tr & lab]).predict_proba(X[dv])[:, 1]
    return p


for col in list(S.columns):
    S["融合 現行＋" + col] = fuse(col)
S["現行最佳"] = M.s
S.to_pickle(FA + "/work/owl_scores.pkl")
emph_neg = (M.y_emphysema == 1).values
rows = []
for col in S.columns:
    r = {"分數": col}
    for nm, sel in [("OOF", tr), ("dev", dv)]:
        m = sel & lab
        r[f"{nm}"] = auroc(y[m], S[col].values[m])
        r[f"{nm} 年齡配對"] = matched_auc(y[m], S[col].values[m], M.age.values[m])
        me = m & ((y == 1) | emph_neg)
        r[f"{nm} 陽性對肺氣腫陰性"] = auroc(y[me], S[col].values[me])
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(FA + "/tables/q5_owl_case_models.csv", index=False)
print(md_table(R)); print("done", time.time() - t0)
