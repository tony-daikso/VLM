"""Q5: OWL per-lobe unit features (frozen; owl_probe/full/cache/emb_matrix.npz, units 0-4 = LUL LLL RUL RML RLL, 4 windows x 448).
A) lobe-level logistic (shared head): reported lobes of positives = 1, all lobes of negatives = 0 (unreported lobes of positives
   dropped) -> does the reported lobe score higher than the other lobes?  case-level max / mean lobe score AUROC.
B) case-level small logistic: mean-lobe features, + left/right asymmetry (|LUL-RUL|, |LLL-RLL|) and lobe range (max-min).
All OOF with split.csv folds (train); dev from the full-train fit (direction only).  Fusion with the current best score =
2-feature logistic cross-fitted on the same folds.  Writes tables/q5_owl_*.csv, work/owl_scores.pkl"""
import sys, json, time
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/lung_opacity_analysis/src")
from lo_common import *

t0 = time.time()
M = pd.read_pickle(FA + "/work/master.pkl")
z = np.load(BK + "/owl_probe/full/cache/emb_matrix.npz")
vol = z["vol"]; units = list(z["units"]); P = z["P"]
LOB = ["LUL", "LLL", "RUL", "RML", "RLL"]
assert units[:5] == ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]
pos_of = {v: i for i, v in enumerate(vol)}
idx = np.array([pos_of[v] for v in M.index])
E = z["E"][idx][:, :5].astype(np.float32)          # n,5,4,448
Pr = P[idx][:, :5]
del z
n = len(M); E = E.reshape(n, 5, -1)
print("loaded", E.shape, "missing lobes", int((~Pr).sum()), time.time() - t0, flush=True)

tr = (M.split == "train").values; dv = (M.split == "dev").values
mu = E[tr].reshape(-1, E.shape[2]).mean(0); sd = E[tr].reshape(-1, E.shape[2]).std(0) + 1e-6
E = (E - mu) / sd
pca = PCA(128, random_state=0).fit(E[tr][::3].reshape(-1, E.shape[2]))
Z = pca.transform(E.reshape(-1, E.shape[2])).reshape(n, 5, 128).astype(np.float32)
Z /= Z[tr].reshape(-1, 128).std(0)
print("pca var", pca.explained_variance_ratio_.sum(), time.time() - t0, flush=True)
del E
y = M.y.values; fold = M.fold.values; lab = ~np.isnan(y)
folds = sorted(set(fold[tr]))


def fit_pred(X, yv, trmask, temask, C):
    m = LogisticRegression(C=C, max_iter=3000).fit(X[trmask], yv[trmask]); return m.predict_proba(X[temask])[:, 1]


def oof_case(X, C):
    """case-level OOF (train) + dev(full fit)."""
    p = np.full(n, np.nan)
    for k in folds:
        a = tr & lab & (fold != k); b = tr & (fold == k)
        p[b] = fit_pred(X, np.nan_to_num(y), a, b, C)
    p[dv] = fit_pred(X, np.nan_to_num(y), tr & lab, dv, C)
    return p


# ---------------- A) lobe-level model
lob_sets = M.lobes.map(lambda s: set(s.split(",")) - {""}).values
rep = np.zeros((n, 5), bool)
for i, s in enumerate(lob_sets):
    for j, l in enumerate(LOB):
        rep[i, j] = l in s
ylob = np.where(y[:, None] == 1, np.where(rep, 1.0, np.nan), np.where(y[:, None] == 0, 0.0, np.nan))
Xl = np.concatenate([Z, np.broadcast_to(np.eye(5, dtype=np.float32), (n, 5, 5))], 2)   # shared head + lobe offset
lobe_score = np.full((n, 5), np.nan)
for C in [0.01]:
    for k in folds + ["dev"]:
        a = tr & ((fold != k) if k != "dev" else True)
        b = (tr & (fold == k)) if k != "dev" else dv
        Xa = Xl[a].reshape(-1, Xl.shape[2]); ya = ylob[a].reshape(-1); ok = ~np.isnan(ya) & Pr[a].reshape(-1)
        m = LogisticRegression(C=C, max_iter=3000).fit(Xa[ok], ya[ok])
        lobe_score[b] = m.decision_function(Xl[b].reshape(-1, Xl.shape[2])).reshape(-1, 5)
    print("lobe model done", time.time() - t0, flush=True)
lobe_score[~Pr] = np.nan

# localisation among positives with exactly one reported lobe
OUT = {}
rows = []
prior = np.nansum(rep[tr & (y == 1)], 0); prior_lobe = int(np.argmax(prior))
for nm, sel in [("train OOF", tr), ("dev", dv)]:
    one = sel & (y == 1) & (rep.sum(1) == 1) & Pr.all(1)
    two = sel & (y == 1) & (rep.sum(1) >= 1) & (rep.sum(1) <= 4) & Pr.all(1)
    ls = lobe_score[one]; rr_ = rep[one]
    top1 = (np.argmax(ls, 1) == np.argmax(rr_, 1)).mean()
    rk = np.array([(ls[i] > ls[i][rr_[i]][0]).sum() + 1 for i in range(len(ls))])
    # within-case AUROC (reported vs not reported lobes), averaged over cases with 1-4 reported lobes
    wc = [auroc(rep[i].astype(float), lobe_score[i]) for i in np.where(two)[0]]
    # residual vs case mean: is the reported lobe above the case mean more than expected?
    rows.append({"資料": nm, "單一肺葉陽性 n": int(one.sum()), "報告肺葉排第 1 名比例": top1, "機率基準": .2,
                 "先驗基準（永遠猜最常見肺葉 " + LOB[prior_lobe] + "）": (np.argmax(rr_, 1) == prior_lobe).mean(),
                 "報告肺葉平均名次（1–5）": rk.mean(), "1–4 葉陽性 n": int(two.sum()), "例內 AUROC（報告葉 對 其他葉）平均": float(np.nanmean(wc))})
    # per reported lobe
    for j, l in enumerate(LOB):
        mm = rr_[:, j]
        if mm.sum() >= 10:
            rows.append({"資料": nm + f"｜報告={l}", "單一肺葉陽性 n": int(mm.sum()),
                         "報告肺葉排第 1 名比例": (np.argmax(ls[mm], 1) == j).mean(), "報告肺葉平均名次（1–5）": rk[mm].mean()})
pd.DataFrame(rows).to_csv(FA + "/tables/q5_owl_lobe_localisation.csv", index=False)

# ---------------- B) case-level feature sets
mean_l = np.nanmean(np.where(Pr[..., None], Z, np.nan), 1)
mean_l = np.nan_to_num(mean_l)
asym = np.c_[np.abs(Z[:, 0] - Z[:, 2]), np.abs(Z[:, 1] - Z[:, 4]), Z[:, 0] - Z[:, 2], Z[:, 1] - Z[:, 4]]
rng_ = Z.max(1) - Z.min(1)
ls_feat = np.c_[np.nanmax(lobe_score, 1), np.nanmean(lobe_score, 1), np.nanmax(lobe_score, 1) - np.nanmin(lobe_score, 1),
                np.abs(lobe_score[:, 0] - lobe_score[:, 2]), np.abs(lobe_score[:, 1] - lobe_score[:, 4])]
ls_feat = np.nan_to_num(ls_feat)
FS = {"B0 平均肺葉特徵（128）": mean_l,
      "B1 五葉串接（640）": Z.reshape(n, -1),
      "B2 平均＋左右不對稱＋葉間範圍（768）": np.c_[mean_l, asym, rng_],
      "B3 平均＋肺葉分數摘要（max／mean／range／左右差）": np.c_[mean_l, ls_feat]}
S = pd.DataFrame(index=M.index)
S["lobe_max"] = np.nanmax(lobe_score, 1); S["lobe_mean"] = np.nanmean(lobe_score, 1)
for nm, X in FS.items():
    for C in [0.003, 0.03]:
        S[f"{nm}|C={C}"] = oof_case(X.astype(np.float32), C)
        print(nm, C, time.time() - t0, flush=True)

# fusion with current best score (cross-fitted)
def fuse(col):
    X = np.c_[logit(M.s.values), logit(np.clip(S[col].values, 1e-6, 1 - 1e-6)) if S[col].max() <= 1 else S[col].values]
    p = np.full(n, np.nan)
    for k in folds:
        a = tr & lab & (fold != k); b = tr & (fold == k)
        p[b] = LogisticRegression(C=1.0).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
    p[dv] = LogisticRegression(C=1.0).fit(X[tr & lab], y[tr & lab]).predict_proba(X[dv])[:, 1]
    return p


for col in list(S.columns):
    S["融合 現行＋" + col] = fuse(col)
S["s_best"] = M.s
S.to_pickle(FA + "/work/owl_scores.pkl")

uni = M.side.isin(["left", "right"]).values; bil = (M.side == "bilateral").values
rows = []
for col in S.columns:
    r = {"分數": col}
    for nm, sel in [("OOF", tr), ("dev", dv)]:
        m = sel & lab
        r[f"{nm} 全部"] = auroc(y[m], S[col].values[m])
        r[f"{nm} 年齡配對"] = matched_auc(y[m], S[col].values[m], M.age.values[m])
        mu_ = sel & ((y == 0) | ((y == 1) & uni))
        r[f"{nm} 單側陽性 對 全部陰性"] = auroc(y[mu_], S[col].values[mu_])
        mb = sel & ((y == 0) | ((y == 1) & bil))
        r[f"{nm} 雙側陽性 對 全部陰性"] = auroc(y[mb], S[col].values[mb])
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(FA + "/tables/q5_owl_case_models.csv", index=False)
print(md_table(pd.read_csv(FA + "/tables/q5_owl_lobe_localisation.csv")))
print(md_table(R))
print("done", time.time() - t0)
