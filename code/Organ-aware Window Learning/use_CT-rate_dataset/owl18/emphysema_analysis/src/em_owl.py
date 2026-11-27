"""Q5 肺氣腫: OWL per-lobe unit features (frozen; owl_probe/full/cache/emb_matrix.npz, units 0-4 = LUL LLL RUL RML RLL).
Adapted from fibrosis_analysis/fa_owl.py + fa_owl_lobe2.py.
A) lobe-level logistic (shared head + lobe offset).  Lobe targets: positives -> lobes named in the quote = 1; positives without a
   named lobe -> all lobes on the stated side(s) = 1 (emphysema is mostly written as diffuse 'both lungs'); negatives -> all 0.
   Then (prior-free) localisation: per-lobe AUROC 'named vs not named' among positives with named lobes, and upper-vs-lower:
   among positives whose quote says only upper/apex vs only lower/basal, AUROC of (mean upper-lobe score - mean lower-lobe score).
B) case-level small logistic: mean-lobe features, 5-lobe concat, mean + upper-lower gradient + left-right asymmetry.
   Fusion with the current best = 2-feature logistic cross-fitted on the same folds.
Writes tables/q5_owl_*.csv, work/owl_scores.pkl, work/owl_Z.npy, work/owl_lobe_scores.npy"""
import sys, time
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/emphysema_analysis/src")
from em_common import *

t0 = time.time()
M = pd.read_pickle(FA + "/work/master.pkl")
z = np.load(BK + "/owl_probe/full/cache/emb_matrix.npz")
vol = z["vol"]; units = list(z["units"]); P = z["P"]
LOB = ["LUL", "LLL", "RUL", "RML", "RLL"]
assert units[:5] == ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]
pos_of = {v: i for i, v in enumerate(vol)}
idx = np.array([pos_of[v] for v in M.index])
E = z["E"][idx][:, :5].astype(np.float32)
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
del E
np.save(FA + "/work/owl_Z.npy", Z)
print("pca var", pca.explained_variance_ratio_.sum(), time.time() - t0, flush=True)
y = M.y.values; fold = M.fold.values; lab = ~np.isnan(y)
folds = sorted(set(fold[tr]))

# ---------------- A) lobe-level model
rep = np.zeros((n, 5), bool)
for i, s in enumerate(M.lobes.values):
    for j, l in enumerate(LOB):
        rep[i, j] = l in s.split(",")
named = rep.any(1)
side = M.side.values
tgt = np.full((n, 5), np.nan)
tgt[y == 0] = 0.0
for i in np.where(y == 1)[0]:
    if named[i]:
        tgt[i] = np.where(rep[i], 1.0, np.nan)          # unnamed lobes of named-lobe positives dropped
    elif side[i] == "left":
        tgt[i] = [1, 1, np.nan, np.nan, np.nan]
    elif side[i] == "right":
        tgt[i] = [np.nan, np.nan, 1, 1, 1]
    else:
        tgt[i] = 1.0
Xl = np.concatenate([Z, np.broadcast_to(np.eye(5, dtype=np.float32), (n, 5, 5))], 2)
LS = np.full((n, 5), np.nan)
for k in folds + ["dev"]:
    a = tr & ((fold != k) if k != "dev" else True)
    b = (tr & (fold == k)) if k != "dev" else dv
    Xa = Xl[a].reshape(-1, Xl.shape[2]); ya = tgt[a].reshape(-1); ok = ~np.isnan(ya) & Pr[a].reshape(-1)
    m = LogisticRegression(C=0.01, max_iter=3000).fit(Xa[ok], ya[ok])
    LS[b] = m.decision_function(Xl[b].reshape(-1, Xl.shape[2])).reshape(-1, 5)
LS[~Pr] = np.nan
np.save(FA + "/work/owl_lobe_scores.npy", LS)
print("lobe model done", time.time() - t0, flush=True)

rows = []
zone = M.zone.values
for nm, sel in [("train OOF", tr), ("dev", dv)]:
    cen = LS - np.nanmean(LS[sel & (y == 0)], 0)
    posl = sel & (y == 1) & named & (rep.sum(1) <= 4) & Pr.all(1)
    for j, l in enumerate(LOB):
        rows.append({"資料": nm, "指標": f"(a) {l} 分數：引句含 {l} 對 不含（有寫肺葉的陽性內）", "n": int(posl.sum()),
                     "值": auroc(rep[posl, j].astype(float), LS[posl, j])})
    one = sel & (y == 1) & (rep.sum(1) == 1) & Pr.all(1)
    rows.append({"資料": nm, "指標": "(b) 單一肺葉陽性：置中後報告肺葉排第 1 名比例（機率 .20）", "n": int(one.sum()),
                 "值": float((np.argmax(cen[one], 1) == np.argmax(rep[one], 1)).mean()) if one.sum() else np.nan})
    upm = np.nanmean(cen[:, [0, 2]], 1); lom = np.nanmean(cen[:, [1, 4]], 1)
    ul = sel & (y == 1) & np.isin(zone, ["只寫上葉／肺尖", "只寫下葉／基底"]) & Pr.all(1)
    rows.append({"資料": nm, "指標": "(c) 上葉字眼 對 下葉字眼：上葉平均−下葉平均 AUROC", "n": int(ul.sum()),
                 "值": auroc((zone[ul] == "只寫上葉／肺尖").astype(float), (upm - lom)[ul])})
    uni = sel & (y == 1) & np.isin(side, ["left", "right"]) & Pr.all(1)
    dlr = np.nanmean(cen[:, :2], 1) - np.nanmean(cen[:, 2:], 1)
    rows.append({"資料": nm, "指標": "(d) 單側陽性：左葉平均−右葉平均 分辨 左 對 右（AUROC）", "n": int(uni.sum()),
                 "值": auroc((side[uni] == "left").astype(float), dlr[uni])})
    # (e) upper-only positives vs all negatives: upper-minus-lower gradient
    up = sel & (y == 1) & (zone == "只寫上葉／肺尖") & Pr.all(1); ng = sel & (y == 0) & Pr.all(1)
    rows.append({"資料": nm, "指標": "(e) 上葉−下葉梯度：只寫上葉陽性 對 全部陰性", "n": int(up.sum()),
                 "值": auroc(np.r_[np.ones(up.sum()), np.zeros(ng.sum())], np.r_[(upm - lom)[up], (upm - lom)[ng]])})
    # (f) case max-lobe vs mean-lobe score as a case score
    mm = sel & lab
    rows.append({"資料": nm, "指標": "(f) 肺葉分數取最大值當 case 分數 AUROC", "n": int(mm.sum()), "值": auroc(y[mm], np.nanmax(LS[mm], 1))})
    rows.append({"資料": nm, "指標": "(f) 肺葉分數取平均當 case 分數 AUROC", "n": int(mm.sum()), "值": auroc(y[mm], np.nanmean(LS[mm], 1))})
R = pd.DataFrame(rows); R.to_csv(FA + "/tables/q5_owl_lobe_localisation.csv", index=False)
print(md_table(R), flush=True)


# ---------------- B) case-level feature sets
def oof_case(X, C):
    p = np.full(n, np.nan)
    for k in folds:
        a = tr & lab & (fold != k); b = tr & (fold == k)
        p[b] = LogisticRegression(C=C, max_iter=3000).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
    p[dv] = LogisticRegression(C=C, max_iter=3000).fit(X[tr & lab], y[tr & lab]).predict_proba(X[dv])[:, 1]
    return p


mean_l = np.nan_to_num(np.nanmean(np.where(Pr[..., None], Z, np.nan), 1))
grad = Z[:, [0, 2]].mean(1) - Z[:, [1, 4]].mean(1)
asym = np.c_[Z[:, 0] - Z[:, 2], Z[:, 1] - Z[:, 4]]
FS = {"B0 平均肺葉特徵（128）": mean_l, "B1 五葉串接（640）": Z.reshape(n, -1),
      "B2 平均＋上下葉梯度＋左右差（512）": np.c_[mean_l, grad, asym]}
S = pd.DataFrame(index=M.index)
S["A 肺葉模型 max"] = np.nanmax(LS, 1); S["A 肺葉模型 mean"] = np.nanmean(LS, 1)
for nm, X in FS.items():
    S[nm] = oof_case(X.astype(np.float32), 0.01)
    print(nm, time.time() - t0, flush=True)


def fuse(col):
    v = S[col].values
    X = np.c_[logit(M.s.values), logit(np.clip(v, 1e-6, 1 - 1e-6)) if np.nanmax(v) <= 1 and np.nanmin(v) >= 0 else np.nan_to_num(v)]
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
marked = ((M.y == 1) & ((M.sev == "中重度字眼") | M.grp.isin(["panlob", "bullous", "mixed"]))).values
upo = ((M.y == 1) & (M.zone == "只寫上葉／肺尖")).values
rows = []
for col in S.columns:
    r = {"分數": col}
    for nm, sel in [("OOF", tr), ("dev", dv)]:
        m = sel & lab
        r[f"{nm} 全部"] = auroc(y[m], S[col].values[m])
        r[f"{nm} 年齡配對"] = matched_auc(y[m], S[col].values[m], M.age.values[m])
        mm = sel & ((y == 0) | marked); r[f"{nm} 明顯肺氣腫"] = auroc(y[mm], S[col].values[mm])
        mu_ = sel & ((y == 0) | upo); r[f"{nm} 只寫上葉陽性"] = auroc(y[mu_], S[col].values[mu_])
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(FA + "/tables/q5_owl_case_models.csv", index=False)
print(md_table(R)); print("done", time.time() - t0)
