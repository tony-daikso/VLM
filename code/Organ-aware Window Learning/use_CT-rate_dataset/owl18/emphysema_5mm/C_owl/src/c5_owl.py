"""Part C step 2: 5 mm OWL per-lobe analysis for emphysema (= emphysema_analysis/src/em_owl.py with 5 mm features swapped in).
Features: all5mm 5 mm OWL emb (lobe units 0-4 = LUL LLL RUL RML RLL, 4 windows x 448).  Base score for fusion: opt6 final 5 mm.
A) lobe-level logistic (shared head + lobe offset); targets from v6 quotes (named lobes / stated side / all lobes).
   Localisation: (a) per-lobe named vs not, (b) single-lobe top-1, (c) upper vs lower wording, (d) unilateral side, (e) gradient,
   (f) max/mean lobe as case score.
B) case-level small logistic: B0 mean lobes (128), B1 concat (640), B2 mean + upper-lower gradient + left-right asym (512).
   Fusion with s5 = 2-feature logistic cross-fitted on the same folds.  Metrics: D0, age-matched, 嚴重/輕微/未寫程度 vs 陰性,
   upper-only positives; patient bootstrap 1000 for deltas vs s5.
Writes work/owl5_Z.npy, work/owl5_lobe_scores.npy, work/owl5_scores.pkl, tables/c1_*.csv"""
import os, sys, time
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c5_common import *

t0 = time.time()
M = pd.read_pickle(C5 + "/work/master5.pkl")
vol = np.load(C5 + "/work/owl5_vol.npy"); P = np.load(C5 + "/work/owl5_P.npy")
pos_of = {v: i for i, v in enumerate(vol)}
idx = np.array([pos_of[v] for v in M.index])
E = np.load(C5 + "/work/owl5_lobeE.npy", mmap_mode="r")[idx].astype(np.float32)
E = E.reshape(E.shape[0], 5, -1)                     # (N, 5 lobes, 4 windows x 448) as in em_owl.py
Pr = P[idx][:, :5]
LOB = ["LUL", "LLL", "RUL", "RML", "RLL"]
n = len(M)
print("loaded", E.shape, "missing lobes", int((~Pr).sum()), time.time() - t0, flush=True)
tr = (M.split == "train").values; dv = (M.split == "dev").values
Ef = np.where(Pr[..., None], E, np.nan)
mu = np.nanmean(Ef[tr].reshape(-1, E.shape[2]), 0); sd = np.nanstd(Ef[tr].reshape(-1, E.shape[2]), 0) + 1e-6
del Ef
E = (E - mu) / sd
E[~Pr] = 0.0
fitrows = E[tr][::3][Pr[tr][::3]]
pca = PCA(128, random_state=0).fit(fitrows)
Z = pca.transform(E.reshape(-1, E.shape[2])).reshape(n, 5, 128).astype(np.float32)
Z /= Z[tr][Pr[tr]].std(0)
Z[~Pr] = 0.0
del E, fitrows
np.save(C5 + "/work/owl5_Z.npy", Z)
print("pca var", pca.explained_variance_ratio_.sum(), time.time() - t0, flush=True)
y = M.y.values; fold = M.fold.values; lab = ~np.isnan(y)
folds = sorted(set(fold[tr]))
sev = M.sev.values; age = M.age.values

# ---------------- A) lobe-level model
rep = np.zeros((n, 5), bool)
for i, s in enumerate(M.lobes.values):
    for j, l in enumerate(LOB):
        rep[i, j] = l in s.split(",")
named = rep.any(1); side = M.side.values
tgt = np.full((n, 5), np.nan); tgt[y == 0] = 0.0
for i in np.where(y == 1)[0]:
    if named[i]:
        tgt[i] = np.where(rep[i], 1.0, np.nan)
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
np.save(C5 + "/work/owl5_lobe_scores.npy", LS)
print("lobe model done", time.time() - t0, flush=True)

rows = []
zone = M.zone.values
for nm, sel in [("train OOF", tr), ("dev", dv)]:
    cen = LS - np.nanmean(LS[sel & (y == 0)], 0)
    posl = sel & (y == 1) & named & (rep.sum(1) <= 4) & Pr.all(1)
    for j, l in enumerate(LOB):
        rows.append({"資料": nm, "指標": f"(a) {l} 分數：引句含 {l} 對 不含（有寫肺葉的陽性內）", "n": int(posl.sum()),
                     "n含": int(rep[posl, j].sum()), "值": auroc(rep[posl, j].astype(float), LS[posl, j])})
    one = sel & (y == 1) & (rep.sum(1) == 1) & Pr.all(1)
    rows.append({"資料": nm, "指標": "(b) 單一肺葉陽性：置中後報告肺葉排第 1 名比例（機率 .20）", "n": int(one.sum()), "n含": np.nan,
                 "值": float((np.argmax(cen[one], 1) == np.argmax(rep[one], 1)).mean()) if one.sum() else np.nan})
    upm = np.nanmean(cen[:, [0, 2]], 1); lom = np.nanmean(cen[:, [1, 4]], 1)
    ul = sel & (y == 1) & np.isin(zone, ["只寫上葉／肺尖", "只寫下葉／基底"]) & Pr.all(1)
    rows.append({"資料": nm, "指標": "(c) 上葉字眼 對 下葉字眼：上葉平均−下葉平均 AUROC", "n": int(ul.sum()),
                 "n含": int((zone[ul] == "只寫上葉／肺尖").sum()), "值": auroc((zone[ul] == "只寫上葉／肺尖").astype(float), (upm - lom)[ul])})
    uni = sel & (y == 1) & np.isin(side, ["left", "right"]) & Pr.all(1)
    dlr = np.nanmean(cen[:, :2], 1) - np.nanmean(cen[:, 2:], 1)
    rows.append({"資料": nm, "指標": "(d) 單側陽性：左葉平均−右葉平均 分辨 左 對 右（AUROC）", "n": int(uni.sum()),
                 "n含": int((side[uni] == "left").sum()), "值": auroc((side[uni] == "left").astype(float), dlr[uni])})
    up = sel & (y == 1) & (zone == "只寫上葉／肺尖") & Pr.all(1); ng = sel & (y == 0) & Pr.all(1)
    rows.append({"資料": nm, "指標": "(e) 上葉−下葉梯度：只寫上葉陽性 對 全部陰性", "n": int(up.sum()), "n含": np.nan,
                 "值": auroc(np.r_[np.ones(up.sum()), np.zeros(ng.sum())], np.r_[(upm - lom)[up], (upm - lom)[ng]])})
    mm = sel & lab
    rows.append({"資料": nm, "指標": "(f) 肺葉分數取最大值當 case 分數 AUROC（D0）", "n": int(mm.sum()), "n含": np.nan, "值": auroc(y[mm], np.nanmax(LS[mm], 1))})
    rows.append({"資料": nm, "指標": "(f) 肺葉分數取平均當 case 分數 AUROC（D0）", "n": int(mm.sum()), "n含": np.nan, "值": auroc(y[mm], np.nanmean(LS[mm], 1))})
R = pd.DataFrame(rows); R.to_csv(C5 + "/tables/c1_owl5_lobe_localisation.csv", index=False)
print(md_table(R), flush=True)


# ---------------- B) case-level
def oof_case(X, C):
    p = np.full(n, np.nan)
    for k in folds:
        a = tr & lab & (fold != k); b = tr & (fold == k)
        p[b] = LogisticRegression(C=C, max_iter=3000).fit(X[a], y[a]).decision_function(X[b])
    p[dv] = LogisticRegression(C=C, max_iter=3000).fit(X[tr & lab], y[tr & lab]).decision_function(X[dv])
    return p


cnt = Pr.sum(1, keepdims=True).clip(1)
mean_l = (Z * Pr[..., None]).sum(1) / cnt
grad = Z[:, [0, 2]].mean(1) - Z[:, [1, 4]].mean(1)
asym = np.c_[Z[:, 0] - Z[:, 2], Z[:, 1] - Z[:, 4]]
FS = {"B0 平均肺葉特徵（128）": mean_l, "B1 五葉串接（640）": Z.reshape(n, -1), "B2 平均＋上下葉梯度＋左右差（512）": np.c_[mean_l, grad, asym]}
S = pd.DataFrame(index=M.index)
S["s5 現行 5 mm 18 類分數"] = logit(M.s5.values)
S["A 肺葉模型 max"] = np.nanmax(LS, 1); S["A 肺葉模型 mean"] = np.nanmean(LS, 1)
for nm, X in FS.items():
    S[nm] = oof_case(X.astype(np.float32), 0.01)
    print(nm, time.time() - t0, flush=True)


def fuse(v):
    X = np.c_[logit(M.s5.values), np.nan_to_num(v)]
    p = np.full(n, np.nan)
    for k in folds:
        a = tr & lab & (fold != k); b = tr & (fold == k)
        p[b] = LogisticRegression(C=1.0).fit(X[a], y[a]).decision_function(X[b])
    p[dv] = LogisticRegression(C=1.0).fit(X[tr & lab], y[tr & lab]).decision_function(X[dv])
    return p


for col in [c for c in S.columns if not c.startswith("s5")]:
    S["融合 s5＋" + col] = fuse(S[col].values)
S.to_pickle(C5 + "/work/owl5_scores.pkl")

upo = ((M.y == 1) & (M.zone == "只寫上葉／肺尖")).values
NEGM = sev == "陰性"
EVALS = {"D0": lab, "嚴重 vs 陰性": NEGM | (sev == "嚴重"), "輕微 vs 陰性": NEGM | (sev == "輕微"),
         "未寫程度 vs 陰性": NEGM | (sev == "未寫程度"), "只寫上葉陽性 vs 陰性": (y == 0) | upo}
rows = []
for col in S.columns:
    r = {"分數": col}
    for nm, sel in [("OOF", tr), ("dev", dv)]:
        for en, em in EVALS.items():
            m = sel & em & lab
            r[f"{nm} {en}"] = auroc(y[m], S[col].values[m])
            if en in ("D0", "嚴重 vs 陰性"):
                r[f"{nm} {en} 年齡配對"] = matched_auc(y[m], S[col].values[m], age[m])
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(C5 + "/tables/c1_owl5_case_models.csv", index=False)
print(md_table(R), flush=True)

# ---- bootstrap deltas vs s5 (train OOF, patient-level)
W = boot_counts(M.patient_id.values[tr], 1000, seed=0)
base = S["s5 現行 5 mm 18 類分數"].values
rows = []
for col in S.columns[1:]:
    for en in ["D0", "嚴重 vs 陰性", "輕微 vs 陰性", "未寫程度 vs 陰性"]:
        m = EVALS[en][tr] & lab[tr]
        yy = y[tr]; ww = np.where(m, 1.0, 0.0)
        fa = FastAUC(np.where(m, yy, np.nan), S[col].values[tr]); fb = FastAUC(np.where(m, yy, np.nan), base[tr])
        pt = fa() - fb(); d = np.array([fa(w) - fb(w) for w in W])
        rows.append({"分數": col, "定義": en, "OOF": fa(), "Δ vs s5": pt, "CI低": np.nanpercentile(d, 2.5), "CI高": np.nanpercentile(d, 97.5)})
R = pd.DataFrame(rows); R.to_csv(C5 + "/tables/c1_owl5_case_deltas.csv", index=False)
print(md_table(R)); print("done", time.time() - t0)
