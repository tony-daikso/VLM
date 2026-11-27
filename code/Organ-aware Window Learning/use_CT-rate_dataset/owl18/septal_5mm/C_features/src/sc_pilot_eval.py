"""septal C 步驟 3：間隔線特徵 pilot（≤500 例 train，全部是肺浸潤陽性，間隔增厚 陽 250／陰 250）評估。
- 單一特徵 AUROC（方向不固定：報告 max(AUC, 1−AUC) 並標方向）、病人層級 bootstrap CI、年齡 ±2 配對 AUROC
- 與 5 mm base（B8 OOF logit）的 Spearman、與毛玻璃比例的 Spearman
- 增量：pilot 內重複 5-fold CV（10 次），LR([B8, 特徵]) 對 LR([B8])；以及全部線特徵（L2 LR）＋B8
只用 train OOF 分數；dev 不碰。"""
import os, sys, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sc_common import *
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

install_guard()
P = C + "/pilot"
rows = [json.loads(l) for l in open(P + "/lines_pilot.jsonl")]
ok = [r for r in rows if "error" not in r]
lin_ok = all(abs(r["lineage"]["img_zooms"][2] - 5) < 1e-3 and abs(r["lineage"]["mask_zooms"][2] - 5) < 1e-3 and
             "/all5mm/vol5" in r["lineage"]["img"] and "/all5mm/features/masks" in r["lineage"]["mask"] for r in ok)
D = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, str))} for r in ok], index=[r["volume"] for r in ok]).astype(float)
M = pd.read_pickle(W + "/master.pkl").reindex(D.index)
pf = pickle.load(open(W + "/pred_fusion.pkl", "rb"))
b8 = pd.Series(pf["S"]["B8"], index=pf["vols"]).reindex(D.index)
assert (M.split == "train").all() and (M.op == 1).all()
y = M.y.values; age = M.age.values; pat = M.patient.values
BW = boot_weights(pat, 1000, seed=0)
feat_cols = [c for c in D.columns if c not in ("nz", "sec")]
out = []
for c in feat_cols:
    x = D[c].values
    m = ~np.isnan(x)
    if m.sum() < 100:
        continue
    a = wauc(y[m], x[m]); sgn = 1 if a >= 0.5 else -1
    xs = sgn * x
    bs = np.array([wauc(y[m], xs[m], w[m]) for w in BW[:500]])
    out.append(dict(feature=c, n=int(m.sum()), auc=max(a, 1 - a), direction="高→陽" if sgn > 0 else "低→陽",
                    lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5),
                    auc_agematched=matched_wauc(y[m], xs[m], age[m]),
                    rho_b8=spearmanr(x[m], b8.values[m]).correlation, rho_ggo=spearmanr(x[m], D["ggo_frac"].values[m]).correlation,
                    rho_noise=spearmanr(x[m], D["noise_sd"].values[m], nan_policy="omit").correlation,
                    rho_px=spearmanr(x[m], D["px_mm"].values[m]).correlation))
U = pd.DataFrame(out).sort_values("auc", ascending=False)
U.round(4).to_csv(T + "/pilot_single_feature_auc.csv", index=False)


def cv_auc(X, reps=10):
    res = []
    for r in range(reps):
        s = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=r).split(X, y):
            m = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(X[a], y[a])
            s[b] = m.decision_function(X[b])
        res.append(wauc(y, s))
    return float(np.mean(res)), float(np.std(res))


base = b8.values[:, None]
inc = [dict(model="B8 單獨", auc_cv=wauc(y, b8.values), sd=0.0)]
inc.append(dict(model="B8（LR 重擬合）", **dict(zip(("auc_cv", "sd"), cv_auc(base)))))
for c in U.feature.head(8):
    inc.append(dict(model=f"B8＋{c}", **dict(zip(("auc_cv", "sd"), cv_auc(np.column_stack([base, D[c].values]))))))
line_cols = [c for c in feat_cols if c.startswith(("s75_", "s125_", "poly", "bp_sd"))]
inc.append(dict(model="全部線／紋理特徵（L2 LR）", **dict(zip(("auc_cv", "sd"), cv_auc(D[line_cols].values)))))
inc.append(dict(model="B8＋全部線／紋理特徵", **dict(zip(("auc_cv", "sd"), cv_auc(np.column_stack([base, D[line_cols].values]))))))
inc.append(dict(model="B8＋年齡", **dict(zip(("auc_cv", "sd"), cv_auc(np.column_stack([base, age]))))))
inc.append(dict(model="B8＋年齡＋全部線／紋理特徵", **dict(zip(("auc_cv", "sd"), cv_auc(np.column_stack([base, age, D[line_cols].values]))))))
I = pd.DataFrame(inc)
I.round(4).to_csv(T + "/pilot_incremental.csv", index=False)
secs = D["sec"].values
meta = dict(n_rows=len(rows), n_ok=len(ok), n_err=len(rows) - len(ok), lineage_all_ok=bool(lin_ok), n_pos=int((y == 1).sum()),
            n_neg=int((y == 0).sum()), b8_auc_in_pilot=wauc(y, b8.values), age_auc=wauc(y, age),
            sec_median=float(np.median(secs)), compute_sec_median=float(np.median([r["sec"] - r["lineage"]["lock_wait_s"] - r["lineage"]["read_s"] for r in ok])),
            lock_wait_median=float(np.median([r["lineage"]["lock_wait_s"] for r in ok])),
            px_mm_median=float(D.px_mm.median()), px_mm_range=[float(D.px_mm.min()), float(D.px_mm.max())])
json.dump(meta, open(T + "/pilot_meta.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(meta, indent=1, ensure_ascii=False)); print(U.head(25).round(3).to_string()); print(I.round(4).to_string())
