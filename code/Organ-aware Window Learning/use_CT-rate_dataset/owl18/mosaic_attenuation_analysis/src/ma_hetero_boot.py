"""Q6 follow-up: (1) patient-bootstrap CI (1,000) of the fusion gain 'current + heterogeneity GBM' over current on the
hetero case-control subset (train OOF; dev direction); (2) ablation: which feature family carries the gain
(pattern = gravity/zone-corrected residual R_*, lobular contrast L_*, bimodality; vs global = vessel-excluded parenchymal
HU, lung volume, LAA); (3) repeat with 5 different GBM seeds for stability.  Writes tables/q6_fusion_bootstrap.csv"""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_attenuation_analysis/src")
from ma_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
HD = FA + "/work/hetero"
rows = []
for fn in os.listdir(HD):
    f = json.loads(str(np.load(f"{HD}/{fn}")["f"])); f["id"] = fn[:-4]; rows.append(f)
H = pd.DataFrame(rows).set_index("id"); H = H[H.index.isin(M.index)]
lobes = ["LUL", "LLL", "RUL", "RML", "RLL"]
H["R_lo_minus_hi30"] = H.R_lo30 - H.R_hi30
H["R_lobe_max_sd"] = H[[f"R_{l}_sd" for l in lobes]].max(1)
H["R_lobe_max_lo50"] = H[[f"R_{l}_lo50" for l in lobes]].max(1)
H["par_lobe_range"] = H[[f"par_{l}_mean" for l in lobes]].max(1) - H[[f"par_{l}_mean" for l in lobes]].min(1)
H["R_sd_over_parsd"] = H.R_sd / H.par_sd
allf = [c for c in H.columns if c not in ("zx", "zz")]
pat = [c for c in allf if c.startswith(("R_", "L_", "S8_"))]
glob = [c for c in allf if c not in pat]
D = M.loc[H.index]; D = D[D.y.notna()]
t = D[D.split == "train"]; d = D[D.split == "dev"]
y = t.y.values.astype(int); yd = d.y.values.astype(int); fo = t.fold.values
s0 = logit(t.s.values); s0d = logit(d.s.values)


def cv(fn, Xt, Xd):
    o = np.full(len(y), np.nan)
    for k in sorted(np.unique(fo)):
        m = fo == k
        o[m] = fn().fit(Xt[~m], y[~m]).predict_proba(Xt[m])[:, 1]
    return o, fn().fit(Xt, y).predict_proba(Xd)[:, 1]


lrf = lambda: LogisticRegression(C=1.0, max_iter=3000)
Wt = boot_counts(t.patient_id.values, 1000, 0); Wd = boot_counts(d.patient_id.values, 1000, 1)
out = []
for nm, cols in [("全部異質性特徵", allf), ("只用圖樣特徵（重力／分區校正後殘差、小葉對比、雙峰）", pat), ("只用全肺特徵（去血管實質 HU、肺容積、LAA）", glob)]:
    for seed in range(5):
        g = lambda: HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=.05, min_samples_leaf=30, l2_regularization=2.0, random_state=seed)
        o, od = cv(g, H.loc[t.index, cols].values, H.loc[d.index, cols].values)
        Z = np.c_[s0, logit(np.clip(o, 1e-4, 1 - 1e-4))]; Zd = np.c_[s0d, logit(np.clip(od, 1e-4, 1 - 1e-4))]
        of, odf = cv(lrf, Z, Zd)
        r = {"特徵組": nm, "seed": seed, "n_feat": len(cols), "GBM 單獨 OOF": auroc(y, o), "現行 OOF": auroc(y, s0), "融合 OOF": auroc(y, of),
             "OOF 增益": auroc(y, of) - auroc(y, s0), "融合 OOF 年齡配對": matched_auc(y, of, t.age.values),
             "現行 dev": auroc(yd, s0d), "融合 dev": auroc(yd, odf), "dev 增益": auroc(yd, odf) - auroc(yd, s0d)}
        if seed == 0:
            dt = np.array([auroc(y, of, w) - auroc(y, s0, w) for w in Wt]); dd = np.array([auroc(yd, odf, w) - auroc(yd, s0d, w) for w in Wd])
            r.update({"OOF 增益 CI": f"[{fmt(np.percentile(dt, 2.5))}, {fmt(np.percentile(dt, 97.5))}]", "OOF 增益>0 比例": (dt > 0).mean(),
                      "dev 增益 CI": f"[{fmt(np.percentile(dd, 2.5))}, {fmt(np.percentile(dd, 97.5))}]", "dev 增益>0 比例": (dd > 0).mean()})
        out.append(r); print(r, flush=True)
R = pd.DataFrame(out); R.to_csv(T + "q6_fusion_bootstrap.csv", index=False)
print(R.groupby("特徵組")[["GBM 單獨 OOF", "融合 OOF", "OOF 增益", "dev 增益"]].agg(["mean", "std"]).round(4).to_string())
# importance proxy: single-feature volume-matched for pattern features already in q6_single_feature_auc_hetero.csv
