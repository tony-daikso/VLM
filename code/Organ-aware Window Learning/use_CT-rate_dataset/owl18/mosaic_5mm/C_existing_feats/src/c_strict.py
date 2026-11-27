"""C 組 補充：最嚴格混雜控制（A 組定義）——(1) 年齡 ±2 歲＋肺容積 ±150 mL 同時成立的加權配對 AUROC；
(2) A 組 lungvol_age_sex_matched_pairs.csv 的 1:1 配對子集 AUROC。只算主要分數；病人 bootstrap 1000，配對 Δ vs s5。"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c_common import *
install_guard()
M = pd.read_pickle(W + "/master.pkl"); y = M.y.values; lab = ~np.isnan(y)
lv = pd.read_csv(O + "/mosaic_5mm/shared/lung5mm_table.csv", index_col="volume_name")["lung_ml_5mm"].reindex(M.index).values
age = M.age.values
S = {"s5": logit(M.s5.values)}
for n in ["dens", "disp", "d117q", "lobe5", "d117x"]:
    S[n + ":fusA"] = pd.read_pickle(f"{W}/pred_{n}.pkl").fusA.values
C_ = pd.read_pickle(W + "/pred_combo.pkl"); S["combo:ALL"] = C_.ALL.values; S["combo:NEST"] = C_.NEST.values
PR = pd.read_csv(O + "/mosaic_5mm/shared/lungvol_age_sex_matched_pairs.csv")
idcol = "volume_name" if "volume_name" in PR.columns else PR.columns[0]
inpair = M.index.isin(PR[idcol].values)
out = []
for part in ("train", "dev"):
    rows = (M.split == part).values & lab
    idx = np.where(rows & ~np.isnan(age) & ~np.isnan(lv))[0]
    P_ = idx[y[idx] == 1]; N_ = idx[y[idx] == 0]
    pi, nj = [], []
    for p in P_:
        m = (np.abs(age[N_] - age[p]) <= 2) & (np.abs(lv[N_] - lv[p]) <= 150)
        nj.append(N_[m]); pi.append(np.full(m.sum(), p))
    pi = np.concatenate(pi); nj = np.concatenate(nj)
    Cs = {k: ((s[pi] > s[nj]) + 0.5 * (s[pi] == s[nj])).astype(np.float32) for k, s in S.items()}
    rp = rows & inpair
    pt = {k: (Cs[k].mean(), wauc(y[rp], S[k][rp])) for k in S}
    B = {k: [] for k in S}
    for w in boot_weights(M.patient.values, 1000, 0):
        ww = (w[pi] * w[nj]).astype(np.float32); sw = ww.sum()
        for k in S:
            B[k].append((Cs[k] @ ww / sw, wauc(y[rp], S[k][rp], w[rp])))
    for k in S:
        b = np.array(B[k]); d = b - np.array(B["s5"]); dp = np.array(pt[k]) - np.array(pt["s5"])
        lo, hi = np.percentile(b, [2.5, 97.5], 0); dlo, dhi = np.percentile(d, [2.5, 97.5], 0)
        out.append(dict(part=part, score=k, agevol=pt[k][0], agevol_lo=lo[0], agevol_hi=hi[0], d_agevol=dp[0], d_agevol_lo=dlo[0], d_agevol_hi=dhi[0],
                        pairs11=pt[k][1], pairs11_lo=lo[1], pairs11_hi=hi[1], d_pairs11=dp[1], d_pairs11_lo=dlo[1], d_pairs11_hi=dhi[1],
                        n_pairs_weighted=len(pi), n_rows_11=int(rp.sum())))
R = pd.DataFrame(out); R.to_csv(T + "/strict_matched.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 250); print(R.round(3).to_string())
