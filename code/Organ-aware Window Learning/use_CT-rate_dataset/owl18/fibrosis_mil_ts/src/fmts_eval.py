#!/usr/bin/env python3
"""fibrosis_mil_ts — fold-0 evaluation (CT-rate CPU).  Fold 0 of split.csv only (patient-grouped); dev / test_locked /
official valid are never read.

arms   A = fibrosis_mil full_c1 (ImageNet ResNet18 MIL; its existing fold-0 OOF predictions, not retrained)
       B = det5mm TS encoder MIL, fully fine-tuned (runs/ts_b)       C = same, encoder frozen (runs/ts_c, if present)
       R3 = current 3-class head (fibrosis_3class OOF probs, fold-0 rows)
stack  per arm: multinomial LR (StandardScaler, class_weight balanced) on [arm log p2/p0, arm log p1/p0, R3 log p2/p0,
       R3 log p1/p0], fitted with patient-grouped 5-fold inner CV INSIDE fold 0 (out-of-inner-fold predictions).
metrics M1 明顯 vs 陰性, M2 輕微 vs 陰性, M3 任一陽性 vs 陰性 (灰區 / masked excluded).  AUROC; age-matched ±2 y (as in
       fibrosis_mil report); 5-y-bin AUROC weighted by min(n_pos, n_neg).  Patient bootstrap 1,000 (same draws for every
       model) -> 95 % CI and paired Δ CI.
usage: fmts_eval.py [B_cfg] [C_cfg]  -> tables/metrics_fold0.csv, tables/stack_fold0.npz"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

O = "/media/daikso/Tony/CT-rate/owl18"
FM, TS = O + "/fibrosis_mil", O + "/fibrosis_mil_ts"
NB, TOL = 1000, 2.0
B_CFG = sys.argv[1] if len(sys.argv) > 1 else "ts_b"
C_CFG = sys.argv[2] if len(sys.argv) > 2 else "ts_c"


def scores3(P):
    lp = np.log(np.clip(P, 1e-12, 1.0))
    return {"ov": lp[:, 2] - lp[:, 0], "mild": lp[:, 1] - lp[:, 0], "any": np.log(np.clip(1 - P[:, 0], 1e-12, 1.0)) - lp[:, 0]}


def boot_counts(pid, n_boot, seed):
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(pid), return_inverse=True)
    ng = inv.max() + 1
    return np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv] for _ in range(n_boot)]).astype(np.float32)


def load():
    C = pd.read_csv(FM + "/work/cohort_full.csv")
    C = C[(C.split == "train") & (C.fold == 0)].set_index("volume")
    z = np.load(O + "/fibrosis_3class/work/oof_probs.npz", allow_pickle=True)
    C = C.join(pd.DataFrame(z["P"], index=z["vol"], columns=["r0", "r1", "r2"]))
    arms = {"A": FM + "/runs/full_c1/oof_fold0.csv", "B": f"{TS}/runs/{B_CFG}/oof_fold0.csv", "C": f"{TS}/runs/{C_CFG}/oof_fold0.csv"}
    have = []
    for k, f in arms.items():
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f).set_index("volume")
        assert (d.fold == 0).all()
        C = C.join(d[["p0", "p1", "p2"]].rename(columns=lambda c: f"{k}_{c}"))
        have.append(k)
    C = C[C[[f"{k}_p0" for k in have] + ["r0"]].notna().all(1)]
    return C, have


def stack_inner(C, arm, n_in=5, seed=0):
    a = scores3(C[[f"{arm}_p0", f"{arm}_p1", f"{arm}_p2"]].values); r = scores3(C[["r0", "r1", "r2"]].values)
    X = np.c_[a["ov"], a["mild"], r["ov"], r["mild"]]
    y = C.fib3.values
    pids = np.unique(C.patient_id.values)
    g = dict(zip(pids, np.random.default_rng(seed).permutation(len(pids)) % n_in))
    f = np.array([g[p_] for p_ in C.patient_id.values])
    P = np.full((len(C), 3), np.nan)
    for k in range(n_in):
        tr = (f != k) & ~np.isnan(y)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
        m.fit(X[tr], y[tr].astype(int)); P[f == k] = m.predict_proba(X[f == k])
    return P


def main():
    C, have = load()
    print("fold-0 rows", len(C), "arms", have, C.fib3.value_counts(dropna=False).to_dict())
    S = {"R3": scores3(C[["r0", "r1", "r2"]].values)}
    for k in have:
        S[k] = scores3(C[[f"{k}_p0", f"{k}_p1", f"{k}_p2"]].values)
    STK = {}
    for k in have:
        STK[k] = stack_inner(C, k); S[f"stack_{k}"] = scores3(STK[k])
    np.savez(TS + "/tables/stack_fold0.npz", vol=np.array(C.index), **{f"P_{k}": v for k, v in STK.items()})
    W = boot_counts(C.patient_id.values, NB, 0)
    age = C.age.values.astype(float)
    metrics = [("M1", "明顯纖維化 對 陰性", "ov", C.fib3.values == 2), ("M2", "輕微疤痕或條帶 對 陰性", "mild", C.fib3.values == 1),
               ("M3", "任一陽性 對 陰性", "any", np.isin(C.fib3.values, [1, 2]))]
    neg_all = C.fib3.values == 0
    rows, B = [], {}
    for mid, nm, key, pos in metrics:
        okP = pos & ~np.isnan(age); okN = neg_all & ~np.isnan(age)
        WP, WN = W[:, okP], W[:, okN]
        aP, aN = age[okP], age[okN]
        near = (np.abs(aP[:, None] - aN[None]) <= TOL).astype(np.float32)
        bP, bN = np.floor(aP / 5), np.floor(aN / 5)
        bins = [b for b in np.unique(bP) if (bN == b).any()]
        for mk, sc in S.items():
            s = sc[key]
            d = s[okP][:, None] - s[okN][None]
            G = ((d > 0) + 0.5 * (d == 0)).astype(np.float32)
            t = WP @ G
            b_auc = (t * WN).sum(1) / (WP.sum(1) * WN.sum(1))
            b_m = ((WP @ (G * near)) * WN).sum(1) / ((WP @ near) * WN).sum(1)
            num = np.zeros(NB); den = np.zeros(NB); pn = pd_ = 0.0
            for b in bins:
                ip, ineg = bP == b, bN == b
                Gb = G[np.ix_(ip, ineg)]
                wp, wn = WP[:, ip], WN[:, ineg]
                sp, sn = wp.sum(1), wn.sum(1)
                ok = (sp > 0) & (sn > 0)
                ab = np.where(ok, ((wp @ Gb) * wn).sum(1) / np.maximum(sp * sn, 1e-9), 0)
                wgt = np.where(ok, np.minimum(sp, sn), 0)
                num += ab * wgt; den += wgt
                pn += Gb.mean() * min(ip.sum(), ineg.sum()); pd_ += min(ip.sum(), ineg.sum())
            b_s = num / den
            p_auc = float(G.mean()); p_m = float((G * near).sum() / near.sum()); p_s = pn / pd_
            B[(mid, mk)] = (b_auc, b_m, b_s)
            rows.append(dict(指標=mid, 指標名稱=nm, 模型=mk, n陽=int(okP.sum()), n陰=int(okN.sum()),
                             AUROC=p_auc, AUROC_lo=np.percentile(b_auc, 2.5), AUROC_hi=np.percentile(b_auc, 97.5),
                             年齡配對2y=p_m, 年齡配對2y_lo=np.percentile(b_m, 2.5), 年齡配對2y_hi=np.percentile(b_m, 97.5),
                             年齡5y分層=p_s, 年齡5y分層_lo=np.percentile(b_s, 2.5), 年齡5y分層_hi=np.percentile(b_s, 97.5)))
    R = pd.DataFrame(rows)
    pairs = [(x, "A") for x in have if x != "A"] + [(x, "R3") for x in have] + [(f"stack_{x}", "R3") for x in have] + \
            [(f"stack_{x}", "stack_A") for x in have if x != "A"]
    D = []
    for mid, _, _, _ in metrics:
        for a_, b_ in pairs:
            ra = R[(R.指標 == mid) & (R.模型 == a_)].iloc[0]; rb = R[(R.指標 == mid) & (R.模型 == b_)].iloc[0]
            r = dict(指標=mid, 比較=f"{a_} − {b_}")
            for j, (col, nmj) in enumerate([("AUROC", "ΔAUROC"), ("年齡配對2y", "Δ年齡配對2y"), ("年齡5y分層", "Δ年齡5y分層")]):
                dd = B[(mid, a_)][j] - B[(mid, b_)][j]
                r[nmj] = ra[col] - rb[col]; r[nmj + "_lo"], r[nmj + "_hi"] = np.percentile(dd, [2.5, 97.5])
            D.append(r)
    D = pd.DataFrame(D)
    os.makedirs(TS + "/tables", exist_ok=True)
    R.to_csv(TS + "/tables/metrics_fold0.csv", index=False); D.to_csv(TS + "/tables/delta_fold0.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(R.round(4).to_string()); print(D.round(4).to_string())


if __name__ == "__main__":
    main()
