#!/usr/bin/env python3
"""階段 1：結節偵測器「輸出統計」對肺結節三類有沒有幫助（不萃取，用 nodule_feats/cases 現有 7,402 例）。

Rows: train/dev rows that have nodule_feats/cases/<id>.npz and a non-uncertain cls3.
Features (nodule only; no density / airway / HU): probe_nod.nod_feats on comps (argmax seg), comps_p03 (p>=.3),
  >=5 mm comps, plus detector-wide prob summaries (nx_pmax_lung, pmax_all, psum, psum_lung).
Models (per head A = 任何 vs 陰性, B = 確定 vs 其他), 5-fold OOF by split.csv fold on the train subset, refit on all
train subset -> dev subset scored ONCE:
  a_R4 / a_F4   existing nodule3 stack OOF / dev scores (no refit), subset only
  b_LR / b_GBM  nodule stats only
  c_LR / c_GBM  stats + logit(R4 A), logit(R4 B)
Saves features, OOF / dev scores, refit models, results (md + csv). test_locked never read.
"""
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ne_common as N  # noqa: E402

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/nodule_feats/src")
import probe_nod as Q  # noqa: E402

OUT = os.path.join(N.NE, "s1")
CASES = "/media/daikso/Tony/CT-rate/owl18/nodule_feats/cases"


def one(cid):
    z = np.load(os.path.join(CASES, cid + ".npz"))
    f = {}
    f.update(Q.nod_feats(z["comps"], "nod_"))
    f.update(Q.nod_feats(z["comps_p03"], "n03_"))
    c = z["comps"].reshape(-1, len(Q.COLS))
    g5 = Q.nod_feats(c[c[:, 2] >= 5], "n5_")
    f.update({k: v for k, v in g5.items() if not k.startswith(("n5_n_lt5", "n5_n_3_5", "n5_n_ge3", "n5_n_ge5"))})
    ex = json.loads(str(z["extra"]))
    for k in ("pmax_lung", "pmax_all", "psum", "psum_lung"):
        f["nx_" + k] = ex[k]
    return cid, f


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    D = N.rows()
    present = set(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(CASES, "*.npz")))
    fp = os.path.join(OUT, "features_stats.csv")
    if os.path.exists(fp):
        F = pd.read_csv(fp, index_col=0)
    else:
        ids = [v for v in D.vol if v in present]
        res = Parallel(n_jobs=12, batch_size=64)(delayed(one)(i) for i in ids)
        F = pd.DataFrame([f for _, f in res], index=[i for i, _ in res])
        F.index.name = "volume"
        F.to_csv(fp)
    print("features", F.shape, f"{time.time() - t0:.0f}s", flush=True)
    ok = np.isin(D.vol, F.index) & ~np.isnan(D.cls)
    tr = np.where(ok & (D.S == "train"))[0]
    dv = np.where(ok & (D.S == "dev"))[0]
    print("train", len(tr), "dev", len(dv), flush=True)
    X = F.reindex(D.vol).values.astype(float)
    nonneg = np.nanmin(X[ok], 0) >= 0
    X[:, nonneg] = np.log1p(X[:, nonneg])       # fixed per-feature transform (heavy-tailed counts / volumes)
    cols = list(F.columns)
    sc = {}
    for s in ("R4", "F4"):
        x = N.C3.read_scores(os.path.join(N.C3.O3, "stack", s), D.vol, None)
        sc[s] = {"A": x["A"].values.astype(float), "B": x["B"].values.astype(float)}
    R4 = np.stack([N.logit(sc["R4"]["A"]), N.logit(sc["R4"]["B"])], 1)
    XC = np.concatenate([X, R4], 1)
    fold = D.fold
    y = {"A": (D.cls >= 1).astype(float), "B": (D.cls == 2).astype(float)}
    oof = {"a_R4 RADAR 堆疊": {k: sc["R4"][k][tr] for k in "AB"}, "a_F4 RADAR+OWL 堆疊": {k: sc["F4"][k][tr] for k in "AB"}}
    dev = {"a_R4 RADAR 堆疊": {k: sc["R4"][k][dv] for k in "AB"}, "a_F4 RADAR+OWL 堆疊": {k: sc["F4"][k][dv] for k in "AB"}}
    models, info = {}, {}
    for mn, fn, XX in [("b_LR 結節統計", N.lr_oof, X), ("b_GBM 結節統計", N.gbm_oof, X),
                       ("c_LR R4+結節統計", N.lr_oof, XC), ("c_GBM R4+結節統計", N.gbm_oof, XC)]:
        oof[mn], dev[mn] = {}, {}
        for h in "AB":
            o, d, inf, m = fn(XX[tr], y[h][tr], fold[tr], XX[dv])
            oof[mn][h], dev[mn][h] = o, d
            models[(mn, h)], info[f"{mn}|{h}"] = m, inf
            print(mn, h, inf, f"{time.time() - t0:.0f}s", flush=True)
    pickle.dump(dict(models=models, info=info, cols=cols + ["logit_R4_A", "logit_R4_B"], log1p_mask=nonneg),
                open(os.path.join(OUT, "models_s1.pkl"), "wb"))
    for part, idx, S in (("oof", tr, oof), ("dev", dv, dev)):
        P = pd.DataFrame({"volume": D.vol[idx], "cls3": D.cls[idx], "status": D.status[idx]})
        for mn, s in S.items():
            for h in "AB":
                P[f"{mn.split()[0]}_{h}"] = s[h]
        P.to_csv(os.path.join(OUT, f"pred_{part}.csv"), index=False)
    Ro = N.evaluate(oof, D.cls[tr], D.status[tr], D.pid[tr], ref="a_R4 RADAR 堆疊", seed=0)
    Rd = N.evaluate(dev, D.cls[dv], D.status[dv], D.pid[dv], ref="a_R4 RADAR 堆疊", seed=1)
    Ro["part"], Rd["part"] = "OOF", "dev"
    pd.concat([Ro, Rd]).to_csv(os.path.join(OUT, "results_s1.csv"), index=False)
    L = ["# 階段 1：結節偵測器輸出統計 × 肺結節三類（7,402 例子集）\n",
         f"- 子集：已有 nodule_feats/cases 的 train／dev，排除 uncertain → train {len(tr)}、dev {len(dv)}。",
         f"- 特徵：只用結節統計 {len(cols)} 維（顆數、各大小區間、最大徑／體積、信心度、各肺葉、偵測機率總和），log1p；不含密度、氣道、HU。",
         "- (a) 為 nodule3 既有堆疊 R4（只有 RADAR）／F4（RADAR+OWL）的 OOF／dev 分數，只取同一批例子，不重訓。",
         "- (b)(c) 用 split.csv fold 做 5-fold OOF，超參數只看 OOF；dev 用全 train 子集重訓後只評一次。",
         "- 頭 A 分數用於 頭A／可能vs陰性；頭 B 分數用於 頭B／確定vs陰性／確定vs absent。",
         "- CI＝病人層級 bootstrap 1000 次；Δ＝相對 a_R4 的配對差值與 95% CI。test_locked、官方 valid 標籤皆未讀。",
         "\n超參數（OOF 選）：" + "；".join(f"{k}: {v}" for k, v in info.items()),
         N.md_table(Ro, "train OOF", ref=True), N.md_table(Rd, "dev（只評一次）", ref=True)]
    open(os.path.join(OUT, "results_s1.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
