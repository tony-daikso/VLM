#!/usr/bin/env python3
"""nod_mil5 pilot: does the MIL attention (full-grid inference on val) land on det5v2 candidates (pmax >= .5)?
For val 確定 cases with candidates: top-1 / top-10 attention patch contains a candidate (k_any criterion) vs chance,
attention mass on candidate patches / uniform mass (k/N).  det5v2 = analysis only.  usage: nm_attn.py <cfg> [best|last]"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nm_common as C  # noqa: E402
import nm_cover as V  # noqa: E402

cfg = sys.argv[1]; which = sys.argv[2] if len(sys.argv) > 2 else "best"
OUT = f"{C.ROOT}/runs/{cfg}"
P = pd.read_csv(f"{OUT}/val_pred_{which}.csv")
AT = np.load(f"{OUT}/val_att_{which}.npz")
rows = []
for _, r in P.iterrows():
    m = np.load(f"{C.ROOT}/work/meta/{r.volume}.npz")
    G = m["grid"].astype(int); a = AT[r.volume].astype(np.float64)
    assert len(a) == len(G)
    d = C.load_det(r.volume); sel = d["pmax"] >= 0.5
    if not sel.any():
        continue
    cs, cx, cy = C.det_to_crop({k: v[sel] for k, v in d.items()}, m)
    u = np.zeros(len(G), bool)
    for j in range(sel.sum()):
        u |= V.contain(G, cs[j], cx[j], cy[j], "any")
    if not u.any():
        continue
    o = np.argsort(-a)
    rows.append(dict(volume=r.volume, y=int(r.y), eqd_max=float(d["eqd_mm"][sel].max()), N=len(G), k=int(u.sum()),
                     top1=bool(u[o[0]]), top10=bool(u[o[:10]].any()), chance_top1=u.mean(),
                     chance_top10=1 - np.prod([(len(G) - u.sum() - i) / (len(G) - i) for i in range(10)]),
                     mass_ratio=float(a[u].sum() / u.mean())))
R = pd.DataFrame(rows)
R["stratum"] = R.eqd_max.map(V.stratum)
R.to_csv(f"{OUT}/attn_vs_det_{which}.csv", index=False)
for y in (2, 1, 0):
    Q = R[R.y == y]
    if not len(Q):
        continue
    T = pd.concat([Q, Q.assign(stratum="all")]).groupby("stratum").agg(
        cases=("volume", "count"), top1=("top1", "mean"), chance_top1=("chance_top1", "mean"), top10=("top10", "mean"),
        chance_top10=("chance_top10", "mean"), mass_ratio_median=("mass_ratio", "median"))
    print(f"\n## label {y}: attention vs det5v2 candidate patches ({which})\n", T.round(3).to_string())
