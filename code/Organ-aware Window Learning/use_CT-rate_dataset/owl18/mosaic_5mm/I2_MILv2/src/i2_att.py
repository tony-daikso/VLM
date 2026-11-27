#!/usr/bin/env python3
"""I2_MILv2 attention location audit (Spark CPU, nice 10): share of the top-10 % attention instances that are dorsal
(y_frac < 1/3, H3 definition; y_frac from F_MIL meta = 5 mm lung-mask AP extent, 0 = posterior) vs the share among all attended
(allowed) instances; also the share that is dorsal-subpleural (post_dist_mm < 15, i2_extract) and dense (med12 > -300).
usage: i2_att.py <run_dir> [<run_dir> ...]  (absolute or relative to I2 runs/; F runs given as F:<cfg>) -> tables/att_<name>.json"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i2_common as C  # noqa: E402

C.guard(); os.nice(10)
R = C.ROOT
co = pd.read_csv(R + "/work/cohort.csv").set_index("volume")
for arg in sys.argv[1:]:
    if arg.startswith("F:"):
        rd = f"{C.FROOT}/runs/{arg[2:]}"; name = "F_" + arg[2:]; excl = "none"
    else:
        rd = f"{R}/runs/{arg}"; name = arg; excl = json.load(open(f"{rd}/config_cv.json")).get("excl", "none")
    rows = []
    parts = [(f"{rd}/oof_fold{k}.csv", f"{rd}/att_oof_fold{k}.npy", "oof") for k in range(5)]
    if os.path.exists(f"{rd}/dev.csv"):
        parts.append((f"{rd}/dev.csv", f"{rd}/att_dev.npy", "dev"))
    for fc, fa, part in parts:
        o = pd.read_csv(fc); A = np.load(fa).astype(np.float32)
        for v, lg, a in zip(o.volume.values, o.logit.values, A):
            m = np.load(f"{C.FROOT}/work/meta/{v}.npz")
            assert abs(float(m["zooms"][2]) - 5) < 1e-3 and abs(float(m["mask_zooms"][2]) - 5) < 1e-3
            fi = f"{R}/work/inst/{v}.npz"
            if os.path.exists(fi):
                z = np.load(fi); post = z["post_dist_mm"]; dense = z["med12_hu"] > -300
            else:
                post = np.full(128, np.nan); dense = np.zeros(128, bool)
            al = a > 0 if excl != "none" else np.ones(128, bool)
            idx = np.nonzero(al)[0]
            nt = max(int(np.ceil(0.1 * len(idx))), 1)
            t = idx[np.argsort(-a[idx], kind="mergesort")[:nt]]
            yf = m["y_frac"]
            rows.append(dict(volume=v, part=part, logit=lg, post_top=(yf[t] < 1 / 3).mean(), post_all=(yf[idx] < 1 / 3).mean(),
                             dsub_top=(post[t] < 15).mean(), dsub_all=(post[idx] < 15).mean(),
                             dense_top=dense[t].mean(), dense_all=dense[idx].mean(), yf_top=yf[t].mean()))
    d = pd.DataFrame(rows)
    d["label"] = co.label.reindex(d.volume).values
    out = {}
    for part, g in d.groupby("part"):
        g = g[g.label.notna()]
        pos = g[g.label == 1]; neg = g[g.label == 0]
        thr = np.quantile(pos.logit, 0.2)          # sensitivity-80 % threshold of this run -> "FP" = neg above it
        fp = neg[neg.logit >= thr]
        def s(x):
            return {k: round(float(x[k].mean()), 4) for k in ("post_top", "post_all", "dsub_top", "dsub_all", "dense_top", "dense_all")} | {"n": len(x)}
        out[part] = dict(all=s(g), pos=s(pos), neg=s(neg), fp_sens80=s(fp))
    json.dump(out, open(f"{R}/tables/att_{name}.json", "w"), indent=1)
    print(name, json.dumps(out))
