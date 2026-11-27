#!/usr/bin/env python3
"""bronchiectasis_mil5: attention location table (train OOF) + top-attention patch figures (needs meta + patches on this host).
usage: python bx_attn.py <run_dir_name> <stage pilot|full> [n_fig]
meta/patches are read from BX_META_DIRS (colon-separated work dirs; CT-rate + a local copy of Spark meta)."""
import os
import sys

import numpy as np
import pandas as pd

B = "/media/daikso/Tony/CT-rate/owl18/bronchiectasis_mil5"
run, stage = sys.argv[1], sys.argv[2]
NF = int(sys.argv[3]) if len(sys.argv) > 3 else 5
DIRS = os.environ.get("BX_META_DIRS", B + "/work").split(":")
LOBE = {10: "左上葉", 11: "左下葉", 12: "右上葉", 13: "右中葉", 14: "右下葉"}


def find(v, kind, ext):
    for d in DIRS:
        p = f"{d}/{kind}/{v}.{ext}"
        if os.path.exists(p):
            return p
    return None


C = pd.read_csv(f"{B}/work/cohort_{stage}.csv").set_index("volume")
O = pd.read_csv(f"{B}/runs/{run}/oof.csv").set_index("volume")
idx = pd.read_csv(f"{B}/work/index_{stage}.csv")
att = np.load(f"{B}/runs/{run}/att_oof.npy").astype(np.float32)
pos = {v: i for i, v in enumerate(idx.volume)}
vols = [v for v in O.index if find(v, "meta", "npz")]
A_ = att[[pos[v] for v in vols]]
KS = ("lobe", "z_frac", "dist_mm", "depth_frac")
acc = {k: [] for k in KS}
for v in vols:
    with np.load(find(v, "meta", "npz")) as m:
        for k in KS:
            acc[k].append(m[k])
lobe, zf, dist, dep = (np.stack(acc[k]) for k in KS)
y = C.y_bx.reindex(vols).values
pbt = C.y_pbt.reindex(vols).values
groups = [("支擴陽性", y == 1), ("陰性", y == 0), ("陰性＋支氣管周圍增厚", (y == 0) & (pbt == 1))]
rows = []
for g, msk in groups:
    r = {"組": g, "n": int(msk.sum())}
    for lb, ln in LOBE.items():
        r[f"注意力 {ln}"] = float((A_[msk] * (lobe[msk] == lb)).sum(1).mean()); r[f"取樣 {ln}"] = float((lobe[msk] == lb).mean())
    r["注意力 下 1/3（z<.33）"] = float((A_[msk] * (zf[msk] < 1 / 3)).sum(1).mean()); r["取樣 下 1/3"] = float((zf[msk] < 1 / 3).mean())
    r["注意力 中央（depth_frac≥.5）"] = float((A_[msk] * (dep[msk] >= .5)).sum(1).mean()); r["取樣 中央"] = float((dep[msk] >= .5).mean())
    r["注意力 距胸膜 ≤10 mm"] = float((A_[msk] * (dist[msk] <= 10)).sum(1).mean()); r["取樣 ≤10 mm"] = float((dist[msk] <= 10).mean())
    r["注意力最大值中位數"] = float(np.median(A_[msk].max(1)))
    r["前 10 個注意力和中位數"] = float(np.median(np.sort(A_[msk], 1)[:, -10:].sum(1)))
    rows.append(r)
D = pd.DataFrame(rows)
D.to_csv(f"{B}/tables/attention_location_{run}.csv", index=False)
print(D.T.to_string())
if NF:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"]
    s = O.logit_bx.reindex(vols).values
    order = np.argsort(-s)
    os.makedirs(f"{B}/figs/attention_{run}", exist_ok=True)
    for kind, cond in (("TP", y == 1), ("FP", y == 0)):
        lst = [i for i in order if cond[i] and find(vols[i], "patches", "npy")][:NF]
        for rank, i in enumerate(lst):
            v = vols[i]; top = np.argsort(-A_[i])[:8]; x = np.load(find(v, "patches", "npy"))
            fig, ax = plt.subplots(2, 4, figsize=(12, 7.4))
            for a_, j in zip(ax.flat, top):
                a_.imshow(x[j, 1].T[::-1], cmap="gray", vmin=0, vmax=255)
                a_.set_title(f"att {A_[i, j]:.3f}｜{LOBE.get(int(lobe[i, j]), '?')}｜z {zf[i, j]:.2f}｜{dist[i, j]:.0f} mm", fontsize=9)
                a_.axis("off")
            fig.suptitle(f"{'真陽性' if kind == 'TP' else '偽陽性'} #{rank + 1} {v} 年齡 {C.age.get(v, np.nan):.0f} "
                         f"MIL logit={s[i]:.2f}\n前 8 個注意力 patch（中央 5 mm slab，-1024..200 HU，67 mm）", fontsize=10)
            plt.tight_layout(); plt.savefig(f"{B}/figs/attention_{run}/{kind}{rank + 1}_{v}.png", dpi=80); plt.close()
