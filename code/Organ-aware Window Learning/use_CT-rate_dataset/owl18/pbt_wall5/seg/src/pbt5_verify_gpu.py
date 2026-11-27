"""Compare a pbt5_extract run (masks_<x>/, emb_<x>/) with airway_emb_5mm seg5/emb5 (H100/H200) on the same ids.
Reports per case: label agreement (fraction of voxels equal, Dice lumen / wall), emb max abs diff and cosine per key group.
usage: python src/pbt5_verify_gpu.py --ids-file lists/verify_all.txt --masks masks_verify --emb emb_verify --out verify_gpu.csv"""
import argparse
from pathlib import Path

import blosc2
import numpy as np
import pandas as pd

A = Path("/media/daikso/Tony/CT-rate/owl18/pbt_wall5/seg")
AE = Path("/media/daikso/Tony/CT-rate/owl18/airway_emb_5mm")
ap = argparse.ArgumentParser()
ap.add_argument("--ids-file", required=True)
ap.add_argument("--masks", default="masks_verify")
ap.add_argument("--emb", default="emb_verify")
ap.add_argument("--out", default="verify_gpu.csv")
a = ap.parse_args()


def dice(x, y):
    s = x.sum() + y.sum()
    return float(2 * (x & y).sum() / s) if s else float("nan")


rows = []
for cid in [l.strip() for l in open(a.ids_file) if l.strip()]:
    pm, pr = A / a.masks / f"{cid}.b2", AE / "seg5" / f"{cid}.b2"
    em, er = A / a.emb / f"{cid}.npz", AE / "emb5" / f"{cid}.npz"
    if not all(p.exists() for p in (pm, pr, em, er)):
        rows.append(dict(id=cid, status="missing"))
        continue
    m, r = blosc2.unpack_array2(pm.read_bytes()), blosc2.unpack_array2(pr.read_bytes())
    row = dict(id=cid, status="ok", seg_equal_frac=float((m == r).mean()) if m.shape == r.shape else -1)
    for j, nm in ((1, "lumen"), (2, "wall"), (3, "artery"), (4, "vein")):
        row[f"dice_{nm}"] = dice(m == j, r == j)
    zm, zr = np.load(em), np.load(er)
    mx, cs = 0.0, []
    for k in zr.files:
        if k.startswith(("g_", "l_")):
            x, y = zm[k].astype(np.float32).ravel(), zr[k].astype(np.float32).ravel()
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.any():
                mx = max(mx, float(np.abs(x[ok] - y[ok]).max()))
                d = np.linalg.norm(x[ok]) * np.linalg.norm(y[ok])
                if d > 0:
                    cs.append(float(x[ok] @ y[ok] / d))
    row["emb_maxabs"] = mx
    row["emb_cos_min"] = min(cs) if cs else float("nan")
    row["emb_cos_median"] = float(np.median(cs)) if cs else float("nan")
    row["keys_equal"] = set(zm.files) == set(zr.files)
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(A / "logs" / a.out, index=False)
ok = df[df.status == "ok"]
print(df.to_string())
print(f"\nSUMMARY n={len(ok)} seg_equal_frac median {ok.seg_equal_frac.median():.6f} min {ok.seg_equal_frac.min():.6f}; "
      f"dice lumen median {ok.dice_lumen.median():.4f} wall {ok.dice_wall.median():.4f} (min {ok.dice_wall.min():.4f}); "
      f"emb cos median {ok.emb_cos_median.median():.5f} min {ok.emb_cos_min.min():.5f}; keys_equal {int(ok.keys_equal.sum())}/{len(ok)}")
