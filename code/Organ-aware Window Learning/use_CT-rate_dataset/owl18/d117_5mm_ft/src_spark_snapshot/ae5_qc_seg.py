"""airway_emb_5mm step 1 (Spark CPU): voxel-level segmentation degradation, Dataset117 on 5 mm-sim vs thin-slice input, 50 QC cases.
Both segmentations live on the same VS grid (same crop, same resampling; only the z-slab differs), so they are directly comparable.
Per case: volumes (ml) and Dice for lumen / wall / artery / vein inside the lung; lumen and lumen+wall Dice split into central
(> 20 mm from the lung surface) and peripheral (<= 20 mm; distance = EDT of lobe15 as in airway_stats); recall of the thin
lumen (fraction of thin lumen voxels still labelled lumen at 5 mm) by zone; and connected components of the intrapulmonary lumen.
Output results/qc_seg_voxel.csv (copied to CT-rate)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import blosc2
from scipy import ndimage as ndi

A = Path(os.environ.get("AE_ROOT", str(Path.home() / "Desktop/Tony/airway_emb_5mm")))
VS = (0.703125, 0.703125, 1.0)
vml = float(np.prod(VS)) / 1000


def ld(p):
    return blosc2.unpack_array2(Path(p).read_bytes())


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else np.nan


rows = []
ids = [l.strip() for l in open(A / "lists/ids_qc50.txt") if l.strip()]
for cid in ids:
    if not ((A / "seg5" / f"{cid}.b2").exists() and (A / "seg_thin" / f"{cid}.b2").exists()):
        continue
    s5, st = ld(A / "seg5" / f"{cid}.b2"), ld(A / "seg_thin" / f"{cid}.b2")
    with np.load(A / "stage5" / f"{cid}.npz") as z:
        lob = blosc2.unpack_array2(z["lobe"].tobytes()); lobe15 = blosc2.unpack_array2(z["lobe15"].tobytes())
    lung = lob > 0
    d15 = ndi.distance_transform_edt(lobe15 > 0, sampling=(1.5, 1.5, 1.5))
    scale = (np.array(lobe15.shape) - 1) / np.maximum(np.array(lung.shape) - 1, 1)
    # distance-to-surface map on VS by nearest lookup (same as airway_stats dpl)
    gi = [np.clip(np.rint(np.arange(n) * sc).astype(int), 0, m - 1) for n, sc, m in zip(lung.shape, scale, lobe15.shape)]
    dvs = d15[np.ix_(*gi)]
    per = lung & (dvs <= 20)
    cen = lung & (dvs > 20)
    r = {"id": cid}
    for j, nm in [(1, "lum"), (2, "wall"), (3, "art"), (4, "vein")]:
        a, b = (st == j) & lung, (s5 == j) & lung
        r[f"{nm}_thin_ml"], r[f"{nm}_5mm_ml"] = float(a.sum()) * vml, float(b.sum()) * vml
        r[f"dice_{nm}"] = dice(a, b)
    for zn, zm in [("cen", cen), ("per", per)]:
        a, b = (st == 1) & zm, (s5 == 1) & zm
        r[f"lum_thin_ml_{zn}"], r[f"lum_5mm_ml_{zn}"] = float(a.sum()) * vml, float(b.sum()) * vml
        r[f"dice_lum_{zn}"] = dice(a, b)
        r[f"recall_lum_{zn}"] = float((a & b).sum() / max(a.sum(), 1))
        aw_a, aw_b = ((st == 1) | (st == 2)) & zm, ((s5 == 1) | (s5 == 2)) & zm
        r[f"dice_aw_{zn}"] = dice(aw_a, aw_b)
    for tag, s in (("thin", st), ("5mm", s5)):
        lab, n = ndi.label((s == 1) & lung, structure=np.ones((3, 3, 3), bool))
        sz = np.bincount(lab.ravel())[1:] if n else np.zeros(1)
        r[f"lum_ncomp_{tag}"] = int(n)
        r[f"lum_largest_frac_{tag}"] = float(sz.max() / max(sz.sum(), 1))
    rows.append(r)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ("id", "dice_lum", "dice_lum_per", "lum_thin_ml", "lum_5mm_ml")}), flush=True)
import pandas as pd
(A / "results").mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(A / "results/qc_seg_voxel.csv", index=False)
print("n", len(rows))
