#!/usr/bin/env python3
"""Independent cross-check of the 5 mm lung volume: recount lobes 10-14 voxels of all5mm features/masks/<id>.nii.gz (TS total
fast run on the 5 mm image) for 300 random train/dev cases (150 pos, 150 neg), assert z spacing 5.0, compare with lung_raw_ml
of emphysema_5mm B_quant.  Masks read under hdd.lock.  No thin product read (guarded)."""
import gzip, io, sys
import numpy as np, pandas as pd, nibabel as nib
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/A_labels_age/src")
from ma5_common import *
guard()
M = pd.read_pickle(A + "/work/master.pkl")
s = pd.concat([M[M.y == 1].sample(150, random_state=0), M[M.y == 0].sample(150, random_state=0)])
out = []
for v, r in s.iterrows():
    raw = read_locked(f"{O}/all5mm/features/masks/{v}.nii.gz")
    im = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
    z = im.header.get_zooms()
    assert abs(z[2] - 5.0) < 1e-6, (v, z)
    a = np.asarray(im.dataobj)
    n = np.isin(a, [10, 11, 12, 13, 14]).sum()
    out.append(dict(volume=v, y=r.y, my_ml=n * float(np.prod(z)) / 1000, eq5_ml=r.lung_raw_ml, zx=z[0], zz=z[2]))
d = pd.DataFrame(out); d.to_csv(A + "/tables/maskcheck_lungvol.csv", index=False)
d["diff"] = d.my_ml - d.eq5_ml
print(d["diff"].describe()); print("max abs diff mL", d["diff"].abs().max(), "corr", d[["my_ml", "eq5_ml"]].corr().iloc[0, 1])
