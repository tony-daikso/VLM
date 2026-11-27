"""Part C lineage spot-check (5 mm-only rule).  For a random sample of cases (+ the in-plane double-bin redo ids):
 - the cached lobe rows (work/owl5_lobeE.npy, from the U4 5 mm matrix) == all5mm/features/owl/emb/<4 windows>/<id>.npz lobe rows
 - the TS mask in all5mm/features/masks has z zoom 5.0 mm and the same shape as the vol5 image grid (= TS ran on the 5 mm image)
 - the RADAR npz written by the same a5_gpu call says input = '5mm-sim (a5_prep) ...' (not 'thin (repro check)')
Writes tables/c0_lineage_spotcheck.csv"""
import os, sys
import numpy as np, pandas as pd, nibabel as nib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c5_common import *

vol = np.load(C5 + "/work/owl5_vol.npy"); E = np.load(C5 + "/work/owl5_lobeE.npy", mmap_mode="r")
pos = {v: i for i, v in enumerate(vol)}
rng = np.random.default_rng(0)
ids = list(rng.choice(vol, 6, replace=False)) + [l.strip() for l in open(A5 + "/lists/ids_redo_bin.txt")][:3]
W = ["baseline", "lung_L-600_W1500", "mediastinal_L40_W400", "bone_L400_W1800"]
rows = []
for i in ids:
    r = {"volume": i}
    Ei = E[pos[i]].astype(np.float32)                                   # (5 lobes, 4 windows, 448)
    d = []
    for w in W:
        e = np.load(f"{A5}/features/owl/emb/{w}/{i}.npz")["emb"][:5].astype(np.float32)
        d.append(min(float(np.abs(Ei[:, k] - e).max()) for k in range(Ei.shape[1])))
    r["emb_maxdiff"] = max(d)
    m = nib.load(f"{A5}/features/masks/{i}.nii.gz")
    r["mask_zooms"] = tuple(round(float(x), 3) for x in m.header.get_zooms()); r["mask_shape"] = m.shape
    v5 = f"{A5}/vol5/{i}.nii.gz"
    if os.path.exists(v5):
        h = nib.load(v5).header
        r["vol5_shape"] = tuple(int(x) for x in h.get_data_shape()); r["vol5_zooms"] = tuple(round(float(x), 3) for x in h.get_zooms())
        r["grid_match"] = r["vol5_shape"] == tuple(m.shape)
    rd = np.load(f"{A5}/features/radar/{i}.npz") if os.path.exists(f"{A5}/features/radar/{i}.npz") else None
    r["radar_input_meta"] = str(rd["input"]) if rd is not None and "input" in rd.files else "n/a"
    rows.append(r); print(r, flush=True)
D = pd.DataFrame(rows); D.to_csv(C5 + "/tables/c0_lineage_spotcheck.csv", index=False)
print("max emb diff", D.emb_maxdiff.max(), "all z=5", all(abs(z[2] - 5.0) < 1e-3 for z in D.mask_zooms))
