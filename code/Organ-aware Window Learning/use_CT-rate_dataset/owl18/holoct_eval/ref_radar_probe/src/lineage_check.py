#!/usr/bin/env python3
"""ref_radar_probe step 0: verify radar5.h5 is pure simulated-5 mm (read-only).

Checks
  1. radar5.h5 attrs.source_dir == all5mm/features/radar (merge_ctrate.py --emb-dir).
  2. every volume in radar5.h5 is train/dev of owl18/split.csv (no test_locked / exclude / official valid ids).
  3. every per-case features/radar/<id>.npz: meta 'input' starts with "5mm-sim (a5_prep)" (written by a5_gpu.py case_meta,
     never "thin (repro check)"), spacing z == 5.0, mask_source == totalseg, ts_fast == True.
  4. radar5.h5 whole_emb / organ_emb / organ_present == npz (float16 cast) for every case.
  5. every features/masks/<id>.nii.gz (TS fast mask that RADAR pooled with) has z zoom 5.0 (it lives on the vol5 grid).
Writes logs/lineage.json.
"""
import json
import os
import sys
from collections import Counter

import h5py
import nibabel as nib
import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
A = f"{O}/all5mm"
H5 = f"{A}/features/radar5.h5"
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{O}/holoct_eval/ref_radar_probe/logs/lineage.json"

f = h5py.File(H5, "r")
vol = f["volume_name"].asstr()[:]
res = {"h5": H5, "n_h5": int(len(vol)), "source_dir": str(f.attrs["source_dir"])}
res["source_dir_ok"] = os.path.realpath(res["source_dir"]) == os.path.realpath(f"{A}/features/radar")
sp = pd.read_csv(f"{O}/split.csv").set_index("volume")
res["split_counts_in_h5"] = sp.loc[vol, "split"].value_counts().to_dict()
res["n_test_locked_or_exclude_in_h5"] = int((~sp.loc[vol, "split"].isin(["train", "dev"])).sum())
res["n_official_valid_in_h5"] = int(sum(v.startswith("valid_") for v in vol))
res["traindev_all_in_h5"] = bool(set(sp.index[sp.split.isin(["train", "dev"])]) == set(vol))

W = f["whole_emb"][:]
E = f["organ_emb"][:]
P = f["organ_present"][:]
inp, zsp, msrc, fast, mism, mz = Counter(), Counter(), Counter(), Counter(), [], Counter()
bad_mask = []
for i, v in enumerate(vol):
    z = np.load(f"{A}/features/radar/{v}.npz")
    inp[str(z["input"])] += 1
    zsp[float(z["spacing"][2])] += 1
    msrc[str(z["mask_source"])] += 1
    fast[bool(z["ts_fast"])] += 1
    if not (np.array_equal(z["whole_emb"].astype(np.float16), W[i]) and np.array_equal(z["organ_emb"].astype(np.float16), E[i])
            and np.array_equal(z["organ_present"], P[i])):
        mism.append(v)
    h = nib.load(f"{A}/features/masks/{v}.nii.gz").header
    zz = round(float(h.get_zooms()[2]), 3)
    mz[zz] += 1
    if zz != 5.0:
        bad_mask.append(v)
    if i % 2000 == 0:
        print(i, dict(inp), dict(zsp), len(mism), dict(mz), flush=True)
res.update(npz_input=dict(inp), npz_spacing_z=dict(zsp), npz_mask_source=dict(msrc), npz_ts_fast={str(k): c for k, c in fast.items()},
           n_h5_vs_npz_mismatch=len(mism), h5_vs_npz_mismatch_examples=mism[:10], mask_zoom_z=dict(mz), n_mask_not_5mm=len(bad_mask),
           mask_not_5mm_examples=bad_mask[:10])
res["n_thin_input"] = int(sum(c for k, c in inp.items() if not k.startswith("5mm-sim (a5_prep)")))
res["PURE_5MM"] = bool(res["source_dir_ok"] and res["n_test_locked_or_exclude_in_h5"] == 0 and res["n_official_valid_in_h5"] == 0
                       and res["n_thin_input"] == 0 and set(zsp) == {5.0} and not mism and not bad_mask)
json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
