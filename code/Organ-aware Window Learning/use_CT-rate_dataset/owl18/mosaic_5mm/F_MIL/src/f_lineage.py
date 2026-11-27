#!/usr/bin/env python3
"""F_MIL lineage audit (Spark, after sync): every patch file has a meta record proving image = all5mm vol5 (z 5.0 mm) and mask =
5 mm TS mask (all5mm/features/masks or its md5-identical Spark copy nod5/masks5, z 5.0 mm); patch array shape/dtype checked.
-> logs/lineage_rows.csv.gz + logs/lineage_summary.json"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f_common as C  # noqa: E402

C.guard()
W = C.ROOT + "/work"
co = pd.read_csv(W + "/cohort.csv")
G = "/home/daikso_spark/Desktop/Tony/mosaic_5mm/G_dethead/work/from_ct/media/daikso/Tony/CT-rate/owl18/all5mm"
OK_IMG = ("/media/daikso/Tony/CT-rate/owl18/all5mm/vol5/", "/home/daikso_spark/Desktop/Tony/all5mm/vol5/", G + "/vol5/")
OK_MSK = ("/media/daikso/Tony/CT-rate/owl18/all5mm/features/masks/", "/home/daikso_spark/Desktop/Tony/nod5/masks5/", G + "/features/masks/")
rows = []
for v in co.volume:
    f = f"{W}/meta/{v}.npz"
    if not os.path.exists(f):
        rows.append(dict(volume=v, present=False)); continue
    m = np.load(f)
    x = np.load(f"{W}/patches/{v}.npy", mmap_mode="r")
    rows.append(dict(volume=v, present=True, host=str(m["host"]), src_img=str(m["src_img"]), src_mask=str(m["src_mask"]),
                     img_z=float(m["zooms"][2]), mask_z=float(m["mask_zooms"][2]), px=float(m["zooms"][0]),
                     img_ok=str(m["src_img"]).startswith(OK_IMG), mask_ok=str(m["src_mask"]).startswith(OK_MSK),
                     shape_ok=(x.shape == (128, 3, 64, 64) and x.dtype == np.uint8)))
L = pd.DataFrame(rows)
L.to_csv(C.ROOT + "/logs/lineage_rows.csv.gz", index=False)
P = L[L.present]
S = dict(n_cohort=len(co), n_present=int(L.present.sum()), missing=L.volume[~L.present].tolist(),
         img_z_all_5=bool((P.img_z.sub(5).abs() < 1e-3).all()), mask_z_all_5=bool((P.mask_z.sub(5).abs() < 1e-3).all()),
         img_path_ok=int(P.img_ok.sum()), mask_path_ok=int(P.mask_ok.sum()), shape_ok=int(P.shape_ok.sum()),
         by_host=P.host.value_counts().to_dict(), img_roots=P.src_img.str.rsplit("/", n=1).str[0].value_counts().to_dict(),
         mask_roots=P.src_mask.str.rsplit("/", n=1).str[0].value_counts().to_dict(),
         px_median=float(P.px.median()), px_range=[float(P.px.min()), float(P.px.max())])
json.dump(S, open(C.ROOT + "/logs/lineage_summary.json", "w"), indent=1)
print(json.dumps(S, indent=1))
