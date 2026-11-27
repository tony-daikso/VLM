#!/usr/bin/env python3
"""E_dethead 血統稽核：每個 crop 內記錄的來源影像／mask 路徑必須在純 5 mm 目錄（all5mm vol5[_redo|_rerun]、all5mm features/masks
或其 Spark 複本 E_dethead/work/masks5），且不含任何薄切禁用字串。輸出 tables/lineage_summary.csv、lineage_rows.csv.gz。"""
import os, sys, glob, re
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e_common import *  # noqa
install_guard()
crops = sys.argv[1]
OK_IMG = re.compile(r"/all5mm/vol5(_redo|_rerun)?/[^/]+\.(npz|nii\.gz)$")
OK_MSK = re.compile(r"(/all5mm/features/masks/|/septal_5mm/E_dethead/work/masks5/)[^/]+\.nii\.gz$")
rows = []
for f in sorted(glob.glob(crops + "/*.npz")):
    z = np.load(f)
    si, sm = str(z["src_img"]), str(z["src_mask"])
    bad = [b for b in FORBID if b in si or b in sm]
    rows.append({"volume": os.path.basename(f)[:-4], "src_img": si, "src_mask": sm, "img_ok": bool(OK_IMG.search(si)),
                 "mask_ok": bool(OK_MSK.search(sm)), "forbid_hit": ";".join(bad), "host": "Spark" if "daikso_spark" in si else "CT-rate",
                 "img_dir": si.split("/")[-2]})
R = pd.DataFrame(rows)
R.to_csv(E + "/tables/lineage_rows.csv.gz", index=False)
S = R.groupby(["host", "img_dir"]).agg(n=("volume", "size"), img_ok=("img_ok", "all"), mask_ok=("mask_ok", "all"),
                                       forbid_hits=("forbid_hit", lambda s: int((s != "").sum()))).reset_index()
S.to_csv(E + "/tables/lineage_summary.csv", index=False)
print(S.to_string()); print("ALL OK" if R.img_ok.all() and R.mask_ok.all() and (R.forbid_hit == "").all() else "LINEAGE PROBLEM")
