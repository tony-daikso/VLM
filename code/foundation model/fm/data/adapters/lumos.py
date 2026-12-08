"""LUMOS（腰椎骨質疏鬆篩檢：280 腰椎 CT DICOM + X 光 + DXA 臨床資料；CC BY-NC 4.0；region=spine）。

CT 以 lumos_ct_<i>_dcm.zip（001-070/071-140/141-210/211-280，每例一個資料夾 lumos_ct_XXX/）存放，
DICOM 副檔名為 .Dcm。img_path = 'zip://<zip>!lumos_ct_XXX/'，img_kind='dicom_dir'（需解壓整個資料夾；
位置間距可能不均勻（例 ct_250），不要只信 SliceThickness）。lumos_npy.zip 內另有已轉 npy（不使用）。
標籤：lumos_clinical_data.xlsx（DXA BMD/T-score、骨質疏鬆分級 0/1/2，人工/儀器；需 openpyxl 讀，adapter 不讀）。
切分：無官方切分 -> 以 patient 編號（ct 編號）雜湊 train 90/val 5/unassigned 5。
"""
from __future__ import annotations

import glob
import os
import re

from ._chest_common import TONY, cli, hash_split, label_source, make_record, zip_names

NAME = "lumos"
STATS: dict = {}

_DIR = re.compile(r"^(lumos_ct_(\d+))/")


def iter_records(root=None, limit=None):
    global STATS
    STATS = {"yielded": 0}
    if limit is not None and limit <= 0:
        return
    root = root or os.path.join(TONY, "public_ct", "LUMOS")
    d = os.path.join(root, "zenodo_18173664")
    zips = sorted(glob.glob(os.path.join(d, "lumos_ct_*_dcm.zip")))
    xlsx = os.path.join(d, "lumos_clinical_data.xlsx")
    n = 0
    for z in zips:
        dirs = {}
        for nm in zip_names(z):
            m = _DIR.match(nm)
            if m and nm.lower().endswith(".dcm"):
                dirs[m.group(1)] = dirs.get(m.group(1), 0) + 1
        for case in sorted(dirs):
            pid = case.split("_")[-1]
            ls = [label_source("lumos_clinical", "cls", "human", xlsx,
                               ["bmd", "bmc", "T-score", "Z-score", "osteoporosis_label(0/1/2)"],
                               "DXA measurements + osteoporosis grade; join by patient number " + pid)]
            yield make_record(NAME, case, f"zip://{z}!{case}/", "dicom_dir", "spine", hash_split(pid, case),
                              patient_id=pid, label_sources=ls, license_flags=["NC"],
                              notes=f"DICOM ({dirs[case]} files, .Dcm) inside zip; extract folder first; "
                                    "lumbar CT; slice spacing may be uneven; no official split -> hash split")
            n += 1
            STATS["yielded"] = n
            if limit is not None and n >= limit:
                return


if __name__ == "__main__":
    import sys
    cli(sys.modules[__name__])
