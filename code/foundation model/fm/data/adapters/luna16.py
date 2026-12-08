"""LUNA16（888 CT，CC BY 4.0；LIDC-IDRI 衍生）。

只收大小與 zenodo_meta 一致（下載完成）的 zip；subset7-9 於 2026-12-08 仍在下載，故暫不收。
影像是 MHD/RAW，仍壓在 subset0-9.zip（zenodo_3723295 的 subset0-6、zenodo_4121926 的 subset7-9）：
img_path = 'zip://<zip>!subsetN/<seriesuid>.mhd'，img_kind='other'（mhd 與同名 .raw 需一起解壓；
z 間距看 ElementSpacing / TransformMatrix，官網稱排除 >2.5 mm、論文稱 3 mm）。
標註：annotations.csv（結節世界座標 mm + 直徑，det_box，人工）、candidates*.csv（候選，含負例）、
seg-lungs-LUNA16.zip（肺 mask，mhd + zraw；演算法產生 -> pseudo）。
切分：官方只有 10-fold（subset0-9），沒有 train/val/test -> 以 case_id 雜湊 train 90/val 5/unassigned 5。
patient_id：資料沒有提供（seriesuid 為每掃描 ID）-> None。
"""
from __future__ import annotations

import glob
import os

from ._chest_common import (TONY, cli, hash_split, label_source, make_record, zenodo_complete, zip_names)

NAME = "luna16"
STATS: dict = {}


def iter_records(root=None, limit=None):
    global STATS
    STATS = {"yielded": 0, "mhd_without_raw": 0, "zip_incomplete_skipped": 0}
    if limit is not None and limit <= 0:
        return
    root = root or os.path.join(TONY, "public_ct", "LUNA16")
    d1 = os.path.join(root, "zenodo_3723295")
    d2 = os.path.join(root, "zenodo_4121926")
    zips = sorted(glob.glob(os.path.join(d1, "subset*.zip")) + glob.glob(os.path.join(d2, "subset*.zip")))
    if not zips:
        return
    ann = os.path.join(d1, "annotations.csv")
    cand = os.path.join(d1, "candidates_V2.zip")
    lung = os.path.join(d1, "seg-lungs-LUNA16.zip")
    n = 0
    for z in zips:
        if not zenodo_complete(z):  # subset7-9 仍在下載中（大小與 zenodo_meta 不符）
            STATS["zip_incomplete_skipped"] += 1
            continue
        names = zip_names(z)
        raws = {x[:-4] for x in names if x.endswith(".raw")}
        for nm in sorted(x for x in names if x.endswith(".mhd")):
            if nm[:-4] not in raws:
                STATS["mhd_without_raw"] += 1
                continue
            uid = os.path.basename(nm)[:-4]
            sub = os.path.basename(z)[:-4]
            ls = [label_source("luna16_nodules", "det_box", "human", ann, ["nodule"],
                               "annotations.csv rows with seriesuid=" + uid + "; world coords mm (x,y,z) + diameter_mm; "
                               "consensus of >=3 of 4 radiologists"),
                  label_source("luna16_candidates", "det_box", "mixed", cand, ["candidate"],
                               "candidates_V2.zip (class 0/1 candidates; algorithm-generated)"),
                  label_source("luna16_lung_seg", "seg", "pseudo", lung, ["lung"],
                               "seg-lungs-LUNA16.zip: <uid>.mhd + .zraw (algorithm-generated lung mask)")]
            yield make_record(NAME, uid, f"zip://{z}!{nm}", "other", "chest", hash_split(None, uid),
                              patient_id=None, label_sources=ls, report_ref=None, license_flags=["cc_by"],
                              notes=f"{sub}; MHD+RAW inside zip (extract both); official 10-fold only -> hash split; "
                                    "z spacing from ElementSpacing/TransformMatrix")
            n += 1
            STATS["yielded"] = n
            if limit is not None and n >= limit:
                return


if __name__ == "__main__":
    import sys
    cli(sys.modules[__name__])
