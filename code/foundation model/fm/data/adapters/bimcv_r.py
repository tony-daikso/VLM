"""BIMCV-R（約 8k 胸部 CT + 機器翻譯報告；40 個 zip，影像在 zip 內）。

img_path 寫成 'zip://<zip 絕對路徑>!<zip 內路徑>'，img_kind='zip_nifti'：zip 內 .nii.gz 必須先解壓
才能讀 header（core 需自行處理 zip:// 前綴）。zip 內清單取自 BIMCV-R/_logs/zip_contents.tsv。
報告：meta_1.zip 解壓後的 _sample/meta/curated_ct_report_path_En.csv（8,069 筆；以 `path` 欄的檔名對應；
BIMCV-R.csv 只有 7,518 筆，不用）。patient_id = 'sub-S' 後的編號。
切分：官方無切分 -> 以 patient_id md5 雜湊 train 90% / val 5% / unassigned 5%。
已知問題（見 PLAN §3.3 #8）：約 19% affine 軸向置換、948 例 z zoom >20 mm、scl_inter 三種值需套用。
授權：僅限學術、需向作者申請核准（HF YAML 寫 MIT 但內文較嚴，以內文為準）。
"""
from __future__ import annotations

import csv
import os
import re

from ._chest_common import TONY, cli, hash_split, label_source, make_record, read_csv_rows

NAME = "bimcv_r"
STATS: dict = {}

_PID = re.compile(r"sub-S(\d+)")


def iter_records(root=None, limit=None):
    global STATS
    STATS = {"yielded": 0, "no_report": 0, "zip_missing": 0}
    if limit is not None and limit <= 0:
        return
    root = root or os.path.join(TONY, "BIMCV-R")
    zc = os.path.join(root, "_logs", "zip_contents.tsv")
    if not os.path.exists(zc):
        return
    rep_csv = os.path.join(root, "_sample", "meta", "curated_ct_report_path_En.csv")
    have_rep = set()
    if os.path.exists(rep_csv):
        for r in read_csv_rows(rep_csv):
            have_rep.add(os.path.basename(r.get("path", "")))
    zip_ok = {}
    n = 0
    with open(zc, encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) < 2 or not row[1].endswith(".nii.gz"):
                continue
            zname, inner = row[0], row[1]
            zpath = os.path.join(root, zname)
            if zname not in zip_ok:
                zip_ok[zname] = os.path.exists(zpath)
            if not zip_ok[zname]:
                STATS["zip_missing"] += 1
                continue
            base = os.path.basename(inner)
            case = base[: -len(".nii.gz")]
            m = _PID.search(base)
            pid = m.group(1) if m else None
            has = base in have_rep
            if not has:
                STATS["no_report"] += 1
            ls = []
            if has:
                ls.append(label_source("bimcv_labels", "cls", "pseudo", rep_csv,
                                       ["Labels", "Localizations", "labelCUIS"],
                                       "NLP-extracted labels/localizations from Spanish reports; join on `path` basename"))
            yield make_record(
                NAME, case, f"zip://{zpath}!{inner}", "zip_nifti", "chest",
                hash_split(pid, case), patient_id=pid, label_sources=ls,
                report_ref=(rep_csv + "#" + base) if has else None,
                license_flags=["academic_only", "non_commercial_research_only"],
                notes=("image inside zip: extract before reading header (img_path = zip://<zip>!<inner>); "
                       "report = machine-translated EN (Report_en); affine/z-spacing often unreliable "
                       "(see PLAN 3.3 #8); apply scl_inter; split by patient hash (no official split)"
                       + ("" if has else "; NO report row for this image")))
            n += 1
            STATS["yielded"] = n
            if limit is not None and n >= limit:
                return


if __name__ == "__main__":
    import sys
    cli(sys.modules[__name__])
