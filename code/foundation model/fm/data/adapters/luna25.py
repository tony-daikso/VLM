"""LUNA25（Public Training and Development set，Zenodo 14223624，CC BY 4.0）。

README_download.md 記錄約 221 GB 多分卷壓縮檔，但 2026-12-08 檢查時資料夾內只有 README（尚無任何資料檔）。
adapter 只處理「已存在」的 .mha 檔或 .zip 內 .mha；沒有就不產生記錄（STATS['status']='not_downloaded'）。
分卷壓縮檔需先合併解壓；解壓後若出現 .mha，本 adapter 會收 *.mha（img_kind='other'）。
標註（結節 CSV）格式待資料到手後確認，label_sources 先只指向找到的 csv。
"""
from __future__ import annotations

import glob
import os

from ._chest_common import TONY, cli, hash_split, label_source, make_record

NAME = "luna25"
STATS: dict = {}


def iter_records(root=None, limit=None):
    global STATS
    STATS = {"yielded": 0, "status": "not_downloaded"}
    if limit is not None and limit <= 0:
        return
    root = root or os.path.join(TONY, "public_ct", "LUNA25")
    if not os.path.isdir(root):
        return
    mhas = sorted(glob.glob(os.path.join(root, "**", "*.mha"), recursive=True))
    csvs = sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True))
    if not mhas:
        return
    STATS["status"] = "extracted_mha_found"
    ls = [label_source("luna25_csv", "det_box", "human", c, ["nodule"], "format to be verified") for c in csvs]
    n = 0
    for m in mhas:
        case = os.path.basename(m)[:-4]
        yield make_record(NAME, case, m, "other", "chest", hash_split(None, case), patient_id=None,
                          label_sources=ls, license_flags=["cc_by"],
                          notes="MHA; z spacing from ElementSpacing; no official split known -> hash split")
        n += 1
        STATS["yielded"] = n
        if limit is not None and n >= limit:
            return


if __name__ == "__main__":
    import sys
    cli(sys.modules[__name__])
