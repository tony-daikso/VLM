"""HaN-Seg（頭頸 OAR 分割，公開 42 例 CT + T1 MR，CC BY-NC-ND 4.0；region=head_neck）。

HaN-Seg.zip 內 HaN-Seg/set_1/case_XX/case_XX_IMG_CT.nrrd（另有 IMG_MR_T1 與約 30 個 OAR 的 *.seg.nrrd）。
NRRD 不是 NIfTI：img_kind='other'，img_path = 'zip://<zip>!<內部路徑>'（需解壓後以 SimpleITK/nrrd 讀；
z 軸須依方向碼（space directions）取 S/I，不可假設第三軸）。
OAR mask 為人工標註（human），每個 OAR 一個 .seg.nrrd，名稱列在 classes。
切分：無官方切分 -> case_id 雜湊 train 90/val 5/unassigned 5。
"""
from __future__ import annotations

import os
import re

from ._chest_common import TONY, cli, hash_split, label_source, make_record, zip_names

NAME = "han_seg"
STATS: dict = {}

_CT = re.compile(r"^(HaN-Seg/set_\d+/(case_\d+))/case_\d+_IMG_CT\.nrrd$")


def iter_records(root=None, limit=None):
    global STATS
    STATS = {"yielded": 0}
    if limit is not None and limit <= 0:
        return
    root = root or os.path.join(TONY, "public_ct", "HaN-Seg")
    z = os.path.join(root, "zenodo_7442914", "HaN-Seg.zip")
    if not os.path.exists(z):
        return
    names = zip_names(z)
    oars = {}
    for nm in names:
        m = re.match(r"^(HaN-Seg/set_\d+/case_\d+)/case_\d+_OAR_(.+)\.seg\.nrrd$", nm)
        if m:
            oars.setdefault(m.group(1), []).append(m.group(2))
    n = 0
    for nm in sorted(names):
        m = _CT.match(nm)
        if not m:
            continue
        folder, case = m.group(1), m.group(2)
        cls = sorted(oars.get(folder, []))
        ls = []
        if cls:
            ls.append(label_source("hanseg_oar", "seg", "human", f"zip://{z}!{folder}/",
                                   cls, "one binary .seg.nrrd per OAR (case_XX_OAR_<name>.seg.nrrd); inside zip"))
        yield make_record(NAME, case, f"zip://{z}!{nm}", "other", "head_neck", hash_split(None, case),
                          patient_id=case, label_sources=ls, license_flags=["NC", "ND"],
                          notes="NRRD inside zip (extract first); T1 MR in same folder is NOT used; z axis by "
                                "orientation, not axis 3; no official split -> hash split")
        n += 1
        STATS["yielded"] = n
        if limit is not None and n >= limit:
            return


if __name__ == "__main__":
    import sys
    cli(sys.modules[__name__])
