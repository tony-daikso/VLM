"""Seg-CQ500（頭部 CT，顱內出血分割；region=head_neck）。

Seg-CQ500.zip（含 __MACOSX 垃圾項，已略過）內 data/volumes/CQ500-CT-<i>/{CT.nii, brain.nii.gz, ICH_mask.nii.gz}，
共 102 例。img_path = 'zip://<zip>!Seg-CQ500/data/volumes/CQ500-CT-<i>/CT.nii'，img_kind='zip_nifti'
（需解壓後讀 header；z 軸依方向碼取 S/I，厚度 0.62-5.1 mm 不一）。
標註：ICH_mask（放射科醫師人工，human）、brain.nii.gz（U-Net 產生，pseudo）。
授權：Zenodo CC BY 4.0（標註）；原始 CQ500 影像為 qure.ai 條款（CC BY-NC-SA 4.0）-> 保守加 NC、SA。
切分：無官方切分 -> case_id 雜湊 train 90/val 5/unassigned 5。
"""
from __future__ import annotations

import os
import re

from ._chest_common import TONY, cli, hash_split, label_source, make_record, zip_names

NAME = "seg_cq500"
STATS: dict = {}

_CT = re.compile(r"^(Seg-CQ500/data/volumes/(CQ500-CT-\d+))/CT\.nii$")


def iter_records(root=None, limit=None):
    global STATS
    STATS = {"yielded": 0, "no_ich_mask": 0}
    if limit is not None and limit <= 0:
        return
    root = root or os.path.join(TONY, "public_ct", "Seg-CQ500")
    z = os.path.join(root, "zenodo_8063221", "Seg-CQ500.zip")
    if not os.path.exists(z):
        return
    names = zip_names(z)
    nset = set(names)
    n = 0
    for nm in sorted(names):
        m = _CT.match(nm)
        if not m:
            continue
        folder, case = m.group(1), m.group(2)
        ls = []
        if folder + "/ICH_mask.nii.gz" in nset:
            ls.append(label_source("cq500_ich_mask", "seg", "human", f"zip://{z}!{folder}/ICH_mask.nii.gz",
                                   ["intracranial_hemorrhage"], "labeled by radiologists; inside zip"))
        else:
            STATS["no_ich_mask"] += 1
        if folder + "/brain.nii.gz" in nset:
            ls.append(label_source("cq500_brain_mask", "seg", "pseudo", f"zip://{z}!{folder}/brain.nii.gz",
                                   ["brain"], "U-Net generated brain mask; inside zip"))
        yield make_record(NAME, case, f"zip://{z}!{nm}", "zip_nifti", "head_neck", hash_split(None, case),
                          patient_id=case, label_sources=ls, license_flags=["cc_by", "NC", "SA"],
                          notes="CT.nii inside zip (extract first); z axis by orientation codes, thickness "
                                "0.62-5.1 mm; CQ500 image terms (qure.ai) assumed NC-SA; hash split")
        n += 1
        STATS["yielded"] = n
        if limit is not None and n >= limit:
            return


if __name__ == "__main__":
    import sys
    cli(sys.modules[__name__])
