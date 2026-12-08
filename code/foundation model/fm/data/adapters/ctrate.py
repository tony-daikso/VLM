"""CT-RATE 5 mm 版（模擬 5 mm，vol5_5mm/*.npz；23,868 筆，皆來自官方 CT-RATE train）。

切分：split_traindev_full.csv 的 train->train、dev->val。dev 是專案內自官方 train 切出的 2,384 筆
（官方 valid 與 test 不在 vol5_5mm）。ReXGroundingCT 隱藏 test 病例（及同 patient 的其他掃描）
若出現在此資料集，一律標 test_locked。
報告文字不在 taipei1 的 CT-RATE 資料夾（只有 CT-RATE_extra/vqa），report_ref = None，text_id 放 notes。
"""
from __future__ import annotations

import os

from ._chest_common import (cli, ctrate_dir, ctrate_split_map, label_source, make_record,
                            rexg_hidden_patients, scan_names)

NAME = "ctrate"
STATS: dict = {}

DISEASES = ["medical_material", "arterial_wall_calcification", "cardiomegaly", "pericardial_effusion",
            "coronary_artery_wall_calcification", "hiatal_hernia", "lymphadenopathy", "emphysema",
            "atelectasis", "lung_nodule", "lung_opacity", "pulmonary_fibrotic_sequela",
            "pleural_effusion", "mosaic_attenuation_pattern", "peribronchial_thickening",
            "consolidation", "bronchiectasis", "interlobular_septal_thickening"]


def iter_records(root=None, limit=None):
    global STATS
    STATS = {"yielded": 0, "no_split_row": 0, "test_locked_by_rexg": 0}
    if limit is not None and limit <= 0:
        return
    ct = ctrate_dir(root)
    vol_dir = os.path.join(ct, "vol5_5mm")
    if not os.path.isdir(vol_dir):
        return
    on_disk = scan_names(vol_dir, ".npz")
    smap = ctrate_split_map(ct)
    rexg_root = os.path.join(os.path.dirname(ct.rstrip("/")), "ReXGroundingCT")
    hidden_cases, hidden_pats = rexg_hidden_patients(rexg_root)
    lab = os.path.join(ct, "labels", "labels_disease18_v6_traindev.csv")
    stat = os.path.join(ct, "labels", "labels_disease18_status_v6_traindev.csv")
    n = 0
    for vol in sorted(on_disk):
        if vol not in smap:
            STATS["no_split_row"] += 1
            continue
        pid, text_id, split = smap[vol]
        notes = f"text_id={text_id}; 5mm simulated (boxcar-averaged Z; affine Z=5.0); report text not on taipei1 (see CT-RATE_extra/vqa)"
        if vol in hidden_cases or (pid in hidden_pats):
            split = "test_locked"
            STATS["test_locked_by_rexg"] += 1
            notes += "; ReXGroundingCT hidden-test case or same patient -> test_locked"
        ls = [label_source("disease18_v6", "cls", "pseudo", lab, DISEASES,
                           "18 diseases 0/1 derived from reports (LLM/rule), not official CSV; see status csv"),
              label_source("disease18_status_v6", "cls", "pseudo", stat, DISEASES,
                           "present/probable/absent/unmentioned status text")]
        yield make_record(NAME, vol, os.path.join(vol_dir, vol + ".npz"), "npz", "chest", split,
                          patient_id=pid, label_sources=ls, report_ref=None,
                          license_flags=["NC", "SA", "academic_only"], notes=notes)
        n += 1
        STATS["yielded"] = n
        if limit is not None and n >= limit:
            return


if __name__ == "__main__":
    import sys
    cli(sys.modules[__name__])
