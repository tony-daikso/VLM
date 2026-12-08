"""RadGenome-ChestCT（CT-RATE 病例上的 197 區域 SAT 偽標註 mask + 定位報告 + VQA）。

影像取自 CT-RATE vol5_5mm（train+dev）；官方 valid 病例（valid_*）的 CT 不在 taipei1，跳過並計數
（STATS['valid_no_ct']）。mask 全為 tar.gz 且尚未解壓：train_region_mask.tar.gz、
train_anatomy_mask_a{a..e}（分卷未串接）；header 是占位值（1x1x1、單位矩陣，格點為原始薄切格點，
與 ReXGroundingCT 同樣需依 FOV 比例縮放、不翻轉不轉置；2026-12-07 對齊檢查 Dice 0.966-0.972）。
切分沿用 ctrate 的 train/dev->train/val；ReXGroundingCT 隱藏 test 病例與其同 patient -> test_locked。
"""
from __future__ import annotations

import os

from ._chest_common import (TONY, cli, ctrate_split_map, label_source, make_record, read_csv_rows,
                            rexg_hidden_patients, scan_names)

NAME = "radgenome"
STATS: dict = {}


def iter_records(root=None, limit=None):
    global STATS
    STATS = {"yielded": 0, "valid_no_ct": 0, "train_no_ct": 0, "test_locked_by_rexg": 0}
    if limit is not None and limit <= 0:
        return
    root = root or os.path.join(TONY, "RadGenome")
    ds = os.path.join(root, "dataset")
    rf = os.path.join(ds, "radgenome_files")
    cases_csv = os.path.join(rf, "train_case_disorders.csv")
    if not os.path.exists(cases_csv):
        return
    tony = os.path.dirname(root.rstrip("/"))
    ct_root = os.path.join(tony, "CT-RATE")
    vol_dir = os.path.join(ct_root, "vol5_5mm")
    on_disk = scan_names(vol_dir, ".npz")
    smap = ctrate_split_map(ct_root)
    hidden_cases, hidden_pats = rexg_hidden_patients(os.path.join(tony, "ReXGroundingCT"))

    masks = [p for p in ("train_region_mask.tar.gz", "train_anatomy_mask_aa", "train_anatomy_mask_ab",
                         "train_anatomy_mask_ac", "train_anatomy_mask_ad", "train_anatomy_mask_ae")
             if os.path.exists(os.path.join(ds, p))]
    mask_note = ("SAT pseudo-label, 197 regions; archives NOT extracted (tar.gz / split volumes: "
                 + ",".join(masks) + "); member name <volume>/... ; header placeholder (1x1x1, identity), "
                 "grid = original thin-slice CT-RATE grid -> scale by FOV ratio, no flip/transpose")
    mask_paths = [os.path.join(ds, p) for p in masks]
    vqa = [label_source("radgenome_vqa_" + k, "vqa", "pseudo", os.path.join(rf, f"train_vqa_{k}.csv"), [],
                        "GPT-generated QA per anatomy region")
           for k in ("presence", "abnormality", "location", "size")]
    n = 0
    for r in read_csv_rows(cases_csv):
        vol = r["Volumename"].replace(".nii.gz", "")
        if vol not in on_disk:
            STATS["train_no_ct"] += 1
            continue
        pid, _tid, split = smap.get(vol, (None, None, "unassigned"))
        notes = "region-level masks/report on CT-RATE case; Disorders=" + (r.get("Disorders") or "")[:200]
        if vol in hidden_cases or pid in hidden_pats:
            split = "test_locked"
            STATS["test_locked_by_rexg"] += 1
        ls = [label_source("radgenome_region_masks", "seg", "pseudo", p, [], mask_note) for p in mask_paths]
        ls.append(label_source("radgenome_region_report", "report", "pseudo",
                               os.path.join(rf, "train_region_report.csv"), [],
                               "per-region localized report sentences (columns Volumename, Anatomy, Sentence)"))
        ls += vqa
        yield make_record(NAME, vol, os.path.join(vol_dir, vol + ".npz"), "npz", "chest", split,
                          patient_id=pid, label_sources=ls,
                          report_ref=os.path.join(rf, "train_region_report.csv") + "#" + vol,
                          license_flags=["cc_by", "academic_only"], notes=notes)
        n += 1
        STATS["yielded"] = n
        if limit is not None and n >= limit:
            return
    # valid 病例只計數（CT 不在 taipei1）
    if limit is None:
        vc = os.path.join(rf, "validation_case_disorders.csv")
        if os.path.exists(vc):
            STATS["valid_no_ct"] = sum(1 for _ in read_csv_rows(vc))


if __name__ == "__main__":
    import sys
    cli(sys.modules[__name__])
