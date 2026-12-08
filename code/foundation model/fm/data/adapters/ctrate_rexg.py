"""ReXGroundingCT（人工 finding mask，影像為 CT-RATE 病例）。

每個病例一個多標籤堆疊 mask（segmentations/<case>.nii.gz，shape (F,H,W,D)，uint8；channel f 對應 JSON
findings[str(f)] 的文字；同一 channel 內每個唯一像素值 = 一個 instance）。
mask header 是占位值（單位矩陣、1 mm）；格點是原始薄切 CT-RATE 格點。對 taipei1 的 5 mm npz 需：
翻 X、Y，面內縮放（2x2 binning 或依 FOV 比例縮放），Z 向合併（any 或平均，不可 nearest）。

影像取自 CT-RATE vol5_5mm（只有 train+dev）；不在 vol5_5mm 的病例無影像，跳過並計數（STATS['no_ct_5mm']）。
切分：dataset.json 的 train->train、val->val；dataset_v2.json 的 train（新增 1,134）->train；
MICCAI_challenge_dataset.json val 內 additional_miccai2026_val（新增 150）->val。
隱藏 test（dataset.json test 100 + MICCAI test 300）沒有 mask，不產生記錄（STATS['hidden_test_skipped']）。
dataset_v1_corrected 的 114 個校正 mask 以 segmentations_v1_corrected/ 為準（label_sources path 指向校正版）。
"""
from __future__ import annotations

import json
import os

from ._chest_common import TONY, cli, label_source, make_record, scan_names

NAME = "ctrate_rexg"
STATS: dict = {}

MASK_NOTES = ("(F,H,W,D) uint8 multi-label stack; F = #findings (channel f <-> findings[str(f)]); "
              "header placeholder (identity affine, 1 mm); grid = original thin-slice CT-RATE grid; "
              "to align with 5mm npz: flip X,Y, in-plane downscale, merge Z by any/mean (not nearest)")


def _load(root, fn):
    p = os.path.join(root, fn)
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f)


def iter_records(root=None, limit=None):
    global STATS
    STATS = {"yielded": 0, "no_ct_5mm": 0, "hidden_test_skipped": 0, "mask_missing": 0}
    if limit is not None and limit <= 0:
        return
    root = root or os.path.join(TONY, "ReXGroundingCT")
    ct_vol = os.path.join(os.path.dirname(root.rstrip("/")), "CT-RATE", "vol5_5mm")
    if not os.path.isdir(os.path.join(root, "segmentations")):
        return
    on_disk = scan_names(ct_vol, ".npz")
    masks = scan_names(os.path.join(root, "segmentations"), ".nii.gz")
    corrected = scan_names(os.path.join(root, "segmentations_v1_corrected"), ".nii.gz")

    ds = _load(root, "dataset.json")
    v2 = _load(root, "dataset_v2.json")
    mi = _load(root, "MICCAI_challenge_dataset.json")
    STATS["hidden_test_skipped"] = len({x["name"] for x in ds.get("test", [])} |
                                       {x["name"] for x in mi.get("test", [])})

    # (entry, split, json 檔, 分組標記) ，先出現者優先
    plan = []
    plan += [(x, "train", "dataset.json", "protocol_v0") for x in ds.get("train", [])]
    plan += [(x, "val", "dataset.json", "public_val") for x in ds.get("val", [])]
    plan += [(x, "train", "dataset_v2.json", "v2") for x in v2.get("train", [])]
    plan += [(x, "val", "MICCAI_challenge_dataset.json", "miccai_additional_val")
             for x in mi.get("val", []) if x.get("protocol") == "additional_miccai2026_val"]
    seen = set()
    n = 0
    for x, split, jf, grp in plan:
        case = x["name"].replace(".nii.gz", "")
        if case in seen:
            continue
        seen.add(case)
        if case not in masks:
            STATS["mask_missing"] += 1
            continue
        if case not in on_disk:
            STATS["no_ct_5mm"] += 1
            continue
        mpath = os.path.join(root, "segmentations_v1_corrected" if case in corrected else "segmentations",
                             case + ".nii.gz")
        findings = x.get("findings", {})
        notes = f"group={grp}; F={len(findings)}; protocol={x.get('protocol')}; json_shape={x.get('shape')}"
        if case in corrected:
            notes += "; mask from segmentations_v1_corrected"
        ls = [label_source("rexg_masks", "seg", "human", mpath,
                           [findings[k] for k in sorted(findings, key=int)],
                           MASK_NOTES + "; classes = finding texts in channel order"),
              label_source("rexg_findings", "report", "human", os.path.join(root, jf),
                           [], "findings text per channel, categories code, entity_counts")]
        pid = "_".join(case.split("_")[:2]) if case.startswith("train_") else None
        yield make_record(NAME, case, os.path.join(ct_vol, case + ".npz"), "npz", "chest", split,
                          patient_id=pid, label_sources=ls, report_ref=None,
                          license_flags=["NC", "SA", "academic_only"], notes=notes)
        n += 1
        STATS["yielded"] = n
        if limit is not None and n >= limit:
            return


if __name__ == "__main__":
    import sys
    cli(sys.modules[__name__])
