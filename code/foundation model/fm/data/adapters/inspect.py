"""INSPECT（Stanford AIMI，23,248 CTPA + impression + 標籤；DUA）。

只收「已完成改名、且大小與 INSPECT/manifest.tsv 一致」的 full/CTPA/PE*.nii.gz；
.part、.gstmp、大小不符或不在 manifest 者不收（STATS['incomplete_or_foreign']）。
標籤：labels_20250611.tsv（pe_positive 等，NLP 自報告衍生 -> provenance pseudo）；
impressions_20250611.tsv；splits_20250611.tsv（官方 train/valid/test，test 標 'test'，valid -> 'val'）；
study_mapping_20250611.tsv（image_id PE... -> impression_id、person_id）。
排除 12 張缺標籤影像（labels 以相鄰 id 整列重複代替；STATS['excluded_no_label']）。
注意：厚度請以 NIfTI affine 為準；部分檔以 -3024/-2048 填充；int16 檔有極端值需 clip。
"""
from __future__ import annotations

import os
import re

from ._chest_common import TONY, cli, label_source, make_record, read_csv_rows

NAME = "inspect"
STATS: dict = {}

_NAME = re.compile(r"^(PE[0-9a-f]+)\.nii\.gz$")
_SPLIT = {"train": "train", "valid": "val", "test": "test"}


def iter_records(root=None, limit=None):
    global STATS
    STATS = {"yielded": 0, "incomplete_or_foreign": 0, "excluded_no_label": 0, "not_in_mapping": 0,
             "manifest_missing_on_disk": 0}
    if limit is not None and limit <= 0:
        return
    root = root or os.path.join(TONY, "INSPECT")
    full = os.path.join(root, "full")
    ctpa = os.path.join(full, "CTPA")
    man = os.path.join(root, "manifest.tsv")
    if not (os.path.isdir(ctpa) and os.path.exists(man)):
        return
    sizes = {}
    with open(man, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1].isdigit():
                sizes[parts[0]] = int(parts[1])
    lab_p = os.path.join(full, "labels_20250611.tsv")
    imp_p = os.path.join(full, "impressions_20250611.tsv")
    label_ids = {r["impression_id"] for r in read_csv_rows(lab_p, "\t")}
    split_of, person_of = {}, {}
    for r in read_csv_rows(os.path.join(full, "splits_20250611.tsv"), "\t"):
        split_of[r["impression_id"]] = r["split"]
        person_of[r["impression_id"]] = r["person_id"]
    img2imp = {r["image_id"]: r["impression_id"]
               for r in read_csv_rows(os.path.join(full, "study_mapping_20250611.tsv"), "\t")}
    n = 0
    seen = set()
    with os.scandir(ctpa) as it:
        for e in it:
            m = _NAME.match(e.name)
            if not m:
                STATS["incomplete_or_foreign"] += 1
                continue
            rel = f"full/CTPA/{e.name}"
            try:
                sz = e.stat().st_size
            except OSError:
                STATS["incomplete_or_foreign"] += 1
                continue
            if sizes.get(rel) != sz:
                STATS["incomplete_or_foreign"] += 1
                continue
            img = m.group(1)
            imp = img2imp.get(img)
            if imp is None:
                STATS["not_in_mapping"] += 1
                continue
            if imp not in label_ids:
                STATS["excluded_no_label"] += 1
                continue
            seen.add(img)
            ls = [label_source("inspect_labels", "cls", "pseudo", lab_p,
                               ["pe_positive", "pe_acute", "pe_subsegmentalonly", "pe_positive_nlp",
                                "1/6/12_month_mortality", "1/6/12_month_readmission", "12_month_PH",
                                "tte_*"],
                               "NLP-derived from reports + EHR outcomes; join on impression_id=" + imp),
                  label_source("inspect_impression", "report", "human", imp_p, [],
                               "radiologist impression; join on impression_id=" + imp)]
            yield make_record(NAME, img, os.path.join(ctpa, e.name), "nifti", "chest",
                              _SPLIT.get(split_of.get(imp, ""), "unassigned"),
                              patient_id=person_of.get(imp), label_sources=ls,
                              report_ref=imp_p + "#impression_id=" + imp,
                              license_flags=["DUA", "ND", "NC", "non_commercial_research_only"],
                              notes=f"impression_id={imp}; CTPA; thickness from affine not DICOM tag; "
                                    "clip extreme HU; padding -3024/-2048; INSPECT DUA: no redistribution")
            n += 1
            STATS["yielded"] = n
            if limit is not None and n >= limit:
                return


if __name__ == "__main__":
    import sys
    cli(sys.modules[__name__])
