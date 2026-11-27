#!/usr/bin/env python3
"""Shared helpers: Chinese finding names and the official CT-RATE labels joined onto text_id.

The official label csvs have one row per reconstruction (VolumeName) and 18 0/1 columns. text_id_map.csv
(from make_reports_json.py) links VolumeName -> text_id. One text can belong to several scans; if their official
labels differ for a finding, that finding is marked as a conflict for the text (value None).
"""
import csv

from run_disease18 import OFFICIAL

FINDINGS = list(OFFICIAL)

ZH = {
    "medical_material": "醫療植入物／材料",
    "arterial_wall_calcification": "動脈壁鈣化",
    "cardiomegaly": "心臟擴大",
    "pericardial_effusion": "心包膜積液",
    "coronary_artery_wall_calcification": "冠狀動脈壁鈣化",
    "hiatal_hernia": "食道裂孔疝氣",
    "lymphadenopathy": "淋巴結腫大",
    "emphysema": "肺氣腫",
    "atelectasis": "肺塌陷（肺不張）",
    "lung_nodule": "肺結節",
    "lung_opacity": "肺部陰影",
    "pulmonary_fibrotic_sequela": "肺纖維化後遺症",
    "pleural_effusion": "肋膜積液",
    "mosaic_attenuation_pattern": "馬賽克衰減型態",
    "peribronchial_thickening": "支氣管周圍增厚",
    "consolidation": "肺實質化",
    "bronchiectasis": "支氣管擴張",
    "interlobular_septal_thickening": "小葉間隔增厚",
}
assert list(ZH) == FINDINGS


def load_official(map_csv, label_csvs):
    """Returns {text_id: {finding: 0 / 1 / None}}; None = the scans sharing this text disagree, or no label row."""
    vol2tid = {}
    with open(map_csv, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            vol2tid[r["VolumeName"]] = r["text_id"]
    seen = {}  # text_id -> finding -> set of values
    for path in label_csvs:
        with open(path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                tid = vol2tid.get(r["VolumeName"].strip())
                if tid is None:
                    continue
                d = seen.setdefault(tid, {k: set() for k in FINDINGS})
                for k in FINDINGS:
                    d[k].add(int(float(r[OFFICIAL[k]])))
    return {tid: {k: (next(iter(v)) if len(v) == 1 else None) for k, v in d.items()} for tid, d in seen.items()}
