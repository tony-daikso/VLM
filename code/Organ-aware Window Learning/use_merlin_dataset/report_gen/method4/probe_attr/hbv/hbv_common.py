"""Shared definitions for the hepatobiliary / vascular / spleen / kidney attribute probe (probe_attr/hbv).

Labels = labels_disease14 (Qwen extraction of the REFERENCE reports, the same file and fields evaluate.py uses for the
21-attribute table): a case enters an attribute when the disease category is yes / probably_yes and the detail field
is stated (not "not_stated" / null). Test rows are skipped before json parsing (never read).
"""
import json
import os
from pathlib import Path

import numpy as np

BK = Path(os.environ.get("HBV_BK", "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL"))
M4 = BK / "report_gen/m4"
LABELS = BK / "data/labels_disease14_all.jsonl"
OUT = Path(os.environ.get("HBV_OUT", "/media/daikso/Tony/VLM/OWL/report_gen/m4/probe_attr/hbv"))
POS = {"yes", "probably_yes"}

# key: (disease, field, kind, classes / tolerance, zh name, unit set)
#   bin: classes[1] is the positive class; ord / multi: classes in order; num: tolerance
ATTRS = {
    "bdd_site": ("biliary_ductal_dilation", "site", "multi", ["intrahepatic", "extrahepatic", "both"], "膽管擴張部位", "hb"),
    "bdd_cbd": ("biliary_ductal_dilation", "cbd_mm", "num", 2.0, "總膽管徑（mm）", "hb"),
    "gs_calc": ("gallstones", "calcified", "bin", ["no", "yes"], "膽結石鈣化", "gb"),
    "st_grade": ("hepatic_steatosis", "grade", "ord", ["mild", "moderate", "severe"], "脂肪肝程度", "liver"),
    "ath_grade": ("atherosclerosis", "grade", "ord", ["mild", "moderate", "severe"], "動脈粥狀硬化程度", "vasc"),
    "ath_aoil": ("atherosclerosis", "aortoiliac", "bin", ["no", "yes"], "動脈粥狀硬化 主髂動脈", "vasc"),
    "aaa_diam": ("abdominal_aortic_aneurysm", "diameter_cm", "num", 0.3, "腹主動脈瘤直徑（cm）", "vasc"),
    "aaa_rep": ("abdominal_aortic_aneurysm", "repaired", "bin", ["no", "yes"], "腹主動脈瘤已修補", "vasc"),
    "spl_len": ("splenomegaly", "length_cm", "num", 1.0, "脾臟長度（cm）", "spleen"),
    "hy_grade": ("hydronephrosis", "grade", "bin2", ["mild", "moderate", "severe"], "腎水腫程度（輕 vs 中重）", "kidney"),
}
# token units per feature set (token_meta group, unit or "*"); kidney comes from improve/probe/kid.npy
UNITS = {
    "hb": [("organ3", "liver"), ("organ3", "gallbladder"), ("organ3", "pancreas"), ("ru_bile_duct", "*"),
           ("ru_gallstones", "*")],
    "gb": [("organ3", "gallbladder"), ("organ3", "liver"), ("ru_gallstones", "*")],
    "liver": [("organ3", "liver"), ("organ3", "spleen")],
    "vasc": [("organ3", "aorta"), ("ru_atherosclerosis", "*")],
    "spleen": [("organ3", "spleen")],
}
EXTRACT = [("organ3", "liver"), ("organ3", "gallbladder"), ("organ3", "pancreas"), ("organ3", "spleen"),
           ("organ3", "aorta"), ("ru_bile_duct", "*"), ("ru_gallstones", "*"), ("ru_atherosclerosis", "*")]


def read_labels(ids_wanted=None):
    """{case_id: (split, {disease: (category, detail)})} for train / val rows only."""
    out = {}
    with open(LABELS) as f:
        for line in f:
            if '"split": "test"' in line[:120]:
                continue                                  # test rows: skipped before parsing
            r = json.loads(line)
            if r.get("split") not in ("train", "val"):
                continue
            sid = str(r["study_id"])
            if ids_wanted is not None and sid not in ids_wanted:
                continue
            ans = r["answer"] if isinstance(r["answer"], dict) else json.loads(r["answer"])
            out[sid] = (r["split"], {d: (v["category"], v.get("detail", {})) for d, v in ans.items()})
    return out


def stated(v):
    if v is None or v == "not_stated":
        return False
    if isinstance(v, float) and np.isnan(v):
        return False
    return True


def attr_target(key, lab):
    """lab = {disease: (category, detail)} -> target value (class index / float) or None."""
    d, field, kind, arg, _, _ = ATTRS[key]
    cat, det = lab[d]
    if cat not in POS:
        return None
    v = det.get(field)
    if not stated(v):
        return None
    if kind == "num":
        try:
            return float(v)
        except (TypeError, ValueError):
            return None
    if kind == "bin2":
        return None if v not in arg else int(arg.index(v) >= 1)
    return arg.index(v) if v in arg else None
