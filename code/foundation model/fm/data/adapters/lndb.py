"""LNDb（294 CT，平面 0.6-0.8 mm、厚度 293 例 1.0 mm / 1 例 2.0 mm；Zenodo 8348419；CC BY-NC-ND 4.0）。

影像 MHD 壓在 RAR4（data0-5.rar = 訓練 CT；testdata0/1.rar = 官方 test CT）。taipei1 沒有 unrar/7z，
adapter 直接走訪 RAR4 檔頭取檔名（不解壓）。img_path = 'rar://<rar>!LNDb-XXXX.mhd'，img_kind='other'。
標註：allNods.csv / trainNodules*.csv / chars_trainNodules.csv（結節座標 mm，det_box，人工）、masks.rar（結節 mask）、
trainFleischner.csv 等。切分：官方 train / test（testCTs.csv，標 'test'，標註在 testNodules.csv）；
官方 train 內無 val，以 case_id 雜湊 train 90 / val 5 / unassigned 5。
"""
from __future__ import annotations

import os
import re

from ._chest_common import TONY, cli, hash_split, label_source, make_record, rar4_names, read_csv_rows

NAME = "lndb"
STATS: dict = {}

_ID = re.compile(r"LNDb-(\d+)\.mhd$")


def iter_records(root=None, limit=None):
    global STATS
    STATS = {"yielded": 0, "rar_unreadable": 0}
    if limit is not None and limit <= 0:
        return
    root = root or os.path.join(TONY, "public_ct", "LNDb")
    d = os.path.join(root, "zenodo_8348419")
    if not os.path.isdir(d):
        return
    test_ids = set()
    p = os.path.join(d, "testCTs.csv")
    if os.path.exists(p):
        test_ids = {int(r["LNDbID"]) for r in read_csv_rows(p)}
    rars = [f"data{i}.rar" for i in range(6)] + ["testdata0.rar", "testdata1.rar"]
    found = {}
    for rn in rars:
        rp = os.path.join(d, rn)
        if not os.path.exists(rp):
            continue
        names = rar4_names(rp)
        if not names:
            STATS["rar_unreadable"] += 1
        for nm in names:
            m = _ID.search(nm)
            if m:
                found[int(m.group(1))] = (rp, nm)
    n = 0
    for i in sorted(found):
        rp, nm = found[i]
        case = f"LNDb-{i:04d}"
        is_test = i in test_ids or os.path.basename(rp).startswith("testdata")
        if is_test:
            ls = [label_source("lndb_test_nodules", "det_box", "human", os.path.join(d, "testNodules.csv"),
                               ["nodule"], "official test annotations; filter LNDbID=%d" % i)]
            split = "test"
        else:
            ls = [label_source("lndb_nodules", "det_box", "human", os.path.join(d, "allNods.csv"),
                               ["nodule"], "world coords mm; up to 3 radiologists (RadID); filter LNDbID=%d" % i),
                  label_source("lndb_nodule_masks", "seg", "human", os.path.join(d, "masks.rar"), ["nodule"],
                               "masks.rar (RAR4, not extracted): LNDb-XXXX_radN.mhd"),
                  label_source("lndb_nodule_chars", "cls", "human", os.path.join(d, "chars_trainNodules.csv"),
                               ["Texture", "Calcification", "Malignancy", "Spiculation", "Subtlety"],
                               "nodule characteristics"),
                  label_source("lndb_fleischner", "cls", "human", os.path.join(d, "trainset_csv.zip"), [],
                               "trainFleischner.csv inside trainset_csv.zip")]
            split = hash_split(None, case)
        yield make_record(NAME, case, f"rar://{rp}!{nm}", "other", "chest", split, patient_id=None,
                          label_sources=ls, report_ref=os.path.join(d, "report.csv"),
                          license_flags=["NC", "ND"],
                          notes="MHD inside RAR4 (no unrar on taipei1; extract elsewhere); thickness per "
                                "LNDbAcqParams.csv (1.0 mm, one 2.0 mm); report.csv = text report attributes; "
                                + ("official test set" if is_test else "official train -> hash split"))
        n += 1
        STATS["yielded"] = n
        if limit is not None and n >= limit:
            return


if __name__ == "__main__":
    import sys
    cli(sys.modules[__name__])
