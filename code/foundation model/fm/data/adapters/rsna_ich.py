"""RSNA-ICH 2019（頭部 CT，顱內出血；AWS Open Data，RSNA 研究協議，非商用、不得再散布）。

原始是單一 zip（~87.4 萬張單層 DICOM）。由 scripts/rsna_ich_convert.py 以 SeriesInstanceUID 重組為 3D NIfTI
（public_ct/RSNA-ICH/_series/series_nii/<series>.nii.gz，int16 HU，RAS），本 adapter 只列 status=ok 的 series。
region=head_neck；切分：以 patient（PatientID）雜湊 train 90／val 5／unassigned 5（stage_2_test 無公開標註，仍以雜湊切分，影像僅作 SSL）。
標註：stage_2_train.csv 為「每張切片」的出血標籤（human），series 級彙總需另算，這裡只指向 csv。
發佈版 DICOM 無 SliceThickness，層距由 ImagePositionPatient 推得。
"""
from __future__ import annotations

import os

from ._chest_common import TONY, cli, hash_split, label_source, make_record

NAME = "rsna_ich"
STATS: dict = {}


def iter_records(root=None, limit=None):
    global STATS
    STATS = {"yielded": 0, "status": "not_converted"}
    if limit is not None and limit <= 0:
        return
    base = os.path.join(root or os.path.join(TONY, "public_ct", "RSNA-ICH"), "_series")
    ip = os.path.join(base, "series_index.parquet")
    if not os.path.exists(ip):
        return
    import pandas as pd
    d = pd.read_parquet(ip)
    d = d[d.status.isin(["ok", "ok_trimmed"])].sort_values("series")
    STATS["status"] = "converted"
    csv = os.path.join(os.path.dirname(base), "rsna-ihd-dataset.zip")
    ls = [label_source("rsna_ich_slice_labels", "cls", "human", csv + "!rsna-intracranial-hemorrhage-detection/stage_2_train.csv",
                       ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"], "per-slice labels")]
    n = 0
    for r in d.itertuples():
        if not os.path.exists(r.nii):
            continue
        yield make_record(NAME, r.series, r.nii, "nifti", "head_neck", hash_split(str(r.patient), r.series), patient_id=str(r.patient),
                          label_sources=ls, license_flags=["NC", "non_commercial_research_only"],
                          notes="reassembled from single-slice DICOM by ImagePositionPatient; dz=%.2f mm" % r.dz)
        n += 1
        STATS["yielded"] = n
        if limit is not None and n >= limit:
            return


if __name__ == "__main__":
    import sys
    cli(sys.modules[__name__])
