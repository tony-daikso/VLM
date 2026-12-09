"""INSPECT 分類任務表：manifest + labels + 快取存在性 + 排除規則。只回 train／val（test 永遠不回傳）。

排除：orient_flag != ok（含 8 筆 z_invalid）、快取檔不存在、z 軸切片數 < min_z（定位片／極薄體積）、
      重複 image_id（同一 case 只留一筆）。labels 缺失的 12 筆已在 adapter 排除；此處再檢查 label 非 0/1 者丟棄。
同一 impression 對應多張影像時各保留（同 patient 同切分，沒有洩漏）。
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from fm.data.cache import cache_path

INSPECT_LABELS = "/mnt/shared/p01/Tony/INSPECT/full/labels_20250611.tsv"
ALLOWED_SPLITS = ("train", "val")


def build_inspect_table(index_path: str, cache_root: str, label: str = "pe_positive", labels_path: str = INSPECT_LABELS,
                        min_z: int = 64, check_cache: bool = True) -> tuple[pd.DataFrame, dict]:
    df = pd.read_parquet(index_path)
    d = df[df.dataset == "inspect"].copy()
    st = {"manifest_inspect": int(len(d))}
    d = d[d.split.isin(ALLOWED_SPLITS)]
    st["train_val_rows"] = int(len(d))
    d["impression_id"] = d.notes.str.extract(r"impression_id=(\d+)")[0]
    lab = pd.read_csv(labels_path, sep="\t", dtype=str)[["impression_id", label]]
    lab = lab.drop_duplicates("impression_id")
    d = d.merge(lab, on="impression_id", how="left")
    ok = d[label].isin(["0", "1"])
    st["bad_label"] = int((~ok).sum())
    d = d[ok]
    st["orient_not_ok"] = int((d.orient_flag != "ok").sum())
    d = d[d.orient_flag == "ok"]
    d["z"] = d["shape"].apply(lambda s: int(json.loads(s)[2]) if isinstance(s, str) else int(s[2]))
    st["z_too_small"] = int((d.z < min_z).sum())
    d = d[d.z >= min_z]
    d["path"] = [cache_path(cache_root, "inspect", c) for c in d.case_id]
    if check_cache:
        ex = np.array([os.path.exists(p) for p in d.path])
        st["cache_missing"] = int((~ex).sum())
        d = d[ex]
    d = d.drop_duplicates("case_id")
    d["y"] = d[label].astype(int)
    d = d[["uid", "case_id", "patient_id", "split", "path", "y", "z"]].reset_index(drop=True)
    for sp in ALLOWED_SPLITS:
        s = d[d.split == sp]
        st[sp] = {"n": int(len(s)), "pos": int(s.y.sum()), "patients": int(s.patient_id.nunique())}
    assert not (set(d[d.split == "train"].patient_id) & set(d[d.split == "val"].patient_id)), "patient leak"
    assert set(d.split) <= set(ALLOWED_SPLITS)
    return d, st
