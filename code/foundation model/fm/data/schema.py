"""Manifest 欄位契約與驗證。adapter 產生「記錄」(dict)，core 讀 header 後補欄位。"""
from __future__ import annotations

import json
import os
import re
from typing import Any

IMG_KINDS = ("nifti", "npz", "tar_nifti", "zip_nifti", "rar_other", "dicom_dir", "other")
# img_path 合法形式：絕對路徑，或 zip:// tar:// rar:// + <絕對路徑> + ! + <內部路徑>
URI_SCHEMES = ("zip", "tar", "rar")
_URI_RE = re.compile(r"^(zip|tar|rar)://(/[^!]+)!(.+)$")
# img_kind 與 img_path 形式的對應（nifti/npz 必為一般路徑；*_nifti/rar_other 必為對應 scheme；other/dicom_dir 皆可）
KIND_SCHEME = {"tar_nifti": "tar", "zip_nifti": "zip", "rar_other": "rar"}
REGIONS = ("chest", "abdomen", "whole_body", "head_neck", "spine", "other")
SPLITS = ("train", "val", "test", "test_locked", "unassigned")
LABEL_KINDS = ("seg", "det_box", "cls", "report", "vqa")
PROVENANCE = ("human", "pseudo", "mixed", "unknown")
LICENSE_FLAGS = (
    "NC", "ND", "SA", "DUA", "no_public_annotation", "no_val_for_train",
    "non_commercial_research_only", "academic_only", "cc_by",
)
ORIENT_FLAGS = ("ok", "affine_suspect", "z_invalid", "unreadable")

# adapter 必填欄位
ADAPTER_FIELDS = (
    "dataset", "case_id", "patient_id", "img_path", "img_kind", "label_sources",
    "report_ref", "region", "split", "license_flags", "notes",
)
# core 讀 header 後增加欄位 (名稱 -> 缺值預設)
CORE_FIELDS = {
    "shape": None, "spacing": None, "axcodes": "", "z_axis": -1,
    "z_spacing": float("nan"), "plane_spacing": None, "hdr_ok": False,
    "orient_flag": "unreadable", "dtype": "", "scl_slope": float("nan"),
    "scl_inter": float("nan"), "qc_notes": "",
    # tar 成員在（解壓後）tar 串流內的資料 offset／大小；非 tar 為 -1。tar.gz 的 offset 無法隨機存取，僅供記錄
    "member_offset": -1, "member_size": -1,
    # affine 四捨五入（0.01）後的 md5 前 16 碼，供去重指紋用；讀不到 affine 為 ""
    "affine_fp": "",
}
LABEL_SOURCE_FIELDS = ("name", "kind", "provenance", "path", "classes", "notes")
ALL_FIELDS = ("uid",) + ADAPTER_FIELDS + tuple(CORE_FIELDS)


def make_uid(dataset: str, case_id: str) -> str:
    return f"{dataset}/{case_id}"


def validate_record(rec: dict[str, Any]) -> list[str]:
    """回傳錯誤字串清單；空清單代表合格。只檢查 adapter 欄位契約。"""
    errs: list[str] = []
    for k in ADAPTER_FIELDS:
        if k not in rec:
            errs.append(f"missing:{k}")
    if errs:
        return errs
    for k in ("dataset", "case_id", "img_path", "notes"):
        if not isinstance(rec[k], str):
            errs.append(f"type:{k}")
    if not rec["dataset"] or not rec["case_id"]:
        errs.append("empty_id")
    if rec["patient_id"] is not None and not isinstance(rec["patient_id"], str):
        errs.append("type:patient_id")
    if rec["report_ref"] is not None and not isinstance(rec["report_ref"], str):
        errs.append("type:report_ref")
    ip = rec["img_path"]
    scheme = None
    if isinstance(ip, str):
        m = _URI_RE.match(ip)
        if m:
            scheme = m.group(1)
        elif "://" in ip.split("/", 1)[0] or ip.startswith(tuple(s + "://" for s in URI_SCHEMES)):
            errs.append("img_path_bad_uri")  # 例如 zip://相對路徑 或缺少 !<inner>
        elif not os.path.isabs(ip):
            errs.append("img_path_not_absolute")
    if rec["img_kind"] not in IMG_KINDS:
        errs.append(f"bad_img_kind:{rec['img_kind']}")
    elif isinstance(ip, str) and "img_path_bad_uri" not in errs and "img_path_not_absolute" not in errs:
        want = KIND_SCHEME.get(rec["img_kind"])
        if want is not None and scheme != want:
            errs.append(f"kind_path_mismatch:{rec['img_kind']}")
        if rec["img_kind"] in ("nifti", "npz") and scheme is not None:
            errs.append(f"kind_path_mismatch:{rec['img_kind']}")
    if rec["region"] not in REGIONS:
        errs.append(f"bad_region:{rec['region']}")
    if rec["split"] not in SPLITS:
        errs.append(f"bad_split:{rec['split']}")
    lf = rec["license_flags"]
    if not isinstance(lf, (list, tuple)):
        errs.append("type:license_flags")
    else:
        for f in lf:
            if f not in LICENSE_FLAGS:
                errs.append(f"bad_license_flag:{f}")
    ls = rec["label_sources"]
    if not isinstance(ls, (list, tuple)):
        errs.append("type:label_sources")
    else:
        for i, d in enumerate(ls):
            if not isinstance(d, dict):
                errs.append(f"label_sources[{i}]:not_dict")
                continue
            for k in ("name", "kind", "provenance", "path"):
                if k not in d:
                    errs.append(f"label_sources[{i}]:missing:{k}")
            if d.get("kind") not in LABEL_KINDS:
                errs.append(f"label_sources[{i}]:bad_kind:{d.get('kind')}")
            if d.get("provenance") not in PROVENANCE:
                errs.append(f"label_sources[{i}]:bad_provenance:{d.get('provenance')}")
    return errs


def normalize_record(rec: dict[str, Any]) -> dict[str, Any]:
    """補 uid 與 core 欄位預設值（不改動 adapter 給的值）。"""
    out = dict(rec)
    out["uid"] = make_uid(out["dataset"], out["case_id"])
    for k, v in CORE_FIELDS.items():
        out.setdefault(k, v)
    return out


# ---- 表格讀寫 -------------------------------------------------------------
_JSON_COLS = ("label_sources", "license_flags", "shape", "spacing", "plane_spacing")


def _have_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except Exception:
        return False


def records_to_df(records):
    import pandas as pd
    df = pd.DataFrame(records)
    for c in ALL_FIELDS:
        if c not in df.columns:
            df[c] = None
    return df[list(ALL_FIELDS) + [c for c in df.columns if c not in ALL_FIELDS]]


def write_table(df, base: str) -> str:
    """寫 <base>.parquet（有 pyarrow）或 <base>.jsonl.gz。
    巢狀欄位 (label_sources, license_flags, shape, spacing, plane_spacing) 以 JSON 字串存放，
    以 read_table 還原。回傳實際路徑。"""
    d = df.copy()
    for c in _JSON_COLS:
        if c in d.columns:
            d[c] = d[c].map(lambda v: json.dumps(_tolist(v), ensure_ascii=False))
    if _have_pyarrow():
        path = base + ".parquet"
        d.to_parquet(path, index=False)
    else:
        path = base + ".jsonl.gz"
        d.to_json(path, orient="records", lines=True, compression="gzip", force_ascii=False)
    return path


def read_table(path: str):
    import pandas as pd
    if path.endswith(".parquet"):
        d = pd.read_parquet(path)
    else:
        d = pd.read_json(path, orient="records", lines=True, compression="gzip")
    for c in _JSON_COLS:
        if c in d.columns:
            d[c] = d[c].map(lambda v: json.loads(v) if isinstance(v, str) else v)
    return d


def find_table(base: str):
    for ext in (".parquet", ".jsonl.gz"):
        if os.path.exists(base + ext):
            return base + ext
    return None


def _tolist(v):
    if v is None:
        return None
    if hasattr(v, "tolist"):
        return v.tolist()
    return v
