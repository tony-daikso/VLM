"""QC 規則：header／npz → manifest 核心欄位 + qc_notes；跨記錄洩漏檢查。"""
from __future__ import annotations

import math
from typing import Any

from . import archive_io as aio
from . import nifti_utils as nu
from .schema import CORE_FIELDS


def affine_fingerprint(aff) -> str:
    """affine 四捨五入到 0.01 後的 md5 前 16 碼（去重指紋用）。"""
    import hashlib
    import numpy as np
    a = np.round(np.asarray(aff, dtype=float)[:3, :], 2) + 0.0  # +0.0 消除 -0.0
    return hashlib.md5(",".join(f"{x:.2f}" for x in a.ravel()).encode()).hexdigest()[:16]


def _apply_hdr(out: dict, hdr: dict, notes: list) -> None:
    res = nu.analyze_orientation(hdr if hdr.get("affine") is not None else None)
    out.update(shape=hdr["shape"], spacing=hdr["zooms"], axcodes=hdr["axcodes"], dtype=hdr["dtype"],
               scl_slope=hdr["scl_slope"], scl_inter=hdr["scl_inter"], hdr_ok=True)
    if hdr.get("affine") is not None:
        out["affine_fp"] = affine_fingerprint(hdr["affine"])
    else:  # 例如 NRRD 無 space directions：有 shape／spacing 但無方向資訊
        res = {"orient_flag": "affine_suspect", "z_axis": -1, "z_spacing": float("nan"),
               "plane_spacing": None, "notes": ["no_orientation"]}
    if hdr["ndim"] != 3:
        notes.append(f"ndim={hdr['ndim']}")
    if any(s <= 0 or not math.isfinite(s) for s in hdr["zooms"]):
        notes.append("bad_zooms")
    if hdr["scl_inter"] not in (0.0,) or hdr["scl_slope"] != 1.0:
        notes.append(f"scl(slope={hdr['scl_slope']:g},inter={hdr['scl_inter']:g})")
    out.update(orient_flag=res["orient_flag"], z_axis=res["z_axis"], z_spacing=res["z_spacing"],
               plane_spacing=res["plane_spacing"])
    notes += hdr.get("extra_notes", [])
    notes += res["notes"]


def annotate_record(rec: dict[str, Any], head: bytes | None = None, member: tuple | None = None) -> dict[str, Any]:
    """讀 header（或 npz meta），回傳補上 core 欄位的新 dict。永不丟例外。
    head／member：tar.gz 分組串流時，由 worker 先取得的成員前段位元組與 (offset, size)。"""
    out = dict(rec)
    for k, v in CORE_FIELDS.items():
        out.setdefault(k, v)
    notes: list[str] = []
    kind = rec.get("img_kind")
    path = rec.get("img_path")
    try:
        if kind == "npz":
            m = nu.read_npz_meta(path)
            if m is None:
                out["orient_flag"] = "unreadable"
                notes.append("npz_unreadable")
            else:
                out.update(shape=m["shape"][:3] if len(m["shape"]) >= 3 else m["shape"],
                           dtype=m["dtype"], hdr_ok=True)
                if m["affine"] is not None:
                    h = {"shape": m["shape"][:3], "affine": m["affine"],
                         "axcodes": "".join(__import__("nibabel").aff2axcodes(m["affine"]))}
                    res = nu.analyze_orientation(h)
                    out.update(axcodes=h["axcodes"], orient_flag=res["orient_flag"],
                               z_axis=res["z_axis"], z_spacing=res["z_spacing"],
                               plane_spacing=res["plane_spacing"], affine_fp=affine_fingerprint(m["affine"]))
                    notes += res["notes"]
                else:
                    out["orient_flag"] = "ok"
                    notes.append("npz_no_affine")
                if m["spacing"] is not None:
                    out["spacing"] = m["spacing"]
                    if out["z_axis"] == -1 and len(m["spacing"]) == 3:
                        out["z_spacing"] = m["spacing"][2]
                elif m["affine"] is not None:
                    out["spacing"] = nu.axis_spacings(m["affine"])
                    notes.append("npz_spacing_from_affine")
                else:
                    notes.append("npz_no_spacing")
                if "flat_shape" in m:
                    notes.append("npz_flat_uint8_shape_from_key")
                notes.append("npz_keys=" + ",".join(m["keys"][:6]))
        elif kind in ("nifti", "tar_nifti", "zip_nifti", "rar_other", "dicom_dir", "other"):
            scheme = aio.split_uri(path)[0]
            hdr = None
            if scheme is None and kind == "nifti":
                hdr = nu.read_header(path)  # 直接檔案：沿用 nibabel（第一版行為）
                if hdr is None:
                    out["orient_flag"] = "unreadable"
                    notes.append("unreadable")
                else:
                    hdr["fmt"] = "nifti"
            else:
                try:
                    hdr, info = aio.read_any(path, kind, head=head)
                    if member is not None:
                        info = {"member_offset": member[0], "member_size": member[1]}
                    for k in ("member_offset", "member_size"):
                        if k in info:
                            out[k] = int(info[k])
                except aio.ArchiveError as e:
                    out["orient_flag"] = "unreadable"
                    notes.append(e.note)
                    hdr = None
            if hdr is not None:
                _apply_hdr(out, hdr, notes)
            if scheme is not None or kind in ("dicom_dir", "other"):
                notes.append("hu_not_sampled")
        else:
            out["orient_flag"] = "unreadable"
            notes.append(f"kind_{kind}_not_read")
    except Exception as e:  # noqa: BLE001
        out["orient_flag"] = "unreadable"
        notes.append(f"error:{type(e).__name__}")
    out["qc_notes"] = ";".join(n for n in notes if n)
    return out


def hu_note(stats: dict) -> str:
    if not stats.get("ok"):
        return stats.get("reasons", "hu_error")
    return stats.get("reasons", "")


def check_leakage(df, max_detail: int = 50) -> dict[str, Any]:
    """跨記錄一致性檢查。回傳 dict，ok=True 代表無衝突。
    - patient_split_conflicts：同一 (dataset, patient_id) 出現在多個非 unassigned 的 split
      （跨資料集的同 patient_id 不視為同一人）
    - cross_dataset_patient_overlap：僅供參考，不影響 ok（無法確認為同一人）
    - license_split_conflicts：test_locked/test 被標成可訓練（若有 trainable 欄）、
      no_val_for_train 旗標卻 split=train、ND/DUA 無關不檢
    - duplicate_uid：uid（或 dataset/case_id）重複
    """
    import pandas as pd
    res: dict[str, Any] = {}
    d = df
    pat = d[d["patient_id"].notna()]
    pat = pat[pat["split"] != "unassigned"]
    g = pat.groupby(["dataset", "patient_id"])["split"].nunique()
    bad = g[g > 1]
    res["patient_split_conflicts"] = [
        {"dataset": a, "patient_id": b, "splits": sorted(pat[(pat.dataset == a) & (pat.patient_id == b)]["split"].unique())}
        for a, b in list(bad.index)[:max_detail]]
    res["n_patient_split_conflicts"] = int(len(bad))

    lic = []
    flags = d["license_flags"].map(lambda v: list(v) if v is not None and not isinstance(v, float) else [])
    for i, (idx, row) in enumerate(d.iterrows()):
        f = flags.loc[idx]
        sp = row["split"]
        why = []
        if sp in ("test_locked", "test") and "trainable" in d.columns and bool(row.get("trainable")):
            why.append("locked_split_marked_trainable")
        if "no_val_for_train" in f and sp == "train":
            why.append("no_val_for_train_flag_but_split=train")
        if why:
            lic.append({"uid": row.get("uid") or f"{row['dataset']}/{row['case_id']}", "split": sp, "why": why})
    res["license_split_conflicts"] = lic[:max_detail]
    res["n_license_split_conflicts"] = len(lic)

    uid = d["uid"] if "uid" in d.columns and d["uid"].notna().all() else d["dataset"] + "/" + d["case_id"].astype(str)
    dup = uid[uid.duplicated(keep=False)]
    res["duplicate_uid"] = sorted(dup.unique())[:max_detail]
    res["n_duplicate_uid"] = int(dup.nunique())

    pp = d[d["patient_id"].notna()].groupby("patient_id")["dataset"].nunique()
    res["cross_dataset_patient_overlap"] = {"n": int((pp > 1).sum()), "examples": list(pp[pp > 1].index[:10])}

    res["ok"] = (res["n_patient_split_conflicts"] == 0 and res["n_license_split_conflicts"] == 0
                 and res["n_duplicate_uid"] == 0)
    return res
