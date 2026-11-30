"""Real preprocess stage: uploaded NIfTI or DICOM -> out/ct.nii.gz + out/grid.json.

Convention identical to cases/*/ct.nii.gz (see cases/<id>/grid.json):
  nibabel resample_to_output to 3 mm isotropic, RAS-aligned affine (world coordinates preserved),
  linear interpolation, outside FOV = -1024, int16 HU clipped to [-1024, 3071].
DICOM: all series are grouped by SeriesInstanceUID; the axial abdominal series is chosen
(full z-coverage first, then portal-venous / contrast, then thinnest slices); the choice and all
candidates are recorded in ctx["dicom"] (-> job.json) for the UI.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .pipeline import StageError

VOX = 3.0
HU_MIN, HU_MAX = -1024, 3071


def preprocess(job_dir: Path, ctx: dict, voxel_mm: float = VOX) -> None:
    progress = ctx.get("_progress") or (lambda s: None)
    out = job_dir / "out"
    work = job_dir / "work"
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    kind = ctx.get("input_kind")
    if kind == "nifti":
        src = job_dir / ctx["input_path"]
        source_name = ctx.get("input_name") or src.name
    elif kind == "dicom":
        progress("掃描 DICOM 序列…")
        info = choose_dicom_series(job_dir / ctx["input_path"])
        ctx["dicom"] = info
        ch = info["chosen"]
        progress(f"選用序列：{ch['description'] or ch['series_uid'][-12:]}（{ch['n_slices']} 張，{ch['slice_thickness_mm']} mm）")
        src = work / "series.nii.gz"
        dicom_series_to_nifti(ch.pop("files"), src)
        source_name = f"DICOM series {ch['series_number']} {ch['description']}".strip()
        for k in ("patient_age", "patient_sex", "study_description", "manufacturer", "model"):
            if ch.get(k):
                ctx.setdefault("demographics", {})[k] = ch[k]
    else:
        raise StageError(f"不支援的輸入類型：{kind}")
    progress("重新取樣至 3 mm 網格…")
    grid = nifti_to_contract(src, out / "ct.nii.gz", voxel_mm)
    grid["source"] = source_name
    (out / "grid.json").write_text(json.dumps(grid, ensure_ascii=False, indent=1), encoding="utf-8")
    ctx["grid"] = {k: grid[k] for k in ("shape", "spacing_mm", "axcodes")}
    ctx["detail"] = f"{'×'.join(map(str, grid['shape']))} 體素，{voxel_mm:g} mm（原始 {'×'.join(f'{z:.2f}' for z in grid['source_grid']['zooms'])} mm）"


def nifti_to_contract(src: Path, dst: Path, voxel_mm: float = VOX) -> dict:
    import nibabel as nib
    from nibabel.processing import resample_to_output

    try:
        img = nib.load(str(src))
    except Exception as e:  # noqa: BLE001
        raise StageError("無法讀取 NIfTI 檔", str(e))
    if len(img.shape) == 4:
        if img.shape[3] != 1:
            raise StageError(f"NIfTI 為 4D（{img.shape}），只接受單一 3D 影像")
        img = img.slicer[..., 0]
    if len(img.shape) != 3 or min(img.shape) < 8:
        raise StageError(f"影像維度不正確：{img.shape}")
    src_grid = {"shape": [int(s) for s in img.shape], "zooms": [round(float(z), 4) for z in img.header.get_zooms()[:3]],
                "axcodes": "".join(nib.aff2axcodes(img.affine))}
    data = np.asarray(img.dataobj, dtype=np.float32)
    f32 = nib.Nifti1Image(data, img.affine)
    res = resample_to_output(f32, voxel_sizes=(voxel_mm,) * 3, order=1, mode="constant", cval=float(HU_MIN))
    arr = np.clip(np.rint(np.asarray(res.dataobj, dtype=np.float32)), HU_MIN, HU_MAX).astype(np.int16)
    ras = nib.Nifti1Image(arr, res.affine)
    ras.header.set_xyzt_units("mm")
    ras.set_qform(res.affine, code=1)
    ras.set_sform(res.affine, code=1)
    nib.save(ras, str(dst))
    return {
        "source_grid": src_grid,
        "shape": [int(s) for s in arr.shape],
        "affine": [[round(float(v), 5) for v in row] for row in res.affine],
        "axcodes": "".join(nib.aff2axcodes(res.affine)),
        "spacing_mm": [voxel_mm] * 3,
        "interp": "linear (nibabel resample_to_output, world-coordinate preserving)",
        "dtype": f"int16 HU, clipped [{HU_MIN},{HU_MAX}], outside FOV={HU_MIN}",
        "hu_min": int(arr.min()),
        "hu_max": int(arr.max()),
    }


# ---------------- DICOM ----------------
_BAD = re.compile(r"scout|topo|localizer|locator|surview|dose|report|screen ?save|mip|vr\b|3d", re.I)
_PV = re.compile(r"portal|venous|\bpv\b|\bven\b|70 ?s|門脈|靜脈", re.I)
_ART = re.compile(r"arter|\bart\b|動脈", re.I)
_CON = re.compile(r"c\+|contrast|\bw/\b|with|enhanc|post|顯影|增強", re.I)
_NON = re.compile(r"non[- ]?con|w/o|without|plain|\bnc\b|pre[- ]?con|未顯影|無顯影", re.I)
_ABD = re.compile(r"abd|pelv|liver|腹|骨盆|a/p|ap\b", re.I)
_OTHER = re.compile(r"head|brain|neck|lung|chest only|頭|頸", re.I)


def _f(v, d=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


def choose_dicom_series(root: Path) -> dict:
    import pydicom
    import SimpleITK as sitk

    if not root.exists():
        raise StageError("找不到 DICOM 輸入")
    dirs = sorted({p.parent for p in root.rglob("*") if p.is_file()})
    groups: dict[str, list[str]] = {}
    for d in dirs:
        try:
            uids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(d)) or []
        except Exception:  # noqa: BLE001
            uids = []
        for uid in uids:
            files = list(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(d), uid))
            groups.setdefault(uid, []).extend(files)
    if not groups:
        raise StageError("上傳的檔案中找不到 DICOM 影像序列")
    cands = []
    for uid, files in groups.items():
        files = sorted(set(files))
        try:
            ds = pydicom.dcmread(files[0], stop_before_pixels=True, force=True)
        except Exception:  # noqa: BLE001
            continue
        g = lambda k, d="": getattr(ds, k, d)  # noqa: E731
        desc = " ".join(str(x) for x in (g("SeriesDescription"), g("ProtocolName")) if x).strip()
        itype = "\\".join(str(x) for x in (g("ImageType", []) or []))
        iop = [_f(v) for v in (g("ImageOrientationPatient", []) or [])]
        axial = None
        if len(iop) == 6 and None not in iop:
            n = np.cross(iop[:3], iop[3:])
            axial = bool(abs(n[2]) > 0.9)
        # z extent from all headers (cheap: positions only)
        zs = []
        for fp in files:
            try:
                h = pydicom.dcmread(fp, stop_before_pixels=True, force=True, specific_tags=["ImagePositionPatient"])
                ipp = getattr(h, "ImagePositionPatient", None)
                if ipp is not None:
                    zs.append(float(ipp[2]))
            except Exception:  # noqa: BLE001
                pass
        zs = sorted(set(zs))
        extent = (zs[-1] - zs[0]) if len(zs) > 1 else 0.0
        step = float(np.median(np.diff(zs))) if len(zs) > 2 else None
        thick = _f(g("SliceThickness")) or step
        contrast = bool(str(g("ContrastBolusAgent") or "").strip()) or bool(_CON.search(desc))
        c = {
            "series_uid": str(uid), "series_number": str(g("SeriesNumber") or ""), "description": desc,
            "modality": str(g("Modality") or ""), "image_type": itype, "n_slices": len(files),
            "axial": axial, "slice_thickness_mm": round(thick, 3) if thick else None,
            "z_extent_mm": round(extent, 1), "contrast": contrast and not _NON.search(desc),
            "phase": "portal_venous" if _PV.search(desc) else "arterial" if _ART.search(desc) else
                     "non_contrast" if _NON.search(desc) else ("contrast" if contrast else "unknown"),
            "body_part": str(g("BodyPartExamined") or ""),
            "patient_age": str(g("PatientAge") or ""), "patient_sex": str(g("PatientSex") or ""),
            "study_description": str(g("StudyDescription") or ""),
            "manufacturer": str(g("Manufacturer") or ""), "model": str(g("ManufacturerModelName") or ""),
            "files": files,
        }
        reasons = []
        if c["modality"] and c["modality"] != "CT":
            reasons.append(f"modality {c['modality']}")
        if "LOCALIZER" in itype.upper() or _BAD.search(desc):
            reasons.append("scout/derived")
        if c["axial"] is False:
            reasons.append("non-axial")
        if c["n_slices"] < 20:
            reasons.append("too few slices")
        c["excluded"] = ", ".join(reasons)
        cands.append(c)
    ok = [c for c in cands if not c["excluded"]]
    if not ok:
        raise StageError("找不到可用的軸狀 CT 序列（只有 scout／非軸狀／張數過少的序列）",
                         "; ".join(f"{c['description']}: {c['excluded']}" for c in cands))
    max_ext = max(c["z_extent_mm"] for c in ok) or 1.0
    for c in ok:
        txt = f"{c['description']} {c['body_part']} {c['study_description']}"
        full = c["z_extent_mm"] >= 0.85 * max_ext
        phase = {"portal_venous": 3, "contrast": 2, "arterial": 1, "unknown": 0, "non_contrast": -1}[c["phase"]]
        region = (1 if _ABD.search(txt) else 0) - (2 if _OTHER.search(txt) else 0)
        thick = c["slice_thickness_mm"] or 99.0
        c["score"] = [int(full), phase + region, -round(thick, 2), c["n_slices"]]
    ok.sort(key=lambda c: c["score"], reverse=True)
    chosen = ok[0]
    summary = lambda c: {k: v for k, v in c.items() if k != "files"}  # noqa: E731
    return {
        "n_series": len(cands),
        "rule": "axial CT only; full z-coverage (>=85% of max) > portal-venous/contrast + abdominal > thinnest > most slices",
        "chosen": {**summary(chosen), "files": chosen["files"]},
        "candidates": [summary(chosen)] + [summary(c) for c in cands if c is not chosen],
    }


def dicom_series_to_nifti(files: list[str], dst: Path) -> None:
    import SimpleITK as sitk

    r = sitk.ImageSeriesReader()
    r.SetFileNames(files)
    try:
        img = r.Execute()
    except Exception as e:  # noqa: BLE001
        raise StageError("DICOM 序列讀取失敗", str(e))
    sitk.WriteImage(sitk.Cast(img, sitk.sitkFloat32), str(dst))
