"""Stage 1 (CPU): uploaded DICOM folder / zip / NIfTI -> JOB/work/raw.nii.gz + JOB/work/meta.json.

DICOM: series selection, phase and QC flags = CG10k select_convert.py (vendor/select_convert.py, unchanged functions
       series_summary / classify / pick / load_volume / resample / save_nifti): portal z>=300 mm > unlabeled C+ >
       portal/C+ 200-300 mm > non-contrast; delay / arterial / scout / lung / MPR never chosen. Output 1.5x1.5x3 mm
       int16 HU RAS (the Merlin/CG preprocessing grid). Extra header fields of the chosen series (manufacturer,
       model, institution, station, age, sex, study description) are recorded for the A+ prompt + source detection.
NIfTI: used as given (3D; 4D with one volume is squeezed); phase/scanner/age/sex = unknown unless passed as options.
Zip  : extracted into JOB/work/dicom_unzip (path-traversal safe), then treated as a DICOM folder.

meta.json: cid, job_id, dataset tag (backend: 'cases' = Merlin, 'cases_cg' = CG; or merlin/cg/external), input_kind,
           source file/series, phase, manufacturer, model, institution, age, sex, flags (QC), series list, seconds.
usage: python ingest.py JOB_DIR [--input PATH] [--dataset cases|cases_cg|merlin|cg|external] [--cid ID]
                        [--age 65] [--sex M] [--phase portal]
       default input = the single entry of JOB_DIR/in/ (NIfTI file, .zip or DICOM folder)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
from common_live import Job, safe_id  # noqa: E402

EXTRA_TAGS = ["Manufacturer", "ManufacturerModelName", "InstitutionName", "StationName", "PatientAge", "PatientSex",
              "StudyDescription", "BodyPartExamined", "StudyDate"]


def find_input(job: Job) -> Path:
    items = [p for p in job.inp.iterdir() if not p.name.startswith(".")] if job.inp.exists() else []
    if len(items) == 1:
        return items[0]
    if any(p.suffix == ".dcm" for p in items) or len(items) > 1:
        return job.inp
    raise SystemExit(f"no input in {job.inp}")


def safe_unzip(zp: Path, dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    root = dst.resolve()
    with zipfile.ZipFile(zp) as z:
        for m in z.infolist():
            t = (dst / m.filename).resolve()
            if not str(t).startswith(str(root)) or m.is_dir():
                continue
            t.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as s, open(t, "wb") as d:
                shutil.copyfileobj(s, d)
    return dst


def read_dicom_tree(root: Path):
    """= select_convert.read_headers over every file below root (recursive), plus EXTRA_TAGS."""
    import io
    import pydicom
    import select_convert as sc
    groups = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.startswith("."):
                continue
            p = os.path.join(dp, f)
            try:
                raw = open(p, "rb").read()
                d = pydicom.dcmread(io.BytesIO(raw), stop_before_pixels=True, specific_tags=sc.TAGS + EXTRA_TAGS, force=True)
            except Exception:  # noqa: BLE001
                continue
            if "SeriesInstanceUID" not in d:
                continue
            d.raw_ = raw
            groups.setdefault(str(d.get("SeriesInstanceUID")), []).append(d)
    return groups


def ingest_dicom(job: Job, src: Path, meta: dict):
    import numpy as np
    import select_convert as sc
    groups = read_dicom_tree(src)
    if not groups:
        raise SystemExit("ERROR: 上傳的檔案中找不到 DICOM 影像")
    series = [sc.series_summary(v) for v in groups.values()]
    s, flags = sc.pick(series)
    meta["series"] = [{k: x.get(k) for k in ("num", "desc", "itype", "n", "zext", "thick", "kernel", "phase", "excl")}
                      for x in sorted(series, key=lambda x: sc.fnum(x["num"], 0))]
    meta["flags"] = flags
    if s is None:
        meta["flags"].append("no_eligible_series")
        job.save_meta(meta)
        raise SystemExit("ERROR: 找不到合格的腹部軸狀 CT 序列（delay/arterial/scout/lung 不選）")
    sel = groups[s["uid"]]
    d0 = sel[0]
    g = lambda k: str(d0.get(k) or "").strip()  # noqa: E731
    vol, poss, ipps, r, c, n, ps = sc.load_volume(sel)
    tilt = np.linalg.norm(np.cross(ipps[-1] - ipps[0], n)) if len(ipps) > 1 else 0
    if tilt > 2.0:
        meta["flags"].append("gantry_tilt_or_shift")
    v, t, ps_new = sc.resample(vol, poss, ps)
    shape = sc.save_nifti(v, t, ipps[0], r, c, n, ps_new, job.raw)
    meta.update(source=f"DICOM series {s['num']} {s['desc']}".strip(), series_uid=s["uid"], series_number=s["num"],
                series_description=s["desc"], phase=s["phase"], tier=s["tier"], n_slices=s["n_unique"],
                z_extent_mm=s["zext"], slice_thickness=s["thick"], kernel=s["kernel"],
                src_spacing=f"{ps[0]:.4f}x{ps[1]:.4f}x{np.median(np.diff(poss)):.3f}",
                raw_shape=list(shape), raw_spacing=[ps_new[1], ps_new[0], sc.ZS],
                manufacturer=g("Manufacturer"), model=g("ManufacturerModelName"), institution=g("InstitutionName"),
                station=g("StationName"), age=g("PatientAge"), sex=g("PatientSex"),
                study_description=g("StudyDescription"), body_part=g("BodyPartExamined"))


def ingest_nifti(job: Job, src: Path, meta: dict):
    import nibabel as nib
    import numpy as np
    img = nib.load(str(src))
    orig3d = img.ndim == 3
    if img.ndim == 4:
        if img.shape[3] != 1:
            raise SystemExit(f"ERROR: NIfTI 為 4D（{img.shape}），只接受單一 3D 影像")
        img = img.slicer[..., 0]
    if img.ndim != 3 or min(img.shape) < 8:
        raise SystemExit(f"ERROR: 影像維度不正確：{img.shape}")
    if src.name.endswith(".nii.gz") and orig3d:
        if job.raw.exists() or job.raw.is_symlink():
            job.raw.unlink()
        try:                                          # byte-identical to the upload (Merlin/CG NIfTI = training input)
            os.link(src.resolve(), job.raw)           # same disk: hard link, no 100 MB copy
        except OSError:
            shutil.copyfile(src, job.raw)
    else:
        nib.save(nib.Nifti1Image(np.asanyarray(img.dataobj), img.affine, img.header), str(job.raw))
    meta.update(source=src.name, raw_shape=list(img.shape), raw_spacing=[round(float(z), 4) for z in img.header.get_zooms()[:3]],
                axcodes="".join(nib.aff2axcodes(img.affine)), phase=meta.get("phase") or "unknown",
                manufacturer="", model="", institution="")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_dir")
    ap.add_argument("--input", default=None)
    ap.add_argument("--dataset", default="")
    ap.add_argument("--cid", default=None)
    ap.add_argument("--age", default="")
    ap.add_argument("--sex", default="")
    ap.add_argument("--phase", default="")
    a = ap.parse_args()
    t0 = time.time()
    job = Job(a.job_dir)
    src = Path(a.input) if a.input else find_input(job)
    meta = dict(job_id=job.dir.name, dataset=a.dataset, input=str(src), flags=[])
    if src.is_file() and src.suffix == ".zip":
        src = safe_unzip(src, job.work / "dicom_unzip")
        meta["input_unzipped"] = str(src)
    if src.is_dir():
        meta["input_kind"] = "dicom"
        ingest_dicom(job, src, meta)
    elif src.name.endswith((".nii.gz", ".nii")):
        meta["input_kind"] = "nifti"
        meta["phase"] = a.phase
        ingest_nifti(job, src, meta)
    else:
        raise SystemExit(f"ERROR: 不支援的輸入：{src.name}")
    if a.age:
        meta["age"] = a.age
    if a.sex:
        meta["sex"] = a.sex
    stem = src.name[:-7] if src.name.endswith(".nii.gz") else src.stem
    meta["cid"] = safe_id(a.cid or (stem if meta["input_kind"] == "nifti" else job.dir.name))
    from source_calib import detect_source
    meta["source_detect"] = detect_source(meta)
    meta["seconds"] = round(time.time() - t0, 2)
    job.save_meta(meta)
    job.timing("ingest", time.time() - t0, kind=meta["input_kind"])
    print(f"ingest {meta['cid']} {meta['input_kind']} {meta.get('raw_shape')} source={meta['source_detect']['source']} "
          f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
