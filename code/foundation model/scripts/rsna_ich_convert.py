#!/usr/bin/env python
"""RSNA-ICH：單一 zip 內 ~87.4 萬張單層 DICOM -> 依 SeriesInstanceUID 重組成 3D NIfTI（int16 HU）。

  python scripts/rsna_ich_convert.py --zip ZIP --out DIR [--workers 16] [--limit-series N]
階段 1（header 索引，--resume 則沿用 DIR/slice_index.parquet）：每張只讀 header（stop_before_pixels）。
階段 2（每 series 一個工作）：以 ImagePositionPatient·法向量排序；層數 >=24、層距變異 <=10%、同 shape／pixel spacing 才轉；
  每層個別套用 RescaleSlope／Intercept；寫 DIR/series_nii/<series>.nii.gz（LPS->RAS affine）；已存在則略過（可續跑）。
結果表 DIR/series_index.parquet（status ok／跳過原因、nii 路徑、spacing、shape、patient、study、來自 stage_2_train/test）。
發佈版 DICOM 無 SliceThickness，層距由位置差得到。授權：RSNA 研究協議，非商用，不得再散布（衍生檔只留在 taipei1 內部）。
"""
import argparse, io, os, sys, time, zipfile, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import pydicom, nibabel as nib

ZIP = None


def hdr(names):
    global ZIP
    if ZIP is None or ZIP[0] != os.getpid():
        ZIP = (os.getpid(), zipfile.ZipFile(A.zip))
    z = ZIP[1]
    out = []
    for n in names:
        try:
            ds = pydicom.dcmread(z.open(n), stop_before_pixels=True, force=True)
            ipp = [float(x) for x in ds.ImagePositionPatient]; iop = [float(x) for x in ds.ImageOrientationPatient]
            ps = [float(x) for x in ds.PixelSpacing]
            out.append((n, str(ds.SeriesInstanceUID), str(ds.StudyInstanceUID), str(ds.PatientID), *ipp, *iop, *ps,
                        int(ds.Rows), int(ds.Columns), float(ds.get("RescaleSlope", 1)), float(ds.get("RescaleIntercept", 0)),
                        int(ds.get("PixelRepresentation", 0)), int(ds.get("BitsStored", 16)), str(ds.file_meta.TransferSyntaxUID)))
        except Exception as e:  # noqa
            out.append((n, "ERR:" + type(e).__name__) + (None,) * 20)
    return out

COLS = ["name", "series", "study", "patient", "ix", "iy", "iz", "o0", "o1", "o2", "o3", "o4", "o5", "px", "py",
        "rows", "cols", "slope", "icpt", "pixrep", "bits", "ts"]


def convert(item):
    sid, g = item
    outp = os.path.join(A.out, "series_nii", sid + ".nii.gz")
    r = {"series": sid, "study": g.study.iloc[0], "patient": g.patient.iloc[0], "n": len(g), "nii": "", "status": ""}
    try:
        if len(g) < 24: r["status"] = "too_few_slices"; return r
        if g[["rows", "cols", "px", "py"]].drop_duplicates().shape[0] > 1 or g[["o0", "o1", "o2", "o3", "o4", "o5"]].round(3).drop_duplicates().shape[0] > 1:
            r["status"] = "inhomogeneous"; return r
        row = g[["o0", "o1", "o2"]].iloc[0].values.astype(float); col = g[["o3", "o4", "o5"]].iloc[0].values.astype(float)
        nrm = np.cross(row, col); nrm /= np.linalg.norm(nrm)
        pos = g[["ix", "iy", "iz"]].values.astype(float)
        zz = pos @ nrm
        o = np.argsort(zz); g = g.iloc[o]; zz = zz[o]; pos = pos[o]
        d = np.diff(zz)
        if (d <= 1e-3).any(): r["status"] = "duplicate_z"; return r
        med = float(np.median(d))
        trimmed = False
        if np.abs(d - med).max() > 0.1 * med + 0.05:
            # 以層距跳躍切段，取最長且層距一致的連續段（多段取層數最多者）
            br = np.where(np.abs(d - med) > 0.1 * med + 0.05)[0] + 1
            segs = np.split(np.arange(len(zz)), br)
            seg = max(segs, key=len)
            if len(seg) < 24: r["status"] = "z_irregular"; return r
            g = g.iloc[seg]; zz = zz[seg]; pos = pos[seg]; d = np.diff(zz); med = float(np.median(d)); trimmed = True
            if np.abs(d - med).max() > 0.1 * med + 0.05: r["status"] = "z_irregular"; return r
            r["n_trimmed"] = len(seg)
        if os.path.exists(outp) and os.path.getsize(outp) > 0 and not A.rewrite:
            pass
        else:
            global ZIP
            if ZIP is None or ZIP[0] != os.getpid():
                ZIP = (os.getpid(), zipfile.ZipFile(A.zip))
            z = ZIP[1]
            sl = []
            for n, s, b in zip(g.name, g.slope, g.icpt):
                ds = pydicom.dcmread(io.BytesIO(z.read(n)), force=True)
                arr = ds.pixel_array.astype(np.float32) * float(s) + float(b)
                sl.append(arr)
            vol = np.stack(sl, -1).transpose(1, 0, 2)   # [col, row, z]
            vol = np.clip(np.rint(vol), -8192, 30000).astype(np.int16)
            dx, dy = float(g.px.iloc[0]), float(g.py.iloc[0])
            aff = np.eye(4); aff[:3, 0] = row * dx; aff[:3, 1] = col * dy; aff[:3, 2] = nrm * med; aff[:3, 3] = pos[0]
            aff[:2] *= -1                                 # LPS -> RAS
            img = nib.Nifti1Image(vol, aff); img.set_data_dtype(np.int16)
            os.makedirs(os.path.dirname(outp), exist_ok=True)
            nib.save(img, outp + ".tmp.nii.gz"); os.replace(outp + ".tmp.nii.gz", outp)
        r.update(status="ok_trimmed" if trimmed else "ok", nii=outp, dx=dx if False else float(g.px.iloc[0]), dy=float(g.py.iloc[0]), dz=med,
                 rows=int(g.rows.iloc[0]), cols=int(g.cols.iloc[0]), split_dir=("test" if "stage_2_test" in g.name.iloc[0] else "train"))
    except Exception as e:  # noqa
        r["status"] = "error:" + type(e).__name__ + ":" + str(e)[:80]
    return r


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--limit-series", type=int, default=0)
    ap.add_argument("--rewrite", action="store_true")
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    ip = os.path.join(A.out, "slice_index.parquet")
    if os.path.exists(ip):
        idx = pd.read_parquet(ip)
    else:
        z = zipfile.ZipFile(A.zip); names = [n for n in z.namelist() if n.endswith(".dcm")]; z.close()
        print(time.strftime("%H:%M:%S"), "dcm", len(names), flush=True)
        ch = [names[i:i + 500] for i in range(0, len(names), 500)]
        rows = []
        with Pool(A.workers) as p:
            for k, o in enumerate(p.imap_unordered(hdr, ch)):
                rows += o
                if k % 100 == 0: print(time.strftime("%H:%M:%S"), "hdr", len(rows), flush=True)
        idx = pd.DataFrame(rows, columns=COLS)
        bad = idx[idx.series.astype(str).str.startswith("ERR")]
        print("header errors", len(bad))
        idx = idx[~idx.series.astype(str).str.startswith("ERR")]
        idx.to_parquet(ip)
    print("slices", len(idx), "series", idx.series.nunique(), flush=True)
    items = list(idx.groupby("series"))
    if A.limit_series: items = items[:A.limit_series]
    res = []
    with Pool(A.workers) as p:
        for k, r in enumerate(p.imap_unordered(convert, items, chunksize=4)):
            res.append(r)
            if k % 500 == 0: print(time.strftime("%H:%M:%S"), "series", k, "/", len(items), flush=True)
    rd = pd.DataFrame(res)
    rd.to_parquet(os.path.join(A.out, "series_index%s.parquet" % ("_limit" if A.limit_series else "")))
    print(rd.status.value_counts().to_string())


if __name__ == "__main__":
    main()
