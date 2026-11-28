"""Resample cam_merlin.py outputs (TS prep grid) onto the demo case grid (cases/<id>/ct.nii.gz, 3 mm RAS,
nibabel resample_to_output) and write only the small viewer files to <dst>/<id>/ (runs on CT-rate).

Both grids are 3 mm RAS but have different origins/shapes, so labels + attention are resampled in world
coordinates with nearest neighbour (keeps unit ids and CAM values exact; sub-voxel shift only).
Alignment check: prep HU resampled the same way vs the case ct.nii.gz (Pearson r, mean |dHU| inside body).
hotspot_ras is in world (scanner RAS) mm, so it is grid-independent; it is re-snapped to the case grid voxel.

usage: python export_to_cases.py --src out --cases cases_ref --dst out_cases --ids ids8.txt
       (cases_ref/<id>/ct.nii.gz = copy of the Mac case ct)
"""
import argparse
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--ids", required=True)
    a = ap.parse_args()
    report = {}
    for cid in open(a.ids).read().split():
        s, c, d = Path(a.src) / cid, Path(a.cases) / cid, Path(a.dst) / cid
        d.mkdir(parents=True, exist_ok=True)
        ref = nib.load(str(c / "ct.nii.gz"))
        tgt = (ref.shape, ref.affine)
        same = False
        prep_ct = nib.load(str(s / "ct.nii.gz"))
        same = prep_ct.shape == ref.shape and np.allclose(prep_ct.affine, ref.affine, atol=1e-3)
        ct_r = np.asanyarray(resample_from_to(prep_ct, tgt, order=1, cval=-1024).dataobj).astype(np.float32)
        ct_ref = np.asanyarray(ref.dataobj).astype(np.float32)
        body = (ct_ref > -500) & (ct_r > -500)
        r = float(np.corrcoef(ct_r[body], ct_ref[body])[0, 1])
        mad = float(np.abs(ct_r[body] - ct_ref[body]).mean())

        def put(name, dtype):
            img = nib.load(str(s / name))
            out = img if same else resample_from_to(img, tgt, order=0, cval=0)
            arr = np.asanyarray(out.dataobj).astype(dtype)
            o = nib.Nifti1Image(arr, ref.affine)
            o.set_qform(ref.affine, 1); o.set_sform(ref.affine, 1); o.header.set_data_dtype(dtype)
            o.header["descrip"] = img.header["descrip"]
            nib.save(o, str(d / name))
            return arr

        lab = put("units_label.nii.gz", np.uint8)
        meta = json.load(open(s / "attention_meta.json"))
        inv = np.linalg.inv(ref.affine)
        for f, m in meta.items():
            att = put(f"att_{f}.nii.gz", np.float32)
            m["file"] = f"att_{f}.nii.gz"
            if m.get("hotspot_ras"):
                ijk = np.round(inv @ np.r_[m["hotspot_ras"], 1])[:3].astype(int)
                ok = all(0 <= ijk[k] < ref.shape[k] for k in range(3))
                m["hotspot_ijk_case_grid"] = ijk.tolist() if ok else None
                m["hotspot_value_case_grid"] = round(float(att[tuple(ijk)]), 3) if ok else None
                m.pop("hotspot_zyx", None)
        json.dump(meta, open(d / "attention_meta.json", "w"), ensure_ascii=False, indent=1)
        shutil.copy(s / "labels.json", d / "labels.json")
        report[cid] = dict(same_grid=same, prep_shape=list(prep_ct.shape), case_shape=list(ref.shape),
                           origin_delta_mm=(prep_ct.affine[:3, 3] - ref.affine[:3, 3]).round(2).tolist(),
                           ct_pearson_r=round(r, 4), ct_mean_abs_dHU=round(mad, 1),
                           units_present=int(len(np.unique(lab)) - 1))
        print(cid, report[cid], flush=True)
    json.dump(report, open(Path(a.dst) / "export_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
