#!/usr/bin/env python3
"""holoct_eval: project all5mm vol5 (simulated 5 mm, a5_prep.py) -> uncropped int16 HU NIfTI for HoloCT-8B, dev only.

No new thickening: each volume is the stored all5mm vol5 file (CT-rate all5mm/vol5 or the Spark share copied to
holoct_eval/vol5_src), opened with a5_prep.load_vol5 (the loader every all5mm model used; applies the 2x2 in-plane bin to
legacy unbinned .nii.gz exactly once) and written as .nii.gz with the same affine (qform = sform, code 1).

Per-case geometry check against the ORIGINAL CT-RATE header only (no voxel data read): the expected output affine and
shape are recomputed from the raw header with a5_prep's own slab_affine / bin_inplane / slab_matrix arithmetic; any
mismatch (crop, wrong spacing, wrong orientation) fails the case.
usage: python convert.py --workers 4
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

O = "/media/daikso/Tony/CT-rate/owl18"
H = os.path.join(O, "holoct_eval")
sys.path.insert(0, os.path.join(O, "all5mm", "src"))
OUT = os.path.join(H, "data_dev5mm")
CT = "/media/daikso/CTDATA/CT-RATE"
NANO = "/work/u3254574/Tony/holoct/data_dev5mm"


def src_path(cid):
    for d in (os.path.join(O, "all5mm", "vol5"), os.path.join(H, "vol5_src")):
        for ext in (".npz", ".nii.gz"):
            p = os.path.join(d, cid + ext)
            if os.path.exists(p):
                return p
    return None


def expected(cid):
    """expected (shape, affine) of the 5 mm volume from the raw CT-RATE header (header only)."""
    import nibabel as nib
    import a5_prep as A
    im = nib.load(os.path.join(CT, str(A.ct_rel(cid))))
    ornt = nib.orientations.io_orientation(im.affine)
    aff_c = im.affine @ nib.orientations.inv_ornt_aff(ornt, im.shape)
    shp = np.array(im.shape)[ornt[:, 0].astype(int).argsort()]            # canonical array shape
    zc = np.sqrt((aff_c[:3, :3] ** 2).sum(0))
    n, sp = int(shp[2]), float(zc[2])
    nf = int(round(n * sp / A.FINE))
    ns = int(np.ceil(nf / int(round(A.T_MM / A.FINE))))
    aff5 = A.slab_affine(aff_c, sp)
    X, Y = int(shp[0]), int(shp[1])
    if np.sqrt((aff5[:3, :2] ** 2).sum(0)).max() < A.BIN_BELOW_MM:
        X, Y = X // 2, Y // 2
        a2 = aff5.copy()
        a2[:3, 3] = (aff5 @ np.array([0.5, 0.5, 0.0, 1.0]))[:3]
        a2[:3, :2] = aff5[:3, :2] * 2
        aff5 = a2
    return (X, Y, ns), aff5, nib.aff2axcodes(im.affine), tuple(np.round(im.header.get_zooms()[:3], 4)), tuple(im.shape)


def one(cid):
    import nibabel as nib
    import a5_prep as A
    t = time.time()
    r = {"case_id": cid}
    try:
        p = src_path(cid)
        if p is None:
            raise FileNotFoundError("no vol5 source")
        r["src"] = p
        img = A.load_vol5(p)
        h = np.asarray(img.dataobj)
        aff = img.affine
        assert h.dtype == np.int16 and h.ndim == 3
        eshape, eaff, raw_ax, raw_zooms, raw_shape = expected(cid)
        r.update(raw_axcodes="".join(raw_ax), raw_shape="x".join(map(str, raw_shape)), raw_zooms="x".join(map(str, raw_zooms)))
        if tuple(h.shape) != tuple(eshape):
            raise ValueError(f"shape {h.shape} != expected uncropped {eshape}")
        if not np.allclose(aff, eaff, atol=1e-3):
            raise ValueError(f"affine mismatch max {np.abs(aff - eaff).max():.4g}")
        zooms = np.sqrt((aff[:3, :3] ** 2).sum(0))
        if abs(zooms[2] - 5.0) > 1e-4:
            raise ValueError(f"z spacing {zooms[2]}")
        # HU QC: lung-parenchyma mode in [-960,-500) over the middle 60% of slabs (outside-body air ~ -1000 excluded)
        z0, z1 = int(h.shape[2] * .2), int(np.ceil(h.shape[2] * .8))
        sub = h[::2, ::2, z0:z1].ravel()
        hist = np.bincount((sub[(sub >= -960) & (sub < -500)].astype(np.int32) + 960) // 10, minlength=46)
        r.update(shape="x".join(map(str, h.shape)), sx=round(float(zooms[0]), 4), sy=round(float(zooms[1]), 4),
                 z_spacing=round(float(zooms[2]), 4), n_slices=int(h.shape[2]), hu_min=int(h.min()), hu_max=int(h.max()),
                 lung_mode=int(-960 + 10 * hist.argmax() + 5), frac_air=round(float((sub < -900).mean()), 3),
                 axcodes="".join(nib.aff2axcodes(aff)))
        out = nib.Nifti1Image(h, aff)
        out.set_qform(aff, code=1)
        out.set_sform(aff, code=1)
        out.header.set_xyzt_units("mm", "sec")
        tmp = os.path.join(OUT, f".{cid}.tmp.nii.gz")
        nib.save(out, tmp)
        os.replace(tmp, os.path.join(OUT, f"{cid}.nii.gz"))
        r["mb"] = round(os.path.getsize(os.path.join(OUT, f"{cid}.nii.gz")) / 2**20, 2)
        r["err"] = ""
    except Exception as e:  # noqa: BLE001
        r["err"] = repr(e)[:400]
    r["sec"] = round(time.time() - t, 1)
    return r


def init():
    os.nice(10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    ids = [l.strip() for l in open(os.path.join(H, "ids_dev.txt")) if l.strip()]
    import pandas as pd
    sp = pd.read_csv(os.path.join(O, "split.csv"), usecols=["volume", "split", "official_split"]).set_index("volume").loc[ids]
    assert (sp.split == "dev").all() and (sp.official_split == "train").all() and len(ids) == 2384
    if a.limit:
        ids = ids[:a.limit]
    os.makedirs(OUT, exist_ok=True)
    rows, t0 = [], time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=init, maxtasksperchild=50) as pool:
        for k, r in enumerate(pool.imap_unordered(one, ids), 1):
            rows.append(r)
            if r["err"]:
                print("FAILED", r["case_id"], r["err"], flush=True)
            if k % 100 == 0 or k == len(ids):
                print(f"{k}/{len(ids)} {time.time() - t0:.0f}s fail {sum(bool(x['err']) for x in rows)}", flush=True)
    rows.sort(key=lambda r: ids.index(r["case_id"]))
    keys = ["case_id", "err", "src", "shape", "sx", "sy", "z_spacing", "n_slices", "hu_min", "hu_max", "lung_mode", "frac_air",
            "axcodes", "raw_axcodes", "raw_shape", "raw_zooms", "mb", "sec"]
    with open(os.path.join(H, "logs", "convert_qc.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if not r["err"]]
    with open(os.path.join(OUT, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "nifti_path_on_nano5", "z_spacing", "n_slices"])
        for r in ok:
            w.writerow([r["case_id"], f"{NANO}/{r['case_id']}.nii.gz", r["z_spacing"], r["n_slices"]])
    print(json.dumps({"n": len(rows), "ok": len(ok), "failed": len(rows) - len(ok), "sec": round(time.time() - t0)}))


if __name__ == "__main__":
    main()
