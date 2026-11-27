"""nod5 / det5mm_ft step B1: reconstruct the world affine of the OLD thin C grid (ft_cache C, 1.5 mm crop) per case.

The old ft_cache meta did not store an affine. build_cache.py built C as
  canonical RAS (nib.as_closest_canonical) -> array (x,y,z) transposed to (z,y,x) -> crop lung_box_vox (z0,z1,y0,y1,x0,x1)
  -> torch F.interpolate trilinear, align_corners=False, size C_shape  (source index = (i + .5) * n_in / n_out - .5)
so   world_RAS = A_can @ P_zyx->xyz @ S @ [k, j, i, 1]     (S = per-axis scale n_in/n_out and offset lo + .5*scale - .5)
A_can = canonical affine of the thin CT header. Reading the thin header (header only, no voxel data) is used ONLY to align
the thin-derived ANSWER (labels15) to the 5 mm C5 grid = the "answer generation" exception of the 5 mm rule.
CTDATA reads take the shared HDD flock (/media/daikso/Tony/CT-rate/owl18/hdd.lock) like every CTDATA reader.
ids: train_* only (asserted); split.csv is not read.
Output: <OUT>/oldC_affine.json  {id: {M_zyx (4x4), A_can (4x4), zooms_can_zyx, shape_can_zyx, checks}}   (resumable)
usage: python b1_oldC_affine.py --ids-file lists/batch1_5k_ids.txt
"""
import argparse
import fcntl
import json
import os
import time
from pathlib import Path

import numpy as np

CT = Path("/media/daikso/CTDATA/CT-RATE/dataset")
CACHE = Path(os.environ.get("NE_CACHE", "/media/daikso/Tony/CT-rate/owl18/ft_cache"))
OUT = Path(os.environ.get("NOD5_FT", "/media/daikso/Tony/CT-rate/owl18/nod5/det5mm_ft"))
HDD_LOCK = Path("/media/daikso/Tony/CT-rate/owl18/hdd.lock")
P_ZYX2XYZ = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)


def ct_path(vol):
    sp, n, s, _ = vol.split("_")
    assert sp == "train", vol
    return CT / "train_fixed" / f"{sp}_{n}" / f"{sp}_{n}_{s}" / f"{vol}.nii.gz"


def canonical_affine(img):
    """= nib.as_closest_canonical(img).affine without loading voxel data."""
    from nibabel.orientations import io_orientation, inv_ornt_aff
    o = io_orientation(img.affine)
    A = img.affine @ inv_ornt_aff(o, img.shape[:3])
    shp = np.zeros(3, int)
    for i_in, (i_out, _) in enumerate(o):
        shp[int(i_out)] = img.shape[i_in]
    zooms = np.sqrt((A[:3, :3] ** 2).sum(0))
    return A, shp, zooms


def oldC_M(meta, A_can):
    """4x4: old C index (k, j, i) = (z, y, x) -> world RAS mm."""
    lb = meta["lung_box_vox"]
    cs = meta["C_shape"]
    S = np.eye(4)
    for d in range(3):
        lo, hi = lb[2 * d], lb[2 * d + 1]
        sc = (hi - lo) / cs[d]
        S[d, d] = sc
        S[d, 3] = lo + 0.5 * sc - 0.5
    return A_can @ P_ZYX2XYZ @ S


def main():
    import nibabel as nib
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    assert all(i.startswith("train_") for i in ids), "train_* only"
    f = OUT / "oldC_affine.json"
    res = json.load(open(f)) if f.exists() else {}
    t0 = time.time()
    for n, cid in enumerate(ids):
        if cid in res:
            continue
        meta = json.load(open(CACHE / "meta" / f"{cid}.json"))
        with open(HDD_LOCK, "a") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                img = nib.load(str(ct_path(cid)))     # header only (lazy proxy, no voxel read)
                hdr_aff = img.affine.copy()
                shape = img.shape
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)
        A, shp, zooms = canonical_affine(img)
        chk_shape = list(map(int, shp[::-1])) == list(meta["orig_shape"])
        chk_sp = bool(np.allclose(zooms[::-1], meta["orig_spacing_zyx"], atol=1e-3))
        res[cid] = dict(M_zyx=oldC_M(meta, A).round(6).tolist(), A_can=A.round(6).tolist(), hdr_affine=hdr_aff.round(6).tolist(),
                        shape_hdr=list(map(int, shape)), shape_can_zyx=list(map(int, shp[::-1])), zooms_can_zyx=zooms[::-1].round(5).tolist(),
                        ok_shape=chk_shape, ok_spacing=chk_sp)
        if (n + 1) % 200 == 0:
            json.dump(res, open(f, "w"))
            print(f"{n + 1}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(f, "w"))
    bad = [k for k in ids if not (res[k]["ok_shape"] and res[k]["ok_spacing"])]
    print(f"done {len(ids)}; shape/spacing mismatches vs old meta: {len(bad)} {bad[:10]}; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
