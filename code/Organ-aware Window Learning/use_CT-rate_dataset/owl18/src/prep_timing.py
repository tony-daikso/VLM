"""Single-process timing breakdown of patches.preprocess()/finalize() (same calls, timed one by one).

Run on cases that were not read before (cold page cache). Writes <out>/prep_timing.csv.
usage: python src/prep_timing.py --config config/config_timing.yaml
"""
import argparse
import os
import time

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to
from totalsegmentator.alignment import as_closest_canonical
from totalsegmentator.resampling import change_spacing

from common import case_ids, load_cfg, read_plans
from patches import finalize, label_lookup, units_from_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    plans, lookup = read_plans(cfg), label_lookup(cfg)
    rows = []
    for cid in case_ids(cfg):
        p = os.path.realpath(os.path.join(cfg["ct_dir"], f"{cid}.nii.gz"))
        mp = os.path.realpath(cfg["out"] / "masks" / f"{cid}.nii.gz")
        r = {"id": cid, "ct_mb": os.path.getsize(p) / 2**20, "mask_mb": os.path.getsize(mp) / 2**20}
        t = time.time()
        raw = open(p, "rb").read()                      # pure disk read (exFAT-fuse HDD)
        r["ct_disk_read_s"] = time.time() - t
        del raw
        t = time.time()
        img = nib.load(p)
        arr = np.asanyarray(img.dataobj)                # gunzip + decode (file now in page cache)
        r["ct_gunzip_s"] = time.time() - t
        r["shape"] = "x".join(map(str, img.shape))
        r["ornt"] = "".join(nib.aff2axcodes(img.affine))
        r["zooms"] = "x".join(f"{z:.2f}" for z in img.header.get_zooms()[:3])
        r["dtype"] = str(arr.dtype)
        r["hu_min"], r["hu_max"] = int(arr.min()), int(arr.max())
        img = nib.Nifti1Image(arr, img.affine, img.header)
        t = time.time()
        img = as_closest_canonical(img)
        img = change_spacing(img, plans["spacing"], order=1, dtype=np.int32, nr_cpus=4)
        r["ct_resample_s"] = time.time() - t
        t = time.time()
        msk = nib.load(mp)
        marr = np.asanyarray(msk.dataobj)
        r["mask_read_s"] = time.time() - t
        r["mask_same_grid_as_ct"] = bool(marr.shape == arr.shape)
        msk = nib.Nifti1Image(marr, msk.affine, msk.header)
        t = time.time()
        msk = as_closest_canonical(msk)
        msk = resample_from_to(msk, img, order=0)
        r["mask_regrid_s"] = time.time() - t
        t = time.time()
        lab = np.asanyarray(msk.dataobj).astype(np.int32).transpose(2, 1, 0)
        hu = np.asanyarray(img.dataobj).astype(np.int16).transpose(2, 1, 0)
        units = units_from_labels(cfg, lab, lookup)
        r["units_s"] = time.time() - t
        t = time.time()
        info = finalize(cfg, cid, hu, units, img.affine, True, plans)
        r["finalize_save_s"] = time.time() - t
        r["shape3mm"] = "x".join(map(str, hu.shape))
        r["n_tiles"] = sum(len(d.get("tiles", [])) for d in info["units"].values())
        r["prep_npz_mb"] = os.path.getsize(cfg["out"] / "prep" / f"{cid}.npz") / 2**20
        r["total_s"] = sum(v for k, v in r.items() if k.endswith("_s"))
        rows.append(r)
        print(r, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(cfg["out"] / "prep_timing.csv", index=False)
    print(df.describe().T.to_string())


if __name__ == "__main__":
    main()
