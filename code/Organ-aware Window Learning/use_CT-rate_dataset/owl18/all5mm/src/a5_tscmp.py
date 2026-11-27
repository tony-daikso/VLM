#!/usr/bin/env python3
"""all5mm: TS fast masks, ts_lean (in-process predictor) vs stock API masks already written by a5_gpu --ts-api (benchmark).
usage: python a5_tscmp.py <ids-file> <api-mask-dir> <in-dir>"""
import os, sys, time
from pathlib import Path
import numpy as np
R = Path(os.environ.get("A5_ROOT", "/work/james128333/Tony/all5mm"))
sys.path.insert(0, str(R / "src"))
import nibabel as nib
import a5_prep, ts_lean
ts_lean.install()
from totalsegmentator.python_api import totalsegmentator
ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
for cid in ids:
    p = Path(sys.argv[3]) / f"{cid}.npz"
    img = a5_prep.load_vol5(p if p.exists() else Path(sys.argv[3]) / f"{cid}.nii.gz")
    nii = nib.Nifti1Image(np.asarray(img.dataobj, dtype=np.float32), img.affine, img.header)
    t = time.time()
    seg = np.asarray(totalsegmentator(nii, None, ml=True, fast=True, device="gpu", quiet=True).dataobj).astype(np.uint8)
    dt = time.time() - t
    ref = np.asarray(nib.load(str(Path(sys.argv[2]) / f"{cid}.nii.gz")).dataobj).astype(np.uint8)
    agree = float((seg == ref).mean())
    labs = [l for l in np.unique(ref) if l > 0]
    d = [2 * ((seg == l) & (ref == l)).sum() / ((seg == l).sum() + (ref == l).sum()) for l in labs]
    print(f"{cid} lean {dt:.2f}s shape {seg.shape} voxel agreement {agree:.6f} labels {len(labs)} dice min {min(d):.4f} mean {np.mean(d):.5f}", flush=True)
