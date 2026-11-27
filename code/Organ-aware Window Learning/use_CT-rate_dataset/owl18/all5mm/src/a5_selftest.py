#!/usr/bin/env python3
"""all5mm: check a5_prep.simulate() against the VERBATIM det5mm thick_slab (slab output) on random data and on 2 real cases,
and check the slab affine (slab centre = mean of the native z coordinates it averages)."""
import os, sys, gzip
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/det5mm/src")
import a5_prep as P
from ne_stage2_copy import thick_slab  # verbatim reference (det5mm)

rng = np.random.default_rng(0)
for n, sp in [(37, 1.0), (101, 1.5), (64, 0.625), (300, 1.25), (20, 5.0), (13, 7.0)]:
    x = rng.integers(-1024, 2000, size=(n, 9, 7)).astype(np.int16)          # (z, y, x) for thick_slab
    _, slab = thick_slab(x, sp=sp, T=5.0, fine=0.5)
    mine = P.simulate(np.ascontiguousarray(x.transpose(2, 1, 0)), sp).transpose(2, 1, 0)
    d = np.abs(np.rint(slab).astype(np.int64) - mine.astype(np.int64))
    print(f"random n={n} sp={sp}: slabs {slab.shape[0]} vs {mine.shape[0]}, max|diff| {d.max()} (n>0: {(d > 0).sum()})")
    assert slab.shape[0] == mine.shape[0] and d.max() <= 1
    # affine: centre of slab k in native index units = weighted mean of native indices
    W = P.slab_matrix(n, sp)
    cen = W @ np.arange(n) / W.sum(1)
    pred = -0.5 + (5.0 * np.arange(W.shape[0]) + 2.5) / sp
    inner = slice(0, max(1, W.shape[0] - 2))
    print(f"   W row sums {W.sum(1).min():.6f}-{W.sum(1).max():.6f}; centre err (inner slabs) {np.abs(cen - pred)[inner].max():.3f} vox")

import nibabel as nib
from totalsegmentator.alignment import as_closest_canonical
for cid in sys.argv[1:]:
    raw = open(P.CTROOT / P.ct_rel(cid), "rb").read()
    img = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
    c = as_closest_canonical(nib.Nifti1Image(np.asanyarray(img.dataobj).astype(np.int16), img.affine))
    h = np.asarray(c.dataobj); sp = float(c.header.get_zooms()[2])
    _, slab = thick_slab(np.ascontiguousarray(h.transpose(2, 1, 0)), sp=sp, T=5.0, fine=0.5)
    mine = P.simulate(h, sp)
    d = np.abs(np.rint(slab).astype(np.int64) - mine.transpose(2, 1, 0).astype(np.int64))
    a2 = P.slab_affine(c.affine, sp)
    print(f"{cid}: native {h.shape} zooms {c.header.get_zooms()} orig axcodes {nib.aff2axcodes(img.affine)}; slabs {mine.shape}; "
          f"max|diff| {d.max()}, n>0 {(d > 0).sum()}; slab zooms {nib.affines.voxel_sizes(a2).round(3)}; "
          f"z0 native {c.affine[2, 3]:.2f} slab {a2[2, 3]:.2f}")
    assert d.max() <= 1
print("SELFTEST OK")
