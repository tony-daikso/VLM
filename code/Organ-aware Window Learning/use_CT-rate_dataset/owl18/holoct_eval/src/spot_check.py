#!/usr/bin/env python3
"""holoct_eval spot check: (1) output NIfTI stats; (2) bit-exact re-generation from the raw CT-RATE file with a5_prep's own
functions (as_closest_canonical -> simulate -> slab_affine -> bin_inplane, i.e. a5_prep._prep minus the save);
(3) world-coordinate consistency with the ORIGINAL CT-RATE NIfTI: the middle slab is compared with the raw volume sampled
at the same world (RAS mm) coordinates, and against a left-right flipped sampling (must be clearly worse)."""
import fcntl
import gzip
import os
import sys

import numpy as np

O = "/media/daikso/Tony/CT-rate/owl18"
sys.path.insert(0, os.path.join(O, "all5mm", "src"))
import a5_prep as A  # noqa: E402
import nibabel as nib  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from totalsegmentator.alignment import as_closest_canonical  # noqa: E402

OUT = os.path.join(O, "holoct_eval", "data_dev5mm")
LOCK = os.path.join(O, "hdd.lock")

for cid in sys.argv[1:]:
    im5 = nib.load(os.path.join(OUT, cid + ".nii.gz"))
    h5 = np.asarray(im5.dataobj)
    z = im5.header.get_zooms()
    print(f"== {cid}: shape {h5.shape} dtype {h5.dtype} spacing {tuple(round(float(v), 4) for v in z)} "
          f"axcodes {''.join(nib.aff2axcodes(im5.affine))} qform/sform code {int(im5.header['qform_code'])}/{int(im5.header['sform_code'])} "
          f"HU min/max {h5.min()}/{h5.max()}")
    k0, k1 = int(h5.shape[2] * .3), int(h5.shape[2] * .7)
    sub = h5[:, :, k0:k1]
    lung = sub[(sub >= -960) & (sub < -500)]
    hist = np.bincount((lung.astype(np.int32) + 960) // 10, minlength=46)
    print(f"   lung-range voxels (middle 40% slabs, HU in [-960,-500)): mode {-960 + 10 * hist.argmax() + 5}, "
          f"median {int(np.median(lung))}; outside air (<-990) frac {float((sub < -990).mean()):.3f}")
    # raw
    p = os.path.join(A.CTROOT, str(A.ct_rel(cid)))
    with open(LOCK, "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            raw = open(p, "rb").read()
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    img = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
    del raw
    hu = np.asanyarray(img.dataobj)
    if hu.dtype != np.int16:
        hu = np.clip(np.rint(hu), -32768, 32767).astype(np.int16)
    print(f"   raw: shape {img.shape} zooms {tuple(round(float(v), 4) for v in img.header.get_zooms()[:3])} "
          f"axcodes {''.join(nib.aff2axcodes(img.affine))} HU min/max {hu.min()}/{hu.max()}")
    img_c = as_closest_canonical(nib.Nifti1Image(hu, img.affine))
    hc = np.asarray(img_c.dataobj)
    zc = np.array(img_c.header.get_zooms()[:3], float)
    g = A.simulate(hc, float(zc[2]))
    ga = A.slab_affine(img_c.affine, float(zc[2]))
    g, ga = A.bin_inplane(g, ga)
    same_shape = g.shape == h5.shape
    d = int(np.abs(g.astype(np.int32) - h5.astype(np.int32)).max()) if same_shape else -1
    print(f"   regenerated from raw with a5_prep functions: shape {g.shape} equal={same_shape}, max|voxel diff| {d}, "
          f"max|affine diff| {np.abs(ga - im5.affine).max():.2e}")
    # world-coordinate check (middle slab)
    k = h5.shape[2] // 2
    ii, jj = np.meshgrid(np.arange(0, h5.shape[0], 4), np.arange(0, h5.shape[1], 4), indexing="ij")
    vox = np.stack([ii.ravel(), jj.ravel(), np.full(ii.size, k), np.ones(ii.size)])
    world = im5.affine @ vox
    rv = np.linalg.inv(img.affine) @ world
    samp = ndi.map_coordinates(hu.astype(np.float32), rv[:3], order=1, mode="nearest")
    ref = h5[ii, jj, k].ravel().astype(np.float32)
    worldf = world.copy()
    worldf[0] = 2 * world[0].mean() - world[0]           # mirror left-right about the slab centre (world space)
    sampf = ndi.map_coordinates(hu.astype(np.float32), (np.linalg.inv(img.affine) @ worldf)[:3], order=1, mode="nearest")
    worlds = world.copy()
    worlds[2] += 15.0                                     # 15 mm cranial shift
    samps = ndi.map_coordinates(hu.astype(np.float32), (np.linalg.inv(img.affine) @ worlds)[:3], order=1, mode="nearest")
    c, cf, cs = (np.corrcoef(ref, v)[0, 1] for v in (samp, sampf, samps))
    print(f"   world-coord check slab {k}: corr(5mm, raw@same RAS mm) {c:.4f}, median|diff| {np.median(np.abs(ref - samp)):.0f} HU; "
          f"corr with L-R mirrored raw {cf:.4f}; corr with raw shifted +15 mm S {cs:.4f}")
