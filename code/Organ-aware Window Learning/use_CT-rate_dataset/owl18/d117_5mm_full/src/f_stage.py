"""d117_5mm_full: pure-5 mm loader for the full-cohort Dataset117 (5 mm fine-tuned) extraction.

Input = ONLY all5mm products:
  * image  all5mm/vol5/<id>.{npz,nii.gz} via all5mm/src/a5_prep.load_vol5 (verbatim copy, md5 98202402...): the simulated 5 mm
           whole volume (det5mm thick_slab boxcar, banded weight-matrix form; slab thickness = spacing = 5.0 mm; canonical RAS;
           2x2 in-plane binning when the native pixel is < 0.6 mm, applied once).
  * mask   all5mm/features/masks/<id>.nii.gz (CT-rate) == nod5/masks5 (Spark copy): TotalSegmentator total --fast run ON vol5;
           same grid as vol5 (asserted: shape and affine).
No thin-slice image, no HF / CTDATA file, no thin-slice mask or feature is opened here.

Per case (CPU, deterministic):
  1. asserts: z spacing == 5.0 mm (affine column norm), axcodes RAS, mask shape == vol5 shape, |mask affine - vol5 affine| < 1e-3.
  2. crop = 5 mm-TS lungs (labels 10..14) + 10 mm (int(10 / spacing) voxels per axis = 2 slabs in z), as d117_prep.
  3. HU to the Dataset117 plan grid VS = 0.703125 x 0.703125 x 1.0:
       in-plane  d117_mat.inplane_vs (torch trilinear align_corners=True, z untouched, rint)
       z         d117_mat.back_from_slab with sp = 1.0 (= the second half of det5mm thick_slab: scipy zoom order 1, mode nearest,
                 grid_mode=True, slab centres at the centres of 5 x 1 mm sub-slices; rint) -> 5 * n_slabs slices of 1.0 mm.
     The pilot (d117_5mm_ft stage_c) instead re-sliced the thin crop with the same thick_slab (phase at the crop start) and went
     slab -> native z -> 1 mm; here the slab grid of vol5 (phase at the volume start) is mapped straight to 1 mm.
  4. lobes 1..5 (LUL LLL RUL RML RLL = TS 10..14 - 9) -> VS by nearest (= d117_mat.lobe_vs); lobe15 = TS change_spacing order 0
     to 1.5 mm (as d117_prep); dens5 = ae5_prep.densitometry on the 5 mm slab crop with the 5 mm lobes (pilot: on the 5 mm
     back-projection onto the native grid).
Returns dict(hu, lobe, lobe15, dens5, sim, meta)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
VS = (0.703125, 0.703125, 1.0)
VOL5 = Path(os.environ.get("F_VOL5", "/media/daikso/Tony/CT-rate/owl18/all5mm/vol5"))
MASK5 = Path(os.environ.get("F_MASK5", "/media/daikso/Tony/CT-rate/owl18/all5mm/features/masks"))
MASK_SRC = "all5mm/features/masks = TotalSegmentator total --fast on vol5 (same grid)"


def vol5_path(cid):
    for ext in (".npz", ".nii.gz"):
        p = VOL5 / f"{cid}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"no vol5 for {cid} in {VOL5}")


STAGEC = os.environ.get("F_STAGEC", "")   # optional dir of crop5 packs (crop() output shipped to another GPU host)


def crop(cid):
    """vol5 + 5 mm TS mask -> 5 mm crop (slab grid). All 5 mm asserts are here."""
    import nibabel as nib
    import a5_prep as A5
    p = vol5_path(cid)
    img = A5.load_vol5(p)
    h = np.asarray(img.dataobj).astype(np.int16)
    aff = np.asarray(img.affine, float)
    zooms = np.sqrt((aff[:3, :3] ** 2).sum(0))
    # ---- HARD RULE asserts (5 mm only)
    assert abs(zooms[2] - 5.0) < 1e-3, (cid, "z spacing", zooms)
    assert nib.aff2axcodes(aff) == ("R", "A", "S"), (cid, nib.aff2axcodes(aff))
    m = nib.load(str(MASK5 / f"{cid}.nii.gz"))
    assert tuple(m.shape) == tuple(h.shape), (cid, "mask shape", m.shape, h.shape)
    assert np.abs(np.asarray(m.affine, float) - aff).max() < 1e-3, (cid, "mask affine", m.affine, aff)
    lab = np.asarray(m.dataobj).astype(np.uint8)
    lung = (lab >= 10) & (lab <= 14)
    vox5_ml = float(np.prod(zooms)) / 1000
    if lung.sum() * vox5_ml < 0.5:
        raise ValueError(f"5 mm lung mask too small ({lung.sum() * vox5_ml:.2f} ml)")
    addon = (np.array([10, 10, 10]) / zooms).astype(int)
    nz = np.nonzero(lung)
    bbox = [[max(0, int(w.min()) - int(a_)), min(int(n_), int(w.max()) + 1 + int(a_))] for w, a_, n_ in zip(nz, addon, lung.shape)]
    sl = tuple(slice(a_, b_) for a_, b_ in bbox)
    affc = np.copy(aff)
    affc[:3, 3] = np.dot(aff, np.array([bbox[0][0], bbox[1][0], bbox[2][0], 1]))[:3]
    hc = np.ascontiguousarray(h[sl])
    lb = np.where(lung[sl], lab[sl] - 9, 0).astype(np.uint8)
    return dict(hc=hc, lb=lb, affc=affc, zooms=zooms, bbox=bbox, src=p.name)


def save_crop(C, path):
    import blosc2
    cp = {"codec": blosc2.Codec.ZSTD, "clevel": 5, "filters": [blosc2.Filter.SHUFFLE], "nthreads": 2}
    tmp = str(path) + ".tmp.npz"
    np.savez(tmp, hc=np.frombuffer(blosc2.pack_array2(np.ascontiguousarray(C["hc"]), cparams=cp), np.uint8),
             lb=np.frombuffer(blosc2.pack_array2(np.ascontiguousarray(C["lb"]), cparams=cp), np.uint8), affc=C["affc"], zooms=C["zooms"],
             bbox=np.array(C["bbox"]), src=C["src"], z_mm=float(C["zooms"][2]))
    os.replace(tmp, path)


def load_crop(path):
    import blosc2
    with np.load(path) as z:
        C = dict(hc=blosc2.unpack_array2(z["hc"].tobytes()), lb=blosc2.unpack_array2(z["lb"].tobytes()), affc=z["affc"],
                 zooms=z["zooms"], bbox=z["bbox"].tolist(), src=str(z["src"]))
    assert abs(C["zooms"][2] - 5.0) < 1e-3 and C["hc"].shape == C["lb"].shape, ("crop5 pack", path)
    return C


def finish(C, want_dens=True):
    import nibabel as nib
    import d117_mat as MT
    import ae5_prep as AE
    hc, lb, affc, zooms = C["hc"], C["lb"], C["affc"], C["zooms"]
    ns = hc.shape[2]
    hip = MT.inplane_vs(hc, zooms)                                   # (X', Y', ns) int16, in-plane VS
    hu = MT.back_from_slab(hip, ns * 5, 1.0, T=5.0)                  # (X', Y', 5 ns) int16 on 1.0 mm
    lobe = MT.lobe_vs(lb, (zooms[0], zooms[1], 5.0))
    assert lobe.shape == hu.shape, (lobe.shape, hu.shape)
    out = dict(hu=hu, lobe=lobe)
    from totalsegmentator.resampling import change_spacing
    out["lobe15"] = np.asarray(change_spacing(nib.Nifti1Image(lb, affc), [1.5, 1.5, 1.5], order=0, dtype=np.uint8,
                                              nr_cpus=1).dataobj).astype(np.uint8)
    if want_dens:
        lab_c = np.where(lb > 0, lb + 9, 0).astype(np.uint8)
        out["dens5"] = AE.densitometry(hc, lab_c, affc, zooms)
    sim = dict(recipe="all5mm vol5 = a5_prep.simulate (det5mm ne_stage2_copy.thick_slab, banded weight-matrix form; slabs kept)",
               T_mm=5.0, fine_mm=0.5, source=f"all5mm/vol5/{C['src']}", z_mm=float(zooms[2]), inplane_mm=[float(zooms[0]), float(zooms[1])],
               mask_src=MASK_SRC, n_slabs=int(ns), vs_z="d117_mat.back_from_slab(sp=1.0)", thin=False)
    out["sim"] = sim
    out["meta"] = dict(bbox5=[list(map(int, b)) for b in C["bbox"]], affine_crop5=np.asarray(affc).tolist(), shape5=list(hc.shape),
                       shape_vs=list(hu.shape), vs=list(VS), zooms5=np.asarray(zooms).tolist())
    return out


def stage(cid, want_dens=True):
    if STAGEC:
        return finish(load_crop(Path(STAGEC) / f"{cid}.npz"), want_dens)
    return finish(crop(cid), want_dens)


if __name__ == "__main__":   # smoke: python f_stage.py <id>
    import time
    t = time.time()
    o = stage(sys.argv[1])
    print({k: (v.shape, v.dtype) if hasattr(v, "shape") else v for k, v in o.items() if k != "dens5"}, f"{time.time() - t:.1f}s")
    print(json.dumps(o["dens5"]["lung"]))
