#!/usr/bin/env python3
"""bronchiectasis_mil5 step 1 (CPU, CT-rate or Spark): lung-wide 2.5D patches from the SIMULATED 5 mm volumes.

INPUT (hard rule: every pixel a model sees is simulated 5 mm):
  image : all5mm vol5/<id>.npz|.nii.gz read with all5mm a5_prep.load_vol5 (= the exact 5 mm-sim volume every all5mm model saw:
          det5mm thick_slab boxcar, 5.0 mm slab thickness = spacing, canonical RAS, in-plane 2x2 bin when native px < 0.6 mm).
          Asserted per case: z spacing == 5.0 mm, RAS orientation.
  masks : all5mm/features/masks/<id>.nii.gz = TotalSegmentator total run ON the 5 mm volume (same grid; asserted shape+affine),
          lobes 10-14 only.  No thin-slice mask and no airway segmentation is used.
PATCHES (recipe = fibrosis_mil c1 except the candidate region):
  per 5 mm slab, in-plane linear resample to 0.70 mm (lobe labels nearest); candidate centres = lung pixels (lobes 10-14) on a
  12 mm grid over the WHOLE lung cross-section (not only the subpleural band: bronchi run from hilum to periphery);
  sampling weight lower lobes (LLL 11 / RLL 14) x1.5, others x1 (bronchiectasis is lower-lobe predominant in post-infectious and
  traction forms; no hilar weighting, the whole-lung grid already contains the peri-hilar zone).
  192 instances / case (weighted, without replacement; padded with replacement if fewer candidates).
  instance = 96 x 96 px (67 mm) x 3 channels = 5 mm slabs k-1, k, k+1 (15 mm, 2.5D), HU [-1024, 200] -> uint8.
  -> <root>/work/patches/<id>.npy uint8 [192,3,96,96]; <root>/work/meta/<id>.npz (lobe, slab, z_frac, dist_mm, depth_frac, cx, cy)
usage: BX_ROOT=... A5_DIR=... python bx_extract.py <ids_file> <workers>
test_locked / official valid never opened (only train_/dev ids from the cohort lists, asserted)."""
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(os.environ["BX_ROOT"])                     # .../bronchiectasis_mil5
A5 = Path(os.environ["A5_DIR"])                         # .../all5mm (vol5/, src/a5_prep.py)
MASKS = Path(os.environ.get("BX_MASKS", str(A5 / "features/masks")))
WK = ROOT / "work"
NI, PS, SP = 192, 96, 0.70
HU0, HU1 = -1024.0, 200.0
GRID_MM, W_LOWER = 12.0, 1.5
TL = set()
if os.environ.get("BX_TESTLOCKED"):
    TL = set(open(os.environ["BX_TESTLOCKED"]).read().split())


def init():
    os.nice(10)
    import subprocess
    subprocess.run(["ionice", "-c2", "-n7", "-p", str(os.getpid())], check=False)
    sys.path.insert(0, str(A5 / "src"))


def one(vol):
    import nibabel as nib
    from scipy import ndimage as ndi
    from a5_prep import load_vol5
    t0 = time.time()
    fp, fm = WK / "patches" / f"{vol}.npy", WK / "meta" / f"{vol}.npz"
    if fp.exists() and fm.exists():
        return vol, "skip", 0.0
    if (ROOT / "logs/STOP_extract").exists():
        return vol, "STOP", 0.0
    try:
        assert vol.startswith("train_") and vol not in TL, vol
        p = A5 / "vol5" / f"{vol}.npz"
        if not p.exists():
            p = A5 / "vol5" / f"{vol}.nii.gz"
        img = load_vol5(p)
        msk = nib.load(str(MASKS / f"{vol}.nii.gz"))
        zooms = np.array(img.header.get_zooms()[:3], float)
        assert abs(zooms[2] - 5.0) < 1e-3, f"not 5 mm: {zooms}"
        assert nib.aff2axcodes(img.affine) == ("R", "A", "S"), nib.aff2axcodes(img.affine)
        assert msk.shape == img.shape and np.allclose(msk.affine, img.affine, atol=1e-3), "mask grid != vol5 grid"
        lab = np.asanyarray(msk.dataobj).astype(np.uint8)
        lab[(lab < 10) | (lab > 14)] = 0
        lo, hi = [], []
        for ax in range(3):
            a = np.nonzero(lab.any(axis=tuple(i for i in range(3) if i != ax)))[0]
            lo.append(int(a[0])); hi.append(int(a[-1]))
        mxy = [int(np.ceil(40 / zooms[i])) for i in range(2)]
        sx = slice(max(lo[0] - mxy[0], 0), hi[0] + mxy[0] + 1); sy = slice(max(lo[1] - mxy[1], 0), hi[1] + mxy[1] + 1)
        hu = np.asarray(img.dataobj)[sx, sy].astype(np.float32)          # (X, Y, Z) 5 mm slabs
        lab = lab[sx, sy]
        del img
        Z = hu.shape[2]
        zsl = list(range(lo[2] - 1, hi[2] + 2))                           # lung slabs + 1 neighbour each side
        f = (zooms[0] / SP, zooms[1] / SP)
        X1, Y1 = int(round(hu.shape[0] * f[0])), int(round(hu.shape[1] * f[1]))
        zf_ = (X1 / hu.shape[0], Y1 / hu.shape[1])
        S = len(zsl)
        R = np.full((S, X1, Y1), HU0, np.float32); Lb = np.zeros((S, X1, Y1), np.uint8)
        for s, z in enumerate(zsl):
            if 0 <= z < Z:
                R[s] = ndi.zoom(hu[:, :, z], zf_, order=1, grid_mode=True, mode="nearest")
                Lb[s] = ndi.zoom(lab[:, :, z], zf_, order=0, grid_mode=True, mode="nearest")
        del hu, lab
        g = max(int(round(GRID_MM / SP)), 1)
        lungz = [s for s in range(1, S - 1) if Lb[s].any()]
        zs0, zs1 = min(lungz), max(lungz)
        cand = []
        for s in lungz:
            lung = Lb[s] > 0
            d = ndi.distance_transform_edt(lung) * SP
            dmax = max(float(d.max()), 1e-6)
            sel = lung.copy()
            sel[(np.arange(X1) % g != 0), :] = False
            sel[:, (np.arange(Y1) % g != 0)] = False
            xx, yy = np.nonzero(sel)
            zf = (s - zs0) / max(zs1 - zs0, 1)
            for x, y in zip(xx, yy):
                cand.append((s, x, y, Lb[s, x, y], d[x, y], zf, d[x, y] / dmax))
        cand = np.array(cand, np.float64)
        lobe = cand[:, 3].astype(int)
        w = np.where(np.isin(lobe, [11, 14]), W_LOWER, 1.0)
        rng = np.random.default_rng(zlib.crc32(vol.encode()))
        nc = len(cand)
        if nc >= NI:
            pick = rng.choice(nc, NI, replace=False, p=w / w.sum())
        else:
            pick = np.r_[np.arange(nc), rng.choice(nc, NI - nc, replace=True, p=w / w.sum())]
        pick = pick[np.lexsort((cand[pick, 2], cand[pick, 1], cand[pick, 0]))]
        h = PS // 2
        Rp = np.pad(R, ((0, 0), (h, h), (h, h)), constant_values=HU0)
        del R
        out = np.empty((NI, 3, PS, PS), np.uint8)
        for i, j in enumerate(pick):
            s, x, y = int(cand[j, 0]), int(cand[j, 1]), int(cand[j, 2])
            pp = Rp[s - 1:s + 2, x:x + PS, y:y + PS]
            out[i] = (np.clip((pp - HU0) * (255.0 / (HU1 - HU0)), 0, 255) + 0.5).astype(np.uint8)
        np.save(str(fp) + ".tmp.npy", out); os.replace(str(fp) + ".tmp.npy", fp)
        np.savez(fm, slab=cand[pick, 0].astype(np.int16), cx=cand[pick, 1].astype(np.int16), cy=cand[pick, 2].astype(np.int16),
                 lobe=lobe[pick].astype(np.uint8), dist_mm=cand[pick, 4].astype(np.float32), z_frac=cand[pick, 5].astype(np.float32),
                 depth_frac=cand[pick, 6].astype(np.float32), n_cand=nc, n_slab=S - 2, zooms=zooms, shape_rs=np.array([S, X1, Y1]),
                 lobe_cand_counts=np.bincount(lobe, minlength=15)[10:15], src=str(p.name))
        return vol, "ok", time.time() - t0
    except Exception as e:
        return vol, f"fail {type(e).__name__}: {e}", time.time() - t0


def main():
    ids = [l for l in open(sys.argv[1]).read().split() if l]
    nw = int(sys.argv[2])
    tag = Path(sys.argv[1]).stem
    (WK / "patches").mkdir(parents=True, exist_ok=True); (WK / "meta").mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    log = open(ROOT / f"logs/extract_{tag}.log", "a")
    t = time.time(); k = 0; fails = []; ts = []
    with Pool(nw, initializer=init, maxtasksperchild=50) as p:
        for r in p.imap_unordered(one, ids, chunksize=2):
            k += 1
            if r[1] == "ok":
                ts.append(r[2])
            elif r[1] not in ("skip", "STOP"):
                fails.append(r[:2])
            if k % 100 == 0 or k == len(ids):
                log.write(f"{time.strftime('%m-%d %H:%M:%S')} {tag} {k}/{len(ids)} fails {len(fails)} wall {(time.time() - t) / k:.2f} s/case last={r}\n")
                log.flush()
    J = dict(tag=tag, n=len(ids), n_ok=len(ts), fails=fails, sec=time.time() - t, workers=nw,
             case_sec_mean=float(np.mean(ts)) if ts else None)
    json.dump(J, open(ROOT / f"logs/extract_{tag}.done", "w"), indent=1)
    print(J)


if __name__ == "__main__":
    main()
