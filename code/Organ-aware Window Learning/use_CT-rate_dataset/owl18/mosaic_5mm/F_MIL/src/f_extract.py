#!/usr/bin/env python3
"""F_MIL step 1 (CPU, Spark or CT-rate): mosaic-attenuation patches from the SIMULATED 5 mm volume, density/gravity normalised.

INPUT (pure 5 mm; asserted per case):
  image : all5mm vol5/<id> via all5mm/src/a5_prep.load_vol5 (det5mm thick_slab boxcar, 5.0 mm slab = spacing, canonical RAS).
          assert z spacing == 5.0 mm and axcodes == RAS.
  mask  : 5 mm TotalSegmentator total run ON vol5 (all5mm/features/masks; Spark md5-identical copy nod5/masks5), lobes 10-14.
          assert mask shape + affine == vol5 grid; assert mask z spacing == 5.0 mm; assert mask path is under all5mm/features/masks
          or nod5/masks5.  Patch positions, crop box, normalisation statistics: all from this mask.  Nothing else is read.
  (CT-rate: every image/mask read is done under flock(owl18/hdd.lock).)
DESIGN (anti-shortcut):
  1. per case, on the eroded lung (2 px in-plane erosion, excludes pleura partial-volume) fit a smooth trend
     HU ~ a + b*y + d*z (y = antero-posterior mm = gravity axis in supine CT, z = cranio-caudal mm) by Huber-IRLS on the
     medians of AERATED voxels (HU -1000..-400) in (10 mm AP-bin x slab) cells; trend clipped to the range of the cell medians.  residual R = HU - trend.  -> removes the case's global lung density
     (inspiration depth / dose / kernel offset) AND the gravity (dependent-density) gradient; what remains is local light/dark.
  2. R window [-250, +250] HU -> uint8 (1.96 HU / level).  Non-lung pixels (outside the 5 mm lobe mask dilated 2 px) are set to
     255 (= "tissue"), so chest wall / mediastinum / body habitus are not visible.
  3. multi-scale instance (3 x 64 x 64):
       ch0 fine   0.75 mm/px (48 mm FOV, lobular .. sub-segmental scale), slab k
       ch1 fine   0.75 mm/px, mean of slabs k-1 and k+1 (15 mm z-context, 2.5D)
       ch2 coarse 2.00 mm/px (128 mm FOV, segmental / regional scale), slab k (Gaussian pre-filter before down-sampling)
  4. candidate centres: eroded-lung pixels with in-slab depth >= 6 mm on a 15 mm grid, every lung slab with both neighbours;
     128 instances / case, uniform without replacement (padded with replacement); seed = crc32(id).  Fixed count -> bag size
     carries no lung-volume information.
OUT: work/patches/<id>.npy uint8 [128,3,64,64]; work/meta/<id>.npz (slab, z_frac, y_frac, lobe, depth_mm, coefs, med, mad, ...)
usage: python f_extract.py <ids_file> <workers> | smoke <ids_file>
test_locked / official valid never opened (only train_ ids of split.csv train/dev, asserted)."""
import fcntl
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f_common as C  # noqa: E402

C.guard()
WK = Path(C.ROOT) / "work"
NI, PS = 128, 64
SPF, SPC = 0.75, 2.0
W0, W1 = -250.0, 250.0
GRID_MM, DEPTH_MM = 15.0, 6.0


def init():
    os.nice(10)
    C.guard()
    sys.path.insert(0, C.A5 + "/src")


def _read(path, loader):
    if C.LOCK is None:
        return loader(path)
    with open(C.LOCK, "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            return loader(path)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def fit_trend(hu, ler, ymm, zmm):
    """robust trend of AERATED lung (HU in [-1000, -400]) on (10 mm AP-bin x slab) cells: HU ~ a + b*y + d*z (y, z in 100 mm).
    Huber IRLS on cell medians weighted by sqrt(count).  Linear only (a quadratic was pulled by dense dependent areas in QC)."""
    yb = np.floor(ymm / 10.0).astype(int)
    rows, ws, ts = [], [], []
    for k in range(hu.shape[2]):
        m = ler[:, :, k] & (hu[:, :, k] > -1000) & (hu[:, :, k] < -400)
        if m.sum() < 30:
            continue
        v = hu[:, :, k][m]
        yy = np.broadcast_to(yb[None, :], m.shape)[m]
        for b in np.unique(yy):
            s = v[yy == b]
            if len(s) >= 30:
                rows.append([1, (b + 0.5) * 0.1, zmm[k] / 100.0]); ws.append(np.sqrt(len(s))); ts.append(np.median(s))
    X = np.array(rows); w0 = np.array(ws); t = np.array(ts)
    w = w0.copy()
    for _ in range(10):
        coef, *_ = np.linalg.lstsq(X * w[:, None], t * w, rcond=None)
        r = t - X @ coef
        s_ = 1.4826 * np.median(np.abs(r)) + 1e-6
        u = np.abs(r) / (1.345 * s_)
        w = w0 * np.where(u <= 1, 1.0, 1.0 / u)
    return np.r_[coef, t.min(), t.max()], len(t)


def trend_map(coef, ymm, zmm):
    tr = (coef[0] + coef[1] * ymm / 100.0)[:, None] + (coef[2] * zmm / 100.0)[None, :]   # (Y, Z)
    return np.clip(tr, coef[3], coef[4])


def one(vol, keep=False):
    import nibabel as nib
    from scipy import ndimage as ndi
    from a5_prep import load_vol5
    t0 = time.time()
    fp, fm = WK / "patches" / f"{vol}.npy", WK / "meta" / f"{vol}.npz"
    if fp.exists() and fm.exists() and not keep:
        return vol, "skip", 0.0
    if (Path(C.ROOT) / "logs/STOP_extract").exists():
        return vol, "STOP", 0.0
    try:
        assert vol.startswith("train_"), vol
        p = Path(C.VOL5) / f"{vol}.npz"
        if not p.exists():
            p = Path(C.VOL5) / f"{vol}.nii.gz"
        mp_ = Path(C.MASKS) / f"{vol}.nii.gz"
        assert str(mp_).startswith(("/media/daikso/Tony/CT-rate/owl18/all5mm/features/masks/",
                                    "/home/daikso_spark/Desktop/Tony/nod5/masks5/",
                                    "/home/daikso_spark/Desktop/Tony/mosaic_5mm/G_dethead/work/from_ct/media/daikso/Tony/CT-rate/owl18/all5mm/features/masks/")), mp_
        img = _read(p, load_vol5)
        msk = _read(mp_, lambda q: (lambda m: (np.asanyarray(m.dataobj).astype(np.uint8), m.affine, m.header.get_zooms()))(nib.load(str(q))))
        lab, maff, mz = msk
        zooms = np.array(img.header.get_zooms()[:3], float)
        assert abs(zooms[2] - 5.0) < 1e-3, f"image not 5 mm: {zooms}"
        assert abs(float(mz[2]) - 5.0) < 1e-3, f"mask not 5 mm: {mz}"
        assert nib.aff2axcodes(img.affine) == ("R", "A", "S"), nib.aff2axcodes(img.affine)
        assert lab.shape == img.shape and np.allclose(maff, img.affine, atol=1e-3), "mask grid != vol5 grid"
        lab[(lab < 10) | (lab > 14)] = 0
        lo, hi = [], []
        for ax in range(3):
            a = np.nonzero(lab.any(axis=tuple(i for i in range(3) if i != ax)))[0]
            lo.append(int(a[0])); hi.append(int(a[-1]))
        mxy = [int(np.ceil(70 / zooms[i])) for i in range(2)]
        sx = slice(max(lo[0] - mxy[0], 0), hi[0] + mxy[0] + 1); sy = slice(max(lo[1] - mxy[1], 0), hi[1] + mxy[1] + 1)
        sz = slice(lo[2], hi[2] + 1)
        hu = np.asarray(img.dataobj)[sx, sy, sz].astype(np.float32)
        lab = lab[sx, sy, sz]
        del img, msk
        X, Y, Z = hu.shape
        lung = lab > 0
        st2 = ndi.generate_binary_structure(2, 1)
        ler = np.zeros_like(lung)
        for k in range(Z):
            if lung[:, :, k].any():
                ler[:, :, k] = ndi.binary_erosion(lung[:, :, k], st2, iterations=2)
        ymm = (np.arange(Y) - Y / 2.0) * zooms[1]
        zmm = (np.arange(Z) - Z / 2.0) * zooms[2]
        coef, ncell = fit_trend(hu, ler, ymm, zmm)
        R = hu - trend_map(coef, ymm, zmm)[None, :, :]
        del hu
        rl = R[ler]
        med_res = float(np.median(rl)); mad_res = float(np.median(np.abs(rl - med_res)))
        # resample per slab: fine 0.75 mm and coarse 2.0 mm
        ff = (zooms[0] / SPF, zooms[1] / SPF); fc = (zooms[0] / SPC, zooms[1] / SPC)
        Xf, Yf = int(round(X * ff[0])), int(round(Y * ff[1])); Xc, Yc = int(round(X * fc[0])), int(round(Y * fc[1]))
        Rf = np.empty((Z, Xf, Yf), np.uint8); Lf = np.zeros((Z, Xf, Yf), np.uint8); Ef = np.zeros((Z, Xf, Yf), bool)
        Rc = np.empty((Z, Xc, Yc), np.uint8)
        sig = [max(0.0, 0.4 * (SPC / zooms[i] - 1)) for i in range(2)]

        def q(a):
            return (np.clip((a - W0) * (255.0 / (W1 - W0)), 0, 255) + 0.5).astype(np.uint8)
        for k in range(Z):
            r = R[:, :, k]
            lk = lung[:, :, k]
            r = np.where(ndi.binary_dilation(lk, st2, iterations=2), r, W1)
            Rf[k] = q(ndi.zoom(r, (Xf / X, Yf / Y), order=1, grid_mode=True, mode="nearest"))
            Lf[k] = ndi.zoom(lab[:, :, k], (Xf / X, Yf / Y), order=0, grid_mode=True, mode="nearest")
            Ef[k] = ndi.zoom(ler[:, :, k].astype(np.uint8), (Xf / X, Yf / Y), order=0, grid_mode=True, mode="nearest") > 0
            rs = ndi.gaussian_filter(r, sig) if max(sig) > 0 else r
            Rc[k] = q(ndi.zoom(rs, (Xc / X, Yc / Y), order=1, grid_mode=True, mode="nearest"))
        del R
        g = max(int(round(GRID_MM / SPF)), 1)
        cand = []
        lz = [k for k in range(Z) if Ef[k].any()]
        for k in lz:
            if k == 0 or k == Z - 1:
                continue
            d = ndi.distance_transform_edt(Lf[k] > 0) * SPF
            sel = Ef[k] & (d >= DEPTH_MM)
            sel[(np.arange(Xf) % g != 0), :] = False
            sel[:, (np.arange(Yf) % g != 0)] = False
            xx, yy = np.nonzero(sel)
            for x, y in zip(xx, yy):
                cand.append((k, x, y, Lf[k, x, y], d[x, y]))
        cand = np.array(cand, np.float64)
        nc = len(cand)
        assert nc >= 16, f"too few candidates {nc}"
        rng = np.random.default_rng(zlib.crc32(vol.encode()))
        pick = rng.choice(nc, NI, replace=False) if nc >= NI else np.r_[np.arange(nc), rng.choice(nc, NI - nc, replace=True)]
        pick = pick[np.lexsort((cand[pick, 2], cand[pick, 1], cand[pick, 0]))]
        h = PS // 2
        Rfp = np.pad(Rf, ((0, 0), (h, h), (h, h)), constant_values=255)
        Rcp = np.pad(Rc, ((0, 0), (h, h), (h, h)), constant_values=255)
        out = np.empty((NI, 3, PS, PS), np.uint8)
        for i, j in enumerate(pick):
            k, x, y = int(cand[j, 0]), int(cand[j, 1]), int(cand[j, 2])
            out[i, 0] = Rfp[k, x:x + PS, y:y + PS]
            out[i, 1] = ((Rfp[k - 1, x:x + PS, y:y + PS].astype(np.uint16) + Rfp[k + 1, x:x + PS, y:y + PS] + 1) // 2).astype(np.uint8)
            xc, yc = int(round(x * SPF / SPC)), int(round(y * SPF / SPC))
            xc = min(max(xc, 0), Xc - 1); yc = min(max(yc, 0), Yc - 1)
            out[i, 2] = Rcp[k, xc:xc + PS, yc:yc + PS]
        lzs = np.nonzero(lung.any((0, 1)))[0]
        zf = (cand[pick, 0] - lzs[0]) / max(lzs[-1] - lzs[0], 1)
        ylung = np.nonzero(lung.any((0, 2)))[0]
        yf = (cand[pick, 2] * SPF / zooms[1] - ylung[0]) / max(ylung[-1] - ylung[0], 1)
        if keep:
            return out
        np.save(str(fp) + ".tmp.npy", out); os.replace(str(fp) + ".tmp.npy", fp)
        np.savez(fm, slab=cand[pick, 0].astype(np.int16), cx=cand[pick, 1].astype(np.int16), cy=cand[pick, 2].astype(np.int16),
                 lobe=cand[pick, 3].astype(np.uint8), depth_mm=cand[pick, 4].astype(np.float32), z_frac=zf.astype(np.float32),
                 y_frac=yf.astype(np.float32), n_cand=nc, coef=coef, n_cell=ncell, med_res=med_res, mad_res=mad_res,
                 zooms=zooms, mask_zooms=np.array(mz[:3], float), src_img=str(p), src_mask=str(mp_), host=C.HOST)
        return vol, "ok", time.time() - t0
    except Exception as e:
        return vol, f"fail {type(e).__name__}: {e}", time.time() - t0


def main():
    if sys.argv[1] == "smoke":
        init()
        ids = [l for l in open(sys.argv[2]).read().split() if l][:4]
        for v in ids:
            r = one(v)
            print(r, flush=True)
        json.dump(C.opened_dirs(), open(Path(C.ROOT) / f"logs/opened_dirs_smoke_{C.HOST}.json", "w"), indent=1)
        return
    ids = [l for l in open(sys.argv[1]).read().split() if l]
    nw = int(sys.argv[2])
    tag = Path(sys.argv[1]).stem
    (WK / "patches").mkdir(parents=True, exist_ok=True); (WK / "meta").mkdir(parents=True, exist_ok=True)
    log = open(Path(C.ROOT) / f"logs/extract_{tag}_{C.HOST}.log", "a")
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
    J = dict(tag=tag, host=C.HOST, n=len(ids), n_ok=len(ts), fails=fails, sec=time.time() - t, workers=nw,
             case_sec_mean=float(np.mean(ts)) if ts else None)
    json.dump(J, open(Path(C.ROOT) / f"logs/extract_{tag}_{C.HOST}.done", "w"), indent=1)
    print(J)


if __name__ == "__main__":
    main()
