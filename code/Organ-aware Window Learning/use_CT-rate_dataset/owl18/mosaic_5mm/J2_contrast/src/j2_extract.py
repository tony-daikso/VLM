#!/usr/bin/env python3
"""J2_contrast step 1 (CPU, nice 10): CONTRAST-type instances for mosaic attenuation, from the SIMULATED 5 mm volume only.

Mosaic attenuation = adjacent lobules of different density (low-attenuation lobules next to normal / denser parenchyma).  v1
(F_MIL) shows the network residual HU at fixed windows; J2 makes the RELATIVE density explicit / widens the field of view.

INPUT (pure 5 mm; asserted per case, identical to F_MIL f_extract.py):
  image : all5mm vol5/<id> via all5mm/src/a5_prep.load_vol5 (5.0 mm slabs, RAS).  assert z 5.0 mm, RAS.
  mask  : 5 mm TotalSegmentator total run ON vol5 (all5mm/features/masks; Spark md5-identical copy nod5/masks5), lobes 10-14.
          assert mask grid == vol5 grid, mask z 5.0 mm, mask path under the 5 mm mask roots.
  (CT-rate: every image / mask read under flock(owl18/hdd.lock).)
COMMON (copied verbatim from F_MIL f_extract.py v1): crop, eroded lung, Huber-IRLS aerated-lung trend a+b*y+d*z, residual R,
  fine 0.75 mm / coarse 2.0 mm per-slab resampling, candidate grid (15 mm, depth >= 6 mm), 128 picks with seed crc32(id).
  LINEAGE ASSERT: the re-derived picks (slab, cx, cy) must equal F_MIL work/meta/<id>.npz, and channel 0 of the C patch must be
  byte-identical to channel 0 of F_MIL work/patches/<id>.npy (when the F files exist).
NEW
  contrast map C (per slab, native in-plane grid): parenchyma weight w = eroded lung & R < +150 HU (vessels / walls excluded);
     S = G_2mm(R w) / G_2mm(w)        (lobular-scale parenchymal density)
     Ref = G_12mm(R w) / G_12mm(w)    (same-region reference density, ~ several lobules)
     C = S - Ref inside the lung (2 px dilated), 0 outside.  window [-80, +80] HU -> uint8 (128 = 0, 0.63 HU / level).
     -> C < 0 = lobule darker than its neighbourhood (the R_p5 / regional-residual signal of group B, made pixelwise).
  variant C ("contrast channels", v1 geometry, 128 x 3 x 64 x 64):
     ch0 R fine 0.75 mm/px slab k (== v1 ch0), ch1 C fine 0.75 mm/px slab k, ch2 C coarse 2.0 mm/px slab k (128 mm FOV).
  variant W ("wide", 48 x 3 x 96 x 96): 48 of the 128 v1 positions chosen by farthest-point sampling in mm (coverage),
     ch0 R 1.25 mm/px slab k (120 mm FOV: many lobules side by side), ch1 R 1.25 mm/px mean(k-1, k+1), ch2 R 3.0 mm/px slab k
     (288 mm FOV, whole hemithorax regional pattern).  Gaussian pre-filter before down-sampling as v1 coarse.
OUT: work/patches_C/<id>.npy uint8 [128,3,64,64]; work/patches_W/<id>.npy uint8 [48,3,96,96]; work/meta/<id>.npz
usage: python j2_extract.py <ids_file> <workers> | smoke <ids_file>
test_locked / official valid never opened (only train_ ids; asserted)."""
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
import j2_common as C  # noqa: E402

C.guard()
WK = Path(C.ROOT) / "work"
FW = Path(C.FROOT) / "work"
NI, PS = 128, 64
SPF, SPC = 0.75, 2.0
W0, W1 = -250.0, 250.0
GRID_MM, DEPTH_MM = 15.0, 6.0
# new
NW, PSW, SPW, SPW3 = 48, 96, 1.25, 3.0
CW = 80.0
SIG_S, SIG_REF, VESSEL = 2.0, 12.0, 150.0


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


def fit_trend(hu, ler, ymm, zmm):   # verbatim F_MIL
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
    tr = (coef[0] + coef[1] * ymm / 100.0)[:, None] + (coef[2] * zmm / 100.0)[None, :]
    return np.clip(tr, coef[3], coef[4])


def q(a):
    return (np.clip((a - W0) * (255.0 / (W1 - W0)), 0, 255) + 0.5).astype(np.uint8)


def qc(a):
    return (np.clip(a * (127.0 / CW) + 128.0, 0, 255) + 0.5).astype(np.uint8)


def fps(P, n):
    """deterministic farthest-point sampling of n rows of P (mm coords); start = point nearest the centroid."""
    sel = [int(np.argmin(((P - P.mean(0)) ** 2).sum(1)))]
    d = ((P - P[sel[0]]) ** 2).sum(1)
    for _ in range(n - 1):
        j = int(np.argmax(d)); sel.append(j)
        d = np.minimum(d, ((P - P[j]) ** 2).sum(1))
    return np.array(sel)


def one(vol, keep=False):
    import nibabel as nib
    from scipy import ndimage as ndi
    from a5_prep import load_vol5
    t0 = time.time()
    fc_, fw_, fm = WK / "patches_C" / f"{vol}.npy", WK / "patches_W" / f"{vol}.npy", WK / "meta" / f"{vol}.npz"
    if fc_.exists() and fw_.exists() and fm.exists() and not keep:
        return vol, "skip", 0.0
    if (Path(C.ROOT) / "logs/STOP_extract").exists():
        return vol, "STOP", 0.0
    try:
        assert vol.startswith("train_"), vol
        p = Path(C.VOL5) / f"{vol}.npz"
        if not p.exists():
            p = Path(C.VOL5) / f"{vol}.nii.gz"
        mp_ = Path(C.MASKS) / f"{vol}.nii.gz"
        assert str(p).startswith(C.OK_IMG), p
        assert str(mp_).startswith(C.OK_MASK), mp_
        img = _read(p, load_vol5)
        msk = _read(mp_, lambda q_: (lambda m: (np.asanyarray(m.dataobj).astype(np.uint8), m.affine, m.header.get_zooms()))(nib.load(str(q_))))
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
        ff = (zooms[0] / SPF, zooms[1] / SPF); fcz = (zooms[0] / SPC, zooms[1] / SPC)
        Xf, Yf = int(round(X * ff[0])), int(round(Y * ff[1])); Xc, Yc = int(round(X * fcz[0])), int(round(Y * fcz[1]))
        Xw, Yw = int(round(X * zooms[0] / SPW)), int(round(Y * zooms[1] / SPW))
        X3, Y3 = int(round(X * zooms[0] / SPW3)), int(round(Y * zooms[1] / SPW3))
        Rf = np.empty((Z, Xf, Yf), np.uint8); Lf = np.zeros((Z, Xf, Yf), np.uint8); Ef = np.zeros((Z, Xf, Yf), bool)
        Cf = np.full((Z, Xf, Yf), 128, np.uint8); Cc = np.full((Z, Xc, Yc), 128, np.uint8)
        Rw = np.empty((Z, Xw, Yw), np.uint8); R3 = np.empty((Z, X3, Y3), np.uint8)
        sig = [max(0.0, 0.4 * (SPC / zooms[i] - 1)) for i in range(2)]
        sigw = [max(0.0, 0.4 * (SPW / zooms[i] - 1)) for i in range(2)]
        sig3 = [max(0.0, 0.4 * (SPW3 / zooms[i] - 1)) for i in range(2)]
        ss = [SIG_S / zooms[i] for i in range(2)]; sr = [SIG_REF / zooms[i] for i in range(2)]
        cstat = []
        for k in range(Z):
            r0 = R[:, :, k]
            lk = lung[:, :, k]
            dl = ndi.binary_dilation(lk, st2, iterations=2)
            r = np.where(dl, r0, W1)
            Rf[k] = q(ndi.zoom(r, (Xf / X, Yf / Y), order=1, grid_mode=True, mode="nearest"))
            Lf[k] = ndi.zoom(lab[:, :, k], (Xf / X, Yf / Y), order=0, grid_mode=True, mode="nearest")
            Ef[k] = ndi.zoom(ler[:, :, k].astype(np.uint8), (Xf / X, Yf / Y), order=0, grid_mode=True, mode="nearest") > 0
            rs = ndi.gaussian_filter(r, sig) if max(sig) > 0 else r
            # (v1 Rc not needed for J2: coarse channel of C is the contrast map)
            rw = ndi.gaussian_filter(r, sigw) if max(sigw) > 0 else r
            Rw[k] = q(ndi.zoom(rw, (Xw / X, Yw / Y), order=1, grid_mode=True, mode="nearest"))
            r3 = ndi.gaussian_filter(r, sig3) if max(sig3) > 0 else r
            R3[k] = q(ndi.zoom(r3, (X3 / X, Y3 / Y), order=1, grid_mode=True, mode="nearest"))
            del rs
            # contrast map
            w = (ler[:, :, k] & (r0 < VESSEL)).astype(np.float32)
            if w.sum() >= 30:
                rw0 = np.where(w > 0, r0, 0.0).astype(np.float32)
                S = ndi.gaussian_filter(rw0, ss, mode="constant") / np.maximum(ndi.gaussian_filter(w, ss, mode="constant"), 1e-3)
                Gs = ndi.gaussian_filter(w, ss, mode="constant")
                Rf_ = ndi.gaussian_filter(rw0, sr, mode="constant") / np.maximum(ndi.gaussian_filter(w, sr, mode="constant"), 1e-3)
                cm = np.where(dl & (Gs > 0.05), S - Rf_, 0.0).astype(np.float32)
                vv = cm[ler[:, :, k]]
                cstat.append([k, float(np.percentile(vv, 5)), float(np.percentile(vv, 50)), float(np.percentile(vv, 95))])
                Cf[k] = qc(ndi.zoom(cm, (Xf / X, Yf / Y), order=1, grid_mode=True, mode="nearest"))
                cs = ndi.gaussian_filter(cm, sig) if max(sig) > 0 else cm
                Cc[k] = qc(ndi.zoom(cs, (Xc / X, Yc / Y), order=1, grid_mode=True, mode="nearest"))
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
        # ---- lineage assert vs F_MIL v1 positions
        pos_ok = -1
        fmeta = FW / "meta" / f"{vol}.npz"
        if fmeta.exists():
            fz = np.load(fmeta)
            pos_ok = int(np.array_equal(fz["slab"], cand[pick, 0].astype(np.int16)) and np.array_equal(fz["cx"], cand[pick, 1].astype(np.int16))
                         and np.array_equal(fz["cy"], cand[pick, 2].astype(np.int16)))
            assert pos_ok == 1, "instance positions differ from F_MIL v1 meta"
        h = PS // 2
        Rfp = np.pad(Rf, ((0, 0), (h, h), (h, h)), constant_values=255)
        Cfp = np.pad(Cf, ((0, 0), (h, h), (h, h)), constant_values=128)
        Ccp = np.pad(Cc, ((0, 0), (h, h), (h, h)), constant_values=128)
        outC = np.empty((NI, 3, PS, PS), np.uint8)
        for i, j in enumerate(pick):
            k, x, y = int(cand[j, 0]), int(cand[j, 1]), int(cand[j, 2])
            outC[i, 0] = Rfp[k, x:x + PS, y:y + PS]
            outC[i, 1] = Cfp[k, x:x + PS, y:y + PS]
            xc, yc = int(round(x * SPF / SPC)), int(round(y * SPF / SPC))
            xc = min(max(xc, 0), Xc - 1); yc = min(max(yc, 0), Yc - 1)
            outC[i, 2] = Ccp[k, xc:xc + PS, yc:yc + PS]
        ch0_ok = -1
        fpat = FW / "patches" / f"{vol}.npy"
        if fpat.exists():
            ch0_ok = int(np.array_equal(np.load(fpat, mmap_mode="r")[:, 0], outC[:, 0]))
            assert ch0_ok == 1, "C ch0 != F_MIL v1 ch0"
        # ---- wide variant
        Pmm = np.c_[cand[pick, 1] * SPF, cand[pick, 2] * SPF, cand[pick, 0] * zooms[2]]
        wsel = np.sort(fps(Pmm, NW))
        hw = PSW // 2
        Rwp = np.pad(Rw, ((0, 0), (hw, hw), (hw, hw)), constant_values=255)
        R3p = np.pad(R3, ((0, 0), (hw, hw), (hw, hw)), constant_values=255)
        outW = np.empty((NW, 3, PSW, PSW), np.uint8)
        for i, jj in enumerate(wsel):
            j = pick[jj]
            k, x, y = int(cand[j, 0]), int(cand[j, 1]), int(cand[j, 2])
            xw = min(max(int(round(x * SPF / SPW)), 0), Xw - 1); yw = min(max(int(round(y * SPF / SPW)), 0), Yw - 1)
            outW[i, 0] = Rwp[k, xw:xw + PSW, yw:yw + PSW]
            outW[i, 1] = ((Rwp[k - 1, xw:xw + PSW, yw:yw + PSW].astype(np.uint16) + Rwp[k + 1, xw:xw + PSW, yw:yw + PSW] + 1) // 2).astype(np.uint8)
            x3 = min(max(int(round(x * SPF / SPW3)), 0), X3 - 1); y3 = min(max(int(round(y * SPF / SPW3)), 0), Y3 - 1)
            outW[i, 2] = R3p[k, x3:x3 + PSW, y3:y3 + PSW]
        if keep:
            return outC, outW
        np.save(str(fc_) + ".tmp.npy", outC); os.replace(str(fc_) + ".tmp.npy", fc_)
        np.save(str(fw_) + ".tmp.npy", outW); os.replace(str(fw_) + ".tmp.npy", fw_)
        np.savez(fm, slab=cand[pick, 0].astype(np.int16), cx=cand[pick, 1].astype(np.int16), cy=cand[pick, 2].astype(np.int16),
                 w_idx=wsel.astype(np.int16), cstat=np.array(cstat, np.float32), coef=coef, n_cell=ncell, n_cand=nc,
                 pos_match_F=pos_ok, ch0_match_F=ch0_ok, zooms=zooms, mask_zooms=np.array(mz[:3], float), src_img=str(p),
                 src_mask=str(mp_), host=C.HOST)
        return vol, "ok", time.time() - t0
    except Exception as e:
        return vol, f"fail {type(e).__name__}: {e}", time.time() - t0


def main():
    for s in ("patches_C", "patches_W", "meta"):
        (WK / s).mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "smoke":
        init()
        ids = [l for l in open(sys.argv[2]).read().split() if l][:4]
        for v in ids:
            print(one(v), flush=True)
        json.dump(C.opened_dirs(), open(Path(C.ROOT) / f"logs/opened_dirs_smoke_{C.HOST}.json", "w"), indent=1)
        return
    ids = [l for l in open(sys.argv[1]).read().split() if l]
    nw = int(sys.argv[2])
    tag = Path(sys.argv[1]).stem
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
