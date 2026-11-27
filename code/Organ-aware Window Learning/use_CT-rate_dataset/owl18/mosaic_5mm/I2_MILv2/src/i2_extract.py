#!/usr/bin/env python3
"""I2_MILv2 step 1 (CPU, Spark, nice 10): re-read the SIMULATED 5 mm volume + 5 mm TS mask and, at the SAME 128 instance positions
F_MIL picked (F_MIL/work/meta/<id>.npz slab/cx/cy), produce
  (B1) patches_pw/<id>.npy uint8 [128,3,64,64]: same 3 channels / window / non-lung=255 as v1, but the per-case LINEAR trend
       a+b*y+d*z is replaced by a NON-LINEAR per-slab piecewise median profile: on each slab, eroded-lung AERATED voxels
       (HU -1000..-400) are split into NQ=6 antero-posterior quantile bins of y; bin medians at the bins' median y are linearly
       interpolated (flat beyond the ends) -> P_k(y); residual = HU - P_k(y).  Slabs with < 300 aerated voxels fall back to the
       v1 linear trend.
  (B2/C flags) inst/<id>.npz per instance:
       post_dist_mm : in-slab distance from the instance centre to the lung-mask exterior walking POSTERIOR (RAS: -y index)
                      -> dorsal subpleural instance = post_dist_mm < 15.
       med12_hu     : median RAW HU of in-mask pixels in the central 12 mm box (fine 0.75 mm grid)  -> dense = med12 > -300
       frac48_dense : fraction of in-mask pixels with raw HU > -300 in the whole 48 mm fine patch (reported, not a rule)
INPUT asserts per case (as F): z == 5.0 mm (image and mask), RAS, mask grid == vol5 grid, mask path under the 5 mm mask roots,
train_ ids only.  smoke mode also re-creates the v1 patches with the v1 linear trend and asserts byte equality with F_MIL/work/patches
(proves the geometry is identical).
usage: python i2_extract.py <ids_file> <workers> | smoke <ids_file>"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i2_common as C  # noqa: E402

C.guard()
WK = Path(C.ROOT) / "work"
FWK = Path(C.FROOT) / "work"
NI, PS = 128, 64
SPF, SPC = 0.75, 2.0
W0, W1 = -250.0, 250.0
NQ = 6
SMOKE = False


def init():
    os.nice(10)
    C.guard()
    sys.path.insert(0, C.A5 + "/src")


def fit_trend(hu, ler, ymm, zmm):          # == F_MIL f_extract.fit_trend (v1)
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


def piecewise_profile(hu, ler, lin):
    """(Y, Z) per-slab piecewise-linear median profile over AP quantile bins; fallback column = v1 linear trend."""
    Y, Z = hu.shape[1], hu.shape[2]
    P = lin.copy(); nfb = 0; dv = []
    yidx = np.arange(Y, dtype=np.float64)
    for k in range(Z):
        m = ler[:, :, k] & (hu[:, :, k] > -1000) & (hu[:, :, k] < -400)
        if m.sum() < 300:
            nfb += 1; continue
        yy = np.broadcast_to(yidx[None, :], m.shape)[m]; v = hu[:, :, k][m]
        edges = np.quantile(yy, np.linspace(0, 1, NQ + 1))
        b = np.clip(np.searchsorted(edges, yy, side="right") - 1, 0, NQ - 1)
        cs, ms = [], []
        for j in range(NQ):
            s = b == j
            if s.sum() >= 30:
                cs.append(np.median(yy[s])); ms.append(np.median(v[s]))
        if len(cs) < 2:
            nfb += 1; continue
        cs = np.array(cs); ms = np.array(ms); o = np.argsort(cs, kind="mergesort")
        P[:, k] = np.interp(yidx, cs[o], ms[o])
        dv.append(ms[o][0] - ms[o][-1])           # dorsal (low y) minus ventral median HU
    return P, nfb, (float(np.median(dv)) if dv else float("nan"))


def one(vol):
    import nibabel as nib
    from scipy import ndimage as ndi
    from a5_prep import load_vol5
    t0 = time.time()
    fp, fi = WK / "patches_pw" / f"{vol}.npy", WK / "inst" / f"{vol}.npz"
    if fp.exists() and fi.exists() and not SMOKE:
        return vol, "skip", 0.0
    if (Path(C.ROOT) / "logs/STOP_extract").exists():
        return vol, "STOP", 0.0
    try:
        assert vol.startswith("train_"), vol
        fm = np.load(FWK / "meta" / f"{vol}.npz")
        p = Path(C.VOL5) / f"{vol}.npz"
        if not p.exists():
            p = Path(C.VOL5) / f"{vol}.nii.gz"
        mp_ = Path(C.MASKS) / f"{vol}.nii.gz"
        assert str(mp_).startswith(C.OK_MASK), mp_
        assert os.path.basename(str(fm["src_img"])) == p.name and os.path.basename(str(fm["src_mask"])) == mp_.name
        img = load_vol5(p)
        m_ = nib.load(str(mp_)); lab = np.asanyarray(m_.dataobj).astype(np.uint8); maff = m_.affine; mz = m_.header.get_zooms()
        zooms = np.array(img.header.get_zooms()[:3], float)
        assert abs(zooms[2] - 5.0) < 1e-3, f"image not 5 mm: {zooms}"
        assert abs(float(mz[2]) - 5.0) < 1e-3, f"mask not 5 mm: {mz}"
        assert np.allclose(zooms, fm["zooms"], atol=1e-4), "zooms differ from F meta"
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
        del img, m_
        X, Y, Z = hu.shape
        lung = lab > 0
        st2 = ndi.generate_binary_structure(2, 1)
        ler = np.zeros_like(lung)
        for k in range(Z):
            if lung[:, :, k].any():
                ler[:, :, k] = ndi.binary_erosion(lung[:, :, k], st2, iterations=2)
        ymm = (np.arange(Y) - Y / 2.0) * zooms[1]
        zmm = (np.arange(Z) - Z / 2.0) * zooms[2]
        coef, _ = fit_trend(hu, ler, ymm, zmm)
        assert np.allclose(coef, fm["coef"], rtol=1e-4, atol=1e-3), ("trend coef differs from F meta", coef, fm["coef"])
        lin = trend_map(coef, ymm, zmm)
        Ppw, nfb, dv = piecewise_profile(hu, ler, lin)
        ff = (zooms[0] / SPF, zooms[1] / SPF); fc = (zooms[0] / SPC, zooms[1] / SPC)
        Xf, Yf = int(round(X * ff[0])), int(round(Y * ff[1])); Xc, Yc = int(round(X * fc[0])), int(round(Y * fc[1]))
        sig = [max(0.0, 0.4 * (SPC / zooms[i] - 1)) for i in range(2)]

        def q(a):
            return (np.clip((a - W0) * (255.0 / (W1 - W0)), 0, 255) + 0.5).astype(np.uint8)
        TR = {"pw": Ppw}
        if SMOKE:
            TR["v1"] = lin
        Rf = {k_: np.empty((Z, Xf, Yf), np.uint8) for k_ in TR}; Rc = {k_: np.empty((Z, Xc, Yc), np.uint8) for k_ in TR}
        Lf = np.zeros((Z, Xf, Yf), np.uint8); Hf = np.empty((Z, Xf, Yf), np.float32)
        for k in range(Z):
            lk = lung[:, :, k]
            dil = ndi.binary_dilation(lk, st2, iterations=2)
            for nm, P in TR.items():
                r = np.where(dil, hu[:, :, k] - P[None, :, k], W1)
                Rf[nm][k] = q(ndi.zoom(r, (Xf / X, Yf / Y), order=1, grid_mode=True, mode="nearest"))
                rs = ndi.gaussian_filter(r, sig) if max(sig) > 0 else r
                Rc[nm][k] = q(ndi.zoom(rs, (Xc / X, Yc / Y), order=1, grid_mode=True, mode="nearest"))
            Lf[k] = ndi.zoom(lab[:, :, k], (Xf / X, Yf / Y), order=0, grid_mode=True, mode="nearest")
            Hf[k] = ndi.zoom(hu[:, :, k], (Xf / X, Yf / Y), order=1, grid_mode=True, mode="nearest")
        del hu
        sl, cx, cy = fm["slab"].astype(int), fm["cx"].astype(int), fm["cy"].astype(int)
        h = PS // 2
        out = {}
        for nm in TR:
            Rfp = np.pad(Rf[nm], ((0, 0), (h, h), (h, h)), constant_values=255)
            Rcp = np.pad(Rc[nm], ((0, 0), (h, h), (h, h)), constant_values=255)
            o = np.empty((NI, 3, PS, PS), np.uint8)
            for i in range(NI):
                k, x, y = sl[i], cx[i], cy[i]
                o[i, 0] = Rfp[k, x:x + PS, y:y + PS]
                o[i, 1] = ((Rfp[k - 1, x:x + PS, y:y + PS].astype(np.uint16) + Rfp[k + 1, x:x + PS, y:y + PS] + 1) // 2).astype(np.uint8)
                xc, yc = int(round(x * SPF / SPC)), int(round(y * SPF / SPC))
                xc = min(max(xc, 0), Xc - 1); yc = min(max(yc, 0), Yc - 1)
                o[i, 2] = Rcp[k, xc:xc + PS, yc:yc + PS]
            out[nm] = o
        post = np.empty(NI, np.float32); med12 = np.empty(NI, np.float32); f48 = np.empty(NI, np.float32)
        for i in range(NI):
            k, x, y = sl[i], cx[i], cy[i]
            assert Lf[k, x, y] > 0, "instance centre outside 5 mm lung mask"
            col = Lf[k, x, :y + 1] > 0
            z0 = np.nonzero(~col)[0]
            post[i] = (y - (z0[-1] if len(z0) else -1)) * SPF
            b = slice(max(x - 8, 0), x + 8), slice(max(y - 8, 0), y + 8)
            mm = Lf[k][b] > 0
            med12[i] = np.median(Hf[k][b][mm])
            b = slice(max(x - h, 0), x + h), slice(max(y - h, 0), y + h)
            mm = Lf[k][b] > 0
            f48[i] = (Hf[k][b][mm] > -300).mean()
        res = dict(post_dist_mm=post, med12_hu=med12, frac48_dense=f48, pw_nfallback=nfb, pw_nslab=Z, pw_dv_median=dv,
                   zooms=zooms, mask_zooms=np.array(mz[:3], float), src_img=str(p), src_mask=str(mp_), host=C.HOST, nq=NQ)
        if SMOKE:
            ref = np.load(FWK / "patches" / f"{vol}.npy")
            res["v1_equal"] = bool((ref == out["v1"]).all()); res["v1_maxdiff"] = int(np.abs(ref.astype(int) - out["v1"]).max())
            res["pw_vs_v1_meanabs"] = float(np.abs(out["pw"].astype(int) - ref).mean())
            return vol, "smoke", res
        np.save(str(fp) + ".tmp.npy", out["pw"]); os.replace(str(fp) + ".tmp.npy", fp)
        np.savez(str(fi) + ".tmp.npz", **res); os.replace(str(fi) + ".tmp.npz", fi)
        return vol, "ok", time.time() - t0
    except Exception as e:
        return vol, f"fail {type(e).__name__}: {e}", time.time() - t0


def main():
    global SMOKE
    if sys.argv[1] == "smoke":
        SMOKE = True
        init()
        ids = [l for l in open(sys.argv[2]).read().split() if l][:int(sys.argv[3]) if len(sys.argv) > 3 else 4]
        R = []
        for v in ids:
            r = one(v)
            if r[1] == "smoke":
                d = r[2]
                R.append(dict(volume=v, v1_equal=d["v1_equal"], v1_maxdiff=d["v1_maxdiff"], pw_vs_v1=d["pw_vs_v1_meanabs"],
                              nfb=d["pw_nfallback"], nslab=d["pw_nslab"], dv=d["pw_dv_median"],
                              dorsal15=float((d["post_dist_mm"] < 15).mean()), dense=float((d["med12_hu"] > -300).mean())))
            else:
                R.append(dict(volume=v, status=r[1]))
            print(R[-1], flush=True)
        json.dump(dict(rows=R, opened=C.opened_dirs()), open(Path(C.ROOT) / f"logs/smoke_{C.HOST}.json", "w"), indent=1, default=str)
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
            if k % 200 == 0 or k == len(ids):
                log.write(f"{time.strftime('%m-%d %H:%M:%S')} {tag} {k}/{len(ids)} fails {len(fails)} wall {(time.time() - t) / k:.2f} s/case last={r[:2]}\n")
                log.flush()
    J = dict(tag=tag, host=C.HOST, n=len(ids), n_ok=len(ts), fails=fails, sec=time.time() - t, workers=nw,
             case_sec_mean=float(np.mean(ts)) if ts else None, opened=C.opened_dirs())
    json.dump(J, open(Path(C.ROOT) / f"logs/extract_{tag}_{C.HOST}.done", "w"), indent=1)
    print(J)


if __name__ == "__main__":
    main()
