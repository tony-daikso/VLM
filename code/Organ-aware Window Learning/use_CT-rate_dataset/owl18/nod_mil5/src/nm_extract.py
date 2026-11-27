#!/usr/bin/env python3
"""nod_mil5 step 1 (CPU): per-case 5 mm lung crop volume for on-the-fly 2.5D patch MIL.

Per case (from the 5 mm image + 5 mm TS lobe mask only, see nm_common.load_case):
  crop   = 5 mm lung bbox (lobes 10-14) + 10 mm in-plane margin; z = lung slabs + 1 neighbour slab each side
           (z stays 5 mm; out-of-volume neighbour slabs padded with -1024 HU)
  resample in-plane to 0.70 mm (image linear, lung mask nearest; scipy zoom grid_mode, as fib5)
  work/crops/<id>.npy   int16 (S, X, Y) HU (S = slabs, X/Y = RAS x/y at 0.7 mm), uncompressed (memmap-able)
  work/meta/<id>.npz    patch grid (top-left s, x0, y0; 64 px, stride 32, lung fraction >= .2 on the centre slab),
                        lung mask (packbits), crop box, zoom factors, lung bbox (vol5 index), sizes, timings, sources
usage: nm_extract.py <ids_file> <workers>"""
import json
import os
import socket
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nm_common as C  # noqa: E402

WK = f"{C.ROOT}/work"


def init():
    os.nice(10)
    os.environ["OMP_NUM_THREADS"] = "1"


def one(vol):
    from scipy import ndimage as ndi
    import blosc2
    t0 = time.time()
    fc, fm = f"{WK}/crops/{vol}.npy", f"{WK}/meta/{vol}.npz"
    if os.path.exists(fc) and os.path.exists(fm):
        return vol, "skip", {}, sorted(C.OPENED)
    if os.path.exists(f"{C.ROOT}/logs/STOP_extract"):
        return vol, "STOP", {}, sorted(C.OPENED)
    try:
        h, lab, aff, px, canon = C.load_case(vol)
        t1 = time.time()
        lung = (lab >= 10) & (lab <= 14)
        del lab
        if not lung.any():
            raise ValueError("no lung in 5 mm TS mask")
        lo, hi = [], []
        for ax in range(3):
            a = np.nonzero(lung.any(axis=tuple(i for i in range(3) if i != ax)))[0]
            lo.append(int(a[0])); hi.append(int(a[-1]))
        mxy = [int(np.ceil(C.MARGIN_MM / px[i])) for i in range(2)]
        xs = slice(max(lo[0] - mxy[0], 0), min(hi[0] + mxy[0] + 1, h.shape[0]))
        ys = slice(max(lo[1] - mxy[1], 0), min(hi[1] + mxy[1] + 1, h.shape[1]))
        zidx = np.arange(lo[2] - 1, hi[2] + 2)
        zin = (zidx >= 0) & (zidx < h.shape[2])
        S = len(zidx)
        slabs = np.full((S, xs.stop - xs.start, ys.stop - ys.start), C.PAD_HU, np.float32)
        lsl = np.zeros(slabs.shape, np.uint8)
        slabs[zin] = np.moveaxis(h[xs, ys][:, :, zidx[zin]].astype(np.float32), 2, 0)
        lsl[zin] = np.moveaxis(lung[xs, ys][:, :, zidx[zin]], 2, 0)
        lsl[0] = 0; lsl[-1] = 0
        del h, lung
        X1, Y1 = int(round(slabs.shape[1] * px[0] / C.SP)), int(round(slabs.shape[2] * px[1] / C.SP))
        zf = (X1 / slabs.shape[1], Y1 / slabs.shape[2])
        R = np.empty((S, X1, Y1), np.int16); Lb = np.empty((S, X1, Y1), bool)
        for s in range(S):
            R[s] = np.clip(np.rint(ndi.zoom(slabs[s], zf, order=1, grid_mode=True, mode="nearest")), -1024, 3071)
            Lb[s] = ndi.zoom(lsl[s], zf, order=0, grid_mode=True, mode="nearest") > 0
        del slabs, lsl
        t2 = time.time()
        G, fr = C.grid(Lb)
        cover = np.zeros(Lb.shape, bool)
        for s, x0, y0 in G:
            cover[s, x0:x0 + C.PS, y0:y0 + C.PS] = True
        lung_cov = float((cover & Lb).sum() / max(Lb.sum(), 1))
        t3 = time.time()
        np.save(fc + ".tmp.npy", R); os.replace(fc + ".tmp.npy", fc)
        b_i16 = len(blosc2.pack_array2(R, cparams=dict(codec=blosc2.Codec.ZSTD, clevel=5, filters=[blosc2.Filter.SHUFFLE])))
        W = (np.clip((R.astype(np.float32) - C.HU0) * (255.0 / (C.HU1 - C.HU0)), 0, 255) + 0.5).astype(np.uint8)
        b_u8 = len(blosc2.pack_array2(W, cparams=dict(codec=blosc2.Codec.ZSTD, clevel=5, filters=[blosc2.Filter.SHUFFLE])))
        info = dict(S=S, X=X1, Y=Y1, n_patch=len(G), n_lung_slab=int(Lb[1:-1].any((1, 2)).sum()), lung_cov=lung_cov,
                    mb_npy=os.path.getsize(fc) / 1e6, mb_blosc_i16=b_i16 / 1e6, mb_blosc_u8=b_u8 / 1e6,
                    px_vol5=float(px[0]), canon=canon, t_load=t1 - t0, t_resample=t2 - t1, t_grid=t3 - t2)
        np.savez(fm + ".tmp.npz", grid=G.astype(np.int16), frac=fr.astype(np.float16), lung_pack=np.packbits(Lb.ravel()),
                 shape=np.array(Lb.shape), crop=np.array([xs.start, xs.stop, ys.start, ys.stop, zidx[0], zidx[-1]]),
                 zf=np.array(zf), lung_lo=np.array(lo), lung_hi=np.array(hi), px_vol5=px, affine_vol5=aff,
                 info=json.dumps(info), src=json.dumps(dict(vol5=C.vol5_path(vol), mask=f"{C.MASK}/{vol}.nii.gz",
                                                             check="z voxel 5.0 mm asserted; mask shape+affine == vol5")))
        os.replace(fm + ".tmp.npz", fm)
        info["t_total"] = time.time() - t0
        return vol, "ok", info, sorted(C.OPENED)
    except Exception as e:  # noqa: BLE001
        if isinstance(e, PermissionError):
            raise
        return vol, f"fail {type(e).__name__}: {e}", {"t_total": time.time() - t0}, sorted(C.OPENED)


def main(ids_file, nw):
    import pandas as pd
    ids = [l.strip() for l in open(ids_file) if l.strip()]
    host = socket.gethostname()
    log = open(f"{C.ROOT}/logs/extract_progress.txt", "a")
    t = time.time(); rows = []; fails = []; dirs = set()
    with Pool(nw, initializer=init, maxtasksperchild=50) as p:
        for k, r in enumerate(p.imap_unordered(one, ids, chunksize=2), 1):
            dirs.update(r[3])
            if r[1] == "ok":
                rows.append(dict(volume=r[0], **r[2]))
            elif r[1] not in ("skip", "STOP"):
                fails.append(r[:2])
            if k % 50 == 0 or k == len(ids):
                log.write(f"{time.strftime('%m-%d %H:%M:%S')} {k}/{len(ids)} ok {len(rows)} fails {len(fails)} wall "
                          f"{(time.time() - t) / k:.2f} s/case\n"); log.flush()
    wall = time.time() - t
    D = pd.DataFrame(rows)
    D.to_csv(f"{C.ROOT}/tables/extract_stats.csv", index=False, mode="a", header=not os.path.exists(f"{C.ROOT}/tables/extract_stats.csv"))
    dirs.update(C.OPENED)
    J = dict(host=host, ids_file=ids_file, n=len(ids), n_ok=len(rows), fails=fails, wall_sec=round(wall), workers=nw,
             data_dirs_opened=sorted(d for d in dirs if not d.startswith(WK)), forbidden_patterns=C.FORBID)
    json.dump(J, open(f"{C.ROOT}/logs/extract_{os.path.basename(ids_file)}.done", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in J.items() if k != "fails"}, ensure_ascii=False), "fails:", fails[:20])


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
