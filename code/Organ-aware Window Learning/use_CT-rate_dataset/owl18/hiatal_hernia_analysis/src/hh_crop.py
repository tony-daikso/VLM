"""Hiatus crops for the local-CNN pilot: from ft_cache A (3 mm HU) + M3 (TS mask), a 40 x 48 x 48 voxel box (120 mm SI x
144 mm AP x 144 mm LR) around the distal end of the TS oesophagus (z from 36 mm below to 84 mm above its lowest voxel).
Train/dev ids only.  Writes work/crops_hu.npy (int16) + work/crops_lab.npy (uint8: 1 eso, 2 sto, 3 heart, 4 lung, 5 liver, 6 aorta)
+ work/crops_ids.csv.   usage: python hh_crop.py <workers>"""
import sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_analysis/src")
from hh_common import *
from hh_quant import load

DZ, DY, DX = 40, 48, 48
LMAP = np.zeros(256, np.uint8)
LMAP[15] = 1; LMAP[6] = 2; LMAP[51] = 3; LMAP[[10, 11, 12, 13, 14]] = 4; LMAP[5] = 5; LMAP[52] = 6


def crop(cid):
    try:
        A, M = load(cid)
        e = np.where((M == 15).any((1, 2)))[0]
        if len(e) == 0:
            return cid, None, None, "no eso"
        eb = int(e.min())
        zz, yy, xx = np.where(M[eb:eb + 5] == 15)
        cy, cx = int(round(yy.mean())), int(round(xx.mean()))
        z0, y0, x0 = eb - 12, cy - DY // 2, cx - DX // 2
        h = np.full((DZ, DY, DX), -1024, np.int16); l = np.zeros((DZ, DY, DX), np.uint8)
        sz = [slice(max(0, a), min(n, a + d)) for a, d, n in zip((z0, y0, x0), (DZ, DY, DX), A.shape)]
        dz = [slice(s.start - a, s.stop - a) for s, a in zip(sz, (z0, y0, x0))]
        h[tuple(dz)] = A[tuple(sz)]; l[tuple(dz)] = LMAP[M[tuple(sz)]]
        return cid, h, l, ""
    except Exception as ex:
        return cid, None, None, str(ex)[:80]


if __name__ == "__main__":
    w = int(sys.argv[1])
    ids = list(pd.read_pickle(FA + "/work/master.pkl").index)
    H = np.lib.format.open_memmap(FA + "/work/crops_hu.npy", "w+", np.int16, (len(ids), DZ, DY, DX))
    L = np.lib.format.open_memmap(FA + "/work/crops_lab.npy", "w+", np.uint8, (len(ids), DZ, DY, DX))
    pos = {c: i for i, c in enumerate(ids)}; ok = np.zeros(len(ids), bool); err = {}
    t = time.time()
    with Pool(w) as p:
        for k, (cid, h, l, e) in enumerate(p.imap_unordered(crop, ids, chunksize=16)):
            if h is not None:
                H[pos[cid]] = h; L[pos[cid]] = l; ok[pos[cid]] = True
            else:
                err[cid] = e
            if (k + 1) % 2000 == 0:
                print(k + 1, f"{time.time() - t:.0f}s", flush=True)
    H.flush(); L.flush()
    pd.DataFrame({"volume": ids, "ok": ok}).to_csv(FA + "/work/crops_ids.csv", index=False)
    print("done", ok.sum(), "errors", len(err), list(err.items())[:5], f"{time.time() - t:.0f}s")
