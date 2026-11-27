#!/usr/bin/env python3
"""fibrosis_mil — step 1 (CT-rate CPU): pilot cohort + simulated-5 mm subpleural 2D patches.

stages
  cohort : pilot cohort from fibrosis_3class/labels_fib3_v1.csv (train split only for OOF; dev all labelled for the one final eval)
           train: 明顯纖維化 all (1,502) + 輕微疤痕或條帶 1,000 + 陰性 1,200 (random, natural age mix) + 灰區 300 (inference only,
           needed for 舊 D0). dev: every case with a v6 label (v6 uncertain dropped).  -> work/cohort.csv
  extract: per case (CPU pool, bounded memory, CTDATA reads under the shared hdd.lock flock):
           RAS canonical, lung bbox crop (+40 mm xy, +10 mm z), TS lobes 10-14.
           5 mm simulation: z linearly interpolated to 0.5 mm, boxcar mean of 10 sub-slices -> one slab every 5 mm (no overlap).
           in-plane resampled to 0.70 mm (linear; lobe labels nearest at the slab-centre native slice).
           instance centres: 2D EDT inside the slab lung mask, subpleural band = lung pixels <= 20 mm from the lung surface,
           centre grid every 12 mm; sampling weight upper lobes (LUL/RUL) x2, apex (top 25 % of lung z-range) x1.5, others x1.
           192 instances / case (weighted, without replacement; padded with replacement if fewer candidates).
           instance = 96 x 96 px (67 mm) x 3 channels = slabs k-1, k, k+1 (15 mm context), HU [-1024, 200] -> uint8.
           -> work/patches/<vol>.npy uint8 [192,3,96,96]; work/meta/<vol>.npz (lobe, slab, z_frac, apex, cx, cy, dist_mm, ...)
  pack   : one contiguous uint8 shard per split (train cohort / dev) + index csv -> shards/
test_locked / official valid are never opened (cohort comes from labels_fib3_v1.csv train/dev rows only)."""
import fcntl
import gzip
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

O = Path("/media/daikso/Tony/CT-rate/owl18")
FM = O / "fibrosis_mil"
WK = FM / "work"
CT = Path("/media/daikso/CTDATA/CT-RATE/dataset")
LOCK = O / "hdd.lock"
COHORT = os.environ.get("FM_COHORT", "cohort.csv")       # full-train scale-up: cohort_full.csv
NI, PS, SP, SLAB, FINE = 192, 96, 0.70, 5.0, 0.5
HU0, HU1 = -1024.0, 200.0
BAND_MM, GRID_MM = 20.0, 12.0
W_UPPER, W_APEX = 2.0, 1.5


def ct_path(vol):
    sp, n, s, _ = vol.split("_")
    assert sp == "train", vol          # train/dev rows only; official valid (test_locked) is never opened
    return CT / "train_fixed" / f"{sp}_{n}" / f"{sp}_{n}_{s}" / f"{vol}.nii.gz"


# ------------------------------------------------------------------------------------------------ cohort
def stage_cohort():
    L = pd.read_csv(O / "fibrosis_3class/labels_fib3_v1.csv")
    rng = np.random.default_rng(20261117)
    tr = L[L.split == "train"]
    pick = []
    for nm, m, n in [("明顯纖維化", tr.fib3 == 2, None), ("輕微疤痕或條帶", tr.fib3 == 1, 1000), ("陰性", tr.fib3 == 0, 1200),
                     ("灰區", tr.grey_atel, 300)]:
        idx = tr.index[m.values]
        if n is not None:
            idx = rng.choice(idx, n, replace=False)
        x = L.loc[np.sort(idx)].copy(); x["cohort_group"] = nm; pick.append(x)
    dv = L[(L.split == "dev") & L.y_v6.notna()].copy(); dv["cohort_group"] = "dev"
    C = pd.concat(pick + [dv])
    assert C.volume.is_unique and set(C.split) == {"train", "dev"}
    C.to_csv(WK / "cohort.csv", index=False)
    print(C.groupby(["split", "cohort_group"]).size()); print(pd.crosstab(C[C.split == "train"].cohort_group, C[C.split == "train"].fold))


# ------------------------------------------------------------------------------------------------ extract
def init():
    os.nice(10)
    import subprocess
    subprocess.run(["ionice", "-c2", "-n7", "-p", str(os.getpid())], check=False)


def slab_matrix(nz, dz, z0, z1):
    """W [n_slab, nz]: z-linear interpolation to 0.5 mm then boxcar 5 mm; slab centres cover [z0, z1] (mm, voxel-centre coords)
    plus one extra slab above and below (neighbour channels).  Returns W and slab-centre positions (mm)."""
    k = int(round(SLAB / FINE))
    ns = int(np.ceil((z1 - z0) / SLAB)) + 1
    cen = z0 + SLAB / 2 + SLAB * (np.arange(ns + 2) - 1)
    W = np.zeros((len(cen), nz), np.float32)
    for s, c in enumerate(cen):
        for p in c - SLAB / 2 + FINE / 2 + FINE * np.arange(k):
            f = np.clip(p / dz, 0, nz - 1)
            i0 = int(np.floor(f)); i1 = min(i0 + 1, nz - 1); w = f - i0
            W[s, i0] += (1 - w) / k; W[s, i1] += w / k
    return W, cen


def one(vol):
    import nibabel as nib
    from scipy import ndimage as ndi
    t0 = time.time()
    fp, fm = WK / "patches" / f"{vol}.npy", WK / "meta" / f"{vol}.npz"
    if fp.exists() and fm.exists():
        return vol, "skip", 0.0, 0.0
    if (FM / "logs/STOP_extract").exists():
        return vol, "STOP", 0.0, 0.0
    try:
        with open(LOCK, "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                raw = open(ct_path(vol), "rb").read()
                mraw = open(O / "masks" / f"{vol}.nii.gz", "rb").read()
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)
        tr = time.time() - t0
        img = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(gzip.decompress(raw))); del raw
        msk = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(gzip.decompress(mraw))); del mraw
        lab = np.asanyarray(msk.dataobj).astype(np.uint8)
        assert lab.shape == img.shape, (lab.shape, img.shape)
        lab[(lab < 10) | (lab > 14)] = 0
        zooms = np.array(img.header.get_zooms()[:3], float)
        lo, hi = [], []
        for ax in range(3):
            a = np.nonzero(lab.any(axis=tuple(i for i in range(3) if i != ax)))[0]
            lo.append(int(a[0])); hi.append(int(a[-1]))
        mxy = [int(np.ceil(40 / zooms[i])) for i in range(2)]
        mz = int(np.ceil(10 / zooms[2]))
        sl = (slice(max(lo[0] - mxy[0], 0), hi[0] + mxy[0] + 1), slice(max(lo[1] - mxy[1], 0), hi[1] + mxy[1] + 1),
              slice(max(lo[2] - mz, 0), hi[2] + mz + 1))
        lab = lab[sl]
        hu16 = np.asanyarray(img.dataobj)[sl]
        del img
        nzc = hu16.shape[2]; dz = zooms[2]
        zl0 = (lo[2] - sl[2].start) * dz; zl1 = (hi[2] - sl[2].start) * dz
        W, cen = slab_matrix(nzc, dz, zl0, zl1)
        S = len(cen)
        slabs = np.empty((S,) + hu16.shape[:2], np.float32)                  # S, X, Y
        for x0 in range(0, hu16.shape[0], 64):                                # chunked (bounded memory)
            slabs[:, x0:x0 + 64] = np.tensordot(W, hu16[x0:x0 + 64].astype(np.float32), axes=([1], [2]))
        del hu16
        ci = np.clip(np.round(cen / dz).astype(int), 0, nzc - 1)
        lsl = np.ascontiguousarray(np.moveaxis(lab[:, :, ci], 2, 0))         # lobe label at slab-centre native slice
        del lab
        f = (zooms[0] / SP, zooms[1] / SP)
        X1, Y1 = int(round(slabs.shape[1] * f[0])), int(round(slabs.shape[2] * f[1]))
        zf_ = (X1 / slabs.shape[1], Y1 / slabs.shape[2])
        R = np.empty((S, X1, Y1), np.float32); Lb = np.empty((S, X1, Y1), np.uint8)
        for s in range(S):
            R[s] = ndi.zoom(slabs[s], zf_, order=1, grid_mode=True, mode="nearest")
            Lb[s] = ndi.zoom(lsl[s], zf_, order=0, grid_mode=True, mode="nearest")
        del slabs, lsl
        # candidate centres on real slabs (exclude the 2 padding slabs)
        g = max(int(round(GRID_MM / SP)), 1)
        lungz = [s for s in range(1, S - 1) if Lb[s].any()]
        zs0, zs1 = min(lungz), max(lungz)
        cand = []
        for s in lungz:
            lung = Lb[s] > 0
            d = ndi.distance_transform_edt(lung) * SP
            band = lung & (d <= BAND_MM)
            band[(np.arange(X1) % g != 0), :] = False
            band[:, (np.arange(Y1) % g != 0)] = False
            xx, yy = np.nonzero(band)
            zf = (s - zs0) / max(zs1 - zs0, 1)
            for x, y in zip(xx, yy):
                cand.append((s, x, y, Lb[s, x, y], d[x, y], zf))
        cand = np.array(cand, np.float64)
        lobe = cand[:, 3].astype(int); zf = cand[:, 5]
        apex = zf >= 0.75
        w = np.where(np.isin(lobe, [10, 12]), W_UPPER, 1.0) * np.where(apex, W_APEX, 1.0)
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
            p = Rp[s - 1:s + 2, x:x + PS, y:y + PS]                            # (3, x, y) ; padded coords: centre x+h
            out[i] = (np.clip((p - HU0) * (255.0 / (HU1 - HU0)), 0, 255) + 0.5).astype(np.uint8)
        np.save(str(fp) + ".tmp.npy", out); os.replace(str(fp) + ".tmp.npy", fp)
        np.savez(fm, slab=cand[pick, 0].astype(np.int16), cx=cand[pick, 1].astype(np.int16), cy=cand[pick, 2].astype(np.int16),
                 lobe=lobe[pick].astype(np.uint8), dist_mm=cand[pick, 4].astype(np.float32), z_frac=zf[pick].astype(np.float32),
                 apex=apex[pick], n_cand=nc, n_slab=S - 2, zooms=zooms, shape_rs=np.array([S, X1, Y1]),
                 lobe_cand_counts=np.bincount(lobe, minlength=15)[10:15])
        return vol, "ok", time.time() - t0, tr
    except Exception as e:
        return vol, f"fail {type(e).__name__}: {e}", time.time() - t0, 0.0


def stage_extract(n=None, nw=7, which="all"):
    C = pd.read_csv(WK / COHORT)
    if which != "all":
        C = C[C.split == which]
    ids = list(C.volume)
    if n:
        ids = ids[::max(len(ids) // n, 1)][:n]
    log = open(FM / "logs/extract_progress.txt", "a")
    t = time.time(); k = 0; fails = []; ts = []
    with Pool(nw, initializer=init, maxtasksperchild=20) as p:
        for r in p.imap_unordered(one, ids, chunksize=1):
            k += 1
            if r[1] == "ok":
                ts.append(r[2:])
            elif r[1] not in ("skip", "STOP"):
                fails.append(r[:2])
            if k % 50 == 0 or k == len(ids):
                log.write(f"{time.strftime('%m-%d %H:%M:%S')} {which} {k}/{len(ids)} fails {len(fails)} wall {(time.time() - t) / k:.2f} s/case "
                          f"last={r}\n"); log.flush()
    tsa = np.array(ts) if ts else np.zeros((0, 2))
    J = dict(which=which, n=len(ids), n_ok=len(ts), fails=fails, sec=time.time() - t, workers=nw,
             case_sec_mean=float(tsa[:, 0].mean()) if len(tsa) else None, read_sec_mean=float(tsa[:, 1].mean()) if len(tsa) else None)
    json.dump(J, open(FM / f"logs/extract_{which}{'_n' + str(n) if n else ''}{'' if COHORT == 'cohort.csv' else '_' + COHORT[:-4]}.done", "w"), indent=1)
    print(J)


# ------------------------------------------------------------------------------------------------ pack
def stage_pack(splits=("train", "dev")):
    C = pd.read_csv(WK / "cohort.csv")
    (FM / "shards").mkdir(exist_ok=True)
    for sp in splits:
        x = C[C.split == sp].reset_index(drop=True)
        ok = np.array([(WK / "patches" / f"{v}.npy").exists() for v in x.volume])
        x = x[ok].reset_index(drop=True)
        A = np.lib.format.open_memmap(FM / f"shards/{sp}_x.tmp.npy", mode="w+", dtype=np.uint8, shape=(len(x), NI, 3, PS, PS))
        mets = {k: [] for k in ["lobe", "slab", "z_frac", "apex", "dist_mm"]}
        for i, v in enumerate(x.volume):
            A[i] = np.load(WK / "patches" / f"{v}.npy")
            m = np.load(WK / "meta" / f"{v}.npz")
            for k in mets:
                mets[k].append(m[k])
        A.flush(); del A
        os.replace(FM / f"shards/{sp}_x.tmp.npy", FM / f"shards/{sp}_x.npy")
        np.savez(FM / f"shards/{sp}_meta.npz", **{k: np.stack(v) for k, v in mets.items()})
        cols = ["volume", "split", "fold", "patient_id", "age", "fib3", "y_v6", "grey_atel", "cohort_group"]
        x[cols].to_csv(FM / f"shards/{sp}_index.csv", index=False)
        print(sp, len(x), "missing", int((~ok).sum()))


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "cohort":
        stage_cohort()
    elif st == "extract":
        stage_extract(int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "0" else None,
                      int(sys.argv[3]) if len(sys.argv) > 3 else 7, sys.argv[4] if len(sys.argv) > 4 else "all")
    elif st == "cohort_full":
        L = pd.read_csv(O / "fibrosis_3class/labels_fib3_v1.csv")
        F = L[(L.split == "train") & L.y_v6.notna()].copy()
        P = pd.read_csv(WK / "cohort.csv").set_index("volume").cohort_group
        F["cohort_group"] = F.volume.map(P).fillna("擴大新增")
        F.to_csv(WK / "cohort_full.csv", index=False)
        print(len(F), F.fib3_name.value_counts().to_dict(), F.cohort_group.value_counts().to_dict())
    elif st == "pack":
        stage_pack(tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("train", "dev"))
