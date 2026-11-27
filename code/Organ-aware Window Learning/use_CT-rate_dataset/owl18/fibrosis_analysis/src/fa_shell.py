"""Subpleural shell densitometry for the 7,402 nodule_feats cases (train/dev only; random order so any prefix is a sample).
Per case: CT (read under the shared hdd.lock flock) + TS total mask (lobes 10-14), RAS canonical, lung bbox crop,
EDT distance (mm) to the lung boundary.  Bands: b1 (1.5,5] mm, b2 (5,10], b3 (10,20], core >20.  Regions: side (L/R) x
cranio-caudal third (low/mid/up) x band x antero-posterior half (A/P, split at the lung-bbox y midpoint).
Voxels with spacing < 0.9 mm are subsampled with stride 2 (speed).  Saves a coarse HU histogram (25 HU bins, -1100..500) per region + mean local SD (3x3x3) per region.
Output: work/shell/<vol>.npz ; logs/shell_progress.txt ; DONE file logs/shell.done"""
import os, sys, time, gzip, json, fcntl, random
import numpy as np
from pathlib import Path
from multiprocessing import Pool

O = Path("/media/daikso/Tony/CT-rate/owl18")
OUT = O / "fibrosis_analysis/work/shell"
CT = Path("/media/daikso/CTDATA/CT-RATE/dataset")
LOCK = O / "hdd.lock"
HMIN, HMAX, BW = -1100, 500, 25
NB = (HMAX - HMIN) // BW + 1   # 65
BANDS = [(1.5, 5), (5, 10), (10, 20), (20, 1e9)]


def ct_path(vol):
    sp, n, s, _ = vol.split("_")
    return CT / ("train_fixed" if sp == "train" else "valid_fixed") / f"{sp}_{n}" / f"{sp}_{n}_{s}" / f"{vol}.nii.gz"


def init():
    os.nice(10)
    import subprocess
    subprocess.run(["ionice", "-c2", "-n7", "-p", str(os.getpid())], check=False)


def one(vol):
    import nibabel as nib
    from scipy import ndimage as ndi
    t0 = time.time()
    out = OUT / f"{vol}.npz"
    if out.exists():
        return vol, "skip", 0
    if (OUT.parent.parent / "logs/STOP_shell").exists():
        return vol, "STOP", 0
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
        lung = (lab >= 10) & (lab <= 14)
        nz = np.nonzero(lung)
        bb = tuple(slice(max(int(w.min()) - 2, 0), int(w.max()) + 3) for w in nz)
        zooms = np.array(img.header.get_zooms()[:3], float)
        st = [2 if zz < 0.9 else 1 for zz in zooms]          # in-plane stride 2 (~1.2-1.6 mm) for speed
        bb = tuple(slice(b.start, b.stop, k) for b, k in zip(bb, st))
        zooms = zooms * np.array(st)
        lung = lung[bb]; lab = lab[bb]
        hu = np.asarray(img.dataobj[bb], dtype=np.float32)
        dist = ndi.distance_transform_edt(lung, sampling=zooms).astype(np.float32)
        m1 = ndi.uniform_filter(hu, 3); m2 = ndi.uniform_filter(hu * hu, 3)
        lsd = np.sqrt(np.maximum(m2 - m1 * m1, 0)); del m1, m2
        sel = lung
        d = dist[sel]; h = hu[sel]; sd = lsd[sel]; lb = lab[sel]
        X, Y, Z = np.nonzero(sel)
        side = (lb <= 11).astype(np.int64)          # 1 = left (10,11), 0 = right
        z0, z1 = Z.min(), Z.max()
        zone = np.minimum(((Z - z0) * 3) // max(z1 - z0 + 1, 1), 2)   # RAS: 0 = inferior third, 2 = superior
        ymid = (Y.min() + Y.max()) / 2.0
        ap = (Y > ymid).astype(np.int64)            # RAS: 1 = anterior half, 0 = posterior
        band = np.full(d.shape, -1, np.int64)
        for k, (lo, hi) in enumerate(BANDS):
            band[(d > lo) & (d <= hi)] = k
        ok = band >= 0
        reg = ((side * 3 + zone) * 4 + band) * 2 + ap        # 2*3*4*2 = 48
        hv = ((np.clip(h, HMIN, HMAX) - HMIN) // BW).astype(np.int64)
        H = np.bincount(reg[ok] * NB + hv[ok], minlength=48 * NB).reshape(48, NB).astype(np.int32)
        SD = np.bincount(reg[ok], weights=sd[ok], minlength=48)
        np.savez_compressed(out, H=H, SDsum=SD.astype(np.float64), zooms=zooms, vox_ml=float(np.prod(zooms)) / 1000,
                            n_lung=int(sel.sum()))
        return vol, "ok", time.time() - t0, tr
    except Exception as e:
        return vol, f"fail {type(e).__name__}: {e}", time.time() - t0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ids = sorted(x[:-4] for x in os.listdir(O / "nodule_feats/cases"))
    import pandas as pd
    sp = pd.read_csv(O / "split.csv", usecols=["volume", "split"]).set_index("volume").split
    ids = [i for i in ids if sp.get(i) in ("train", "dev")]
    random.Random(20261117).shuffle(ids)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(ids)
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    ids = ids[:n]
    log = open(O / "fibrosis_analysis/logs/shell_progress.txt", "a")
    t = time.time(); k = 0; fails = []
    with Pool(nw, initializer=init, maxtasksperchild=50) as p:
        for r in p.imap_unordered(one, ids, chunksize=1):
            k += 1
            if not r[1] in ("ok", "skip", "STOP"):
                fails.append(r[:2])
            if k % 50 == 0 or k == len(ids):
                log.write(f"{time.strftime('%m-%d %H:%M:%S')} {k}/{len(ids)} fails {len(fails)} {(time.time() - t) / k:.2f} s/case last={r}\n"); log.flush()
    json.dump(dict(n=len(ids), fails=fails, sec=time.time() - t), open(O / "fibrosis_analysis/logs/shell.done", "w"))


if __name__ == "__main__":
    main()
