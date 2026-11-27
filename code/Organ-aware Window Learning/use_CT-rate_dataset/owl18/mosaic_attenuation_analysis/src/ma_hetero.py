"""Mosaic-specific parenchymal heterogeneity features (CPU; train/dev only; test_locked / valid never touched).
Case set: the 7,402 nodule_feats cases (train/dev) -> ALL mosaic positives + uncertain + a random sample of negatives
(case-control, fixed seed, shuffled together so any prefix keeps the same design).
Per case: CT + TS total mask (lobes 10-14) read under the shared hdd.lock flock; RAS canonical; lung bbox crop; strided to a
~2 mm grid (stride round(2/spacing) per axis).
  parenchyma = lung eroded 1 vox (~2 mm), minus vessels/airway walls (HU > -500, dilated 1 vox) and air (HU < -1000+20)
  normalised-convolution smoothing of parenchymal HU at sigma 3 mm (lobular), 8 mm and 20 mm (regional)
  gravity/zone removal: residual R = S8 - median(S8 | side, z-tercile, AP-decile)
  features (whole lung, per lobe, per side x z-tercile): SD / IQR / p5 / p95 of R; fraction of voxels with R < -30/-50 HU
  (relatively lucent lobules) and > +30/+50; SD of (S3 - S20) (lobular contrast); 2-component bimodality coefficient of S8;
  parenchymal HU p10/p50/p90 and lung volume (inspiration level); AP gradient slope (HU per cm, dependent density).
Output: work/hetero/<vol>.npz (json string 'f'); logs/hetero_progress.txt; logs/hetero.done"""
import os, sys, time, gzip, json, fcntl, random
import numpy as np
from pathlib import Path
from multiprocessing import Pool

O = Path("/media/daikso/Tony/CT-rate/owl18")
FA = O / "mosaic_attenuation_analysis"
OUT = FA / "work/hetero"
CT = Path("/media/daikso/CTDATA/CT-RATE/dataset")
LOCK = O / "hdd.lock"
LOB = {10: "LUL", 11: "LLL", 12: "RUL", 13: "RML", 14: "RLL"}


def ct_path(vol):
    sp, n, s, _ = vol.split("_")
    return CT / ("train_fixed" if sp == "train" else "valid_fixed") / f"{sp}_{n}" / f"{sp}_{n}_{s}" / f"{vol}.nii.gz"


def init():
    os.nice(10)
    import subprocess
    subprocess.run(["ionice", "-c2", "-n7", "-p", str(os.getpid())], check=False)


def nconv(h, m, sig_vox):
    from scipy import ndimage as ndi
    a = ndi.gaussian_filter(h * m, sig_vox, mode="constant", truncate=3.0)
    b = ndi.gaussian_filter(m, sig_vox, mode="constant", truncate=3.0)
    return np.where(b > 0.2, a / np.maximum(b, 1e-3), np.nan).astype(np.float32)


def rstats(r, pre, f):
    r = r[np.isfinite(r)]
    if r.size < 500:
        return
    q = np.percentile(r, [5, 25, 75, 95])
    f[pre + "sd"] = float(r.std()); f[pre + "iqr"] = float(q[2] - q[1]); f[pre + "p5"] = float(q[0]); f[pre + "p95"] = float(q[3])
    for t in (30, 50):
        f[pre + f"lo{t}"] = float((r < -t).mean()); f[pre + f"hi{t}"] = float((r > t).mean())


def bimodality(x):
    x = x[np.isfinite(x)]
    if x.size < 500:
        return np.nan
    from scipy.stats import skew, kurtosis
    n = x.size; g = skew(x); k = kurtosis(x)
    return float((g * g + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


def one(vol):
    import nibabel as nib
    from scipy import ndimage as ndi
    t0 = time.time()
    out = OUT / f"{vol}.npz"
    if out.exists():
        return vol, "skip", 0
    if (FA / "logs/STOP_hetero").exists():
        return vol, "STOP", 0
    try:
        with open(LOCK, "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                raw = open(ct_path(vol), "rb").read()
                mraw = open(O / "masks" / f"{vol}.nii.gz", "rb").read()
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)
        tread = time.time() - t0
        img = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(gzip.decompress(raw))); del raw
        msk = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(gzip.decompress(mraw))); del mraw
        lab = np.asanyarray(msk.dataobj).astype(np.uint8)
        assert lab.shape == img.shape, (lab.shape, img.shape)
        lung = (lab >= 10) & (lab <= 14)
        nz = np.nonzero(lung)
        bb = tuple(slice(max(int(w.min()) - 2, 0), int(w.max()) + 3) for w in nz)
        zooms = np.array(img.header.get_zooms()[:3], float)
        st = [max(1, int(round(2.0 / zz))) for zz in zooms]      # ~2 mm grid (speed; lobules are 10-25 mm)
        bb = tuple(slice(b.start, b.stop, k) for b, k in zip(bb, st))
        zooms = zooms * np.array(st)
        lung = lung[bb]; lab = lab[bb]
        hu = np.asarray(img.dataobj[bb], dtype=np.float32); del img
        f = {"zx": float(zooms[0]), "zz": float(zooms[2])}
        vox_ml = float(np.prod(zooms)) / 1000
        f["lung_ml"] = float(lung.sum() * vox_ml)
        hl = hu[lung]
        f["lung_mean"] = float(hl.mean())
        f["lung_p10"], f["lung_p50"], f["lung_p90"] = [float(v) for v in np.percentile(hl, [10, 50, 90])]
        f["laa950"] = float((hl < -950).mean()); f["laa856"] = float((hl < -856).mean())
        er = ndi.binary_erosion(lung, iterations=1)
        vess = ndi.binary_dilation(hu > -500, iterations=1)
        par = er & ~vess & (hu > -980)
        f["par_frac"] = float(par.sum() / max(lung.sum(), 1))
        hp = hu[par]
        f["par_mean"] = float(hp.mean()); f["par_sd"] = float(hp.std())
        f["par_p10"], f["par_p50"], f["par_p90"] = [float(v) for v in np.percentile(hp, [10, 50, 90])]
        m = par.astype(np.float32)
        h0 = np.where(par, hu, 0).astype(np.float32)
        S3 = nconv(h0, m, 3.0 / zooms); S8 = nconv(h0, m, 8.0 / zooms); S20 = nconv(h0, m, 20.0 / zooms)
        del h0, m, vess, er
        X, Y, Z = np.nonzero(par)
        lb = lab[par]; side = (lb <= 11).astype(np.int64)
        z0, z1 = Z.min(), Z.max(); zone = np.minimum(((Z - z0) * 3) // max(z1 - z0 + 1, 1), 2)
        y0, y1 = Y.min(), Y.max(); apd = np.minimum(((Y - y0) * 10) // max(y1 - y0 + 1, 1), 9)   # RAS: 0 = posterior
        s8 = S8[par]; s3 = S3[par]; s20 = S20[par]; hp = hu[par]
        # AP gradient (dependent density): slope of parenchymal HU vs y (cm)
        ok = np.isfinite(s8)
        yc = Y[ok] * zooms[1] / 10.0
        f["ap_slope"] = float(np.polyfit(yc, s8[ok], 1)[0]) if ok.sum() > 1000 else np.nan
        key = (side * 3 + zone) * 10 + apd
        R = np.full(s8.shape, np.nan, np.float32)
        for k in np.unique(key):
            sel = (key == k) & ok
            if sel.sum() >= 50:
                R[sel] = s8[sel] - np.median(s8[sel])
        L = s3 - s20
        rstats(R, "R_", f); f["L_sd"] = float(np.nanstd(L)); f["S8_bimod"] = bimodality(s8)
        f["S8_sd"] = float(np.nanstd(s8))
        for code, nm in LOB.items():
            sel = lb == code
            rstats(R[sel], f"R_{nm}_", f)
            f[f"L_{nm}_sd"] = float(np.nanstd(L[sel])) if sel.sum() > 500 else np.nan
            f[f"par_{nm}_mean"] = float(hp[sel].mean()) if sel.sum() > 500 else np.nan
        for si, sn in enumerate("RL"):
            for zi, zn in enumerate(["low", "mid", "up"]):
                sel = (side == si) & (zone == zi)
                rstats(R[sel], f"R_{sn}{zn}_", f)
        np.savez_compressed(out, f=json.dumps(f))
        return vol, "ok", time.time() - t0, tread
    except Exception as e:
        return vol, f"fail {type(e).__name__}: {e}", time.time() - t0


def case_list():
    import pandas as pd
    ids = sorted(x[:-4] for x in os.listdir(O / "nodule_feats/cases"))
    sp = pd.read_csv(O / "split.csv", usecols=["volume", "split"]).set_index("volume").split
    st = pd.read_csv(O / "labels_disease18_status.csv", index_col="volume")["mosaic_attenuation_pattern"]
    ids = [i for i in ids if sp.get(i) in ("train", "dev")]
    pos = [i for i in ids if st.get(i) in ("present", "probable", "uncertain")]
    neg = [i for i in ids if st.get(i) in ("absent", "unmentioned")]
    rng = random.Random(20261118)
    neg = rng.sample(neg, min(len(neg), int(sys.argv[3]) if len(sys.argv) > 3 else 1900))
    allc = pos + neg; rng.shuffle(allc)
    return allc


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ids = case_list()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(ids)
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    ids = ids[:n]
    log = open(FA / "logs/hetero_progress.txt", "a")
    log.write(f"{time.strftime('%m-%d %H:%M:%S')} start n={len(ids)} workers={nw}\n"); log.flush()
    t = time.time(); k = 0; fails = []
    with Pool(nw, initializer=init, maxtasksperchild=40) as p:
        for r in p.imap_unordered(one, ids, chunksize=1):
            k += 1
            if r[1] not in ("ok", "skip", "STOP"):
                fails.append(r[:2])
            if k % 25 == 0 or k == len(ids) or k <= 3:
                log.write(f"{time.strftime('%m-%d %H:%M:%S')} {k}/{len(ids)} fails {len(fails)} {(time.time() - t) / k:.2f} s/case last={r}\n"); log.flush()
    json.dump(dict(n=len(ids), fails=fails, sec=time.time() - t), open(FA / "logs/hetero.done", "w"))


if __name__ == "__main__":
    main()
