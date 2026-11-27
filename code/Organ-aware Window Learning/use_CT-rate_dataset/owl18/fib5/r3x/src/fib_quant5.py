#!/usr/bin/env python3
"""fib_quant5.py — 5 mm lung quantitative features for 肺纖維化 R3x (CPU only, computed in place on each host).

Inputs (5 mm only):
  vol5  : all5mm/vol5/<id>.{npz,nii.gz} read with load_vol5 (verbatim copy of all5mm/src/a5_prep.load_vol5 + bin_inplane;
          the simulated 5 mm slab volume = the only image every model sees)
  mask  : 5 mm TotalSegmentator `total` mask of that same vol5 (CT-rate all5mm/features/masks, Spark nod5/masks5); lobes
          10 LUL, 11 LLL, 12 RUL, 13 RML, 14 RLL. Grid (shape + affine) must equal load_vol5's grid, otherwise the case is
          retried on the alternate vol5 dirs (--alt-vol-dirs, e.g. vol5_redo) and else marked grid_mismatch (features NaN).
Per case (lung = lobes 10-14, d = 3-D Euclidean distance in mm to the nearest non-lung voxel, true voxel spacing):
  parenchyma P = lung & d > 2 mm (drops the partial-volume rim); subpleural S = P & d <= 15 mm; core K = P & d > 15 mm
  lower = LLL + RLL, upper = LUL + RUL; basal / apical = lowest / highest third of the lung z-extent (world mm);
  posterior / anterior = below / above the median world-y of the lung voxels (supine: posterior = dependent).
  HAA = fraction of voxels with -700 <= HU <= -250; dense = HU > -250; LAA950 / LAA910 = HU < -950 / -910.
  local SD = in-plane 3x3 HU standard deviation (reticulation / texture proxy), evaluated on P voxels with HU < -500.
Feature list: see FEATURES (q_* columns); volumes in mL. Output: <out>/quant_<host>.csv (resumable, one row per id,
`status` ok | small_lung | grid_mismatch | missing | error:<msg>).
Guards: r3x_guard audit hook (test_locked / official valid / CTDATA / thin caches refused); ids must be train_*;
the vol5 / mask directories are never listed (paths built from the id list, os.path.exists only)."""
import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3x_guard as G  # noqa: E402

G.install()
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LOBE = {10: "LUL", 11: "LLL", 12: "RUL", 13: "RML", 14: "RLL"}
BIN_BELOW_MM = 0.6
HAA = (-700, -250)


# ---------------------------------------------------------------- load_vol5 (verbatim from all5mm/src/a5_prep.py)
def bin_inplane(h, aff):
    px = np.sqrt((np.asarray(aff)[:3, :2] ** 2).sum(0))
    if os.environ.get("A5_INPLANE_BIN", "1") == "0" or px.max() >= BIN_BELOW_MM:
        return h, aff
    X, Y = (h.shape[0] // 2) * 2, (h.shape[1] // 2) * 2
    v = h[:X, :Y].astype(np.float32).reshape(X // 2, 2, Y // 2, 2, h.shape[2]).mean((1, 3))
    a2 = np.array(aff, float).copy()
    a2[:3, 3] = (aff @ np.array([0.5, 0.5, 0.0, 1.0]))[:3]
    a2[:3, :2] = aff[:3, :2] * 2
    return np.clip(np.rint(v), -32768, 32767).astype(np.int16), a2


def load_vol5(path):
    import nibabel as nib
    path = str(path)
    if path.endswith(".nii.gz"):
        im = nib.load(path)
        h, aff = np.asarray(im.dataobj).astype(np.int16), im.affine
    else:
        import blosc2
        z = np.load(path)
        h, aff = blosc2.unpack_array2(z["hu"].tobytes()), z["affine"]
        px = np.sqrt((np.asarray(aff)[:3, :2] ** 2).sum(0)).max()
        if px > 1.5 * float(np.max(z["native_zooms"][:2])):
            return h, np.asarray(aff, float)
    h, aff = bin_inplane(h, aff)
    return h, np.asarray(aff, float)


# ---------------------------------------------------------------- features
def frac(x, lo=None, hi=None):
    if x.size < 50:
        return np.nan
    m = np.ones(x.size, bool)
    if lo is not None:
        m &= x >= lo
    if hi is not None:
        m &= x <= hi
    return float(m.mean())


def mom(x):
    if x.size < 50:
        return np.nan, np.nan, np.nan, np.nan
    x = x.astype(np.float64)
    mu, sd = x.mean(), x.std()
    z = (x - mu) / max(sd, 1e-6)
    return float(mu), float(sd), float((z ** 3).mean()), float((z ** 4).mean() - 3)


def pct(x, qs):
    if x.size < 50:
        return [np.nan] * len(qs)
    return [float(v) for v in np.percentile(x, qs)]


def features(H, M, aff):
    from scipy import ndimage as ndi
    zo = np.sqrt((aff[:3, :3] ** 2).sum(0))
    vml = float(np.prod(zo)) / 1000.0
    lung = (M >= 10) & (M <= 14)
    f = {"q_vol_total_ml": float(lung.sum() * vml)}
    for k, n in LOBE.items():
        f[f"q_volfrac_{n}"] = float((M == k).sum() * vml) / max(f["q_vol_total_ml"], 1e-6)
    if f["q_vol_total_ml"] < 500:
        return f, "small_lung"
    ix = np.where(lung.any((1, 2)))[0]; iy = np.where(lung.any((0, 2)))[0]; iz = np.where(lung.any((0, 1)))[0]
    sl = (slice(ix[0], ix[-1] + 1), slice(iy[0], iy[-1] + 1), slice(iz[0], iz[-1] + 1))
    Hc = np.clip(H[sl].astype(np.float32), -1100, 1000); Mc = M[sl]; L = lung[sl]
    d = ndi.distance_transform_edt(np.pad(L, 1), sampling=zo)[1:-1, 1:-1, 1:-1]
    # world coordinates along y (anterior +) and z (superior +); canonical affine is diagonal up to sign
    ycoord = aff[1, 1] * (np.arange(Hc.shape[1]) + iy[0]) + aff[1, 3]
    zcoord = aff[2, 2] * (np.arange(Hc.shape[2]) + iz[0]) + aff[2, 3]
    Y = np.broadcast_to(ycoord[None, :, None], Hc.shape); Z = np.broadcast_to(zcoord[None, None, :], Hc.shape)
    P = L & (d > 2.0)
    S = P & (d <= 15.0); K = P & (d > 15.0)
    lower = (Mc == 11) | (Mc == 14); upper = (Mc == 10) | (Mc == 12)
    zl = Z[L]; zlo, zhi = zl.min(), zl.max(); third = (zhi - zlo) / 3.0
    basal = Z < zlo + third; apical = Z > zhi - third
    ymed = float(np.median(Y[L]))
    post = Y < ymed; ant = ~post
    # in-plane 3x3 local SD
    m1 = ndi.uniform_filter(Hc, size=(3, 3, 1)); m2 = ndi.uniform_filter(Hc * Hc, size=(3, 3, 1))
    lsd = np.sqrt(np.clip(m2 - m1 * m1, 0, None))
    hp = Hc[P]
    mu, sd, sk, ku = mom(hp)
    f.update(q_hu_mean=mu, q_hu_sd=sd, q_hu_skew=sk, q_hu_kurt=ku)
    for q, v in zip((5, 10, 25, 50, 75, 90, 95), pct(hp, (5, 10, 25, 50, 75, 90, 95))):
        f[f"q_hu_p{q}"] = v
    f["q_laa950"] = frac(hp, hi=-950); f["q_laa910"] = frac(hp, hi=-910)
    f["q_dense"] = frac(hp, lo=-250)
    regions = {"all": P, "lower": P & lower, "upper": P & upper, "rml": P & (Mc == 13), "basal": P & basal, "apical": P & apical,
               "sub": S, "core": K, "sub_lower": S & lower, "core_lower": K & lower, "sub_basal": S & basal, "sub_apical": S & apical,
               "sub_post_lower": S & lower & post, "sub_ant_lower": S & lower & ant, "sub_ant": S & ant, "sub_post": S & post,
               "core_ant": K & ant}
    for rn, rm in regions.items():
        f[f"q_haa_{rn}"] = frac(Hc[rm], *HAA)
    for rn in ("lower", "sub_lower", "sub_ant_lower", "sub_basal", "sub_ant"):
        x = Hc[regions[rn]]
        f[f"q_dense_{rn}"] = frac(x, lo=-250)
        f[f"q_p90_{rn}"] = pct(x, (90,))[0]
        f[f"q_p50_{rn}"] = pct(x, (50,))[0]
    f["q_haa_grad_sub_core_lower"] = f["q_haa_sub_lower"] - f["q_haa_core_lower"]
    f["q_haa_grad_lower_upper"] = f["q_haa_lower"] - f["q_haa_upper"]
    f["q_haa_grad_post_ant_sub_lower"] = f["q_haa_sub_post_lower"] - f["q_haa_sub_ant_lower"]
    f["q_haa_grad_basal_apical_sub"] = f["q_haa_sub_basal"] - f["q_haa_sub_apical"]
    for k, n in LOBE.items():
        x = Hc[P & (Mc == k)]
        mu_, _, sk_, ku_ = mom(x)
        f[f"q_{n}_hu_mean"] = mu_; f[f"q_{n}_hu_skew"] = sk_; f[f"q_{n}_hu_kurt"] = ku_
        f[f"q_{n}_haa"] = frac(x, *HAA)
        f[f"q_{n}_p90"] = pct(x, (90,))[0]
    lowpar = Hc < -500
    for rn in ("all", "sub", "core", "sub_lower", "core_lower", "sub_ant_lower", "sub_basal"):
        x = lsd[regions[rn] & lowpar]
        f[f"q_lsd_{rn}"] = float(x.mean()) if x.size >= 50 else np.nan
        f[f"q_lsd_gt60_{rn}"] = frac(x, lo=60)
    f["q_lsd_ratio_sub_core_lower"] = f["q_lsd_sub_lower"] / f["q_lsd_core_lower"] if f["q_lsd_core_lower"] and f["q_lsd_core_lower"] > 0 else np.nan
    f["q_lsd_ratio_sub_core"] = f["q_lsd_sub"] / f["q_lsd_core"] if f["q_lsd_core"] and f["q_lsd_core"] > 0 else np.nan
    # reticulation proxy: HAA voxels with high local SD among subpleural lower parenchyma
    x = regions["sub_lower"]
    f["q_ret_sub_lower"] = float(((Hc >= HAA[0]) & (Hc <= HAA[1]) & (lsd > 80))[x].mean()) if x.sum() >= 50 else np.nan
    x = regions["sub_ant_lower"]
    f["q_ret_sub_ant_lower"] = float(((Hc >= HAA[0]) & (Hc <= HAA[1]) & (lsd > 80))[x].mean()) if x.sum() >= 50 else np.nan
    f["q_vol_lower_upper_ratio"] = (f["q_volfrac_LLL"] + f["q_volfrac_RLL"]) / max(f["q_volfrac_LUL"] + f["q_volfrac_RUL"], 1e-6)
    f["q_vol_sub_frac"] = float(S.sum()) / max(float(P.sum()), 1.0)
    f["q_px_mm"] = float(zo[:2].max())
    return f, "ok"


def find_vol(vid, dirs):
    for d in dirs:
        for ext in (".npz", ".nii.gz"):
            p = os.path.join(d, vid + ext)
            if os.path.exists(p):
                yield p


def one(args):
    vid, vol_dirs, mask_dir = args
    t = time.time()
    try:
        import nibabel as nib
        pm = os.path.join(mask_dir, vid + ".nii.gz")
        if not os.path.exists(pm):
            return {"volume": vid, "status": "missing_mask"}
        mi = nib.load(pm)
        M = np.asarray(mi.dataobj).astype(np.uint8)
        used = None
        for pv in find_vol(vid, vol_dirs):
            H, aff = load_vol5(pv)
            if H.shape == M.shape and np.allclose(aff, mi.affine, atol=1e-2):
                used = pv
                break
        if used is None:
            return {"volume": vid, "status": "grid_mismatch" if any(True for _ in find_vol(vid, vol_dirs)) else "missing_vol"}
        f, st = features(H, M, aff)
        return {"volume": vid, "status": st, "vol_src": os.path.basename(os.path.dirname(used)), "sec": round(time.time() - t, 2), **f}
    except G.GuardError:
        raise
    except Exception as e:  # noqa: BLE001
        return {"volume": vid, "status": "error:" + repr(e)[:200], "tb": traceback.format_exc()[-400:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True, help="text file, one train_* id per line")
    ap.add_argument("--vol-dir", required=True)
    ap.add_argument("--alt-vol-dirs", default="", help="comma list; tried only when the main vol5 grid differs from the mask")
    ap.add_argument("--mask-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    for p in (a.ids, a.vol_dir, a.mask_dir, a.out, *[x for x in a.alt_vol_dirs.split(",") if x]):
        G.check(p, "arg")
    ids = [x.strip() for x in open(a.ids) if x.strip()]
    G.guard_ids(ids, a.ids)
    done = set()
    if os.path.exists(a.out):
        done = set(pd.read_csv(a.out, usecols=["volume"]).volume)
    todo = [v for v in ids if v not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"ids {len(ids)} done {len(done)} todo {len(todo)} workers {a.workers}", flush=True)
    vds = [a.vol_dir] + [x for x in a.alt_vol_dirs.split(",") if x]
    import multiprocessing as mp
    t0 = time.time(); buf = []; n = 0
    cols = None
    if os.path.exists(a.out):
        cols = list(pd.read_csv(a.out, nrows=1).columns)

    def flush():
        nonlocal buf, cols
        if not buf:
            return
        D = pd.DataFrame(buf)
        if cols is None:
            ok = D[D.status == "ok"]
            if len(ok) == 0:
                return            # wait until an ok row fixes the column order
            cols = ["volume", "status", "vol_src", "sec"] + [c for c in ok.columns if c.startswith("q_")] + ["tb"]
            D.reindex(columns=cols).to_csv(a.out, index=False)
        else:
            D.reindex(columns=cols).to_csv(a.out, mode="a", header=False, index=False)
        buf = []

    with mp.get_context("fork").Pool(a.workers, maxtasksperchild=200) as pool:
        for r in pool.imap_unordered(one, [(v, vds, a.mask_dir) for v in todo], chunksize=2):
            buf.append(r); n += 1
            if len(buf) >= 50:
                flush()
            if n % 200 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"[{el:7.0f}s] {n}/{len(todo)}  {n / el:.2f}/s  eta {(len(todo) - n) / max(n / el, 1e-6) / 60:.0f} min", flush=True)
    flush()
    D = pd.read_csv(a.out)
    print("QUANT_DONE", len(D), D.status.str.split(":").str[0].value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main()
