#!/usr/bin/env python3
"""fibrosis_overt_opt — step 1 (CT-rate CPU): targeted ILD quantitative features on the SIMULATED 5 mm image.

Cohort: labels_fib3_v1.csv, fib3 in {0 陰性, 2 明顯} only (grey zone / 輕微 / v6-uncertain not used), split train + dev.
        test_locked / official valid are never opened (ct_path asserts train_* volumes; dev rows come from official train).
Order (any prefix is usable): phase 1 = train 明顯 (all) + 4,000 random train 陰性; phase 2 = dev 明顯+陰性; phase 3 = rest of train 陰性.

5 mm simulation = fibrosis_mil/src/fm_extract.py exactly: RAS canonical, lung bbox crop, z linear interpolation to 0.5 mm then
boxcar mean of 10 sub-slices -> one slab every 5 mm (non-overlapping); in-plane linear resample to 0.70 mm; TS lobe label
(TotalSegmentator total, RADAR run, owl18/masks -> A6000/ctrate_radar/masks) taken at the slab-centre native slice, nearest.

Per case features (all from the 5 mm slabs):
  vol_*      lung / lobe volumes (mL), lower/upper ratio, L/R ratio, lung height, lung-bbox width/depth, body width/depth at mid-lung
             (native slice, HU>-400 largest component) and volume normalised to body frame.
  d_<reg>_*  density stats (mean, sd, haa=-600..-250 %, dense>-250 %, laa950 %, p50/p75/p90) for regions:
             lung, LL (lower lobes), UL (upper lobes), LL band (1.4-15 mm from lung surface, 2D in-plane EDT per slab like the MIL),
             LL band10 (1.4-10 mm), LL core (>20 mm), UL band, basal-third band, apical-third band, LLL band, RLL band,
             LL band non-dependent (anterior 2/3) / dependent (posterior 1/3).
  t_<reg>_*  texture in LL band and UL band: Sobel gradient magnitude (HU/mm) mean, 3x3 local SD mean, reticular fraction
             (local SD>80 & mean -800..-300), GLCM (16 levels on -1000..-200 HU, d=1,2 px, 4 angles, region-masked) contrast /
             homogeneity / energy / correlation / entropy, LBP (uniform P=8 R=1) 10-bin histogram + entropy.
  c_*        air-component counts (2D per slab, HU<-900 inside lung, area 2-80 mm2) whose ring (2 px dilation, inside lung) mean HU
             > -600 / > -400 -> honeycomb-like cysts (min depth <=10 mm) and peripheral airway-like lumina (depth 5-30 mm, area 1-40 mm2)
             in lower lobes / upper lobes; per 100 mL of the region.
Output: work/feat/<vol>.json ; logs/extract_progress.txt"""
import os as _os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_k, "1")
import fcntl
import gzip
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

O = Path("/media/daikso/Tony/CT-rate/owl18")
FO = O / "fibrosis_overt_opt"
WK = FO / "work"
CT = Path("/media/daikso/CTDATA/CT-RATE/dataset")
LOCK = O / "hdd.lock"
SP, SLAB, FINE = 0.70, 5.0, 0.5
VOX_ML = SP * SP * SLAB / 1000.0
LOBES = {10: "LUL", 11: "LLL", 12: "RUL", 13: "RML", 14: "RLL"}


def ct_path(vol):
    sp, n, s, _ = vol.split("_")
    assert sp == "train", vol          # train/dev rows only; official valid (test_locked) is never opened
    return CT / "train_fixed" / f"{sp}_{n}" / f"{sp}_{n}_{s}" / f"{vol}.nii.gz"


def stage_cohort():
    L = pd.read_csv(O / "fibrosis_3class/labels_fib3_v1.csv")
    L = L[L.split.isin(["train", "dev"]) & L.fib3.isin([0, 2])].copy()
    assert L.volume.str.startswith("train_").all()
    rng = np.random.default_rng(20261118)
    tr = L[L.split == "train"]
    neg = tr.index[tr.fib3.values == 0]
    neg1 = set(rng.choice(neg, 4000, replace=False))
    ph = np.where(L.split == "dev", 2, np.where(L.fib3 == 2, 1, np.where(L.index.isin(neg1), 1, 3)))
    L["phase"] = ph
    L["r"] = rng.random(len(L))
    L = L.sort_values(["phase", "r"]).drop(columns="r")
    L.to_csv(WK / "cohort.csv", index=False)
    print(pd.crosstab([L.split, L.phase], L.fib3))


def init():
    os.nice(10)
    import subprocess
    subprocess.run(["ionice", "-c2", "-n7", "-p", str(os.getpid())], check=False)


def slab_matrix(nz, dz, z0, z1):
    """identical to fibrosis_mil fm_extract.slab_matrix."""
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


def dstats(v):
    n = v.size
    if n < 100:
        return dict(n=n, mean=np.nan, sd=np.nan, haa=np.nan, dense=np.nan, laa950=np.nan, p50=np.nan, p75=np.nan, p90=np.nan)
    p = np.percentile(v, [50, 75, 90])
    return dict(n=n, mean=float(v.mean()), sd=float(v.std()), haa=float(((v >= -600) & (v <= -250)).mean() * 100),
                dense=float((v > -250).mean() * 100), laa950=float((v < -950).mean() * 100), p50=p[0], p75=p[1], p90=p[2])


def glcm_feats(Q, M):
    """Q uint8 levels 1..16 (0 = outside), summed over slabs; region-masked GLCM features for d=1,2."""
    from skimage.feature import graycomatrix
    out = {}
    for di, d in enumerate((1, 2)):
        G = np.zeros((17, 17), np.float64)
        for s in range(Q.shape[0]):
            if M[s].sum() < 50:
                continue
            q = np.where(M[s], Q[s], 0).astype(np.uint8)
            g = graycomatrix(q, [d], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=17, symmetric=True)
            G += g[:, :, 0, :].sum(-1)
        G = G[1:, 1:]
        if G.sum() < 100:
            for k in ("contrast", "homog", "energy", "corr", "entropy"):
                out[f"glcm{d}_{k}"] = np.nan
            continue
        P = G / G.sum()
        i, j = np.indices(P.shape)
        mi, mj = (P * i).sum(), (P * j).sum()
        si, sj = np.sqrt((P * (i - mi) ** 2).sum()), np.sqrt((P * (j - mj) ** 2).sum())
        out[f"glcm{d}_contrast"] = float((P * (i - j) ** 2).sum())
        out[f"glcm{d}_homog"] = float((P / (1 + np.abs(i - j))).sum())
        out[f"glcm{d}_energy"] = float(np.sqrt((P ** 2).sum()))
        out[f"glcm{d}_corr"] = float((P * (i - mi) * (j - mj)).sum() / max(si * sj, 1e-9))
        out[f"glcm{d}_entropy"] = float(-(P[P > 0] * np.log2(P[P > 0])).sum())
    return out


def one(vol):
    import nibabel as nib
    from scipy import ndimage as ndi
    from skimage.feature import local_binary_pattern
    t0 = time.time()
    fo = WK / "feat" / f"{vol}.json"
    if fo.exists():
        return vol, "skip", 0.0, 0.0
    if (FO / "logs/STOP_extract").exists():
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
        F = {"vol": vol, "nat_dx": zooms[0], "nat_dz": zooms[2]}
        # body frame at mid-lung native slice (whole slice, before crop)
        zm = (lo[2] + hi[2]) // 2
        sl2 = np.asarray(img.dataobj[:, :, zm], dtype=np.float32)
        body = sl2 > -400
        lb, nl = ndi.label(body)
        if nl:
            big = lb == (np.argmax(np.bincount(lb.ravel())[1:]) + 1)
            xs, ys = np.nonzero(big)
            F["body_w_mm"] = float((xs.max() - xs.min() + 1) * zooms[0]); F["body_ap_mm"] = float((ys.max() - ys.min() + 1) * zooms[1])
            F["body_area_cm2"] = float(big.sum() * zooms[0] * zooms[1] / 100)
        del sl2, body, lb
        mxy = [int(np.ceil(10 / zooms[i])) for i in range(2)]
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
        slabs = np.empty((S,) + hu16.shape[:2], np.float32)
        for x0 in range(0, hu16.shape[0], 64):
            slabs[:, x0:x0 + 64] = np.tensordot(W, hu16[x0:x0 + 64].astype(np.float32), axes=([1], [2]))
        del hu16
        ci = np.clip(np.round(cen / dz).astype(int), 0, nzc - 1)
        lsl = np.ascontiguousarray(np.moveaxis(lab[:, :, ci], 2, 0))
        del lab
        X1, Y1 = int(round(slabs.shape[1] * zooms[0] / SP)), int(round(slabs.shape[2] * zooms[1] / SP))
        zf_ = (X1 / slabs.shape[1], Y1 / slabs.shape[2])
        R = np.empty((S, X1, Y1), np.float32); Lb = np.empty((S, X1, Y1), np.uint8)
        for s in range(S):
            R[s] = ndi.zoom(slabs[s], zf_, order=1, grid_mode=True, mode="nearest")
            Lb[s] = ndi.zoom(lsl[s], zf_, order=0, grid_mode=True, mode="nearest")
        del slabs, lsl
        tsim = time.time() - t0
        # ---------------------------------------------------------------- masks / geometry
        lung = Lb > 0
        zs = np.nonzero(lung.any((1, 2)))[0]; zs0, zs1 = zs.min(), zs.max()
        nzs = zs1 - zs0 + 1
        zidx = np.arange(S)[:, None, None]
        basal = (zidx >= zs0) & (zidx < zs0 + nzs / 3)          # RAS: z increases cranially
        apical = (zidx > zs1 - nzs / 3) & (zidx <= zs1)
        ys = np.nonzero(lung.any((0, 1)))[0]; y0, y1 = ys.min(), ys.max()
        dep = (np.arange(Y1)[None, None, :] < y0 + (y1 - y0) / 3)   # posterior third (supine dependent)
        xs = np.nonzero(lung.any((0, 2)))[0]
        dist = np.zeros(R.shape, np.float32)
        for s in zs:
            dist[s] = ndi.distance_transform_edt(lung[s]) * SP
        band = lung & (dist > 1.4) & (dist <= 15)
        band10 = lung & (dist > 1.4) & (dist <= 10)
        core = lung & (dist > 20)
        LL = (Lb == 11) | (Lb == 14); UL = (Lb == 10) | (Lb == 12)
        # ---------------------------------------------------------------- volumes
        for k, nm in LOBES.items():
            F[f"vol_{nm}"] = float((Lb == k).sum() * VOX_ML)
        F["vol_lung"] = float(lung.sum() * VOX_ML)
        F["vol_L"] = F["vol_LUL"] + F["vol_LLL"]; F["vol_R"] = F["vol_RUL"] + F["vol_RML"] + F["vol_RLL"]
        F["vol_lower"] = F["vol_LLL"] + F["vol_RLL"]; F["vol_upper"] = F["vol_LUL"] + F["vol_RUL"]
        F["vol_lower_upper_ratio"] = F["vol_lower"] / max(F["vol_upper"], 1)
        F["vol_lowerfrac"] = F["vol_lower"] / max(F["vol_lung"], 1)
        F["vol_LR_ratio"] = F["vol_L"] / max(F["vol_R"], 1)
        F["vol_LLL_RLL_ratio"] = F["vol_LLL"] / max(F["vol_RLL"], 1)
        F["geo_height_mm"] = float(nzs * SLAB)
        F["geo_width_mm"] = float((xs.max() - xs.min() + 1) * SP); F["geo_ap_mm"] = float((y1 - y0 + 1) * SP)
        F["vol_lung_per_bbox"] = F["vol_lung"] * 1000 / (F["geo_height_mm"] * F["geo_width_mm"] * F["geo_ap_mm"])
        if "body_w_mm" in F:
            F["vol_lung_per_body3"] = F["vol_lung"] * 1e3 / (F["body_w_mm"] * F["body_ap_mm"] * F["body_w_mm"]) * 1e3
            F["vol_lung_per_bodyarea_h"] = F["vol_lung"] * 1e3 / (F["body_area_cm2"] * 100 * F["geo_height_mm"])
            F["geo_width_per_body"] = F["geo_width_mm"] / F["body_w_mm"]
        # ---------------------------------------------------------------- densities
        L_ = (Lb == 10) | (Lb == 11)
        regs = {"lung": lung, "LL": LL, "UL": UL, "LLband": LL & band, "LLband10": LL & band10, "LLcore": LL & core,
                "ULband": UL & band, "ULcore": UL & core, "basband": basal & band, "apiband": apical & band,
                "LLLband": (Lb == 11) & band, "RLLband": (Lb == 14) & band, "LLband_nd": LL & band & ~dep,
                "LLband_dep": LL & band & dep, "basband_nd": basal & band & ~dep, "Lband": L_ & band, "Rband": lung & ~L_ & band}
        for rn, m in regs.items():
            for k, v in dstats(R[m]).items():
                F[f"d_{rn}_{k}"] = v
        F["vol_LLband_ml"] = float(regs["LLband"].sum() * VOX_ML)
        # ---------------------------------------------------------------- texture
        Rc = np.clip(R, -1000, -200)
        gm = np.empty_like(R); lsd = np.empty_like(R); lmn = np.empty_like(R)
        for s in zs:
            gx = ndi.sobel(Rc[s], 0) / (8 * SP); gy = ndi.sobel(Rc[s], 1) / (8 * SP)
            gm[s] = np.hypot(gx, gy)
            m1 = ndi.uniform_filter(Rc[s], 3); m2 = ndi.uniform_filter(Rc[s] ** 2, 3)
            lmn[s] = m1; lsd[s] = np.sqrt(np.maximum(m2 - m1 ** 2, 0))
        Q = (1 + np.clip((Rc + 1000) / 50.0, 0, 15.999)).astype(np.uint8)
        for rn in ("LLband", "ULband", "basband", "LLband_nd"):
            m = regs[rn]
            if m.sum() < 100:
                continue
            F[f"t_{rn}_grad"] = float(gm[m].mean()); F[f"t_{rn}_lsd"] = float(lsd[m].mean())
            F[f"t_{rn}_retic"] = float(((lsd[m] > 80) & (lmn[m] > -800) & (lmn[m] < -300)).mean() * 100)
            if rn in ("LLband", "ULband"):
                for k, v in glcm_feats(Q, m).items():
                    F[f"t_{rn}_{k}"] = v
                h = np.zeros(10)
                for s in zs:
                    if m[s].any():
                        lbp = local_binary_pattern(np.round(Rc[s]).astype(np.int16), 8, 1, method="uniform")
                        h += np.bincount(lbp[m[s]].astype(int), minlength=10)[:10]
                h = h / max(h.sum(), 1)
                for i in range(10):
                    F[f"t_{rn}_lbp{i}"] = float(h[i])
                F[f"t_{rn}_lbp_entropy"] = float(-(h[h > 0] * np.log2(h[h > 0])).sum())
        del gm, lsd, lmn, Q
        # ---------------------------------------------------------------- air components (honeycomb / airway proxies)
        cnt = {k: 0 for k in ("hc600_LL", "hc400_LL", "hc600_UL", "hc400_UL", "aw700_LL", "aw700_UL", "air_LLband")}
        area_px = SP * SP
        for s in zs:
            air = (R[s] < -900) & lung[s]
            if not air.any():
                continue
            lbl, n = ndi.label(air)
            if n == 0:
                continue
            idx = np.arange(1, n + 1)
            area = np.bincount(lbl.ravel(), minlength=n + 1)[1:] * area_px
            dmin = np.asarray(ndi.minimum(dist[s], lbl, idx))
            dil = ndi.grey_dilation(lbl, size=(5, 5))
            ring = (lbl == 0) & (dil > 0) & lung[s]
            rs = np.bincount(dil[ring], weights=R[s][ring], minlength=n + 1)[1:]
            rn_ = np.bincount(dil[ring], minlength=n + 1)[1:]
            rmean = np.where(rn_ > 0, rs / np.maximum(rn_, 1), -1000)
            lob = np.asarray(ndi.maximum(Lb[s], lbl, idx))
            isLL = np.isin(lob, [11, 14]); isUL = np.isin(lob, [10, 12])
            hcz = (area >= 2) & (area <= 80) & (dmin <= 10)
            awz = (area >= 1) & (area <= 40) & (dmin > 5) & (dmin <= 30)
            cnt["hc600_LL"] += int((hcz & (rmean > -600) & isLL).sum()); cnt["hc400_LL"] += int((hcz & (rmean > -400) & isLL).sum())
            cnt["hc600_UL"] += int((hcz & (rmean > -600) & isUL).sum()); cnt["hc400_UL"] += int((hcz & (rmean > -400) & isUL).sum())
            cnt["aw700_LL"] += int((awz & (rmean > -700) & isLL).sum()); cnt["aw700_UL"] += int((awz & (rmean > -700) & isUL).sum())
            cnt["air_LLband"] += int((hcz & isLL).sum())
        vLL = max(F["vol_lower"], 1) / 100; vUL = max(F["vol_upper"], 1) / 100
        for k, v in cnt.items():
            F[f"c_{k}"] = v
            F[f"c_{k}_per100ml"] = v / (vLL if k.endswith("LL") or "LL" in k else vUL)
        F["sec_read"] = tr; F["sec_sim"] = tsim; F["sec_total"] = time.time() - t0
        F["n_slab"] = int(nzs)
        tmp = str(fo) + ".tmp"
        json.dump({k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in F.items()}, open(tmp, "w"))
        os.replace(tmp, fo)
        return vol, "ok", time.time() - t0, tr
    except Exception as e:
        import traceback
        return vol, f"fail {type(e).__name__}: {e} {traceback.format_exc()[-300:]}", time.time() - t0, 0.0


def stage_extract(n=None, nw=11, phases="1,2,3"):
    C = pd.read_csv(WK / "cohort.csv")
    C = C[C.phase.isin([int(p) for p in phases.split(",")])]
    ids = list(C.volume)
    if n:
        ids = ids[:n]
    log = open(FO / "logs/extract_progress.txt", "a")
    t = time.time(); k = 0; fails = []; ts = []
    with Pool(nw, initializer=init, maxtasksperchild=20) as p:
        for r in p.imap(one, ids, chunksize=1):        # ordered: completed prefix follows the phase order
            k += 1
            if r[1] == "ok":
                ts.append(r[2:])
            elif r[1] not in ("skip", "STOP"):
                fails.append(r[:2])
                log.write(f"FAIL {r[0]} {r[1]}\n")
            if k % 50 == 0 or k == len(ids):
                log.write(f"{time.strftime('%m-%d %H:%M:%S')} phases {phases} {k}/{len(ids)} fails {len(fails)} "
                          f"wall {(time.time() - t) / k:.2f} s/case\n"); log.flush()
    tsa = np.array(ts) if ts else np.zeros((0, 2))
    J = dict(phases=phases, n=len(ids), n_ok=len(ts), fails=fails, sec=time.time() - t, workers=nw,
             wall_per_case=(time.time() - t) / max(len(ids), 1),
             case_sec_mean=float(tsa[:, 0].mean()) if len(tsa) else None, read_sec_mean=float(tsa[:, 1].mean()) if len(tsa) else None)
    json.dump(J, open(FO / f"logs/extract_{phases.replace(',', '')}{'_n' + str(n) if n else ''}.done", "w"), indent=1)
    print(J)


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "cohort":
        stage_cohort()
    elif st == "extract":
        stage_extract(int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "0" else None,
                      int(sys.argv[3]) if len(sys.argv) > 3 else 11, sys.argv[4] if len(sys.argv) > 4 else "1,2,3")
    elif st == "one":
        print(one(sys.argv[2]))
