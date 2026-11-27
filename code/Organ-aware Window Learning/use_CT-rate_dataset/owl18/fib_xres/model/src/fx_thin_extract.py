#!/usr/bin/env python3
"""fib_xres / model — THIN twin of the fib5 MIL patch cache + thin lung quant features (CT-rate CPU, no GPU).

THIN-SLICE DATA IS ALLOWED ONLY INSIDE fib_xres (the thin-vs-5 mm comparison, user 11-27). Nothing here feeds the all-5 mm
pipeline; fib5 / all5mm / nod_xres files are only READ.

Design = "paired patches": for every case the thin bag has EXACTLY the same 192 instances as the fib5 5 mm bag
(fib5/work/meta/<vol>.npz: same slab index, same in-plane centre, same 0.70 mm resampling grid, same 3 channels at slab
centres k-1, k, k+1 = -5 / 0 / +5 mm, same HU window / uint8), so thin vs 5 mm differs ONLY in slice thickness:
    5 mm : vol5 slab = z-linear (torch align_corners=False) upsample to 0.5 mm, boxcar of 10 fine samples (a5_prep recipe)
    thin : same interpolation, boxcar of 3 fine samples centred on the slab centre = 1.5 mm slab (nod_xres thin = 1.5 mm)
In-plane processing is identical to vol5 (2x2 bin when native pixel < 0.6 mm, then fib5's crop -> ndi.zoom to 0.70 mm).
The vol5 grid is recomputed from the raw header (a5_prep.slab_affine / bin_inplane geometry), and EVERY case is checked by
re-building its 5 mm patches the same way and comparing them with the fib5 patch file (stored: mad5 = mean |diff| in uint8
units, eq5 = fraction of identical pixels). Cases with mad5 > 1.0 are flagged (status check_fail) and excluded downstream.

Thin quant (optional, --quant 1): fib5 r3x fib_quant5.features() (verbatim copy below) on the native thin canonical volume +
the thin TotalSegmentator mask owl18/masks/<vol>.nii.gz (canonicalised the same way) -> work/quant_thin/<vol>.json.

Inputs : cohort = fib5/work/cohort_full.csv (split == train only); raw CT under CTDATA train_fixed (read under owl18/hdd.lock).
Outputs: work/patches_thin/<vol>.npy uint8 [192,3,96,96]; work/meta_thin/<vol>.npz; work/quant_thin/<vol>.json; logs/.
Guards : ids must be train_* and in the train cohort; any path containing test_locked / valid_fixed is refused (audit hook).
usage  : python fx_thin_extract.py extract <ids_file> <workers> [--quant 1] | pilot <ids_file> <n>
"""
import fcntl
import gzip
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

FORBID = ("test_locked", "valid_fixed", "/valid_")


def _audit(ev, args):
    if ev == "open" and args and isinstance(args[0], (str, bytes)):
        p = os.fsdecode(args[0])
        for f in FORBID:
            if f in p:
                raise PermissionError(f"fib_xres guard: forbidden path opened: {p}")


sys.addaudithook(_audit)
import numpy as np  # noqa: E402

O = Path("/media/daikso/Tony/CT-rate/owl18")
FIB5 = O / "fib5"
ROOT = Path(os.environ.get("FX_ROOT", str(O / "fib_xres/model")))
WK = ROOT / "work"
CT = Path("/media/daikso/CTDATA/CT-RATE/dataset/train_fixed")
TMASK = O / "masks"
LOCK = O / "hdd.lock"
NI, PS, SP = 192, 96, 0.70
HU0, HU1 = -1024.0, 200.0
T5, FINE, THIN_N = 5.0, 0.5, 3            # thin slab = 3 fine samples x 0.5 mm = 1.5 mm
BIN_BELOW_MM = 0.6
QUANT = False


def ct_path(vol):
    sp, n, s, _ = vol.split("_")
    assert sp == "train", vol
    return CT / f"{sp}_{n}" / f"{sp}_{n}_{s}" / f"{vol}.nii.gz"


def init(q):
    global QUANT
    QUANT = q
    os.nice(10)
    os.environ["OMP_NUM_THREADS"] = "1"
    import subprocess
    subprocess.run(["ionice", "-c2", "-n7", "-p", str(os.getpid())], check=False)


def read_locked(paths):
    out = []
    with open(LOCK, "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            for p in paths:
                out.append(open(p, "rb").read() if p is not None else None)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    return out


def canon(raw_bytes, as_int16=True):
    import nibabel as nib
    img = nib.Nifti1Image.from_bytes(gzip.decompress(raw_bytes))
    a = np.asanyarray(img.dataobj)
    if as_int16 and a.dtype != np.int16:
        a = np.clip(np.rint(a), -32768, 32767).astype(np.int16)
    img_c = nib.as_closest_canonical(nib.Nifti1Image(a, img.affine))       # = totalsegmentator.alignment.as_closest_canonical
    return np.asarray(img_c.dataobj), np.asarray(img_c.affine, float), np.array(img_c.header.get_zooms()[:3], float)


def fine_src(n, sp):
    """continuous native z index of fine sample j (torch F.interpolate linear, align_corners=False, size nf) + nf."""
    nf = int(round(n * sp / FINE))
    scale = n / nf
    return (lambda j: np.clip((np.asarray(j, float) + 0.5) * scale - 0.5, 0, n - 1)), nf


def zweights(n, sp, k, kind):
    """weight vector over native slices for vol5 slab k: kind '5' = 10 fine samples (a5_prep, incl. edge replicate),
    'thin' = 3 fine samples centred on the slab centre (fine positions 10k+3.5, 10k+4.5, 10k+5.5)."""
    src, nf = fine_src(n, sp)
    kk = int(round(T5 / FINE))
    if kind == "5":
        js = np.minimum(np.arange(kk * k, kk * k + kk), nf - 1)        # last partial slab: edge-replicated fine rows
    else:
        js = np.minimum(kk * k + 4.5 + np.arange(THIN_N) - (THIN_N - 1) / 2, nf - 1)
    w = np.zeros(n, np.float64)
    for f in src(js):
        i0 = int(np.floor(f)); i1 = min(i0 + 1, n - 1); a = f - i0
        w[i0] += (1 - a) / len(js); w[i1] += a / len(js)
    return w


def slab_img(H, w, binned):
    nz = np.nonzero(w)[0]
    acc = np.zeros(H.shape[:2], np.float32)
    for i in nz:
        acc += np.float32(w[i]) * H[:, :, i].astype(np.float32)
    acc = np.clip(np.rint(acc), -32768, 32767)                         # vol5 stores rint int16 slabs
    if binned:
        X, Y = (acc.shape[0] // 2) * 2, (acc.shape[1] // 2) * 2
        acc = np.rint(acc[:X, :Y].reshape(X // 2, 2, Y // 2, 2).mean((1, 3)))
    return acc.astype(np.float32)


def patches_for(H, sp, binned, m, kind, nslab):
    """rebuild fib5's patch tensor for this case from the native volume with slab kind '5' or 'thin'."""
    from scipy import ndimage as ndi
    crop = m["crop"]; xs = slice(int(crop[0]), int(crop[1])); ys = slice(int(crop[2]), int(crop[3]))
    zidx = np.arange(int(crop[4]), int(crop[5]) + 1)
    S, X1, Y1 = [int(v) for v in m["shape_rs"]]
    assert S == len(zidx), ("shape_rs vs crop", S, len(zidx))
    Xc, Yc = xs.stop - xs.start, ys.stop - ys.start
    zf_ = (X1 / Xc, Y1 / Yc)
    cs, cx, cy = m["slab"].astype(int), m["cx"].astype(int), m["cy"].astype(int)
    need = sorted({int(s + d) for s in cs for d in (-1, 0, 1)})
    hh = PS // 2
    R = {}
    for s in need:
        z = int(zidx[s])
        if 0 <= z < nslab:
            img = slab_img(H, zweights(H.shape[2], sp, z, kind), binned)
            sl = img[xs, ys]
            assert sl.shape == (Xc, Yc), ("crop outside vol5 grid", sl.shape, (Xc, Yc))
        else:
            sl = np.full((Xc, Yc), HU0, np.float32)
        r = ndi.zoom(sl, zf_, order=1, grid_mode=True, mode="nearest")
        assert r.shape == (X1, Y1), (r.shape, X1, Y1)
        R[s] = np.pad(r, ((hh, hh), (hh, hh)), constant_values=HU0)
    out = np.empty((NI, 3, PS, PS), np.uint8)
    for i in range(NI):
        p = np.stack([R[cs[i] + d][cx[i]:cx[i] + PS, cy[i]:cy[i] + PS] for d in (-1, 0, 1)])
        out[i] = (np.clip((p - HU0) * (255.0 / (HU1 - HU0)), 0, 255) + 0.5).astype(np.uint8)
    return out


# ---------------------------------------------------------------- quant (verbatim from fib5/r3x/src/fib_quant5.py)
LOBE = {10: "LUL", 11: "LLL", 12: "RUL", 13: "RML", 14: "RLL"}
HAA = (-700, -250)


def frac(x, lo=None, hi=None):
    if x.size < 50:
        return np.nan
    mm = np.ones(x.size, bool)
    if lo is not None:
        mm &= x >= lo
    if hi is not None:
        mm &= x <= hi
    return float(mm.mean())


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
    x = regions["sub_lower"]
    f["q_ret_sub_lower"] = float(((Hc >= HAA[0]) & (Hc <= HAA[1]) & (lsd > 80))[x].mean()) if x.sum() >= 50 else np.nan
    x = regions["sub_ant_lower"]
    f["q_ret_sub_ant_lower"] = float(((Hc >= HAA[0]) & (Hc <= HAA[1]) & (lsd > 80))[x].mean()) if x.sum() >= 50 else np.nan
    f["q_vol_lower_upper_ratio"] = (f["q_volfrac_LLL"] + f["q_volfrac_RLL"]) / max(f["q_volfrac_LUL"] + f["q_volfrac_RUL"], 1e-6)
    f["q_vol_sub_frac"] = float(S.sum()) / max(float(P.sum()), 1.0)
    f["q_px_mm"] = float(zo[:2].max())
    return f, "ok"


# ---------------------------------------------------------------- per case
def one(vol):
    t0 = time.time()
    fp, fm, fq = WK / "patches_thin" / f"{vol}.npy", WK / "meta_thin" / f"{vol}.npz", WK / "quant_thin" / f"{vol}.json"
    need_p = not (fp.exists() and fm.exists())
    need_q = QUANT and not fq.exists()
    if not need_p and not need_q:
        return vol, "skip", 0.0, {}
    if (ROOT / "logs/STOP_extract").exists():
        return vol, "STOP", 0.0, {}
    info = {}
    try:
        assert vol.startswith("train_"), vol
        m = dict(np.load(FIB5 / "work/meta" / f"{vol}.npz"))
        raw, mraw = read_locked([ct_path(vol), (TMASK / f"{vol}.nii.gz") if need_q else None])
        info["read_s"] = round(time.time() - t0, 2)
        H, aff, zo = canon(raw); del raw
        sp = float(zo[2]); n = H.shape[2]
        nslab = int(np.ceil(int(round(n * sp / FINE)) / int(round(T5 / FINE))))
        binned = bool(max(zo[0], zo[1]) < BIN_BELOW_MM)
        px5 = np.array([zo[0] * (2 if binned else 1), zo[1] * (2 if binned else 1), T5])
        assert np.allclose(px5, m["px_vol5"], atol=1e-3), ("vol5 pixel mismatch", px5.tolist(), m["px_vol5"].tolist())
        info.update(native_zooms=[round(float(v), 4) for v in zo], binned=binned, nslab=nslab)
        if need_p:
            ref = np.load(FIB5 / "work/patches" / f"{vol}.npy")
            p5 = patches_for(H, sp, binned, m, "5", nslab)
            dif = np.abs(p5.astype(np.int16) - ref.astype(np.int16))
            info.update(mad5=float(dif.mean()), eq5=float((dif == 0).mean()), max5=int(dif.max()))
            del p5, ref, dif
            pt = patches_for(H, sp, binned, m, "thin", nslab)
            status = "ok" if info["mad5"] <= 1.0 else "check_fail"
            np.save(str(fp) + ".tmp.npy", pt); os.replace(str(fp) + ".tmp.npy", fp)
            np.savez(str(fm) + ".tmp.npz", status=status, thin_mm=FINE * THIN_N, info=json.dumps(info),
                     native_zooms=zo, src=json.dumps(dict(ct=str(ct_path(vol)), meta5=str(FIB5 / "work/meta" / f"{vol}.npz"))))
            os.replace(str(fm) + ".tmp.npz", fm)
            info["status"] = status
        if need_q:
            tq = time.time()
            Mm, maff, _ = canon(mraw, as_int16=False); del mraw
            Mm = Mm.astype(np.uint8)
            if Mm.shape != H.shape or not np.allclose(maff, aff, atol=1e-2):
                q = {"volume": vol, "status": "grid_mismatch"}
            else:
                f, st = features(H, Mm, aff)
                q = {"volume": vol, "status": st, "vol_src": "thin_native", "sec": round(time.time() - tq, 2), **f}
            json.dump(q, open(str(fq) + ".tmp", "w")); os.replace(str(fq) + ".tmp", fq)
            info["quant"] = q["status"]; info["quant_s"] = round(time.time() - tq, 2)
        return vol, info.get("status", "ok"), time.time() - t0, info
    except Exception as e:  # noqa: BLE001
        if isinstance(e, PermissionError):
            raise
        return vol, f"fail {type(e).__name__}: {e}"[:300], time.time() - t0, {"tb": traceback.format_exc()[-300:]}


def load_ids(ids_file):
    import csv
    ids = [l.strip() for l in open(ids_file) if l.strip()]
    coh = {r["volume"] for r in csv.DictReader(open(FIB5 / "work/cohort_full.csv")) if r["split"] == "train"}
    bad = [v for v in ids if v not in coh or not v.startswith("train_")]
    assert not bad, f"ids outside the train cohort: {bad[:5]}"
    return ids


def stage_extract(ids_file, nw, quant):
    for d in ("patches_thin", "meta_thin", "quant_thin"):
        (WK / d).mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    ids = load_ids(ids_file)
    log = open(ROOT / "logs/thin_extract_progress.txt", "a")
    flog = open(ROOT / "logs/thin_extract_cases.jsonl", "a")
    t = time.time(); k = 0; nok = 0; fails = []
    with Pool(nw, initializer=init, initargs=(quant,), maxtasksperchild=40) as p:
        for r in p.imap_unordered(one, ids, chunksize=1):
            k += 1
            if r[1] not in ("skip", "STOP"):
                flog.write(json.dumps({**r[3], "volume": r[0], "status": r[1], "sec": round(r[2], 2)}) + "\n"); flog.flush()
            if r[1] == "ok":
                nok += 1
            elif r[1] not in ("skip", "STOP"):
                fails.append(r[:2])
            if k % 100 == 0 or k == len(ids):
                log.write(f"{time.strftime('%m-%d %H:%M:%S')} {k}/{len(ids)} ok {nok} notok {len(fails)} "
                          f"wall {(time.time() - t) / k:.2f} s/case last={r[:3]}\n"); log.flush()
    J = dict(ids_file=str(ids_file), n=len(ids), n_ok_this_run=nok, n_notok=len(fails), fails=fails[:200],
             sec=round(time.time() - t), workers=nw, quant=quant)
    json.dump(J, open(ROOT / f"logs/thin_extract_{Path(ids_file).stem}.done", "w"), indent=1)
    print(json.dumps({k_: v for k_, v in J.items() if k_ != "fails"}), "fails:", fails[:10])


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "extract":
        q = "--quant" in sys.argv and sys.argv[sys.argv.index("--quant") + 1] == "1"
        stage_extract(sys.argv[2], int(sys.argv[3]), q)
    elif st == "pilot":
        ids = load_ids(sys.argv[2])[: int(sys.argv[3])]
        init(True)
        for d in ("patches_thin", "meta_thin", "quant_thin"):
            (WK / d).mkdir(parents=True, exist_ok=True)
        for v in ids:
            r = one(v)
            print(r[0], r[1], round(r[2], 1), json.dumps(r[3]), flush=True)
