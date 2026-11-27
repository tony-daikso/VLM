#!/usr/bin/env python3
"""馬賽克衰減 (mosaic_attenuation_pattern) lobular-scale heterogeneity features, PURE 5 mm lineage (B 組, 2026-11-25).

Rule (11-23): thin slices only to create the 5 mm simulation.  Everything here is read from 5 mm products:
  image : all5mm vol5/<id>.npz|.nii.gz via a5_prep.load_vol5 (det5mm thick_slab 5 mm boxcar; npz carries sim.T_mm == 5.0)
  mask  : all5mm features/masks/<id>.nii.gz (= TotalSegmentator run ON THE 5 mm IMAGE; Spark nod5/masks5 is an md5-identical copy;
          the mask md5 is recorded per case and re-checked against the CT-rate all5mm copy in the analysis step)
Per-case asserts (recorded in 'lineage'): image z spacing == 5.0, mask z spacing == 5.0, identical shape, affine allclose 1e-3,
npz sim.T_mm == 5.0, image path inside .../all5mm/vol5*, mask path inside all5mm/features/masks or nod5/masks5.
An audit hook refuses any open() of thin data (CTDATA raw CT-RATE, owl18/masks thin TS, ft_cache, old 11-18 mosaic work),
test_locked or official valid.  /media reads are done under owl18/hdd.lock (fcntl.flock; bytes read under the lock).

Feature design (adapted from the void 11-18 thin-slice ma_hetero.py, re-calibrated for 5 mm partial volume):
  lung      = TS lobes 10-14; in-plane erosion ~2 mm AND z-erosion 1 slab (top / bottom slab of each lung mixes chest wall /
              diaphragm / liver inside the 5 mm boxcar)
  vessels   = (HU > Tv) | (in-plane band-pass residual G(0.5 mm) - G(4 mm) > Tres & HU > -880), dilated 1 px in-plane.
              Tv = clip(lung p50 + 250, -650, -400); Tres = clip(4 x robust (MAD) SD of the residual in lung, 60, 180).
              Re-calibrated for 5 mm partial volume: a 2 mm vessel crossing the slab only reaches about -500 HU and a 1 mm vessel
              about -670 HU, so the thin-slice fixed -500 misses most small vessels; the band-pass residual catches the small
              bright tubular remainder without touching lobular-scale (10-25 mm) density differences.  A white top-hat (6 mm)
              was tried first in the smoke test and rejected: noise-biased at 5 mm, it flagged 30-95 % of the lung as vessel.
  air       = HU < -980 excluded (bullae / airway lumen)
  grid      = in-plane block-mean of parenchymal HU to ~2 mm (count-weighted), z stays 5 mm
  smoothing = normalised convolution at sigma 3 / 8 / 20 mm (z sigma in 5 mm units)
  residual  R = S8 - median(S8 | side, z-tercile, AP-decile)  (removes gravity AP gradient and zone effect)
  features  whole / per lobe / per side x z-tercile: SD, IQR, p5, p95 of R, frac R<-30/-50 (lucent lobules), R>+30/+50;
            lobular contrast SD(S3 - S20), SD(S8 - S20); S8 bimodality + SD; regional spread (SD of side x tercile medians,
            lobe mean range); AP slope; global parenchymal HU p10/50/90, LAA-950/-856, lung volume;
            vascular ratio: local vessel density (8 mm) in the most lucent vs most dense R decile (mosaic perfusion =
            fewer / smaller vessels in the lucent areas) + corr(R, vessel density);
            clusters of R<-40 / R>+40 (3-D, 2 mm x 2 mm x 5 mm grid): count >= 1 ml per litre, largest ml, fraction in >= 1 ml.
No labels read.  train/dev ids only.  Output: <out>.jsonl (resumable).
usage: python mh5_extract.py --ids-file f --out o.jsonl --mask-dir M --vol-dirs d1,d2 --a5-src S [--workers N] [--lock L]
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
import argparse, fcntl, gzip, hashlib, io, json, sys, time, multiprocessing as mp
import numpy as np

LOB = {10: "LUL", 11: "LLL", 12: "RUL", 13: "RML", 14: "RLL"}
FORBID = ("/CTDATA", "/owl18/masks/", "ft_cache", "crop_int16", "valid_fixed", "test_locked", "/masks_thin", "nodule_feats",
          "mosaic_attenuation_analysis", "quant_raw")
_G = {}


def _audit(ev, args):
    if ev != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    p = os.fsdecode(os.fspath(args[0])) if isinstance(args[0], (bytes, os.PathLike)) else args[0]
    for f in FORBID:
        if f in p:
            raise PermissionError(f"mh5 guard: forbidden path opened: {p}")


def read_bytes(paths):
    lk = _G.get("lock"); t = time.time()
    if _G.get("remote"):
        # remote CT-rate HDD (D stage, = emphysema_5mm eq5_extract remote mode): each file streamed by
        # `flock <owl18/hdd.lock> cat <file>` on the CT-rate host, i.e. under the same lock as local readers
        import subprocess, shlex
        b = [subprocess.run(["ssh", "-o", "BatchMode=yes", _G["remote"], f"flock {shlex.quote(_G['remote_lock'])} cat {shlex.quote(p)}"],
                            capture_output=True, check=True).stdout for p in paths]
        return b, 0.0, time.time() - t
    if lk and any(p.startswith("/media/") for p in paths):
        with open(lk, "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                w = time.time() - t
                b = [open(p, "rb").read() for p in paths]
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
    else:
        w = 0.0
        b = [open(p, "rb").read() for p in paths]
    return b, w, time.time() - t - w


def load_case(cid):
    import nibabel as nib
    import a5_prep
    # mask dirs (comma list, first hit): all5mm/features/masks (CT-rate), nod5/masks5 (Spark md5-identical copy), or
    # B_hetero/work/masks_from_ct_all5mm (byte copies of CT-rate all5mm masks for the redo_bin ids missing from masks5)
    mps = [os.path.join(d, cid + ".nii.gz") for d in _G["mask_dir"].split(",")]
    mp_ = mps[0] if _G.get("remote") else next((p for p in mps if os.path.exists(p)), mps[0])
    assert any(t in mp_ for t in ("/all5mm/features/masks", "/nod5/masks5", "/B_hetero/work/masks_from_ct_all5mm")), \
        f"mask dir not all5mm 5 mm TS: {mp_}"
    if _G.get("remote"):
        cands = [_G["remote_files"][cid]] if cid in _G["remote_files"] else []
    else:
        cands = [os.path.join(d, cid + e) for d in _G["vol_dirs"] for e in (".npz", ".nii.gz") if os.path.exists(os.path.join(d, cid + e))]
    if not cands:
        raise FileNotFoundError("no vol5 file")
    bl, wait, rd = read_bytes([mp_] + cands)
    mmd5 = hashlib.md5(bl[0]).hexdigest()
    m = nib.Nifti1Image.from_bytes(gzip.decompress(bl[0]))
    mz = [float(v) for v in m.header.get_zooms()[:3]]
    assert abs(mz[2] - 5.0) < 1e-3, f"mask z spacing {mz}"
    tried = []
    for p, b in zip(cands, bl[1:]):
        assert "/all5mm/vol5" in p, f"image not all5mm vol5: {p}"
        ext = ".npz" if p.endswith(".npz") else ".nii.gz"
        tmp = f"/dev/shm/mh5_{os.getpid()}{ext}"
        with open(tmp, "wb") as fh:
            fh.write(b)
        try:
            im = a5_prep.load_vol5(tmp)
            ok = im.shape == m.shape and np.allclose(im.affine, m.affine, atol=1e-3)
            tried.append((p, ok))
            if not ok:
                continue
            iz = [float(v) for v in im.header.get_zooms()[:3]]
            assert abs(iz[2] - 5.0) < 1e-3, f"image z spacing {iz}"
            sim_T = None
            if ext == ".npz":
                z = np.load(io.BytesIO(b))
                if "sim" in z.files:
                    sim_T = float(json.loads(str(z["sim"])).get("T_mm", np.nan))
                    assert abs(sim_T - 5.0) < 1e-6, f"sim T {sim_T}"
            H = np.asarray(im.dataobj).astype(np.int16).transpose(2, 1, 0)    # (z, y, x) canonical RAS: z up, y anterior
            M = np.asarray(m.dataobj).astype(np.uint8).transpose(2, 1, 0)
            lin = {"img": p, "img_zooms": iz, "mask": mp_, "mask_zooms": mz, "mask_md5": mmd5, "same_grid": True,
                   "sim_T_mm": sim_T, "lock_wait_s": round(wait, 2), "read_s": round(rd, 2), "remote": _G.get("remote") or None}
            return H, M, iz, lin
        finally:
            os.remove(tmp)
    raise ValueError(f"no vol5 image matching the 5 mm mask grid: {tried}")


def nconv(h, w, sig_vox):
    from scipy import ndimage as ndi
    a = ndi.gaussian_filter(h * w, sig_vox, mode="constant", truncate=3.0)
    b = ndi.gaussian_filter(w, sig_vox, mode="constant", truncate=3.0)
    return np.where(b > 0.15, a / np.maximum(b, 1e-3), np.nan).astype(np.float32)


def rstats(r, pre, f):
    r = r[np.isfinite(r)]
    if r.size < 200:
        return
    q = np.percentile(r, [5, 25, 75, 95])
    f[pre + "sd"] = float(r.std()); f[pre + "iqr"] = float(q[2] - q[1]); f[pre + "p5"] = float(q[0]); f[pre + "p95"] = float(q[3])
    for t in (30, 50):
        f[pre + f"lo{t}"] = float((r < -t).mean()); f[pre + f"hi{t}"] = float((r > t).mean())


def bimodality(x):
    x = x[np.isfinite(x)]
    if x.size < 200:
        return np.nan
    from scipy.stats import skew, kurtosis
    n = x.size; g = skew(x); k = kurtosis(x)
    return float((g * g + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


def blockred(a, k):
    """sum over k x k in-plane blocks of a (z, y, x) array (cropped to a multiple of k)."""
    z, y, x = a.shape
    a = a[:, : y // k * k, : x // k * k]
    return a.reshape(z, y // k, k, x // k, k).sum((2, 4))


def clusters(mask, vml, lung_l, tag, f):
    from scipy import ndimage as ndi
    lab, n = ndi.label(mask)
    if n == 0:
        f[f"cl{tag}_n1ml_per_l"] = 0.0; f[f"cl{tag}_max_ml"] = 0.0; f[f"cl{tag}_frac1ml"] = 0.0
        return
    s = np.bincount(lab.ravel())[1:].astype(np.float64) * vml
    f[f"cl{tag}_n1ml_per_l"] = float((s >= 1.0).sum() / max(lung_l, 1e-3))
    f[f"cl{tag}_max_ml"] = float(s.max())
    f[f"cl{tag}_frac1ml"] = float(s[s >= 1.0].sum() / max(lung_l * 1000, 1e-3))


def features(H, M, sp):
    from scipy import ndimage as ndi
    sx, sy, sz = sp
    f = {"sx": sx, "sy": sy, "sz": sz, "nz": int(H.shape[0])}
    lung0 = (M >= 10) & (M <= 14)
    f["lung_ml"] = float(lung0.sum() * sx * sy * sz / 1000)
    zz = np.nonzero(lung0.any((1, 2)))[0]; yy = np.nonzero(lung0.any((0, 2)))[0]; xx = np.nonzero(lung0.any((0, 1)))[0]
    sl = (slice(max(zz.min() - 1, 0), zz.max() + 2), slice(max(yy.min() - 3, 0), yy.max() + 4), slice(max(xx.min() - 3, 0), xx.max() + 4))
    Hc = H[sl].astype(np.float32); Mc = M[sl]; L0 = lung0[sl]
    hl = Hc[L0]
    f["lung_mean"] = float(hl.mean())
    f["lung_p10"], f["lung_p50"], f["lung_p90"] = [float(v) for v in np.percentile(hl, [10, 50, 90])]
    f["laa950"] = float((hl < -950).mean()); f["laa856"] = float((hl < -856).mean())
    # erosion: in-plane ~2 mm + 1 slab in z (5 mm partial volume at apex / diaphragm)
    st_ip = np.zeros((3, 3, 3), bool); st_ip[1] = ndi.generate_binary_structure(2, 1)
    it = max(1, int(round(2.0 / sx)))
    L = ndi.binary_erosion(L0, structure=st_ip, iterations=it)
    st_z = np.zeros((3, 3, 3), bool); st_z[:, 1, 1] = True
    L = ndi.binary_erosion(L, structure=st_z, iterations=1)
    f["lung_er_frac"] = float(L.sum() / max(L0.sum(), 1))
    # vessels (re-calibrated for 5 mm): absolute threshold Tv OR in-plane band-pass (DoG 0.5 mm / 4 mm) residual above an adaptive
    # noise-scaled threshold (top-hat was noise-biased at 5 mm; DoG residual of pure noise ~ noise SD)
    tv = float(np.clip(f["lung_p50"] + 250.0, -650.0, -400.0)); f["Tv"] = tv
    g1 = ndi.gaussian_filter(Hc, (0.0, 0.5 / sy, 0.5 / sx))
    bg = ndi.gaussian_filter(Hc, (0.0, 4.0 / sy, 4.0 / sx))
    res = g1 - bg; del g1, bg
    rl = res[L]
    mad = float(np.median(np.abs(rl - np.median(rl)))) * 1.4826
    tr = float(np.clip(4.0 * mad, 60.0, 180.0)); f["res_mad"] = mad; f["Tres"] = tr
    vess = (Hc > tv) | ((res > tr) & (Hc > -880.0))
    vess = ndi.binary_dilation(vess, structure=st_ip, iterations=1)
    del res
    air = Hc < -980
    par = L & ~vess & ~air
    f["vess_frac"] = float((L & vess).sum() / max(L.sum(), 1)); f["air_frac"] = float((L & air).sum() / max(L.sum(), 1))
    f["par_frac"] = float(par.sum() / max(L.sum(), 1))
    hp = Hc[par]
    if hp.size < 2000:
        raise ValueError(f"too few parenchyma voxels {hp.size}")
    f["par_mean"] = float(hp.mean()); f["par_sd"] = float(hp.std())
    f["par_p10"], f["par_p50"], f["par_p90"] = [float(v) for v in np.percentile(hp, [10, 50, 90])]
    # ~2 mm in-plane block grid (count-weighted mean), z = 5 mm
    b = max(1, int(round(2.0 / sx)))
    cnt = blockred(par.astype(np.float32), b); hs = blockred(np.where(par, Hc, 0).astype(np.float32), b)
    lcnt = blockred(L.astype(np.float32), b); vcnt = blockred((L & vess).astype(np.float32), b)
    # block label = majority lobe of lung voxels
    lobe_b = np.zeros(cnt.shape, np.uint8); best = np.zeros(cnt.shape, np.float32)
    for code in LOB:
        c = blockred((L & (Mc == code)).astype(np.float32), b)
        upd = c > best; lobe_b[upd] = code; best[upd] = c[upd]
    w = cnt / float(b * b)                                     # parenchymal fraction of block
    hb = np.where(cnt > 0, hs / np.maximum(cnt, 1), 0).astype(np.float32)
    gz = (sz, sy * b, sx * b); f["grid_mm"] = [round(g, 3) for g in gz]
    sig = lambda s: tuple(s / g for g in gz)
    S3 = nconv(hb, w, sig(3.0)); S8 = nconv(hb, w, sig(8.0)); S20 = nconv(hb, w, sig(20.0))
    lw = lcnt / float(b * b)
    vd = nconv(np.where(lcnt > 0, vcnt / np.maximum(lcnt, 1), 0).astype(np.float32), lw, sig(8.0))   # local vessel density
    P = (w >= 0.5) & (lobe_b > 0)
    Z, Y, X = np.nonzero(P)
    lb = lobe_b[P]; side = (lb <= 11).astype(np.int64)                    # 1 = left, 0 = right
    zone = np.zeros(Z.shape, np.int64)
    for s_ in (0, 1):
        m_ = side == s_
        if m_.sum() == 0:
            continue
        z0, z1 = Z[m_].min(), Z[m_].max()
        zone[m_] = np.minimum(((Z[m_] - z0) * 3) // max(z1 - z0 + 1, 1), 2)
    y0, y1 = Y.min(), Y.max(); apd = np.minimum(((Y - y0) * 10) // max(y1 - y0 + 1, 1), 9)   # 0 = posterior (dependent)
    s8 = S8[P]; s3 = S3[P]; s20 = S20[P]; v8 = vd[P]
    ok = np.isfinite(s8)
    f["n_blocks"] = int(ok.sum())
    yc = Y[ok] * gz[1] / 10.0
    f["ap_slope"] = float(np.polyfit(yc, s8[ok], 1)[0]) if ok.sum() > 500 else np.nan
    key = (side * 3 + zone) * 10 + apd
    R = np.full(s8.shape, np.nan, np.float32)
    for kk in np.unique(key):
        sel = (key == kk) & ok
        if sel.sum() >= 30:
            R[sel] = s8[sel] - np.median(s8[sel])
    Lc = s3 - s20; L8 = s8 - s20
    rstats(R, "R_", f)
    f["L_sd"] = float(np.nanstd(Lc)); f["L8_sd"] = float(np.nanstd(L8))
    f["S8_bimod"] = bimodality(s8); f["S8_sd"] = float(np.nanstd(s8))
    # regional spread (not removed by R): side x tercile medians, lobe means
    meds = [np.nanmedian(s8[(side == si) & (zone == zi)]) for si in (0, 1) for zi in (0, 1, 2) if ((side == si) & (zone == zi) & ok).sum() > 50]
    f["reg_med_sd"] = float(np.std(meds)) if len(meds) >= 4 else np.nan
    for code, nm in LOB.items():
        sel = lb == code
        rstats(R[sel], f"R_{nm}_", f)
        f[f"L_{nm}_sd"] = float(np.nanstd(Lc[sel])) if sel.sum() > 200 else np.nan
        f[f"S8_{nm}_mean"] = float(np.nanmean(s8[sel])) if sel.sum() > 200 else np.nan
    lm = [f[f"S8_{nm}_mean"] for nm in LOB.values() if np.isfinite(f[f"S8_{nm}_mean"])]
    f["lobe_mean_range"] = float(max(lm) - min(lm)) if len(lm) >= 3 else np.nan
    for si, sn in enumerate("RL"):
        for zi, zn in enumerate(["low", "mid", "up"]):
            sel = (side == si) & (zone == zi)
            rstats(R[sel], f"R_{sn}{zn}_", f)
    # vascular ratio (mosaic perfusion: fewer vessels in lucent lobules)
    okv = np.isfinite(R) & np.isfinite(v8)
    if okv.sum() > 500:
        q10, q90 = np.percentile(R[okv], [10, 90])
        lo = okv & (R <= q10); hi = okv & (R >= q90)
        f["v_lo"] = float(v8[lo].mean()); f["v_hi"] = float(v8[hi].mean())
        f["v_ratio"] = float(f["v_lo"] / f["v_hi"]) if f["v_hi"] > 0 else np.nan
        f["v_corr"] = float(np.corrcoef(R[okv], v8[okv])[0, 1])
        lo30 = okv & (R < -30)
        f["v_lo30"] = float(v8[lo30].mean() - v8[okv].mean()) if lo30.sum() > 30 else np.nan
    # clusters of lucent / dense residual on the block grid
    Rg = np.full(S8.shape, np.nan, np.float32); Rg[P] = R
    vml = gz[0] * gz[1] * gz[2] / 1000.0
    lung_l = float(P.sum() * vml / 1000.0)
    with np.errstate(invalid="ignore"):
        clusters(Rg < -40, vml, lung_l, "lo40", f); clusters(Rg > 40, vml, lung_l, "hi40", f)
    return f


def one(cid):
    try:
        t = time.time()
        H, M, sp, lin = load_case(cid)
        f = features(H, M, sp)
        f = {"volume": cid, **f, "lineage": lin, "host": _G["host"], "sec": round(time.time() - t, 2)}
        return json.dumps({k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in f.items()})
    except Exception as e:  # noqa: BLE001
        return json.dumps({"volume": cid, "error": repr(e)[:400], "host": _G.get("host")})


def init(mask_dir, vol_dirs, a5_src, lock, host, remote="", remote_lock="", remote_files=None):
    sys.path.insert(0, a5_src)
    _G.update(mask_dir=mask_dir, vol_dirs=vol_dirs, lock=lock, host=host, remote=remote, remote_lock=remote_lock,
              remote_files=remote_files or {})
    sys.addaudithook(_audit)
    try:
        os.nice(10)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--mask-dir", required=True); ap.add_argument("--vol-dirs", required=True); ap.add_argument("--a5-src", required=True)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--lock", default="")
    ap.add_argument("--host", default=os.uname()[1]); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--remote", default="", help="user@host: read vol5 + mask from that host (flock remote lock + cat)")
    ap.add_argument("--remote-lock", default="/media/daikso/Tony/CT-rate/owl18/hdd.lock")
    ap.add_argument("--remote-list", default="", help="remote vol5 paths, one per line; --mask-dir is then the REMOTE mask dir")
    ap.add_argument("--reverse", action="store_true"); ap.add_argument("--skip-jsonl", default="", help="comma list: ids done elsewhere")
    a = ap.parse_args()
    rfiles = {}
    if a.remote:
        for l in open(a.remote_list):
            p = l.strip()
            if p:
                rfiles[os.path.basename(p).replace(".nii.gz", "").replace(".npz", "")] = p
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    assert not any(i.startswith(("valid", "test")) for i in ids), "refused non-train ids"
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try:
                d = json.loads(l)
                if "error" not in d:
                    done.add(d["volume"])
            except Exception:
                pass
    for extra in [x for x in a.skip_jsonl.split(",") if x]:
        if os.path.exists(extra):
            for l in open(extra):
                try:
                    d = json.loads(l)
                    if "error" not in d:
                        done.add(d["volume"])
                except Exception:
                    pass
    todo = [i for i in ids if i not in done]
    if a.reverse:
        todo = todo[::-1]
    if a.limit:
        todo = todo[:a.limit]
    print(time.strftime("%F %T"), len(ids), "ids", len(todo), "todo", flush=True)
    t0 = time.time(); n = 0; nerr = 0
    stop = os.path.join(os.path.dirname(os.path.abspath(a.out)), "STOP")
    with mp.get_context("fork").Pool(a.workers, initializer=init, initargs=(a.mask_dir, a.vol_dirs.split(","), a.a5_src, a.lock, a.host,
                                                                                   a.remote, a.remote_lock, rfiles),
                                     maxtasksperchild=100) as pool, open(a.out, "a") as fh:
        for r in pool.imap_unordered(one, todo, chunksize=1):
            fh.write(r + "\n"); n += 1; nerr += '"error"' in r
            if n % 25 == 0 or n <= 2:
                fh.flush(); el = time.time() - t0
                print(time.strftime("%F %T"), n, f"err {nerr}", f"{el / n:.2f} s/case wall, ETA {(len(todo) - n) * el / n / 60:.0f} min", flush=True)
            if os.path.exists(stop):
                print("STOP file seen", flush=True); pool.terminate(); break
    print(time.strftime("%F %T"), "finished", n, "errors", nerr, flush=True)


if __name__ == "__main__":
    main()
