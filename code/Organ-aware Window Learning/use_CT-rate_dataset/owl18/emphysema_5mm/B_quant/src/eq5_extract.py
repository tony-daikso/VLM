#!/usr/bin/env python3
"""肺氣腫 lung-density quantification, PURE 5 mm lineage (2026-11-23 rule: thin images only to create the 5 mm simulation).

Inputs (read-only):
  image : all5mm vol5/<id>.npz|.nii.gz via a5_prep.load_vol5 (raw CT-RATE -> canonical -> det5mm thick_slab 5 mm boxcar slabs,
          native in-plane, 2x2 binned when < 0.6 mm).  The ONLY step that touched thin slices is a5_prep itself.
  mask  : all5mm features/masks/<id>.nii.gz (Spark: md5-identical copy nod5/masks5) = TotalSegmentator total fast run ON THE
          5 mm IMAGE (a5_gpu.py, thin=False).  Lobes 10-14, trachea 16, aorta 52.
Per-case lineage checks (asserted; recorded in the output row): mask z spacing == 5.0, image z spacing == 5.0, same shape,
affine allclose 1e-3; .npz sim record T_mm == 5.0.  An audit hook refuses any open() of thin data / old quant outputs /
test_locked / official valid.
HDD reads (/media/...) are done under owl18/hdd.lock (fcntl.flock, bytes read under the lock, decoded after) = pbt_wall5 run5.py.

Regions (all on the 5 mm grid): lung = lobes 10-14 eroded 1 px in-plane (chest-wall / mediastinal partial volume);
  whole, 5 lobes, upper / middle / lower zone (equal-lung-volume thirds along z), subpleural shell (<= 20 mm from the lung
  surface, anisotropic EDT on the un-eroded lung) and core (> 20 mm).
Per region: exact n / mean / sd / percentiles; HU histogram [-1100, -500) 1-HU bins + under / over counts (-> any threshold,
  kernel-specific thresholds, offset correction are computed post hoc from the histogram).
Smoothed variant: in-plane Gaussian sigma 1.0 mm (z untouched: the 5 mm boxcar already averages along z) -> whole / upper / lower
  histograms + clusters.
LAA clusters (6-connected 3-D, lung region): thresholds raw -950, raw -910, raw (-950 + air offset), smoothed -950: n clusters,
  D exponent (slope of log cumulative count vs log size, clusters >= 2 voxels, >= 10 clusters), count with equivalent sphere
  diameter >= 5 mm / >= 10 mm, LAA fraction in clusters >= 10 mm, largest cluster ml.
QC: tracheal air (label 16 eroded 2 px in-plane) median / p10 / p90 HU; tracheal lumen core (in-plane EDT >= 4 mm, fallback
  2.5 mm) median -> air_offset = core median + 1000 (used only when core median < -850); aortic blood (label 52 eroded 2 px).
No labels read.  train/dev ids only.  Output: <out>.jsonl (scalars + lineage, resumable) + <hist-dir>/<id>.npz (hist uint32).
usage: python eq5_extract.py --ids-file f --out o.jsonl --hist-dir D --mask-dir M --vol-dirs d1,d2 --a5-src S [--workers N]
       [--lock /media/daikso/Tony/CT-rate/owl18/hdd.lock] [--split split.csv]"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse, fcntl, gzip, io, json, sys, time, multiprocessing as mp
import numpy as np

LOBE_ID = {"LUL": 10, "LLL": 11, "RUL": 12, "RML": 13, "RLL": 14}
H0, H1 = -1100, -500                      # histogram range, 1-HU bins; + under / over
NB = H1 - H0
REGIONS = ["whole", "upper", "middle", "lower", "shell", "core", "LUL", "LLL", "RUL", "RML", "RLL", "s_whole", "s_upper", "s_lower"]
PCTS = [1, 5, 10, 15, 25, 50, 75, 90, 95]
FORBID = ("/CTDATA", "/owl18/masks/", "ft_cache", "crop_int16", "valid_fixed", "test_locked", "/masks_thin", "nodule_feats",
          "quant_raw", "em_quant", "fibrosis_analysis/work", "emphysema_analysis/work")
_G = {}


def _audit(ev, args):
    if ev != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    p = os.fsdecode(args[0]) if not isinstance(args[0], os.PathLike) else os.fspath(args[0])
    if isinstance(p, str):
        for f in FORBID:
            if f in p:
                raise PermissionError(f"eq5 guard: forbidden path opened: {p}")


def read_bytes(paths):
    lk = _G.get("lock")
    t = time.time()
    if _G.get("remote"):
        # remote CT-rate HDD: each file streamed by `flock <hdd.lock> cat <file>` on the CT-rate host (same lock as local readers)
        import subprocess, shlex
        b = []
        for p in paths:
            cmd = f"flock {shlex.quote(_G['remote_lock'])} cat {shlex.quote(p)}"
            b.append(subprocess.run(["ssh", "-o", "BatchMode=yes", _G["remote"], cmd], capture_output=True, check=True).stdout)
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


def candidates(cid):
    for d in _G["vol_dirs"]:
        for ext in (".npz", ".nii.gz"):
            p = os.path.join(d, cid + ext)
            if os.path.exists(p):
                yield p


def load_case(cid):
    import nibabel as nib
    import a5_prep
    mp_ = os.path.join(_G["mask_dir"], cid + ".nii.gz")
    if _G.get("remote"):
        cands = [_G["remote_files"][cid]]
    else:
        cands = list(candidates(cid))
    if not cands:
        raise FileNotFoundError("no vol5 file")
    bl, wait, rd = read_bytes([mp_] + cands)
    m = nib.Nifti1Image.from_bytes(gzip.decompress(bl[0]))
    mz = [float(v) for v in m.header.get_zooms()[:3]]
    assert abs(mz[2] - 5.0) < 1e-3, f"mask z spacing {mz}"
    tried = []
    for p, b in zip(cands, bl[1:]):
        ext = ".npz" if p.endswith(".npz") else ".nii.gz"
        tmp = f"/dev/shm/eq5_{os.getpid()}{ext}"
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
            H = np.asarray(im.dataobj).astype(np.int16).transpose(2, 1, 0)        # (z, y, x) canonical RAS, z up
            M = np.asarray(m.dataobj).astype(np.uint8).transpose(2, 1, 0)
            lin = {"img": p, "img_zooms": iz, "mask": mp_, "mask_zooms": mz, "sim_T_mm": sim_T, "lock_wait_s": round(wait, 2),
                   "read_s": round(rd, 2), "remote": _G.get("remote") or None}
            return H, M, iz, lin
        finally:
            os.remove(tmp)
    raise ValueError(f"no vol5 image matching the 5 mm mask grid: {tried}")


def hist(v):
    v = v.astype(np.int32)
    h = np.zeros(NB + 2, np.uint32)
    h[0] = (v < H0).sum(); h[-1] = (v >= H1).sum()
    inr = v[(v >= H0) & (v < H1)] - H0
    h[1:-1] = np.bincount(inr, minlength=NB)
    return h


def region_stats(v, nm, f, vml):
    f[f"{nm}_n"] = int(v.size); f[f"{nm}_ml"] = v.size * vml
    if v.size < 50:
        return
    vf = v.astype(np.float64)
    f[f"{nm}_mean"] = float(vf.mean()); f[f"{nm}_sd"] = float(vf.std())
    for p, q in zip(PCTS, np.percentile(v, PCTS)):
        f[f"{nm}_p{p:02d}"] = float(q)
    for t in (-950, -930, -910):
        f[f"{nm}_laa{-t}"] = float((v < t).mean())


def clusters(laa, sp, lung_n, tag, f):
    from scipy import ndimage
    vv = sp[0] * sp[1] * sp[2]                                # mm3 per voxel
    lab, n = ndimage.label(laa)
    f[f"cl{tag}_n"] = int(n); f[f"cl{tag}_n_per_l"] = n / max(lung_n * vv / 1e6, 1e-9)
    if n == 0:
        for k in ("D", "n5mm", "n10mm", "frac10mm", "max_ml", "mean_ml"):
            f[f"cl{tag}_{k}"] = 0.0 if k != "D" else None
        return
    s = np.bincount(lab.ravel())[1:].astype(np.float64)       # voxels
    d = (6 * s * vv / np.pi) ** (1 / 3)
    f[f"cl{tag}_n5mm"] = int((d >= 5).sum()); f[f"cl{tag}_n10mm"] = int((d >= 10).sum())
    f[f"cl{tag}_frac10mm"] = float(s[d >= 10].sum() / s.sum())
    f[f"cl{tag}_max_ml"] = float(s.max() * vv / 1000); f[f"cl{tag}_mean_ml"] = float(s.mean() * vv / 1000)
    s2 = s[s >= 2]
    if len(s2) >= 10:
        u, c = np.unique(s2, return_counts=True)
        cum = np.cumsum(c[::-1])[::-1]                         # N(>= u)
        if len(u) >= 3:
            f[f"cl{tag}_D"] = float(-np.polyfit(np.log(u), np.log(cum), 1)[0])
        else:
            f[f"cl{tag}_D"] = None
    else:
        f[f"cl{tag}_D"] = None


def features(H, M, sp):
    from scipy import ndimage
    sx, sy, sz = sp
    vml = sx * sy * sz / 1000.0
    f = {"sx": sx, "sy": sy, "sz": sz, "nz": int(H.shape[0])}
    lung0 = np.isin(M, list(LOBE_ID.values()))
    f["lung_raw_ml"] = float(lung0.sum() * vml)
    zz = np.nonzero(lung0.any((1, 2)))[0]; yy = np.nonzero(lung0.any((0, 2)))[0]; xx = np.nonzero(lung0.any((0, 1)))[0]
    m_ = 2
    z0, z1 = max(zz.min() - 1, 0), min(zz.max() + 2, H.shape[0])
    y0, y1 = max(yy.min() - m_, 0), min(yy.max() + 1 + m_, H.shape[1])
    x0, x1 = max(xx.min() - m_, 0), min(xx.max() + 1 + m_, H.shape[2])
    Hc, Mc, L0 = H[z0:z1, y0:y1, x0:x1], M[z0:z1, y0:y1, x0:x1], lung0[z0:z1, y0:y1, x0:x1]
    st_ip = np.zeros((3, 3, 3), bool); st_ip[1] = ndimage.generate_binary_structure(2, 1)
    L = ndimage.binary_erosion(L0, structure=st_ip, iterations=1)
    f["lung_ml"] = float(L.sum() * vml)
    # zones: equal-lung-volume thirds along z (z up)
    cnt = L.sum((1, 2)).astype(np.float64); cs = np.cumsum(cnt) / max(cnt.sum(), 1)
    zi = np.arange(L.shape[0])
    zone = np.where(cs <= 1 / 3, 0, np.where(cs <= 2 / 3, 1, 2))             # 0 lower, 1 middle, 2 upper
    Z = zone[zi][:, None, None]
    dist = ndimage.distance_transform_edt(L0, sampling=(sz, sy, sx))
    shell = L & (dist <= 20.0); core = L & (dist > 20.0)
    regs = {"whole": L, "upper": L & (Z == 2), "middle": L & (Z == 1), "lower": L & (Z == 0), "shell": shell, "core": core}
    for nm, lid in LOBE_ID.items():
        regs[nm] = L & (Mc == lid)
    Hs = ndimage.gaussian_filter(Hc.astype(np.float32), sigma=(0.0, 1.0 / sy, 1.0 / sx), mode="nearest")
    Hs = np.rint(Hs).astype(np.int16)
    hists = np.zeros((len(REGIONS), NB + 2), np.uint32)
    for i, nm in enumerate(REGIONS):
        if nm.startswith("s_"):
            src, r = Hs, regs[nm[2:]]
        else:
            src, r = Hc, regs[nm]
        v = src[r]
        hists[i] = hist(v)
        region_stats(v, nm, f, vml)
    # QC: tracheal air, aortic blood (whole volume, eroded 2 px in-plane)
    for nm, lid in (("trach", 16), ("aorta", 52)):
        m = M == lid
        if m.sum() > 0:
            me = ndimage.binary_erosion(m, structure=st_ip, iterations=2)
            v = H[me] if me.sum() >= 20 else H[m]
            f[f"{nm}_n"] = int(v.size)
            q = np.percentile(v, [10, 50, 90])
            f[f"{nm}_p10"], f[f"{nm}_med"], f[f"{nm}_p90"] = map(float, q)
        else:
            f[f"{nm}_n"] = 0
        if nm == "trach" and m.sum() > 0:
            # lumen core: in-plane distance to the trachea mask edge >= 4 mm (>= 2.5 mm fallback) -> no wall partial volume
            dt = np.stack([ndimage.distance_transform_edt(m[k], sampling=(sy, sx)) if m[k].any() else np.zeros(m.shape[1:])
                           for k in range(m.shape[0])])
            for r in (4.0, 2.5):
                c = dt >= r
                if c.sum() >= 20:
                    v = H[c]
                    f["trach_core_r"] = r; f["trach_core_n"] = int(v.size)
                    f["trach_core_med"] = float(np.median(v)); f["trach_core_p10"] = float(np.percentile(v, 10))
                    break
    ok_air = f.get("trach_core_n", 0) >= 20 and f.get("trach_core_med", 0) < -850
    off = (f["trach_core_med"] + 1000.0) if ok_air else 0.0
    f["air_offset_ok"] = bool(ok_air)
    f["air_offset"] = off
    ln = int(L.sum())
    clusters(L & (Hc < -950), sp, ln, "950", f)
    clusters(L & (Hc < -910), sp, ln, "910", f)
    clusters(L & (Hc < -950 + off), sp, ln, "950c", f)
    clusters(L & (Hs < -950), sp, ln, "950s", f)
    return f, hists


def one(cid):
    try:
        t = time.time()
        H, M, sp, lin = load_case(cid)
        f, hists = features(H, M, sp)
        tmp = os.path.join(_G["hist_dir"], f".{cid}.tmp.npz")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, hist=hists, regions=np.array(REGIONS), h0=H0, h1=H1)
        os.replace(tmp, os.path.join(_G["hist_dir"], cid + ".npz"))
        f = {"volume": cid, **f, "lineage": lin, "host": _G["host"], "sec": round(time.time() - t, 2)}
        return json.dumps({k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in f.items()})
    except Exception as e:  # noqa: BLE001
        return json.dumps({"volume": cid, "error": repr(e)[:400]})


def init(mask_dir, vol_dirs, a5_src, hist_dir, lock, host, remote="", remote_lock="", remote_files=None):
    sys.path.insert(0, a5_src)
    _G.update(mask_dir=mask_dir, vol_dirs=vol_dirs, hist_dir=hist_dir, lock=lock, host=host, remote=remote, remote_lock=remote_lock,
              remote_files=remote_files or {})
    sys.addaudithook(_audit)
    try:
        os.nice(10)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True); ap.add_argument("--out", required=True); ap.add_argument("--hist-dir", required=True)
    ap.add_argument("--mask-dir", required=True); ap.add_argument("--vol-dirs", required=True); ap.add_argument("--a5-src", required=True)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--lock", default=""); ap.add_argument("--split", default="")
    ap.add_argument("--host", default=os.uname()[1]); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--remote", default="", help="user@host: read vol5 + mask from that host (flock remote lock + cat)")
    ap.add_argument("--remote-lock", default="/media/daikso/Tony/CT-rate/owl18/hdd.lock")
    ap.add_argument("--remote-list", default="", help="file of remote vol5 paths (one per line); --mask-dir is then the REMOTE mask dir")
    ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args()
    rfiles = {}
    if a.remote:
        for l in open(a.remote_list):
            p = l.strip()
            if p:
                rfiles[os.path.basename(p).replace(".nii.gz", "").replace(".npz", "")] = p
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    assert not any(i.startswith(("valid", "test")) for i in ids), "refused non-train ids"
    if a.split:
        import csv
        sp = {r["volume"]: r["split"] for r in csv.DictReader(open(a.split))}
        bad = [i for i in ids if sp.get(i) not in ("train", "dev")]
        assert not bad, f"refused non train/dev ids: {bad[:3]}"
    os.makedirs(a.hist_dir, exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try:
                d = json.loads(l)
                if "error" not in d:
                    done.add(d["volume"])
            except Exception:
                pass
    for extra in [x for x in os.environ.get("EQ5_SKIP_JSONL", "").split(",") if x]:      # ids finished by the other host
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
    t0 = time.time(); n = 0
    stop = os.path.join(os.path.dirname(os.path.abspath(a.out)), "STOP")
    with mp.get_context("fork").Pool(a.workers, initializer=init, initargs=(a.mask_dir, a.vol_dirs.split(","), a.a5_src, a.hist_dir, a.lock, a.host,
                                                                                   a.remote, a.remote_lock, rfiles),
                                     maxtasksperchild=200) as pool, open(a.out, "a") as fh:
        for r in pool.imap_unordered(one, todo, chunksize=1):
            fh.write(r + "\n"); n += 1
            if n % 50 == 0:
                fh.flush(); el = time.time() - t0
                print(time.strftime("%F %T"), n, f"{el / n:.2f} s/case wall, ETA {(len(todo) - n) * el / n / 60:.0f} min", flush=True)
            if os.path.exists(stop):
                print("STOP file seen", flush=True); pool.terminate(); break
    print(time.strftime("%F %T"), "finished", n, flush=True)


if __name__ == "__main__":
    main()
