"""Atelectasis lobe features, PURE 5 mm lineage (2026-11-23 rule: thin images only to create the 5 mm simulation).

Inputs (read-only, all from all5mm):
  image : all5mm vol5/<id>.npz|.nii.gz via a5_prep.load_vol5 (raw CT-RATE -> canonical -> det5mm thick_slab 5 mm slabs, native
          in-plane (2x2 binned when < 0.6 mm); no crop, no mask, no ft_cache).  Candidate dirs searched in order (rerun, redo, vol5).
  mask  : all5mm features/masks/<id>.nii.gz = TotalSegmentator total (fast) run ON THE 5 mm IMAGE (a5_gpu.py, nano5 job 482364,
          thin=False).  Lobes 10-14, trachea 16, heart 51, liver 5, vertebrae T1-T12 32-43, esophagus 15, aorta 52.
Per-case lineage checks (asserted, recorded in the output row):
  mask z spacing == 5.0; mask shape == image shape; mask affine == image affine (atol 1e-3); image z spacing == 5.0;
  for .npz images the stored simulation record says T_mm == 5.0.
Features: same names as the step-A lobe features, computed on the anisotropic 5 mm grid:
  per lobe volume / HU distribution / >-500, >-100, <-950 fractions / dense ml; 'solid' = HU > -300 after a 2-D in-plane
  opening per slice (cross, iterations = round(3 mm / pixel), i.e. removes in-plane structures < ~6 mm); largest 3-D component;
  centroid normalised to the (5 mm) lung bounding box; z extent; posterior-third >-500 fraction.
  chest: trachea / heart / oesophagus / aorta / lung-midline LR offset vs spine, lung base / apex height, per-slice convex hull
  of each hemithorax lung (2x in-plane stride), hull defect with HU > -300 not lung and not a TS organ.
No labels read.  train/dev ids only.  Output jsonl (resumable).
usage: python lobe5_feats.py --ids-file ids.txt --out f.jsonl --mask-dir D --vol-dirs d1,d2,... --a5-src S [--workers N]"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse, json, sys, time, multiprocessing as mp
import numpy as np

LOBES = ["LUL", "LLL", "RUL", "RML", "RLL"]
LOBE_ID = {"LUL": 10, "LLL": 11, "RUL": 12, "RML": 13, "RLL": 14}
_G = {}


def fetch(remote_path, local_path):
    """copy one file from the CT-rate host (REMOTE=user@host) when it is not present locally (pure copy, read-only on the host)."""
    import subprocess
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    tmp = local_path + f".part{os.getpid()}"
    with open(tmp, "wb") as fh:
        subprocess.run(["ssh", "-o", "BatchMode=yes", _G["remote"], f"cat {remote_path}"], stdout=fh, check=True)
    os.replace(tmp, local_path)
    return local_path


def find_img(cid):
    if _G.get("remote"):
        for ext in (".npz", ".nii.gz"):
            lp = os.path.join(_G["fetch_dir"], "vol5", cid + ext)
            if os.path.exists(lp):
                yield lp
    for d in _G["vol_dirs"]:
        for ext in (".npz", ".nii.gz"):
            p = os.path.join(d, cid + ext)
            if os.path.exists(p):
                yield p


def load_case(cid):
    import nibabel as nib
    import a5_prep
    mp_ = os.path.join(_G["mask_dir"], cid + ".nii.gz")
    fetched = []
    if not os.path.exists(mp_) and _G.get("remote"):
        mp_ = fetch(f"{_G['remote_mask_dir']}/{cid}.nii.gz", os.path.join(_G["fetch_dir"], "masks", cid + ".nii.gz")); fetched.append(mp_)
    if _G.get("remote") and not any(os.path.exists(os.path.join(d, cid + e)) for d in _G["vol_dirs"] for e in (".npz", ".nii.gz")):
        import subprocess
        ext = subprocess.run(["ssh", "-o", "BatchMode=yes", _G["remote"], f"ls {_G['remote_vol_dir']}/{cid}.npz {_G['remote_vol_dir']}/{cid}.nii.gz 2>/dev/null | head -1"],
                             capture_output=True, text=True).stdout.strip()
        if ext:
            fetched.append(fetch(ext, os.path.join(_G["fetch_dir"], "vol5", os.path.basename(ext))))
    _G["fetched"] = fetched
    m = nib.load(mp_)
    mz = [float(v) for v in m.header.get_zooms()[:3]]
    assert abs(mz[2] - 5.0) < 1e-3, f"mask z spacing {mz}"
    tried = []
    for p in find_img(cid):
        im = a5_prep.load_vol5(p)
        ok = im.shape == m.shape and np.allclose(im.affine, m.affine, atol=1e-3)
        tried.append((p, ok))
        if ok:
            iz = [float(v) for v in im.header.get_zooms()[:3]]
            assert abs(iz[2] - 5.0) < 1e-3, f"image z spacing {iz}"
            sim_T = None
            if p.endswith(".npz"):
                z = np.load(p)
                if "sim" in z.files:
                    sim_T = float(json.loads(str(z["sim"])).get("T_mm", np.nan))
                    assert abs(sim_T - 5.0) < 1e-6, f"sim T {sim_T}"
            H = np.asarray(im.dataobj).astype(np.float32).transpose(2, 1, 0)        # (z, y, x) canonical RAS
            M = np.asarray(m.dataobj).astype(np.uint8).transpose(2, 1, 0)
            lin = {"img": p, "img_zooms": iz, "mask": mp_, "mask_zooms": mz, "sim_T_mm": sim_T,
                   "fetched_from": _G.get("remote") if _G.get("fetched") else None}
            return H, M, iz, lin
    raise ValueError(f"no vol5 image matching the 5 mm mask grid: {tried}")


def lobe_stats(H, M, sp):
    from scipy import ndimage
    sx, sy, sz = sp
    vml = sx * sy * sz / 1000.0
    f = {}
    lung = np.isin(M, list(LOBE_ID.values()))
    zz, yy, xx = np.nonzero(lung.any((1, 2)))[0], np.nonzero(lung.any((0, 2)))[0], np.nonzero(lung.any((0, 1)))[0]
    lz0, lz1 = zz.min(), zz.max() + 1; ly0, ly1 = yy.min(), yy.max() + 1; lx0, lx1 = xx.min(), xx.max() + 1
    Hc, Mc = H[lz0:lz1, ly0:ly1, lx0:lx1], M[lz0:lz1, ly0:ly1, lx0:lx1]            # lung bbox from the 5 mm mask
    it = max(1, int(round(3.0 / sx)))
    st2 = ndimage.generate_binary_structure(2, 1)
    dense = Hc > -300
    solid = np.stack([ndimage.binary_opening(dense[k], structure=st2, iterations=it) for k in range(dense.shape[0])])
    for nm, lid in LOBE_ID.items():
        m = Mc == lid
        n = int(m.sum())
        f[f"{nm}_vol"] = n * vml
        if n < 20:
            for k in ["mean", "med", "p05", "p25", "p75", "p95", "sd", "f500", "f100", "f950", "d500", "d100", "solid", "solidcc",
                      "fsolid", "postf500", "cz", "cy", "cx", "ez"]:
                f[f"{nm}_{k}"] = np.nan
            continue
        v = Hc[m]
        q = np.percentile(v, [5, 25, 50, 75, 95])
        f[f"{nm}_mean"] = float(v.mean()); f[f"{nm}_sd"] = float(v.std())
        f[f"{nm}_p05"], f[f"{nm}_p25"], f[f"{nm}_med"], f[f"{nm}_p75"], f[f"{nm}_p95"] = map(float, q)
        f[f"{nm}_f500"] = float((v > -500).mean()); f[f"{nm}_f100"] = float((v > -100).mean()); f[f"{nm}_f950"] = float((v < -950).mean())
        f[f"{nm}_d500"] = float((v > -500).sum() * vml); f[f"{nm}_d100"] = float((v > -100).sum() * vml)
        sm = solid & m; ns = int(sm.sum())
        f[f"{nm}_solid"] = ns * vml; f[f"{nm}_fsolid"] = ns / n
        if ns:
            lab, _ = ndimage.label(sm, structure=np.ones((3, 3, 3)))
            f[f"{nm}_solidcc"] = float(np.bincount(lab.ravel())[1:].max() * vml)
        else:
            f[f"{nm}_solidcc"] = 0.0
        z, y, x = np.nonzero(m)
        f[f"{nm}_cz"] = float(z.mean() / max(Mc.shape[0], 1)); f[f"{nm}_cy"] = float(y.mean() / Mc.shape[1]); f[f"{nm}_cx"] = float(x.mean() / Mc.shape[2])
        f[f"{nm}_ez"] = float((np.percentile(z, 98) - np.percentile(z, 2)) * sz)
        y0, y1 = np.percentile(y, 2), np.percentile(y, 98)
        post = y <= y0 + (y1 - y0) / 3
        f[f"{nm}_postf500"] = float((Hc[z[post], y[post], x[post]] > -500).mean()) if post.any() else np.nan
    return f


def chest_stats(H, M, sp):
    from skimage.morphology import convex_hull_image
    sx, sy, sz = sp
    f = {}
    left = np.isin(M, [10, 11]); right = np.isin(M, [12, 13, 14]); lung = left | right
    lx = np.nonzero(lung)
    width = (np.percentile(lx[2], 99) - np.percentile(lx[2], 1)) * sx
    f["thorax_width_mm"] = float(width)
    vert = np.isin(M, list(range(32, 44)))
    spx = np.nonzero(vert)[2].mean() if vert.any() else np.nan
    f["spine_found"] = float(vert.any())
    for nm, ids in (("trachea", [16]), ("heart", [51]), ("esoph", [15]), ("aorta", [52])):
        m = np.isin(M, ids)
        f[f"{nm}_ml"] = float(m.sum() * sx * sy * sz / 1000)
        f[f"{nm}_xoff"] = float((np.nonzero(m)[2].mean() - spx) * sx / width) if (m.any() and np.isfinite(spx)) else np.nan
    meds = []
    for z in np.unique(lx[0]):
        lxs = np.nonzero(left[z])[1]; rxs = np.nonzero(right[z])[1]
        if len(lxs) > 20 and len(rxs) > 20:
            meds.append((np.percentile(lxs, 97) + np.percentile(rxs, 3)) / 2.0)
    f["mediast_mid_xoff"] = float((np.mean(meds) - spx) * sx / width) if meds and np.isfinite(spx) else np.nan
    for s, m in (("L", left), ("R", right)):
        zs = np.nonzero(m)[0]
        f[f"base_{s}_z"] = float(np.percentile(zs, 1) * sz) if len(zs) else np.nan
        f[f"apex_{s}_z"] = float(np.percentile(zs, 99) * sz) if len(zs) else np.nan
    f["base_R_minus_L_mm"] = f["base_R_z"] - f["base_L_z"]
    f["height_R_minus_L_mm"] = (f["apex_R_z"] - f["base_R_z"]) - (f["apex_L_z"] - f["base_L_z"])
    liver = M == 5
    f["liver_top_minus_Rbase_mm"] = float(np.percentile(np.nonzero(liver)[0], 99) * sz - f["base_R_z"]) if liver.any() else np.nan
    organ = (M > 0) & ~lung
    st = 2 if M.shape[1] > 300 else 1
    pa = sx * sy * st * st
    for s, m in (("L", left), ("R", right)):
        hv = dv = dd = 0
        for z in np.unique(np.nonzero(m)[0]):
            sl = m[z, ::st, ::st]
            if sl.sum() < 5:
                continue
            h = convex_hull_image(sl)
            hv += h.sum()
            dfc = h & ~sl & ~organ[z, ::st, ::st]
            dv += dfc.sum(); dd += (dfc & (H[z, ::st, ::st] > -300)).sum()
        f[f"hull_{s}_ml"] = hv * pa * sz / 1000; f[f"hulldef_{s}_ml"] = dv * pa * sz / 1000; f[f"hulldense_{s}_ml"] = dd * pa * sz / 1000
        f[f"lung_hull_ratio_{s}"] = (m[:, ::st, ::st].sum() / hv) if hv else np.nan
    return f


def one(cid):
    try:
        t = time.time()
        H, M, sp, lin = load_case(cid)
        f = {"volume": cid}
        f.update(lobe_stats(H, M, sp)); f.update(chest_stats(H, M, sp))
        f["lineage"] = lin; f["sec"] = round(time.time() - t, 2)
        for p in _G.get("fetched", []):
            os.remove(p)
        return json.dumps({k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in f.items()})
    except Exception as e:  # noqa: BLE001
        return json.dumps({"volume": cid, "error": repr(e)[:400]})


def init(mask_dir, vol_dirs, a5_src, remote, remote_mask_dir, remote_vol_dir, fetch_dir):
    sys.path.insert(0, a5_src)
    _G.update(mask_dir=mask_dir, vol_dirs=vol_dirs, remote=remote, remote_mask_dir=remote_mask_dir, remote_vol_dir=remote_vol_dir, fetch_dir=fetch_dir)
    try:
        os.nice(10)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True); ap.add_argument("--out", required=True); ap.add_argument("--mask-dir", required=True)
    ap.add_argument("--vol-dirs", required=True); ap.add_argument("--a5-src", required=True); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--split", default="")
    ap.add_argument("--remote", default=""); ap.add_argument("--remote-mask-dir", default=""); ap.add_argument("--remote-vol-dir", default="")
    ap.add_argument("--fetch-dir", default="")
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    if a.split:
        import csv
        sp = {r["volume"]: r["split"] for r in csv.DictReader(open(a.split))}
        bad = [i for i in ids if sp.get(i) not in ("train", "dev")]
        assert not bad, f"refused non train/dev ids: {bad[:3]}"
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try:
                done.add(json.loads(l)["volume"])
            except Exception:
                pass
    todo = [i for i in ids if i not in done]
    print(time.strftime("%F %T"), len(ids), "ids", len(todo), "todo", flush=True)
    t0 = time.time(); n = 0
    with mp.get_context("fork").Pool(a.workers, initializer=init, initargs=(a.mask_dir, a.vol_dirs.split(","), a.a5_src, a.remote, a.remote_mask_dir, a.remote_vol_dir, a.fetch_dir), maxtasksperchild=200) as pool, \
            open(a.out, "a") as fh:
        for r in pool.imap_unordered(one, todo, chunksize=2):
            fh.write(r + "\n"); n += 1
            if n % 500 == 0:
                fh.flush(); el = time.time() - t0
                print(time.strftime("%F %T"), n, f"{el / n:.2f} s/case ETA {(len(todo) - n) * el / n / 60:.0f} min", flush=True)
    print(time.strftime("%F %T"), "finished", n, flush=True)


if __name__ == "__main__":
    main()
