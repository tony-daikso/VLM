"""airway_emb_5mm step 1 (Spark CPU, HF download): SIMULATED 5 mm input for TS lung_vessels (Dataset117).

Per case (identical to airway_emb_pilot/src/ae_prep.py up to the crop, then the det5mm 5 mm simulation):
  1. raw CT-RATE .nii.gz downloaded from HuggingFace ibrahimhamamci/CT-RATE (deleted right after reading), TS total lobe mask
     (owl18/masks copy), lungs + 10 mm crop (TS crop_to_mask semantics), as_closest_canonical  -> h (X,Y,Z) int16 at the NATIVE
     spacing zc (third axis = cranio-caudal).
  2. 5 mm simulation = det5mm/src/ne_stage2_copy.py thick_slab() copied VERBATIM (verified numerically identical on CT-rate,
     see ae5_selftest.py): along z only, linear upsample (torch, align_corners=False) to 0.5 mm, contiguous 5 mm boxcar slabs
     (slab thickness = slab spacing = 5.0 mm, 10 sub-slices, phase 0 = slab edge at the crop start, last partial slab
     edge-replicated), back to the native z grid with scipy.ndimage.zoom(order=1, mode="nearest", grid_mode=True), rint.
     det5mm applied it on the 1.5 mm iso cache; here it is applied on the native z spacing of the canonical crop (thin slices).
  3. resample to VS = 0.703125 x 0.703125 x 1.0 (Dataset117 plan spacing) exactly as ae_prep.resample_vs (torch trilinear,
     align_corners=True; lobes nearest)  => the ONLY image the model sees is 5 mm-sim.
  4. densitometry (nodule_feats extract_nod.densitometry, copied) on the 5 mm-sim native-grid crop, lobe labels 10..14 -> d_*.
  5. lobe15 = TS change_spacing(lobe crop, 1.5 mm, order 0) as in extract_nod (only used for distance-to-lung-surface in
     airway_stats).
  stage5/<id>.npz : hu (blosc2 int16, 5 mm-sim on VS), lobe (blosc2 uint8 VS), lobe15 (blosc2 uint8), dens (json, 5 mm-sim),
                    zooms_native, vs, bbox, shape, sim (json of the parameters)
  QC ids (--qc-ids): additionally stagethin/<id>.npz = the thin-slice pilot input (no slab) + thin densitometry, from the
                    same raw read (reference for the segmentation-degradation check only; never a model result).
Only train/dev ids accepted (split.csv). usage:
  AE_RAW=... AE_MASKS=... python ae5_prep.py --ids-file lists/ids_order.txt --qc-ids lists/ids_qc50.txt --workers 8"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

A = Path(os.environ.get("AE_ROOT", str(Path.home() / "Desktop/Tony/airway_emb_5mm")))
RAW = Path(os.environ.get("AE_RAW", str(A / "raw")))
CT = RAW / "dataset"
MASKS = Path(os.environ.get("AE_MASKS", str(A / "masks")))
SPLIT = Path(os.environ.get("AE_SPLIT", str(A / "lists/split.csv")))
VS = (0.703125, 0.703125, 1.0)
SIM = dict(recipe="det5mm ne_stage2_copy.thick_slab (verbatim)", T_mm=5.0, fine_mm=0.5, phase_mm=0.0, axis="z (canonical S)",
           upsample="torch linear align_corners=False", slab="boxcar mean of 10 sub-slices, spacing = thickness = 5 mm",
           back="scipy.ndimage.zoom order=1 mode=nearest grid_mode=True to the native z grid",
           to_model="torch trilinear align_corners=True to 0.703125x0.703125x1.0 (Dataset117 plan spacing)")
HMIN, HMAX = -1100, 500   # = extract_nod
NB = HMAX - HMIN + 1
TRACHEA = 16
_G = {}


# ------------------------------------------------------------------ det5mm 5 mm simulation (VERBATIM copy of
# /media/daikso/Tony/CT-rate/owl18/det5mm/src/ne_stage2_copy.py thick_slab, md5 of that file be36439556a949cf5250d5c6e310409b)
def thick_slab(x, sp=1.5, T=5.0, fine=0.5):
    """x (z,y,x) at sp mm -> 5 mm boxcar slabs (spacing = thickness = T) -> back to sp (scipy zoom order 1) on x's grid."""
    import torch
    import torch.nn.functional as F
    from scipy import ndimage as ndi
    n = x.shape[0]
    k = int(round(T / fine))
    nf = int(round(n * sp / fine))
    t = torch.from_numpy(x.astype(np.float32))
    Y, X = t.shape[1:]
    f = F.interpolate(t.permute(1, 2, 0).reshape(1, Y * X, n), size=nf, mode="linear", align_corners=False)[0]
    f = f.reshape(Y, X, nf).permute(2, 0, 1)
    ns = int(np.ceil(nf / k))
    if ns * k > nf:      # edge-replicate the last partial slab
        f = torch.cat([f, f[-1:].expand(ns * k - nf, *f.shape[1:])], 0)
    slab = f.reshape(ns, k, *f.shape[1:]).mean(1).numpy()
    nb = int(round(ns * T / sp))
    back = ndi.zoom(slab, (nb / ns, 1, 1), order=1, mode="nearest", grid_mode=True)
    if back.shape[0] < n:
        back = np.concatenate([back, np.repeat(back[-1:], n - back.shape[0], 0)], 0)
    return np.rint(back[:n]).astype(np.int32), slab


# ------------------------------------------------------------------ densitometry (copied from nodule_feats/src/extract_nod.py)
def hist_stats(h, vox_ml):
    n = int(h.sum())
    if n < 50:
        return dict(vol_ml=n * vox_ml, n=n)
    hu = np.arange(HMIN, HMAX + 1, dtype=np.float64)
    mean = float((h * hu).sum() / n)
    sd = float(np.sqrt(max((h * (hu - mean) ** 2).sum() / n, 0)))
    c = np.cumsum(h) / n
    pc = lambda q: float(hu[min(np.searchsorted(c, q), NB - 1)])
    fr = lambda lo, hi: float(h[(hu >= lo) & (hu <= hi)].sum() / n)
    return dict(vol_ml=n * vox_ml, n=n, mean=mean, sd=sd, laa950=fr(-5000, -951), laa910=fr(-5000, -911), laa856=fr(-5000, -857),
                haa=fr(-600, -250), dense250=fr(-249, 5000), p5=pc(.05), p15=pc(.15), p50=pc(.5), p85=pc(.85), p95=pc(.95))


def densitometry(hu, lab, affine, zooms):
    vox_ml = float(np.prod(zooms)) / 1000.0
    dens = {"zooms": [float(z) for z in zooms], "shape": list(hu.shape)}
    lung = (lab >= 10) & (lab <= 14)
    nz = np.nonzero(lung | (lab == TRACHEA))
    bb = tuple(slice(int(w.min()), int(w.max()) + 1) for w in nz)
    lb, hb = lab[bb], hu[bb]
    sel = (lb >= 10) & (lb <= 14)
    hv = np.clip(hb[sel], HMIN, HMAX).astype(np.int64) - HMIN
    code = (lb[sel].astype(np.int64) - 10) * NB + hv
    H = np.bincount(code, minlength=5 * NB).reshape(5, NB)
    grp = {"lung": [0, 1, 2, 3, 4], "LUL": [0], "LLL": [1], "RUL": [2], "RML": [3], "RLL": [4],
           "left": [0, 1], "right": [2, 3, 4], "upper": [0, 2], "lower": [1, 4]}
    for g, rr in grp.items():
        dens[g] = hist_stats(H[rr].sum(0), vox_ml)
    ax = int(np.argmax(np.abs(affine[2, :3])))
    zi = np.nonzero(sel)[ax] + bb[ax].start
    z0, z1 = zi.min(), zi.max()
    zone = np.minimum(((zi - z0) * 3) // max(z1 - z0 + 1, 1), 2)
    if affine[2, ax] < 0:
        zone = 2 - zone
    side = np.where(lb[sel] <= 11, 0, 1)
    Hz = np.bincount(zone * NB + hv, minlength=3 * NB).reshape(3, NB)
    Hzs = np.bincount((side * 3 + zone) * NB + hv, minlength=6 * NB).reshape(6, NB)
    for j, nm in enumerate(["zlow", "zmid", "zup"]):
        dens[nm] = hist_stats(Hz[j], vox_ml)
        dens["L_" + nm] = hist_stats(Hzs[j], vox_ml)
        dens["R_" + nm] = hist_stats(Hzs[3 + j], vox_ml)
    return dens


def ct_path(vol):
    sp, n, s, _ = vol.split("_")
    return CT / ("train_fixed" if sp == "train" else "valid_fixed") / f"{sp}_{n}" / f"{sp}_{n}_{s}" / f"{vol}.nii.gz"


def _init(qc):
    os.nice(10)
    import torch
    torch.set_num_threads(1)
    _G["qc"] = qc


def pack(a):
    import blosc2
    return np.frombuffer(blosc2.pack_array2(np.ascontiguousarray(a), cparams={"codec": blosc2.Codec.ZSTD, "clevel": 3,
                                            "filters": [blosc2.Filter.BITSHUFFLE], "nthreads": 1}), np.uint8)


def resample_vs(h, lb, zc):
    """= airway_emb_pilot ae_prep.resample_vs"""
    import torch
    import torch.nn.functional as F
    shp = tuple(int(round(s * a / b)) for s, a, b in zip(h.shape, zc, VS))
    if shp == tuple(h.shape):
        return h, lb
    with torch.no_grad():
        x = F.interpolate(torch.from_numpy(h).float()[None, None], size=shp, mode="trilinear", align_corners=True)[0, 0]
        h2 = x.round_().clamp_(-32768, 32767).short().numpy()
        del x
        l2 = F.interpolate(torch.from_numpy(lb).float()[None, None], size=shp, mode="nearest")[0, 0].byte().numpy()
    return h2, l2


def _save(path, **kw):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **kw)
    os.replace(tmp, path)


def _prep(cid):
    import nibabel as nib
    from totalsegmentator.alignment import as_closest_canonical
    from totalsegmentator.resampling import change_spacing
    tm = {}
    try:
        if (A / "STOP").exists():
            return cid, "STOP", tm
        t = time.time()
        raw = open(ct_path(cid), "rb").read()
        os.remove(ct_path(cid))
        tm["read_s"] = time.time() - t
        t = time.time()
        img = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
        del raw
        msk = nib.load(str(MASKS / f"{cid}.nii.gz"))
        if msk.shape != img.shape or not np.allclose(msk.affine, img.affine, atol=1e-3):
            from nibabel.processing import resample_from_to
            msk = resample_from_to(msk, img, order=0)
        zooms = np.array(img.header.get_zooms()[:3], float)
        if img.ndim != 3 or np.any(~np.isfinite(zooms)) or np.any(zooms <= 0):
            raise ValueError(f"bad geometry {img.shape} {zooms}")
        hu = np.asanyarray(img.dataobj)
        if hu.dtype != np.int16:
            hu = np.clip(np.rint(hu), -2048, 4000).astype(np.int16)
        lab = np.asanyarray(msk.dataobj).astype(np.uint8)
        lung = (lab >= 10) & (lab <= 14)
        if lung.sum() < 1000:
            raise ValueError(f"lung mask too small ({int(lung.sum())} vox)")
        addon = (np.array([10, 10, 10]) / zooms).astype(int)
        nz = np.nonzero(lung)
        bbox = [[max(0, int(w.min()) - a_), min(n_, int(w.max()) + 1 + a_)] for w, a_, n_ in zip(nz, addon, lung.shape)]
        sl = tuple(slice(a_, b_) for a_, b_ in bbox)
        aff = np.copy(img.affine)
        aff[:3, 3] = np.dot(img.affine, np.array([bbox[0][0], bbox[1][0], bbox[2][0], 1]))[:3]
        img_c = as_closest_canonical(nib.Nifti1Image(hu[sl].astype(np.int32), aff))
        lob_c = as_closest_canonical(nib.Nifti1Image(np.where(lung[sl], lab[sl] - 9, 0).astype(np.uint8), aff))
        del hu, lab, lung
        h = np.asarray(img_c.dataobj).astype(np.int16)
        lb = np.asarray(lob_c.dataobj).astype(np.uint8)
        zc = np.array(img_c.header.get_zooms()[:3], float)
        tm["crop_s"] = time.time() - t
        t = time.time()
        lob15 = change_spacing(lob_c, [1.5, 1.5, 1.5], order=0, dtype=np.uint8, nr_cpus=1)
        lobe15 = np.asarray(lob15.dataobj).astype(np.uint8)
        lab_c = np.where(lb > 0, lb + 9, 0).astype(np.uint8)
        # ---- 5 mm simulation on the native z grid (canonical: axis 2 = S); thick_slab wants (z, y, x)
        x5, _ = thick_slab(np.ascontiguousarray(h.transpose(2, 1, 0)), float(zc[2]), 5.0, 0.5)
        h5 = np.clip(x5, -32768, 32767).astype(np.int16).transpose(2, 1, 0).copy()
        del x5
        tm["sim_s"] = time.time() - t
        t = time.time()
        dens5 = densitometry(h5, lab_c, img_c.affine, zc)
        dens_thin = densitometry(h, lab_c, img_c.affine, zc) if cid in _G["qc"] else None
        tm["dens_s"] = time.time() - t
        t = time.time()
        sim = dict(SIM, native_zooms=zc.tolist())
        hv5, lbv = resample_vs(h5, lb, zc)
        tm["rs_s"] = time.time() - t
        t = time.time()
        _save(A / "stage5" / f"{cid}.npz", hu=pack(hv5), lobe=pack(lbv), lobe15=pack(lobe15), dens=json.dumps(dens5),
              zooms_native=zc, vs=np.array(VS), bbox=np.array(bbox), shape=np.array(hv5.shape), sim=json.dumps(sim))
        if dens_thin is not None:
            hvt, _ = resample_vs(h, lb, zc)
            _save(A / "stagethin" / f"{cid}.npz", hu=pack(hvt), lobe=pack(lbv), lobe15=pack(lobe15), dens=json.dumps(dens_thin),
                  zooms_native=zc, vs=np.array(VS), bbox=np.array(bbox), shape=np.array(hvt.shape), sim=json.dumps({"thin": True}))
        tm["save_s"] = time.time() - t
        tm["shape"] = "x".join(map(str, hv5.shape))
        tm["zn"] = float(zc[2])
        tm["mb"] = (A / "stage5" / f"{cid}.npz").stat().st_size / 2**20
        return cid, None, tm
    except Exception as e:  # noqa: BLE001
        import traceback
        return cid, (repr(e) + traceback.format_exc()[-300:])[:800], tm


def hf_feed(todo, a, say):
    """= ae_prep.hf_feed: download ahead (dl-threads parallel, at most max-raw volumes on disk)."""
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import hf_hub_download

    def dl(cid):
        fn = str(ct_path(cid).relative_to(RAW))
        for tr in range(3):
            try:
                hf_hub_download("ibrahimhamamci/CT-RATE", fn, repo_type="dataset", local_dir=str(RAW))
                return
            except Exception as e:  # noqa: BLE001
                say(f"download retry {tr} {cid} {repr(e)[:150]}")
                time.sleep(5)

    ex = ThreadPoolExecutor(a.dl_threads)
    it = iter(todo)
    q = [(c, ex.submit(dl, c)) for _, c in zip(range(a.dl_threads * 2), it)]
    while q:
        cid, f = q.pop(0)
        f.result()
        yield cid
        while len(list(RAW.glob("dataset/*/*/*/*.nii.gz"))) > a.max_raw:
            time.sleep(1)
        nxt = next(it, None)
        if nxt is not None:
            q.append((nxt, ex.submit(dl, nxt)))
    ex.shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--qc-ids", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dl-threads", type=int, default=16)
    ap.add_argument("--max-raw", type=int, default=60)
    a = ap.parse_args()
    import pandas as pd
    sp = pd.read_csv(SPLIT, usecols=["volume", "split"])
    so = dict(zip(sp.volume, sp.split))
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    qc = set(l.strip() for l in open(a.qc_ids) if l.strip()) if a.qc_ids else set()
    bad = [i for i in list(ids) + sorted(qc) if so.get(i) not in ("train", "dev")]
    assert not bad, f"{len(bad)} ids not train/dev: {bad[:3]}"
    for d in ("stage5", "stagethin", "logs"):
        (A / d).mkdir(exist_ok=True)
    done = lambda i: (A / "stage5" / f"{i}.npz").exists() and (i not in qc or (A / "stagethin" / f"{i}.npz").exists())
    todo = [i for i in ids if not done(i)]
    if a.limit:
        todo = todo[:a.limit]
    say = lambda m: print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)
    say(f"ae5_prep: {len(ids)} ids ({len(qc)} QC), {len(todo)} to do, workers {a.workers}, sim {SIM}")
    ctx = mp.get_context("spawn")
    t0, ok, bad_n, mb = time.time(), 0, 0, 0.0
    logf = open(A / "logs" / "prep5_log.csv", "a")
    with ctx.Pool(a.workers, initializer=_init, initargs=(qc,), maxtasksperchild=50) as pool:
        for k, (cid, err, tm) in enumerate(pool.imap_unordered(_prep, hf_feed(todo, a, say)), 1):
            if err == "STOP":
                continue
            if err:
                bad_n += 1
                with open(A / "logs" / "prep5_failed.jsonl", "a") as f:
                    f.write(json.dumps({"id": cid, "err": err}) + "\n")
                say(f"FAILED {cid} {err[:200]}")
            else:
                ok += 1
                mb += tm["mb"]
                logf.write(",".join([cid] + [f"{tm.get(x, 0):.2f}" for x in ("read_s", "crop_s", "sim_s", "dens_s", "rs_s", "save_s", "mb", "zn")]
                                    + [tm["shape"]]) + "\n")
                logf.flush()
            if k % 50 == 0 or k == len(todo) or k <= 3:
                r = (time.time() - t0) / k
                say(f"{k}/{len(todo)} ok {ok} fail {bad_n}; {r:.2f} s/case; {mb / max(ok, 1):.1f} MB/case; "
                    f"ETA {dt.datetime.now() + dt.timedelta(seconds=r * (len(todo) - k)):%m-%d %H:%M}")
    s = dict(n_ids=len(ids), present=sum(done(i) for i in ids), ok=ok, failed=bad_n, seconds=round(time.time() - t0),
             finished=f"{dt.datetime.now():%F %T}")
    say(f"finished {s}")
    if not (A / "STOP").exists() and s["present"] == len(ids):
        (A / "logs" / "DONE_prep5.json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
