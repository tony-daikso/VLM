"""d117_5mm_ft step 1 (Spark CPU, HF download) - COMPACT stage v2 (11-23 12:00; v1 = d117_prep_v1.py, VS arrays + 3-7 mm rT, retired): pure-5 mm staging for Dataset117 fine-tuning and pilot re-extraction.

Identical to airway_emb_5mm/src/ae5_prep.py (its thick_slab / densitometry / resample_vs / pack are IMPORTED from that file,
copied unchanged next to this one) except that every mask comes from the 5 mm pipeline:
  * lobes / lung = all5mm/features/masks/<id>.nii.gz = TotalSegmentator total run on the 5 mm-sim volume (slab grid, 5 mm z,
    canonical).  Mapped to the native canonical grid by per-axis nearest neighbour on the affines (slab containing each native
    slice centre); off-diagonal affines are rejected.  => crop box (lungs + 10 mm), lung region, lobe regions, lobe15 and the
    densitometry masks are 5 mm-derived.  No thin-slice TS mask is read.
Per case, after download -> as_closest_canonical -> crop (native z):
  v2 compact stage_c/<id>.npz (all roles): slab5 (5.0 mm slabs, int16), lb (5 mm-TS lobe crop, native grid), lobe15, dens5 (on the
     5 mm back-projection), zc / affine / bbox / shape_native, sim; role ft additionally h (thin native crop: teacher input +
     source of the random-phase 5.0 mm variant).  Model-grid arrays are materialised by d117_mat.py (nano5 GPU / Spark CPU).
  (v1, retired:) role ft  (train / monitor / qc lists) -> stage_ft/<id>.npz
     hu_thin : thin-slice crop on VS (= teacher input ONLY; Dataset117 thin pseudo-labels; never a model result input)
     hu_s5   : thick_slab(T=5, phase 0) on the native z grid -> VS (= the inference input, same as ae5)
     hu_rT   : det5mm s2_build.slab_sim (copied verbatim below) with random T in {3.0..7.0 step .5} mm and random phase
               (multiple of .5 mm in [0, T)), seed crc32(id) (= det5mm rule) -> VS
     lobe (VS, 1..5), lobe15 (1.5 mm), dens5 (json, on the 5 mm-sim native crop), sim_s5 / sim_rT (json)
  role pilot -> stage5/<id>.npz in the ae5 format (hu = 5 mm-sim VS, lobe, lobe15, dens, sim with T_mm=5.0) so that
     ae5_extract.py (AE_MODE=5mm assertion) and ae5_quant.py run unchanged.
Only train / dev ids accepted; test_locked is never opened.
usage: D1_ROOT=~/Desktop/Tony/d117_5mm_ft python d117_prep.py --ids-file lists/ids_all_ft.txt --role ft --workers 8"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import multiprocessing as mp
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ae5_prep as AE  # noqa: E402  (thick_slab verbatim det5mm copy, densitometry, resample_vs, pack, ct_path)

R = Path(os.environ.get("D1_ROOT", str(Path.home() / "Desktop/Tony/d117_5mm_ft")))
RAW = R / "raw"
AE.RAW, AE.CT = RAW, RAW / "dataset"
M5 = Path(os.environ.get("D1_MASKS5", str(R / "masks5")))
SPLIT = Path(os.environ.get("D1_SPLIT", str(R / "lists/split_traindev.csv")))
VS = AE.VS
T_CHOICES = np.arange(3.0, 7.01, 0.5)
MASK_SRC = "all5mm/features/masks (TS total on the 5 mm-sim volume), nearest per axis to the native canonical grid"
_G = {}
READY = R / "raw" / "ready"      # --source relay: raw .nii.gz relayed from the CT-rate CTDATA HDD (flat <id>.nii.gz)


def raw_path(cid):
    src = os.environ.get("D1_SOURCE", "hf")
    if src == "local":   # CT-rate: read-only CTDATA copy (never deleted)
        sp, n, s_, _ = cid.split("_")
        return Path(os.environ.get("D1_CT", "/media/daikso/CTDATA/CT-RATE/dataset")) / ("train_fixed" if sp == "train" else "valid_fixed") / \
            f"{sp}_{n}" / f"{sp}_{n}_{s_}" / f"{cid}.nii.gz"
    return READY / f"{cid}.nii.gz" if src == "relay" else AE.ct_path(cid)


def read_raw(cid):
    """local: one HDD reader at a time (flock on owl18/hdd.lock, the shared CT-rate convention); hf / relay: read + delete."""
    if os.environ.get("D1_SOURCE", "hf") == "local":
        import fcntl
        with open(os.environ.get("D1_HDD_LOCK", "/media/daikso/Tony/CT-rate/owl18/hdd.lock"), "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                return open(raw_path(cid), "rb").read()
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)
    raw = open(raw_path(cid), "rb").read()
    os.remove(raw_path(cid))
    return raw


def relay_feed(todo, a, say):
    """yield ids in list order as soon as the relay has moved them into raw/ready (atomic mv after a complete tar);
    an id is skipped if the relay listed it in logs/relay_failed.txt or logs/RELAY_DONE exists and the file never came."""
    for cid in todo:
        while not (READY / f"{cid}.nii.gz").exists():
            fl = R / "logs" / "relay_failed.txt"
            if (fl.exists() and cid in fl.read_text().split()) or (R / "logs" / "RELAY_DONE").exists() or (R / "STOP").exists():
                break
            time.sleep(2)
        else:
            yield cid
            continue
        say(f"skip {cid}: not relayed")


# ---- det5mm/from_nano5/src/s2_build.py slab_sim, copied VERBATIM (random-thickness / random-phase augmentation)
def slab_sim(x, T, phase, sp=1.5, fine=0.5):
    """z-only boxcar slabs of thickness T (spacing = T) starting at -phase mm, back to x's grid (linear at voxel centres)."""
    import torch
    import torch.nn.functional as F
    n = x.shape[0]
    k = int(round(T / fine))
    m = int(round(phase / fine)) % k
    nf = int(round(n * sp / fine))
    t = torch.from_numpy(x.astype(np.float32))
    Y, X = t.shape[1:]
    f = F.interpolate(t.permute(1, 2, 0).reshape(1, Y * X, n), size=nf, mode="linear", align_corners=False)[0]
    f = f.reshape(Y, X, nf).permute(2, 0, 1)
    f = torch.cat([f[:1].expand(m, *f.shape[1:]), f], 0)
    ns = int(np.ceil(f.shape[0] / k))
    if ns * k > f.shape[0]:
        f = torch.cat([f, f[-1:].expand(ns * k - f.shape[0], *f.shape[1:])], 0)
    slab = f.reshape(ns, k, *f.shape[1:]).mean(1)                       # (ns, Y, X)
    cen = ((np.arange(ns) * k - m) + k / 2.0) * fine                     # slab centres, mm from the volume start
    tz = (np.arange(n) + 0.5) * sp
    pos = np.clip(np.interp(tz, cen, np.arange(ns)), 0, ns - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, ns - 1)
    w = torch.from_numpy((pos - i0).astype(np.float32))[:, None, None]
    back = slab[i0] * (1 - w) + slab[i1] * w
    return np.rint(back.numpy()).astype(np.int32)


def map_mask(m5, shape, aff):
    """5 mm mask (slab grid) -> native canonical grid (shape, aff), per-axis nearest; voxels outside -> 0."""
    a5 = np.asarray(m5.affine, float)
    if any(np.abs(a[:3, :3] - np.diag(np.diag(a[:3, :3]))).max() >= 1e-3 for a in (a5, aff)):
        # oblique / sheared affine (rare): general nearest-neighbour resampling on the world coordinates
        import nibabel as nib
        from nibabel.processing import resample_from_to
        out = np.asarray(resample_from_to(m5, (tuple(shape), aff), order=0).dataobj).astype(np.uint8)
        return out, [-1.0, -1.0, -1.0]
    lab5 = np.asarray(m5.dataobj).astype(np.uint8)
    idx, ok = [], []
    for i in range(3):
        w = aff[i, i] * np.arange(shape[i]) + aff[i, 3]
        j = np.floor((w - a5[i, 3]) / a5[i, i] + 0.5).astype(np.int64)
        v = (j >= 0) & (j < lab5.shape[i])
        idx.append(np.clip(j, 0, lab5.shape[i] - 1))
        ok.append(v)
    out = lab5[np.ix_(*idx)]
    out[~ok[0]] = 0
    out[:, ~ok[1]] = 0
    out[:, :, ~ok[2]] = 0
    cov = [float(v.mean()) for v in ok]
    return out, cov


def _init(roles):
    os.nice(10)
    import torch
    torch.set_num_threads(1)
    _G["roles"] = roles


def _prep(cid):
    import nibabel as nib
    from totalsegmentator.alignment import as_closest_canonical
    from totalsegmentator.resampling import change_spacing
    tm = {}
    role = _G["roles"][cid]
    try:
        if (R / "STOP").exists():
            return cid, "STOP", tm
        t = time.time()
        raw = read_raw(cid)
        tm["read_s"] = time.time() - t
        t = time.time()
        img = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
        del raw
        zooms = np.array(img.header.get_zooms()[:3], float)
        if img.ndim != 3 or np.any(~np.isfinite(zooms)) or np.any(zooms <= 0):
            raise ValueError(f"bad geometry {img.shape} {zooms}")
        hu = np.asanyarray(img.dataobj)
        if hu.dtype != np.int16:
            hu = np.clip(np.rint(hu), -2048, 4000).astype(np.int16)
        img_c = as_closest_canonical(nib.Nifti1Image(hu, img.affine))
        del hu, img
        H = np.asarray(img_c.dataobj).astype(np.int16)
        aff = np.asarray(img_c.affine, float)
        zc = np.array(img_c.header.get_zooms()[:3], float)
        lab, cov = map_mask(nib.load(str(M5 / f"{cid}.nii.gz")), H.shape, aff)
        lung = (lab >= 10) & (lab <= 14)
        if lung.sum() < 1000:
            raise ValueError(f"5 mm lung mask too small ({int(lung.sum())} vox)")
        addon = (np.array([10, 10, 10]) / zc).astype(int)
        nz = np.nonzero(lung)
        bbox = [[max(0, int(w.min()) - a_), min(n_, int(w.max()) + 1 + a_)] for w, a_, n_ in zip(nz, addon, lung.shape)]
        sl = tuple(slice(a_, b_) for a_, b_ in bbox)
        affc = np.copy(aff)
        affc[:3, 3] = np.dot(aff, np.array([bbox[0][0], bbox[1][0], bbox[2][0], 1]))[:3]
        h = np.ascontiguousarray(H[sl])
        lb = np.where(lung[sl], lab[sl] - 9, 0).astype(np.uint8)
        del H, lab, lung
        tm["crop_s"] = time.time() - t
        t = time.time()
        lobe15 = np.asarray(change_spacing(nib.Nifti1Image(lb, affc), [1.5, 1.5, 1.5], order=0, dtype=np.uint8,
                                           nr_cpus=1).dataobj).astype(np.uint8)
        lab_c = np.where(lb > 0, lb + 9, 0).astype(np.uint8)
        import d117_mat as MT
        h5 = MT.back_from_slab(MT.slab_from_thin(h, zc[2]), h.shape[2], zc[2])     # native grid: densitometry only
        hip = MT.inplane_vs(h, zc)                                                     # shipped grid (VS in-plane, native z)
        slab5 = MT.slab_from_thin(hip, zc[2])
        tm["sim_s"] = time.time() - t
        t = time.time()
        dens5 = AE.densitometry(h5, lab_c, affc, zc)
        tm["dens_s"] = time.time() - t
        t = time.time()
        sim5 = dict(AE.SIM, recipe="det5mm ne_stage2_copy.thick_slab (verbatim) with the 5 mm slabs rounded to int16 (compact stage)",
                    native_zooms=zc.tolist(), mask_src=MASK_SRC, mask_cov=cov, n_slabs=int(slab5.shape[2]))
        kw = dict(slab5=AE.pack(slab5), lb=AE.pack(lb), lobe15=AE.pack(lobe15), dens5=json.dumps(dens5), sim=json.dumps(sim5),
                  zc=zc, zc_ip=np.array([VS[0], VS[1], zc[2]]), affine_crop=affc, bbox=np.array(bbox), shape_native=np.array(h.shape), vs=np.array(VS), role=role)
        if role == "ft":
            kw["hip"] = AE.pack(hip)      # thin crop, in-plane VS: teacher input + p5 source (training cases only)
        out = R / "stage_c" / f"{cid}.npz"
        AE._save(out, **kw)
        tm["rs_save_s"] = time.time() - t
        tm["shape"] = "x".join(map(str, h.shape))
        tm["zn"] = float(zc[2])
        tm["mb"] = out.stat().st_size / 2**20
        tm["cov"] = min(cov)
        return cid, None, tm
    except Exception as e:  # noqa: BLE001
        import traceback
        return cid, (repr(e) + traceback.format_exc()[-300:])[:800], tm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", action="append", required=True)
    ap.add_argument("--role", action="append", required=True, help="ft or pilot, one per --ids-file")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dl-threads", type=int, default=16)
    ap.add_argument("--max-raw", type=int, default=40)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--source", default="hf", choices=["hf", "relay", "local"])
    a = ap.parse_args()
    os.environ["D1_SOURCE"] = a.source        # inherited by the spawn workers
    import pandas as pd
    so = dict(pd.read_csv(SPLIT, usecols=["volume", "split"]).values)
    roles = {}
    for f, r in zip(a.ids_file, a.role):
        assert r in ("ft", "pilot")
        for l in open(f):
            if l.strip():
                roles[l.strip()] = r
    bad = [i for i in roles if so.get(i) not in ("train", "dev")]
    assert not bad, f"{len(bad)} ids not train/dev: {bad[:3]}"
    for d in ("stage_c", "logs", "raw"):
        (R / d).mkdir(exist_ok=True)
    outp = lambda i: R / "stage_c" / f"{i}.npz"
    ids = list(roles)
    todo = [i for i in ids if not outp(i).exists()]
    if a.limit:
        todo = todo[:a.limit]
    say = lambda m: print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)
    say(f"d117_prep: {len(ids)} ids, {len(todo)} to do, workers {a.workers}")
    t0, ok, nbad, mb = time.time(), 0, 0, 0.0
    logf = open(R / "logs" / f"prep_{a.tag}.csv", "a")
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(roles,), maxtasksperchild=50) as pool:
        for k, (cid, err, tm) in enumerate(pool.imap_unordered(_prep, (relay_feed(todo, a, say) if a.source == "relay" else (iter(todo) if a.source == "local" else AE.hf_feed(todo, a, say)))), 1):
            if err == "STOP":
                continue
            if err:
                nbad += 1
                with open(R / "logs" / f"prep_failed_{a.tag}.jsonl", "a") as f:
                    f.write(json.dumps({"id": cid, "err": err}) + "\n")
                say(f"FAILED {cid} {err[:200]}")
            else:
                ok += 1
                mb += tm["mb"]
                logf.write(",".join([cid, roles[cid]] + [f"{tm.get(x, 0):.2f}" for x in ("read_s", "crop_s", "sim_s", "dens_s", "rs_save_s",
                                                                                        "mb", "zn", "cov", "T", "phase")] + [tm["shape"]]) + "\n")
                logf.flush()
            if k % 50 == 0 or k == len(todo) or k <= 3:
                r = (time.time() - t0) / k
                say(f"{k}/{len(todo)} ok {ok} fail {nbad}; {r:.2f} s/case; {mb / max(ok, 1):.1f} MB/case; disk {mb / 1024:.1f} GB; "
                    f"ETA {dt.datetime.now() + dt.timedelta(seconds=r * (len(todo) - k)):%m-%d %H:%M}")
    s = dict(tag=a.tag, n_ids=len(ids), present=sum(outp(i).exists() for i in ids), ok=ok, failed=nbad,
             seconds=round(time.time() - t0), finished=f"{dt.datetime.now():%F %T}")
    say(f"finished {s}")
    if not (R / "STOP").exists() and s["present"] == len(ids):
        (R / "logs" / f"DONE_prep_{a.tag}.json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
