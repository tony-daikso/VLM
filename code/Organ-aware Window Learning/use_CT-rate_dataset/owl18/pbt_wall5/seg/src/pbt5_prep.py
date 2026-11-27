"""pbt_wall5 seg step 1 (CT-rate CPU, nice 10): SIMULATED 5 mm stage input for Dataset117, built from the thin-run lung crops.

Produces stage/<id>.npz with EXACTLY the airway_emb_5mm stage5 schema and values (owl18/airway_emb_5mm/src/ae5_prep.py,
copied here verbatim as src/ae5_prep_ref.py and imported -> thick_slab / densitometry / resample_vs / pack / _save are the same
code objects; md5 of ae5_prep.py 8b02844869bab6b05fb763983d63418d, of det5mm ne_stage2_copy.py be36439556a949cf5250d5c6e310409b).

Only the SOURCE of the cropped image differs:
  * ae5:  raw CT-RATE nii -> TS total lobe mask (owl18/masks) -> lungs (10..14) bbox + addon=(10/pixdim).astype(int) -> crop.
  * here: pbt_wall/masks/crop_int16/<id>.nii.gz = the SAME crop (seg_lv.py: same bbox rule from the same mask and raw pixdim,
          int16 HU of the raw grid, affine shifted to the crop origin; header descrip "pbtcrop full=AxBxC o=i,j,k" = raw shape and
          crop origin) -> no read of the 4.6 TB CTDATA HDD.  The lobe mask is read from owl18/masks and cropped with that bbox
          (resampled onto the raw grid exactly like ae5 when its geometry differs).  The lung bbox recomputed from the mask with the
          crop-header pixdim must equal the crop box (checked); a crop without descrip geometry gets its origin from that bbox
          (accepted only if the box size equals the crop shape and the mask affine equals the implied raw affine).
  * fallback (no / inconsistent crop): raw read from CTDATA under the shared flock owl18/hdd.lock, then the ae5 code path.
From the crop on, the steps are ae5_prep._prep line by line: as_closest_canonical, lobe15 (TS change_spacing 1.5 mm order 0),
thick_slab 5 mm on the native z grid, densitometry on the 5 mm-sim crop, resample to VS 0.703125x0.703125x1.0, save.
Numerical identity with airway_emb_5mm/stage5 is checked by src/pbt5_verify_stage.py on overlap ids.

Only train/dev ids (owl18/split.csv) accepted; official valid (test_locked) never opened.  STOP file seg/STOP.  Resumable (done =
stage/<id>.npz).  logs/prep_log.csv, logs/prep_failed.jsonl, logs/DONE_prep.json; logs/TRANSFER_DONE touched when every id is
staged (tells the --stream extractor that no more cases will come).
usage: python src/pbt5_prep.py --ids-file lists/todo_5mm.txt --workers 6 [--out-dir stage] [--limit N]"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import multiprocessing as mp
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ae5_prep_ref as R  # noqa: E402  (verbatim copy of airway_emb_5mm/src/ae5_prep.py)

O = Path("/media/daikso/Tony/CT-rate/owl18")
A = O / "pbt_wall5" / "seg"
CROPD = O / "pbt_wall" / "masks" / "crop_int16"
MASKS = O / "masks"
SPLIT = O / "split.csv"
HDD_LOCK = O / "hdd.lock"
CTD = Path("/media/daikso/CTDATA/CT-RATE/dataset")
_G = {}


def ct_path(vol):
    sp, n, s, _ = vol.split("_")
    assert sp == "train", vol   # dev is a subset of official train; official valid is never opened
    return CTD / "train_fixed" / f"{sp}_{n}" / f"{sp}_{n}_{s}" / f"{vol}.nii.gz"


def _init(outdir):
    os.nice(10)
    import subprocess
    subprocess.run(["ionice", "-c2", "-n7", "-p", str(os.getpid())], check=False)
    import torch
    torch.set_num_threads(1)
    _G["out"] = Path(outdir)


def lung_bbox(lung, zooms):
    """= ae5_prep: addon = (10 / zooms).astype(int), bbox of lung +- addon, clipped."""
    addon = (np.array([10, 10, 10]) / zooms).astype(int)
    nz = np.nonzero(lung)
    return [[max(0, int(w.min()) - a_), min(n_, int(w.max()) + 1 + a_)] for w, a_, n_ in zip(nz, addon, lung.shape)]


def from_crop(cid):
    """-> hu_crop int16 (raw orientation), lab_crop uint8, aff (crop affine), zooms (pixdim), bbox, src tag; or None."""
    import nibabel as nib
    from nibabel.processing import resample_from_to
    p = CROPD / f"{cid}.nii.gz"
    if not p.exists():
        return None, "no crop"
    crop = nib.load(str(p))
    cs = tuple(int(s) for s in crop.shape)
    zooms = np.array(crop.header.get_zooms()[:3], float)
    d = bytes(crop.header["descrip"].tobytes()).split(b"\x00")[0].decode(errors="ignore")
    m = re.search(r"full=(\d+)x(\d+)x(\d+) o=(\d+),(\d+),(\d+)", d)
    msk = nib.load(str(MASKS / f"{cid}.nii.gz"))
    ca = crop.affine
    if m:
        full = tuple(int(v) for v in m.groups()[:3])
        o = np.array([int(v) for v in m.groups()[3:]])
        raw_aff = ca.copy()
        raw_aff[:3, 3] = ca[:3, 3] - ca[:3, :3] @ o
        if tuple(msk.shape) != full or not np.allclose(msk.affine, raw_aff, atol=1e-3):
            msk = resample_from_to(msk, (full, raw_aff), order=0)
        lab = np.asanyarray(msk.dataobj).astype(np.uint8)
        lung = (lab >= 10) & (lab <= 14)
        if lung.sum() < 1000:
            raise ValueError(f"lung mask too small ({int(lung.sum())} vox)")
        bbox = [[int(a), int(a) + n] for a, n in zip(o, cs)]
        chk = lung_bbox(lung, zooms)   # crop-header pixdim may differ from the raw pixdim in the last float bits -> +-1 voxel ok
        if any(abs(u - v) > 1 for p_, q_ in zip(chk, bbox) for u, v in zip(p_, q_)):
            return None, f"bbox mismatch crop {bbox} vs mask {chk}"
        src = "crop" if chk == bbox else "crop_tol1"
    else:
        lab = np.asanyarray(msk.dataobj).astype(np.uint8)
        lung = (lab >= 10) & (lab <= 14)
        if lung.sum() < 1000:
            raise ValueError(f"lung mask too small ({int(lung.sum())} vox)")
        bbox = lung_bbox(lung, zooms)
        if tuple(b - a for a, b in bbox) != cs:
            return None, f"no descrip, bbox {bbox} != crop shape {cs}"
        o = np.array([a for a, _ in bbox])
        raw_aff = ca.copy()
        raw_aff[:3, 3] = ca[:3, 3] - ca[:3, :3] @ o
        if not np.allclose(msk.affine, raw_aff, atol=1e-3):
            return None, "no descrip, mask affine != implied raw affine"
        src = "crop_nodescrip"
    sl = tuple(slice(a_, b_) for a_, b_ in bbox)
    hu = np.asanyarray(crop.dataobj)
    if hu.dtype != np.int16:
        hu = np.clip(np.rint(hu), -2048, 4000).astype(np.int16)
    return (np.ascontiguousarray(hu), np.ascontiguousarray(lab[sl]), ca, zooms, bbox, src), None


def from_raw(cid):
    """ae5_prep path (raw read under the shared HDD lock instead of an HF download)."""
    import fcntl
    import nibabel as nib
    from nibabel.processing import resample_from_to
    with open(HDD_LOCK, "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            raw = open(ct_path(cid), "rb").read()
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    img = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
    del raw
    msk = nib.load(str(MASKS / f"{cid}.nii.gz"))
    if msk.shape != img.shape or not np.allclose(msk.affine, img.affine, atol=1e-3):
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
    bbox = lung_bbox(lung, zooms)
    sl = tuple(slice(a_, b_) for a_, b_ in bbox)
    aff = np.copy(img.affine)
    aff[:3, 3] = np.dot(img.affine, np.array([bbox[0][0], bbox[1][0], bbox[2][0], 1]))[:3]
    return np.ascontiguousarray(hu[sl]), np.ascontiguousarray(lab[sl]), aff, zooms, bbox, "raw_hdd"


def _prep(cid):
    import nibabel as nib
    from totalsegmentator.alignment import as_closest_canonical
    from totalsegmentator.resampling import change_spacing
    tm = {}
    try:
        if (A / "STOP").exists():
            return cid, "STOP", tm
        t = time.time()
        got, why = (None, "PBT5_FORCE_RAW") if os.environ.get("PBT5_FORCE_RAW") else from_crop(cid)
        if got is None:
            tm["why_raw"] = why
            got = from_raw(cid)
        hu_s, lab_s, aff, zooms, bbox, src = got
        tm["src"] = src
        tm["read_s"] = time.time() - t
        t = time.time()
        # ---- from here = ae5_prep._prep (crop -> canonical -> lobe15 -> 5 mm sim -> dens -> VS -> save)
        lung_s = (lab_s >= 10) & (lab_s <= 14)
        img_c = as_closest_canonical(nib.Nifti1Image(hu_s.astype(np.int32), aff))
        lob_c = as_closest_canonical(nib.Nifti1Image(np.where(lung_s, lab_s - 9, 0).astype(np.uint8), aff))
        del hu_s, lab_s, lung_s
        h = np.asarray(img_c.dataobj).astype(np.int16)
        lb = np.asarray(lob_c.dataobj).astype(np.uint8)
        zc = np.array(img_c.header.get_zooms()[:3], float)
        tm["crop_s"] = time.time() - t
        t = time.time()
        lob15 = change_spacing(lob_c, [1.5, 1.5, 1.5], order=0, dtype=np.uint8, nr_cpus=1)
        lobe15 = np.asarray(lob15.dataobj).astype(np.uint8)
        lab_c = np.where(lb > 0, lb + 9, 0).astype(np.uint8)
        x5, _ = R.thick_slab(np.ascontiguousarray(h.transpose(2, 1, 0)), float(zc[2]), 5.0, 0.5)
        h5 = np.clip(x5, -32768, 32767).astype(np.int16).transpose(2, 1, 0).copy()
        del x5
        tm["sim_s"] = time.time() - t
        t = time.time()
        dens5 = R.densitometry(h5, lab_c, img_c.affine, zc)
        tm["dens_s"] = time.time() - t
        t = time.time()
        sim = dict(R.SIM, native_zooms=zc.tolist())
        hv5, lbv = R.resample_vs(h5, lb, zc)
        tm["rs_s"] = time.time() - t
        t = time.time()
        out = _G["out"] / f"{cid}.npz"
        R._save(out, hu=R.pack(hv5), lobe=R.pack(lbv), lobe15=R.pack(lobe15), dens=json.dumps(dens5),
                zooms_native=zc, vs=np.array(R.VS), bbox=np.array(bbox), shape=np.array(hv5.shape), sim=json.dumps(sim))
        tm["save_s"] = time.time() - t
        tm["shape"] = "x".join(map(str, hv5.shape))
        tm["zn"] = float(zc[2])
        tm["mb"] = out.stat().st_size / 2**20
        return cid, None, tm
    except Exception as e:  # noqa: BLE001
        return cid, (repr(e) + traceback.format_exc()[-300:])[:800], tm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default=str(A / "stage"))
    ap.add_argument("--tag", default="prep")
    a = ap.parse_args()
    import csv
    so = {r["volume"]: r["split"] for r in csv.DictReader(open(SPLIT))}
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    bad = [i for i in ids if so.get(i) not in ("train", "dev") or not i.startswith("train_")]
    assert not bad, f"{len(bad)} ids not train/dev: {bad[:3]}"
    outd = Path(a.out_dir)
    outd.mkdir(parents=True, exist_ok=True)
    (A / "logs").mkdir(exist_ok=True)
    done = lambda i: (outd / f"{i}.npz").exists()
    todo = [i for i in ids if not done(i)]
    if a.limit:
        todo = todo[:a.limit]
    say = lambda m: print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)
    say(f"pbt5_prep: {len(ids)} ids, {len(todo)} to do, workers {a.workers}, out {outd}, sim {R.SIM}")
    newlog = not (A / "logs" / f"{a.tag}_log.csv").exists()
    logf = open(A / "logs" / f"{a.tag}_log.csv", "a")
    if newlog:
        logf.write("id,src,read_s,crop_s,sim_s,dens_s,rs_s,save_s,mb,zn,shape,finished\n")
    t0, ok, nbad, mb, stopped = time.time(), 0, 0, 0.0, False
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, initializer=_init, initargs=(str(outd),), maxtasksperchild=50) as pool:
        for k, (cid, err, tm) in enumerate(pool.imap_unordered(_prep, todo), 1):
            if err == "STOP":
                stopped = True
                continue
            if err:
                nbad += 1
                with open(A / "logs" / f"{a.tag}_failed.jsonl", "a") as f:
                    f.write(json.dumps({"id": cid, "err": err, "why_raw": tm.get("why_raw")}) + "\n")
                say(f"FAILED {cid} {err[:200]}")
            else:
                ok += 1
                mb += tm["mb"]
                if tm.get("why_raw"):
                    say(f"{cid}: crop not usable ({tm['why_raw']}) -> raw HDD path")
                logf.write(",".join([cid, tm["src"]] + [f"{tm.get(x, 0):.2f}" for x in ("read_s", "crop_s", "sim_s", "dens_s", "rs_s", "save_s", "mb")]
                                    + [f"{tm['zn']:.4f}", tm["shape"], f"{dt.datetime.now():%F %T}"]) + "\n")
                logf.flush()
            if k % 100 == 0 or k == len(todo) or k <= 3:
                r = (time.time() - t0) / k
                say(f"{k}/{len(todo)} ok {ok} fail {nbad}; {r:.2f} s/case; {mb / max(ok, 1):.1f} MB/case; "
                    f"ETA {dt.datetime.now() + dt.timedelta(seconds=r * (len(todo) - k)):%m-%d %H:%M}")
    s = dict(n_ids=len(ids), present=sum(done(i) for i in ids), ok=ok, failed=nbad, stopped=stopped or (A / "STOP").exists(),
             seconds=round(time.time() - t0), finished=f"{dt.datetime.now():%F %T}")
    say(f"finished {s}")
    if not s["stopped"] and s["present"] == len(ids) and a.tag == "prep":
        (A / "logs" / "DONE_prep.json").write_text(json.dumps(s, indent=1))
        (A / "logs" / "TRANSFER_DONE").touch()


if __name__ == "__main__":
    main()
