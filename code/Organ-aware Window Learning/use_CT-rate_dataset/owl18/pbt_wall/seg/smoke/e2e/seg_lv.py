"""pbt_wall seg (CT-rate RTX 3080): TS lung_vessels (TotalSegmentator 2.18 task "lung_vessels" = Dataset117
lung_airways_arteries_veins, nnUNetTrainerSkeletonRecall, fold 0) on the NATIVE grid, masks saved for wall measurement.

Output per case: masks/lv117/<vol>.nii.gz  uint8, same shape / affine / qform / sform as the raw CT (no resampling of the
saved mask): 0 bg, 1 lung_airways (lumen, incl. trachea/bronchi), 2 lung_airways_wall, 3 lung_arteries, 4 lung_veins.
  -> "lung_trachea_bronchia" ~ label 1 (lumen) [1|2 = lumen + wall];  "lung_vessels" = 3|4.

Pipeline (same recipe as nodule_feats/src/extract_nod.py vessel path, which was checked against TS):
  prep workers (CPU, nice/ionice): read raw .nii.gz under the shared HDD flock owl18/hdd.lock (whole file into RAM, then
    release), gunzip, existing TS total lobe mask owl18/masks (Tony disk) -> lungs (10..14) -> crop bbox + 10 mm
    (TS crop_to_mask semantics) -> nib.as_closest_canonical.
  main (GPU): torch trilinear resample to the plan spacing 0.703125x0.703125x1.0 (TS change_spacing rounding), CTNorm,
    nnUNetPredictor sliding window (step 0.5, gaussian, no mirroring = TS defaults), logits trilinear back to the native
    crop grid, argmax (per-channel running max, bounded memory).
  post workers (CPU): undo canonical, paste into a full-size uint8 volume, write <vol>.nii.gz.tmp -> atomic rename.
Also per case masks/crop_int16/<vol>.nii.gz: int16 HU of the raw grid cropped to the lung bbox + 10 mm (original
orientation and voxel size, affine shifted to the crop origin, qform/sform codes kept) = same bbox as the seg input, so later
patch cutting never has to re-read the CTDATA HDD.  Written by the prep worker (tmp -> atomic rename).
Done = BOTH masks/lv117/<vol>.nii.gz and masks/crop_int16/<vol>.nii.gz exist.
Writes go to /media/daikso/Tony (sda); raw reads come from /media/daikso/CTDATA (sdb) -> read/write on different disks.
Only official-train volumes (train_*) are accepted; valid_* (test_locked) is never opened.

Control: STOP file seg/STOP -> no new cases, drain, exit.  Done marker = final mask file (atomic rename).
Failures -> seg/logs/failed.jsonl; a case is retried on later runs until it has failed MAX_FAIL times.
usage: python seg_lv.py --ids lists/queue.txt [--pilot lists/pilot.txt] [--prep 3] [--post 2] [--limit N]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import json
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path

import numpy as np

CT = Path("/media/daikso/CTDATA/CT-RATE/dataset")
O = Path("/media/daikso/Tony/CT-rate/owl18")
PW = O / "pbt_wall"
SEG = PW / "seg"
OUTD = Path(os.environ.get("LV_OUT", PW / "masks" / "lv117"))
CROPD = Path(os.environ.get("CROP_OUT", PW / "masks" / "crop_int16"))
MASKS = O / "masks"                     # TS total lobe masks (RADAR run), native grid
HDD_LOCK = O / "hdd.lock"
STOP = SEG / "STOP"
LOGD = SEG / "logs"
TASK = Path(os.environ.get("LV_TASK", Path.home() / ".totalsegmentator/nnunet/results/Dataset117_lung_airways_arteries_veins_282subj/nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres"))
VS = (0.703125, 0.703125, 1.0)           # plan spacing in canonical (x, y, z)
ADDON_MM = 10.0
MAX_FAIL = 3
LABELS = {0: "background", 1: "lung_airways", 2: "lung_airways_wall", 3: "lung_arteries", 4: "lung_veins"}
_G = {}


def now():
    return dt.datetime.now().strftime("%m-%d %H:%M:%S")


def say(msg):
    print(f"[{now()}] {msg}", flush=True)


def ct_path(vol):
    sp, n, s, _ = vol.split("_")
    assert sp == "train", vol            # official valid (= test_locked / exclude) is never opened
    return CT / "train_fixed" / f"{sp}_{n}" / f"{sp}_{n}_{s}" / f"{vol}.nii.gz"


# ------------------------------------------------------------------ CPU prep
def _init_worker():
    os.nice(10)
    import subprocess
    subprocess.run(["ionice", "-c2", "-n7", "-p", str(os.getpid())], check=False)
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def prep(vol):
    import fcntl
    import nibabel as nib
    tm = {}
    try:
        t = time.time()
        with open(HDD_LOCK, "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                tm["lock_wait_s"] = time.time() - t
                t = time.time()
                with open(ct_path(vol), "rb") as fh:
                    raw = fh.read()
                tm["read_s"] = time.time() - t
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)
        tm["raw_mb"] = len(raw) / 2 ** 20
        t = time.time()
        img = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
        del raw
        tm["gunzip_s"] = time.time() - t
        t = time.time()
        zooms = np.array(img.header.get_zooms()[:3], float)
        if img.ndim != 3 or np.any(~np.isfinite(zooms)) or np.any(zooms <= 0):
            raise ValueError(f"bad geometry {img.shape} {zooms}")
        hu = np.asanyarray(img.dataobj)
        if hu.dtype != np.int16:
            hu = np.clip(np.rint(hu), -2048, 4000).astype(np.int16)
        msk = nib.load(str(MASKS / f"{vol}.nii.gz"))
        if msk.shape != img.shape or not np.allclose(msk.affine, img.affine, atol=1e-3):
            from nibabel.processing import resample_from_to
            msk = resample_from_to(msk, img, order=0)
        lab = np.asanyarray(msk.dataobj).astype(np.uint8)
        lung = (lab >= 10) & (lab <= 14)
        if lung.sum() < 1000:
            raise ValueError(f"lung mask too small ({int(lung.sum())} vox)")
        # TS crop_to_mask: addon mm -> int voxels, bbox of mask > 0, affine shifted to the crop origin
        addon = (np.array([ADDON_MM] * 3) / zooms).astype(int)
        bbox = []
        for ax in range(3):
            other = tuple(a for a in range(3) if a != ax)
            nz = np.nonzero(lung.any(axis=other))[0]
            bbox.append([max(0, int(nz[0]) - addon[ax]), min(lung.shape[ax], int(nz[-1]) + 1 + addon[ax])])
        sl = tuple(slice(a, b) for a, b in bbox)
        aff_crop = img.affine.copy()
        aff_crop[:3, 3] = (img.affine @ np.array([bbox[0][0], bbox[1][0], bbox[2][0], 1.0]))[:3]
        crop = nib.Nifti1Image(np.ascontiguousarray(hu[sl]), aff_crop)
        can = nib.as_closest_canonical(crop)
        tm["crop_s"] = time.time() - t
        t = time.time()
        ch = img.header.copy()
        qc, sc = int(ch["qform_code"]), int(ch["sform_code"])
        ch.set_data_dtype(np.int16)
        cim = nib.Nifti1Image(np.ascontiguousarray(hu[sl]), aff_crop, header=ch)
        cim.set_qform(aff_crop, code=qc if qc > 0 else 1)
        cim.set_sform(aff_crop, code=sc if sc > 0 else 1)
        cim.header["scl_slope"] = 1
        cim.header["scl_inter"] = 0
        # full-grid geometry for pasting a crop-grid mask back: raw shape + crop origin (voxel index in the raw grid)
        cim.header["descrip"] = (f"pbtcrop full={img.shape[0]}x{img.shape[1]}x{img.shape[2]} "
                                 f"o={bbox[0][0]},{bbox[1][0]},{bbox[2][0]}").encode()[:79]
        CROPD.mkdir(parents=True, exist_ok=True)
        ctmp = CROPD / f".{vol}.tmp.nii.gz"
        nib.save(cim, str(ctmp))
        os.replace(ctmp, CROPD / f"{vol}.nii.gz")
        tm["crop_mb"] = os.path.getsize(CROPD / f"{vol}.nii.gz") / 2 ** 20
        tm["cropsave_s"] = time.time() - t
        del cim
        hu_c = np.ascontiguousarray(np.asanyarray(can.dataobj).astype(np.int16))
        hdr = img.header.copy()
        tm["bbox"] = ";".join(f"{a}-{b}" for a, b in bbox)
        out = dict(hu_c=hu_c, zooms_c=np.array(can.header.get_zooms()[:3], float), aff_crop=aff_crop,
                   bbox=np.array(bbox), shape=img.shape, affine=img.affine, hdr=hdr, zooms=zooms)
        return vol, None, out, tm
    except Exception as e:  # noqa: BLE001
        return vol, (repr(e) + " | " + traceback.format_exc()[-400:])[:900], None, tm


# ------------------------------------------------------------------ GPU
class LVModel:
    def __init__(self):
        import torch
        import totalsegmentator.nnunet  # noqa: F401  (registers TS custom trainers, e.g. nnUNetTrainerSkeletonRecall)
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        torch.backends.cudnn.benchmark = False
        self.p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False, perform_everything_on_device=True,
                                 device=torch.device("cuda"), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
        self.p.initialize_from_trained_model_folder(str(TASK), use_folds=[0], checkpoint_name="checkpoint_final.pth")
        assert list(self.p.plans_manager.transpose_forward) == [0, 1, 2]
        sp = list(self.p.configuration_manager.spacing)        # (z, y, x)
        assert np.allclose(sp[::-1], VS), sp
        ip = self.p.plans_manager.foreground_intensity_properties_per_channel["0"]
        self.lo, self.hi, self.mu, self.sd = ip["percentile_00_5"], ip["percentile_99_5"], ip["mean"], max(ip["std"], 1e-8)
        self.spacing = sp

    def __call__(self, hu_c, zooms_c):
        """hu_c int16 (X,Y,Z) canonical, zooms_c (x,y,z) -> uint8 labels (X,Y,Z) on the same grid."""
        import torch
        import torch.nn.functional as F
        with torch.inference_mode():
            x = torch.from_numpy(hu_c).to("cuda").float().permute(2, 1, 0).contiguous()   # (z,y,x) = NibabelIOWithReorient
            shp0 = tuple(x.shape)
            sp = list(zooms_c)[::-1]
            new = tuple(int(round(s * a / b)) for s, a, b in zip(shp0, sp, self.spacing))
            if new != shp0:
                x = F.interpolate(x[None, None], size=new, mode="trilinear", align_corners=True)[0]
            else:
                x = x[None]
            x = (x.clamp(self.lo, self.hi) - self.mu) / self.sd                          # CTNormalization
            lg = self.p.predict_sliding_window_return_logits(x).to("cuda")
            del x
            if tuple(lg.shape[1:]) != shp0:
                best = None
                arg = torch.zeros(shp0, dtype=torch.uint8, device="cuda")
                for c in range(lg.shape[0]):
                    u = F.interpolate(lg[c][None, None].half(), size=shp0, mode="trilinear", align_corners=True)[0, 0]
                    if best is None:
                        best = u
                    else:
                        m = u > best
                        arg[m] = c
                        best = torch.where(m, u, best)
                        del m
                    del u
                del best
            else:
                arg = lg.argmax(0).to(torch.uint8)
            del lg
            return arg.permute(2, 1, 0).contiguous().cpu().numpy()


# ------------------------------------------------------------------ CPU post
def post(vol, lab_c, d):
    import nibabel as nib
    from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
    try:
        t = time.time()
        # undo nib.as_closest_canonical (= totalsegmentator.alignment.undo_canonical)
        ornt = io_orientation(d["aff_crop"])
        back = ornt_transform(axcodes2ornt("RAS"), ornt)
        lab_o = apply_orientation(lab_c, back).astype(np.uint8)
        bbox = d["bbox"]
        exp = tuple(int(b - a) for a, b in bbox)
        if lab_o.shape != exp:
            raise ValueError(f"undo-canonical shape {lab_o.shape} != crop {exp}")
        full = np.zeros(d["shape"], np.uint8)
        full[tuple(slice(int(a), int(b)) for a, b in bbox)] = lab_o
        hdr = d["hdr"]
        qc, sc = int(hdr["qform_code"]), int(hdr["sform_code"])
        hdr.set_data_dtype(np.uint8)
        im = nib.Nifti1Image(full, d["affine"], header=hdr)
        im.set_qform(d["affine"], code=qc if qc > 0 else 1)
        im.set_sform(d["affine"], code=sc if sc > 0 else 1)
        im.header["scl_slope"] = 1
        im.header["scl_inter"] = 0
        OUTD.mkdir(parents=True, exist_ok=True)
        tmp = OUTD / f".{vol}.tmp.nii.gz"
        nib.save(im, str(tmp))
        os.replace(tmp, OUTD / f"{vol}.nii.gz")
        cnt = np.bincount(lab_o.ravel(), minlength=5)[:5]
        vml = float(np.prod(d["zooms"])) / 1000.0
        res = dict(vol=vol, shape="x".join(map(str, d["shape"])), zooms="x".join(f"{z:.3f}" for z in d["zooms"]),
                   crop="x".join(map(str, exp)), airway_ml=round(cnt[1] * vml, 2), wall_ml=round(cnt[2] * vml, 2),
                   artery_ml=round(cnt[3] * vml, 2), vein_ml=round(cnt[4] * vml, 2),
                   out_mb=round(os.path.getsize(OUTD / f"{vol}.nii.gz") / 2 ** 20, 2), post_s=round(time.time() - t, 2))
        return vol, None, res
    except Exception as e:  # noqa: BLE001
        return vol, (repr(e) + " | " + traceback.format_exc()[-400:])[:900], None


# ------------------------------------------------------------------ main
def read_ids(p):
    out = []
    for ln in open(p):
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            out.append(ln.split(",")[0])
    return out


def fail_counts():
    c = {}
    f = LOGD / "failed.jsonl"
    if f.exists():
        for ln in open(f):
            try:
                c[json.loads(ln)["vol"]] = c.get(json.loads(ln)["vol"], 0) + 1
            except Exception:  # noqa: BLE001
                pass
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--pilot", default=None)
    ap.add_argument("--prep", type=int, default=3)
    ap.add_argument("--post", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    LOGD.mkdir(parents=True, exist_ok=True)
    OUTD.mkdir(parents=True, exist_ok=True)
    ids = read_ids(a.ids)
    bad = [v for v in ids if not v.startswith("train_")]
    assert not bad, f"non-train ids in queue: {bad[:5]}"
    pilot = read_ids(a.pilot) if a.pilot else []
    fc = fail_counts()
    def done(v):
        return (OUTD / f"{v}.nii.gz").exists() and (CROPD / f"{v}.nii.gz").exists()
    todo = [v for v in ids if not done(v) and fc.get(v, 0) < MAX_FAIL]
    if a.limit:
        todo = todo[:a.limit]
    say(f"seg_lv {a.tag}: {len(ids)} ids, {len(todo)} to do, prep={a.prep} post={a.post}, out={OUTD}, flock={HDD_LOCK}")
    if not todo:
        say("nothing to do")
    import torch
    model = LVModel()
    say(f"model loaded; plan spacing (z,y,x)={model.spacing}")
    ctx = mp.get_context("spawn")
    pp = ctx.Pool(a.prep, initializer=_init_worker)
    po = ctx.Pool(a.post, initializer=_init_worker)
    logf = LOGD / f"seg_log_{a.tag}.csv"
    cols = ["time", "vol", "status", "lock_wait_s", "read_s", "raw_mb", "gunzip_s", "crop_s", "cropsave_s", "crop_mb", "gpu_s", "post_s", "shape", "bbox",
            "zooms", "crop", "airway_ml", "wall_ml", "artery_ml", "vein_ml", "out_mb", "vram_peak_mb"]
    if logf.exists():
        with open(logf) as fh:
            if fh.readline().strip().split(",") != cols:      # schema changed -> keep the old file, start a new one
                os.replace(logf, logf.with_name(logf.stem + f"_old{int(time.time())}.csv"))
    new = not logf.exists()
    lf = open(logf, "a", newline="")
    w = csv.DictWriter(lf, fieldnames=cols, extrasaction="ignore")
    if new:
        w.writeheader()
    ffail = open(LOGD / "failed.jsonl", "a")
    pending_prep, pending_post, it = [], [], iter(todo)
    max_prep, max_post = a.prep + 2, a.post + 2
    t_start, n_ok, n_fail, stopped = time.time(), 0, 0, False
    tm_by = {}
    pilot_set = set(pilot)
    pilot_flag = PW / "masks" / "PILOT_DONE.json"

    def record_fail(vol, stage, err):
        nonlocal n_fail
        n_fail += 1
        ffail.write(json.dumps(dict(time=now(), vol=vol, stage=stage, err=err)) + "\n")
        ffail.flush()
        w.writerow(dict(time=now(), vol=vol, status=f"fail_{stage}"))
        lf.flush()
        say(f"FAIL {vol} [{stage}] {err[:200]}")

    def fill_prep():
        nonlocal stopped
        while len(pending_prep) < max_prep and not stopped:
            if STOP.exists():
                stopped = True
                say("STOP file seen -> draining")
                break
            v = next(it, None)
            if v is None:
                break
            pending_prep.append(pp.apply_async(prep, (v,)))

    def drain_post(block=False):
        nonlocal n_ok
        while pending_post and (block or pending_post[0].ready() or len(pending_post) >= max_post):
            vol, err, res = pending_post.pop(0).get()
            tm = tm_by.pop(vol, {})
            if err:
                record_fail(vol, "post", err)
                continue
            n_ok += 1
            row = {**{k: (round(v, 2) if isinstance(v, float) else v) for k, v in tm.items()}, **res, "time": now(), "vol": vol, "status": "ok"}
            w.writerow(row)
            lf.flush()
            if pilot_set and not pilot_flag.exists() and vol in pilot_set:
                ndone = sum(done(p) for p in pilot)
                fcn = fail_counts()
                dead = [p for p in pilot if not done(p) and fcn.get(p, 0) >= MAX_FAIL]
                if ndone + len(dead) == len(pilot):
                    json.dump(dict(time=now(), n_pilot=len(pilot), done=ndone, failed=dead, masks_dir=str(OUTD), crops_dir=str(CROPD),
                                   labels=LABELS, note="masks: uint8 on the raw CT grid (same shape/affine); crops: int16 HU, lung bbox+10 mm, own affine"),
                              open(pilot_flag, "w"), indent=1)
                    say(f"PILOT_DONE written: {ndone}/{len(pilot)} ok, {len(dead)} failed")
            if n_ok % 25 == 0:
                el = time.time() - t_start
                rate = el / max(n_ok, 1)
                left = len(todo) - n_ok - n_fail
                say(f"{n_ok + n_fail}/{len(todo)} ok {n_ok} fail {n_fail}; {rate:.2f} s/case wall; "
                    f"ETA {(dt.datetime.now() + dt.timedelta(seconds=rate * left)).strftime('%m-%d %H:%M')}")

    fill_prep()
    while pending_prep:
        vol, err, d, tm = pending_prep.pop(0).get()
        fill_prep()
        if err:
            record_fail(vol, "prep", err)
            continue
        t = time.time()
        try:
            torch.cuda.reset_peak_memory_stats()
            lab_c = model(d["hu_c"], d["zooms_c"])
            torch.cuda.synchronize()
            tm["gpu_s"] = time.time() - t
            tm["vram_peak_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
        except Exception as e:  # noqa: BLE001
            torch.cuda.empty_cache()
            record_fail(vol, "gpu", (repr(e) + " | " + traceback.format_exc()[-400:])[:900])
            continue
        del d["hu_c"]
        tm_by[vol] = tm
        pending_post.append(po.apply_async(post, (vol, lab_c, d)))
        drain_post()
    drain_post(block=True)
    pp.close(); po.close(); pp.join(); po.join()
    el = time.time() - t_start
    summ = dict(tag=a.tag, n_todo=len(todo), ok=n_ok, failed=n_fail, stopped=stopped, seconds=round(el),
                s_per_case=round(el / max(n_ok, 1), 2), finished=now())
    say(f"finished {summ}")
    if not stopped and a.limit == 0:
        json.dump(summ, open(LOGD / f"DONE_{a.tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
