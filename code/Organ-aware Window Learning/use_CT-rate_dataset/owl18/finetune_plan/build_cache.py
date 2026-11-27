"""CT-RATE fine-tune cache builder (CT-rate host).  One HDD read per scan -> A / C / M3 / MC / meta.

  A   full chest (body bbox) 3 mm iso, int16 HU [-1024, 3071]        A/<id>.b2
  C   lung crop (TS lobes 10-14 bbox + 10 mm) 1.5 mm iso, int16 HU     C/<id>.b2
  M3  TS 'total' mask on the A grid (nearest), uint8 (117 classes)     M3/<id>.b2
  MC  lobe labels on the C grid (nearest), uint8: 1 LU, 2 LL, 3 RU, 4 RM, 5 RL (= TS 10..14)   MC/<id>.b2
  meta/<id>.json (orig shape / spacing, bboxes in voxels + mm, output shapes, timings) = completion marker (written last)
Arrays: canonical RAS -> (z,y,x) = nnU-Net NibabelIOWithReorient order (checked: TS297 on A vs M3 lung Dice .952).
Encoding: blosc2.pack_array2, zstd clevel 5 + shuffle.

HDD discipline (pattern of owl18/src/run_full.py): N CPU workers; the raw .nii.gz is read sequentially under
  (1) a multiprocessing lock shared by the workers and (2) a cross-process fcntl.flock on
  /media/daikso/Tony/CT-rate/owl18/hdd.lock (every CTDATA reader should take this lock), never two reads at once.
  Decompression / resampling / encoding run outside the lock.  --raw-dir reads local copies instead (no HDD, no lock).
Only split.csv (volume, split) is read; ids must be train / dev (test_locked refused).  No labels.
Resumable (case done = meta json exists); failures -> logs/failed_<tag>.jsonl; stop: touch <out>/STOP.
Done marker: <out>/logs/DONE_<tag>.json (only when not stopped).
usage: python build_cache.py --ids-file ids.txt --tag pilot [--out /media/daikso/Tony/CT-rate/owl18/ft_cache] [--workers 5]
"""
from __future__ import annotations

import argparse, csv, datetime as dt, fcntl, gzip, json, multiprocessing as mp, os, time
from pathlib import Path

import numpy as np

CT = Path("/media/daikso/CTDATA/CT-RATE/dataset")
MASKS = Path("/media/daikso/Tony/A6000/ctrate_radar/masks")
SPLIT = Path("/media/daikso/Tony/CT-rate/owl18/split.csv")
HDD_LOCK = Path("/media/daikso/Tony/CT-rate/owl18/hdd.lock")
LOBES = [10, 11, 12, 13, 14]
_G = {}


def ct_path(vol):
    sp, n, s, _ = vol.split("_")
    return CT / ("train_fixed" if sp == "train" else "valid_fixed") / f"{sp}_{n}" / f"{sp}_{n}_{s}" / f"{vol}.nii.gz"


def _init(out, raw_dir, lock):
    import torch
    torch.set_num_threads(1)
    _G.update(out=Path(out), raw=Path(raw_dir) if raw_dir else None, lock=lock)


def to_zyx(img, dtype):
    import nibabel as nib
    can = nib.as_closest_canonical(img)
    a = can.get_fdata(dtype=np.float32) if dtype == "f4" else np.asarray(can.dataobj)
    z = np.array(can.header.get_zooms()[:3], float)
    return np.ascontiguousarray(a.transpose(2, 1, 0)), z[::-1].copy()


def resample(arr, sp, box, tgt, mode):
    import torch, torch.nn.functional as F
    z0, z1, y0, y1, x0, x1 = box
    a = arr[z0:z1, y0:y1, x0:x1]
    size = [max(1, int(round(n * s / t))) for n, s, t in zip(a.shape, sp, tgt)]
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]
    o = F.interpolate(t, size=size, mode="nearest") if mode == "nearest" else F.interpolate(t, size=size, mode="trilinear", align_corners=False)
    return o[0, 0].numpy()


def bbox_of(m, step, margin, shape):
    """bbox (voxel, original grid) of a boolean array sampled with `step`, plus margin voxels."""
    idx = np.where(m)
    out = []
    for d in range(3):
        lo, hi = idx[d].min() * step[d], (idx[d].max() + 1) * step[d]
        out += [max(0, int(lo) - margin[d]), min(shape[d], int(hi) + margin[d])]
    return tuple(out)


def pack(a):
    import blosc2
    return blosc2.pack_array2(np.ascontiguousarray(a), cparams={"codec": blosc2.Codec.ZSTD, "clevel": 5, "filters": [blosc2.Filter.SHUFFLE], "nthreads": 1})


def wr(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data) if isinstance(data, bytes) else tmp.write_text(data)
    os.replace(tmp, path)


def _do(cid):
    import nibabel as nib
    from scipy import ndimage
    out, tm = _G["out"], {}
    try:
        if (out / "STOP").exists():
            return cid, "STOP", tm
        if (out / "meta" / f"{cid}.json").exists():
            return cid, None, {"skipped": 1}
        mp_ = MASKS / f"{cid}.nii.gz"
        if not mp_.exists():
            raise FileNotFoundError(f"mask missing {cid}")
        t = time.time()
        if _G["raw"] is not None:
            raw = (_G["raw"] / f"{cid}.nii.gz").read_bytes(); tm["disk_read_s"] = time.time() - t; tm["lock_wait_s"] = 0.0
        else:
            with _G["lock"]:
                with open(HDD_LOCK, "a") as lf:
                    fcntl.flock(lf, fcntl.LOCK_EX)
                    try:
                        tm["lock_wait_s"] = time.time() - t; t = time.time()
                        with open(ct_path(cid), "rb") as fh:
                            raw = fh.read()
                        tm["disk_read_s"] = time.time() - t
                    finally:
                        fcntl.flock(lf, fcntl.LOCK_UN)
        tm["ct_mb"] = len(raw) / 2**20
        t = time.time()
        img = nib.Nifti1Image.from_bytes(gzip.decompress(raw)); del raw
        zooms = np.array(img.header.get_zooms()[:3], float)
        if img.ndim != 3 or not np.all(np.isfinite(zooms)) or np.any(zooms <= 0):
            raise ValueError(f"bad geometry {img.shape} {zooms}")
        arr, sp = to_zyx(img, "f4"); del img
        osh = [int(v) for v in arr.shape]
        msk, msp = to_zyx(nib.load(mp_), "raw")
        if msk.shape != arr.shape:
            raise ValueError(f"mask grid {msk.shape} != ct {arr.shape}")
        msk = msk.astype(np.uint8)
        tm["load_s"] = time.time() - t; t = time.time()
        # body bbox: HU > -500, opening, largest component on a (2,4,4)-strided grid
        st = (2, 4, 4)
        ds = ndimage.binary_opening(arr[::2, ::4, ::4] > -500, iterations=2)
        lab, n = ndimage.label(ds)
        if n:
            big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
            body = bbox_of(lab == big, st, (2, 8, 8), arr.shape)
        else:
            body = (0, arr.shape[0], 0, arr.shape[1], 0, arr.shape[2])
        st2 = (1, 2, 2)
        lung = np.isin(msk[::1, ::2, ::2], LOBES)
        if not lung.any():
            raise ValueError("no lung lobes in TS mask")
        lbox = bbox_of(lung, st2, [int(round(10 / s)) for s in sp], arr.shape)
        tm["bbox_s"] = time.time() - t; t = time.time()
        A = np.clip(np.round(resample(arr, sp, body, (3, 3, 3), "linear")), -1024, 3071).astype(np.int16)
        C = np.clip(np.round(resample(arr, sp, lbox, (1.5, 1.5, 1.5), "linear")), -1024, 3071).astype(np.int16)
        M3 = resample(msk, sp, body, (3, 3, 3), "nearest").astype(np.uint8)
        z0, z1, y0, y1, x0, x1 = lbox
        sub = msk[z0:z1, y0:y1, x0:x1]
        lsub = np.zeros_like(sub)
        for i, l in enumerate(LOBES):
            lsub[sub == l] = i + 1
        MC = resample(lsub, sp, (0, lsub.shape[0], 0, lsub.shape[1], 0, lsub.shape[2]), (1.5, 1.5, 1.5), "nearest").astype(np.uint8)
        if MC.shape != C.shape:
            raise ValueError(f"MC {MC.shape} != C {C.shape}")
        del arr, msk
        tm["resample_s"] = time.time() - t; t = time.time()
        for k, v in (("A", A), ("C", C), ("M3", M3), ("MC", MC)):
            wr(out / k / f"{cid}.b2", pack(v))
        tm["write_s"] = time.time() - t
        meta = dict(id=cid, orig_shape=osh,
                    orig_spacing_zyx=[round(float(v), 4) for v in sp], body_box_vox=list(body), lung_box_vox=list(lbox),
                    body_mm=[round((body[2 * d + 1] - body[2 * d]) * sp[d], 1) for d in range(3)],
                    lung_mm=[round((lbox[2 * d + 1] - lbox[2 * d]) * sp[d], 1) for d in range(3)],
                    A_shape=list(A.shape), C_shape=list(C.shape), lobe_vox_C=[int((MC == i + 1).sum()) for i in range(5)],
                    timings={k: round(v, 3) for k, v in tm.items()}, built=f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}")
        wr(out / "meta" / f"{cid}.json", json.dumps(meta))
        return cid, None, tm
    except Exception as e:  # noqa: BLE001
        return cid, repr(e)[:500], tm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="/media/daikso/Tony/CT-rate/owl18/ft_cache")
    ap.add_argument("--workers", type=int, default=5); ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--log-every", type=int, default=50)
    a = ap.parse_args()
    out = Path(a.out)
    for s in ("A", "C", "M3", "MC", "meta", "logs"):
        (out / s).mkdir(parents=True, exist_ok=True)
    split = {r["volume"]: r["split"] for r in csv.DictReader(open(SPLIT))}
    ids = list(dict.fromkeys(l.strip() for l in open(a.ids_file) if l.strip()))
    bad = [i for i in ids if split.get(i) not in ("train", "dev")]
    assert not bad, f"{len(bad)} ids not train/dev (e.g. {bad[:3]}): refused"
    todo = [i for i in ids if not (out / "meta" / f"{i}.json").exists()]
    say = lambda m: print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)
    say(f"build_cache tag={a.tag}: {len(ids)} ids, {len(ids) - len(todo)} done, {len(todo)} to do; workers={a.workers}; "
        f"src={'raw-dir ' + a.raw_dir if a.raw_dir else 'CTDATA (flock ' + str(HDD_LOCK) + ')'}; out={out}")
    donef = out / "logs" / f"DONE_{a.tag}.json"; donef.unlink(missing_ok=True)
    failf = out / "logs" / f"failed_{a.tag}.jsonl"; logf = out / "logs" / f"log_{a.tag}.csv"
    ctx = mp.get_context("spawn"); lock = ctx.Lock()
    pool = ctx.Pool(a.workers, initializer=_init, initargs=(str(out), a.raw_dir, lock), maxtasksperchild=200)
    cols = ["id", "ct_mb", "lock_wait_s", "disk_read_s", "load_s", "bbox_s", "resample_s", "write_s", "finished"]
    new = not logf.exists(); n_ok = n_fail = 0; stopped = False; t0 = time.time(); recent = []
    with open(logf, "a", newline="") as fh:
        w = csv.writer(fh)
        if new: w.writerow(cols)
        for cid, err, tm in pool.imap_unordered(_do, todo):
            if err == "STOP":
                stopped = True; continue
            if err is None:
                n_ok += 1
                w.writerow([cid] + [f"{tm.get(k, 0):.2f}" for k in cols[1:-1]] + [f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"]); fh.flush()
            else:
                n_fail += 1
                with open(failf, "a") as ff:
                    ff.write(json.dumps({"id": cid, "err": err, "time": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"}) + "\n")
                say(f"FAILED {cid}: {err}")
            recent.append(time.time()); recent = recent[-200:]
            k = n_ok + n_fail
            if k % a.log_every == 0 or k == len(todo):
                rate = (recent[-1] - recent[0]) / max(len(recent) - 1, 1) if len(recent) > 1 else (time.time() - t0) / k
                eta = dt.datetime.now() + dt.timedelta(seconds=rate * (len(todo) - k))
                say(f"done {len(ids) - len(todo) + n_ok}/{len(ids)} (ok {n_ok}, failed {n_fail}, left {len(todo) - k}); "
                    f"{(time.time() - t0) / k:.2f} s/case overall, {rate:.2f} recent; ETA {eta:%m-%d %H:%M}")
    pool.close(); pool.join()
    n_meta = sum((out / "meta" / f"{i}.json").exists() for i in ids)
    summ = dict(tag=a.tag, n_ids=len(ids), n_done=n_meta, ok_this_run=n_ok, failed_this_run=n_fail, seconds=round(time.time() - t0),
                stopped=stopped, finished=f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    say(f"finished: {summ}")
    if not stopped:
        donef.write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
