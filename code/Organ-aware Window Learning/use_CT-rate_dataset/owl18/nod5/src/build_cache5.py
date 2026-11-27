"""nod5 5 mm lung-crop cache builder (C5 / MC5).  Copy of owl18/finetune_plan/build_cache.py with the SOURCE changed to the
simulated 5 mm volumes; crop / resampling / encoding / file format are kept identical to ft_cache so that
nodule_enc/src/nenc_extract.py and det5mm/src/nenc_extract_d5.py read it unchanged (NE_CACHE=<out>).

  C   lung crop (5 mm TS lobes 10-14 bbox + margin) resampled to 1.5 mm iso, int16 HU [-1024, 3071]       C/<id>.b2
  MC  lobe labels on the C grid (nearest-exact), uint8: 1 LU, 2 LL, 3 RU, 4 RM, 5 RL (= TS 10..14)         MC/<id>.b2
  meta/<id>.json = completion marker (written last)

Source (NO thin-slice data anywhere in this script):
  image  all5mm/vol5/<id>.npz|.nii.gz read with all5mm/src/a5_prep.py load_vol5() (legacy in-plane 2x2 bin handled there)
  mask   all5mm/features/masks/<id>.nii.gz = TotalSegmentator 'total' run on the 5 mm volume (same grid / affine as load_vol5)
Differences vs build_cache.py:
  * bbox on the full 5 mm grid (no stride); margin z = 2 slices, y/x = round(10 mm / spacing); clipped, no minimum size
  * MC resampled with mode='nearest-exact' (centre aligned like trilinear align_corners=False; 'nearest' shifts by half a voxel)
  * NO boxcar / thick-slab simulation: vol5 already is 5 mm slabs.  Consumers must NOT apply thick_slab again
    (nenc_extract*.py: run with --thick 0).  meta.already_5mm = true is the guard flag.
  * no A / M3 (only C / MC are consumed downstream)
  * meta adds C grid world affine, 5 mm source spacing / affine, crop box indices, already_5mm, lobe QC
Arrays: canonical RAS -> (z,y,x).  Encoding: blosc2.pack_array2, zstd clevel 5 + shuffle (identical to ft_cache).
Affines in meta: C_affine_xyz maps (i,j,k) of C.transpose(2,1,0) (= RAS x,y,z index) to world mm (nibabel convention,
  nib.Nifti1Image(C.transpose(2,1,0), C_affine_xyz) is a valid image); C_affine_zyx maps C's own (z,y,x) index directly.
Only ids of all5mm/lists/split_traindev.csv with split train/dev are accepted.  No labels read.
--read-lock 1 (default): raw file reads serialised across workers (HDD); --read-lock 0 on SSD.
Resumable (case done = meta json exists); failures -> logs/failed_<tag>.jsonl; lobe problems -> logs/lobe_issues_<tag>.jsonl
(case still written); stop: touch <out>/STOP.  Done marker: <out>/logs/DONE_<tag>.json (only when not stopped).
usage: python build_cache5.py --ids-file ids.txt --tag t [--out ...] [--vol5 ...] [--masks ...] [--a5-src ...] [--workers 6]
"""
from __future__ import annotations

import argparse, csv, datetime as dt, json, multiprocessing as mp, os, sys, time
from pathlib import Path

import numpy as np

A5 = Path("/media/daikso/Tony/CT-rate/owl18/all5mm")
LOBES = [10, 11, 12, 13, 14]
LOBE_NAMES = ["LU", "LL", "RU", "RM", "RL"]
TGT = 1.5
Z_MARGIN_SLICES = 2
XY_MARGIN_MM = 10.0
_G = {}


def _init(out, vol5, masks, a5src, lock):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, a5src)
    import a5_prep
    _G.update(out=Path(out), vol5=Path(vol5), masks=Path(masks), load_vol5=a5_prep.load_vol5, lock=lock)


def to_zyx(img, dtype):
    import nibabel as nib
    can = nib.as_closest_canonical(img)
    a = can.get_fdata(dtype=np.float32) if dtype == "f4" else np.asarray(can.dataobj)
    z = np.array(can.header.get_zooms()[:3], float)
    return np.ascontiguousarray(a.transpose(2, 1, 0)), z[::-1].copy(), np.asarray(can.affine, float)


def out_size(box, sp, tgt):
    return [max(1, int(round((box[2 * d + 1] - box[2 * d]) * sp[d] / tgt[d]))) for d in range(3)]


def resample(arr, sp, box, tgt, mode):
    import torch, torch.nn.functional as F
    z0, z1, y0, y1, x0, x1 = box
    a = arr[z0:z1, y0:y1, x0:x1]
    size = out_size(box, sp, tgt)
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]
    if mode in ("nearest", "nearest-exact"):
        o = F.interpolate(t, size=size, mode=mode)
    else:
        o = F.interpolate(t, size=size, mode="trilinear", align_corners=False)
    return o[0, 0].numpy()


def grid_affine(aff_can, box, size):
    """world affine of the resampled crop.  align_corners=False / nearest-exact: out voxel o <-> in index (o+.5)*s-.5+start."""
    n_in = np.array([box[1] - box[0], box[3] - box[2], box[5] - box[4]], float)
    s = n_in / np.array(size, float)                                   # zyx
    st = np.array([box[0], box[2], box[4]], float)
    M = np.eye(4); M[:3, :3] = np.diag(s); M[:3, 3] = 0.5 * s - 0.5 + st    # out zyx index -> in zyx index
    P = np.eye(4)[[2, 1, 0, 3]]                                         # zyx index <-> xyz index (own inverse)
    aff_zyx = aff_can @ P @ M
    return aff_zyx @ P, aff_zyx, s


def bbox_of(m, margin, shape):
    idx = np.where(m)
    out = []
    for d in range(3):
        lo, hi = int(idx[d].min()), int(idx[d].max()) + 1
        out += [max(0, lo - margin[d]), min(shape[d], hi + margin[d])]
    return tuple(out)


def pack(a):
    import blosc2
    return blosc2.pack_array2(np.ascontiguousarray(a), cparams={"codec": blosc2.Codec.ZSTD, "clevel": 5, "filters": [blosc2.Filter.SHUFFLE], "nthreads": 1})


def wr(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data) if isinstance(data, bytes) else tmp.write_text(data)
    os.replace(tmp, path)


def r4(a):
    return [[round(float(v), 6) for v in row] for row in np.asarray(a)]


def _do(cid):
    import nibabel as nib
    out, tm = _G["out"], {}
    try:
        if (out / "STOP").exists():
            return cid, "STOP", tm, None
        if (out / "meta" / f"{cid}.json").exists():
            return cid, None, {"skipped": 1}, None
        mp_ = _G["masks"] / f"{cid}.nii.gz"
        if not mp_.exists():
            raise FileNotFoundError(f"mask missing {cid}")
        vp = _G["vol5"] / f"{cid}.npz"
        if not vp.exists():
            vp = _G["vol5"] / f"{cid}.nii.gz"
        if not vp.exists():
            raise FileNotFoundError(f"vol5 missing {cid}")
        t = time.time()
        if _G["lock"] is not None:              # HDD: one sequential read at a time (warms the page cache; load_vol5 then reads RAM)
            with _G["lock"]:
                tm["lock_wait_s"] = time.time() - t; t1 = time.time()
                for f in (vp, mp_):
                    with open(f, "rb") as fh:
                        while fh.read(1 << 24):
                            pass
                tm["disk_read_s"] = time.time() - t1
        img = _G["load_vol5"](vp)
        zooms = np.array(img.header.get_zooms()[:3], float)
        if img.ndim != 3 or not np.all(np.isfinite(zooms)) or np.any(zooms <= 0):
            raise ValueError(f"bad geometry {img.shape} {zooms}")
        arr, sp, aff = to_zyx(img, "f4"); del img
        osh = [int(v) for v in arr.shape]
        msk, msp, maff = to_zyx(nib.load(mp_), "raw")
        if msk.shape != arr.shape:
            raise ValueError(f"mask grid {msk.shape} != vol5 {arr.shape}")
        aff_diff = float(np.abs(maff - aff).max())
        msk = msk.astype(np.uint8)
        tm["load_s"] = time.time() - t; t = time.time()
        lung = np.isin(msk, LOBES)
        if not lung.any():
            raise ValueError("no lung lobes in 5 mm TS mask")
        margin = [Z_MARGIN_SLICES, int(round(XY_MARGIN_MM / sp[1])), int(round(XY_MARGIN_MM / sp[2]))]
        lbox = bbox_of(lung, margin, arr.shape)
        z0, z1, y0, y1, x0, x1 = lbox
        sub = msk[z0:z1, y0:y1, x0:x1]
        lobe_vox_src = [int((sub == l).sum()) for l in LOBES]
        tm["bbox_s"] = time.time() - t; t = time.time()
        tgt = (TGT, TGT, TGT)
        C = np.clip(np.round(resample(arr, sp, lbox, tgt, "linear")), -1024, 3071).astype(np.int16)
        lsub = np.zeros_like(sub)
        for i, l in enumerate(LOBES):
            lsub[sub == l] = i + 1
        MC = resample(lsub, sp, (0, lsub.shape[0], 0, lsub.shape[1], 0, lsub.shape[2]), tgt, "nearest-exact").astype(np.uint8)
        if MC.shape != C.shape:
            raise ValueError(f"MC {MC.shape} != C {C.shape}")
        aff_xyz, aff_zyx, s = grid_affine(aff, lbox, C.shape)
        lobe_vox_C = [int((MC == i + 1).sum()) for i in range(5)]
        lm = MC > 0
        hu_lung = C[lm]
        hu_q = np.percentile(hu_lung, [5, 50, 95]).round(1).tolist() if hu_lung.size else None
        del arr, msk
        tm["resample_s"] = time.time() - t; t = time.time()
        for k, v in (("C", C), ("MC", MC)):
            wr(out / k / f"{cid}.b2", pack(v))
        tm["write_s"] = time.time() - t
        issues = {}
        miss_src = [LOBE_NAMES[i] for i, v in enumerate(lobe_vox_src) if v == 0]
        miss_C = [LOBE_NAMES[i] for i, v in enumerate(lobe_vox_C) if v == 0]
        if miss_src: issues["lobes_missing_src"] = miss_src
        if miss_C: issues["lobes_missing_C"] = miss_C
        if aff_diff > 1e-2: issues["mask_affine_maxdiff"] = round(aff_diff, 4)
        meta = dict(id=cid, already_5mm=True, source="all5mm vol5 (load_vol5) + 5 mm TS total mask; no thin-slice input",
                    src_file=vp.name, orig_shape=osh, orig_spacing_zyx=[round(float(v), 4) for v in sp],
                    src_spacing_zyx=[round(float(v), 4) for v in sp], src_affine_canonical_xyz=r4(aff),
                    lung_box_vox=list(lbox), lung_box_margin_vox=margin,
                    lung_mm=[round((lbox[2 * d + 1] - lbox[2 * d]) * sp[d], 1) for d in range(3)],
                    C_shape=list(C.shape), C_spacing_zyx=[round(float(v), 5) for v in s * sp],
                    C_affine_xyz=r4(aff_xyz), C_affine_zyx=r4(aff_zyx),
                    C_resample="torch trilinear align_corners=False", MC_resample="torch nearest-exact",
                    lobe_vox_src=lobe_vox_src, lobe_vox_C=lobe_vox_C, lobes_missing=miss_C,
                    C_lung_hu_p5_p50_p95=hu_q, mask_affine_maxdiff=round(aff_diff, 6),
                    timings={k: round(v, 3) for k, v in tm.items()}, built=f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}")
        wr(out / "meta" / f"{cid}.json", json.dumps(meta))
        return cid, None, tm, issues or None
    except Exception as e:  # noqa: BLE001
        return cid, repr(e)[:500], tm, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="/media/daikso/Tony/CT-rate/owl18/nod5/ft_cache5")
    ap.add_argument("--vol5", default=str(A5 / "vol5")); ap.add_argument("--masks", default=str(A5 / "features" / "masks"))
    ap.add_argument("--a5-src", default=str(A5 / "src")); ap.add_argument("--split", default=str(A5 / "lists" / "split_traindev.csv"))
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--read-lock", type=int, default=1, help="1 = serialise the raw file reads across workers (HDD source)")
    a = ap.parse_args()
    out = Path(a.out)
    for s in ("C", "MC", "meta", "logs"):
        (out / s).mkdir(parents=True, exist_ok=True)
    split = {r["volume"]: r["split"] for r in csv.DictReader(open(a.split))}
    ids = list(dict.fromkeys(l.strip() for l in open(a.ids_file) if l.strip()))
    bad = [i for i in ids if split.get(i) not in ("train", "dev")]
    assert not bad, f"{len(bad)} ids not train/dev (e.g. {bad[:3]}): refused"
    todo = [i for i in ids if not (out / "meta" / f"{i}.json").exists()]
    say = lambda m: print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)
    say(f"build_cache5 tag={a.tag}: {len(ids)} ids, {len(ids) - len(todo)} done, {len(todo)} to do; workers={a.workers}; "
        f"vol5={a.vol5}; masks={a.masks}; out={out}")
    donef = out / "logs" / f"DONE_{a.tag}.json"; donef.unlink(missing_ok=True)
    failf = out / "logs" / f"failed_{a.tag}.jsonl"; logf = out / "logs" / f"log_{a.tag}.csv"
    issf = out / "logs" / f"lobe_issues_{a.tag}.jsonl"
    ctx = mp.get_context("spawn"); lock = ctx.Lock() if a.read_lock else None
    pool = ctx.Pool(a.workers, initializer=_init, initargs=(str(out), a.vol5, a.masks, a.a5_src, lock), maxtasksperchild=200)
    cols = ["id", "lock_wait_s", "disk_read_s", "load_s", "bbox_s", "resample_s", "write_s", "finished"]
    new = not logf.exists(); n_ok = n_fail = n_iss = 0; stopped = False; t0 = time.time(); recent = []
    with open(logf, "a", newline="") as fh:
        w = csv.writer(fh)
        if new: w.writerow(cols)
        for cid, err, tm, iss in pool.imap_unordered(_do, todo):
            if err == "STOP":
                stopped = True; continue
            if err is None:
                n_ok += 1
                w.writerow([cid] + [f"{tm.get(k, 0):.2f}" for k in cols[1:-1]] + [f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"]); fh.flush()
                if iss:
                    n_iss += 1
                    with open(issf, "a") as ff:
                        ff.write(json.dumps({"id": cid, **iss}) + "\n")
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
                say(f"done {len(ids) - len(todo) + n_ok}/{len(ids)} (ok {n_ok}, failed {n_fail}, lobe issues {n_iss}, left {len(todo) - k}); "
                    f"{(time.time() - t0) / k:.2f} s/case overall, {rate:.2f} recent; ETA {eta:%m-%d %H:%M}")
    pool.close(); pool.join()
    n_meta = sum((out / "meta" / f"{i}.json").exists() for i in ids)
    summ = dict(tag=a.tag, n_ids=len(ids), n_done=n_meta, ok_this_run=n_ok, failed_this_run=n_fail, lobe_issues_this_run=n_iss,
                seconds=round(time.time() - t0), stopped=stopped, finished=f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    say(f"finished: {summ}")
    if not stopped:
        donef.write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
