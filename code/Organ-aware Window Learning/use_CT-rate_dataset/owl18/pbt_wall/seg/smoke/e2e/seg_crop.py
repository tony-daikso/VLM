"""pbt_wall seg on a crop (nano5 share of the CT-rate queue; same model / same GPU code as seg_lv.py on the 3080).
Input  <crops>/<vol>.nii.gz  int16 lung-bbox crop from seg_lv.prep (original orientation, crop affine, descrip = full geometry)
Output <out>/<vol>.nii.gz    uint8 labels on the CROP grid (crop affine, descrip copied); CT-rate paste_back.py puts it on the
                             full raw grid -> masks/lv117/<vol>.nii.gz (identical format to the 3080 path).
IO workers (CPU) load + canonicalise; main = seg_lv.LVModel (trilinear to plan spacing, CTNorm, sliding window step 0.5,
gaussian, no mirroring, logits trilinear back, argmax); writer workers undo canonical + save (tmp -> rename).
Resumable (done = output exists), STOP file <out>/../STOP, logs/<tag>.csv, DONE_<tag>.json.
usage: python seg_crop.py --crops DIR --out DIR --logs DIR --tag T [--ids list] [--io 6] [--limit N]"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seg_lv as S  # noqa: E402


def load(p):
    import nibabel as nib
    try:
        t = time.time()
        im = nib.load(p)
        hu = np.asanyarray(im.dataobj)
        if hu.dtype != np.int16:
            hu = np.clip(np.rint(hu), -2048, 4000).astype(np.int16)
        can = nib.as_closest_canonical(nib.Nifti1Image(hu, im.affine))
        d = dict(hu_c=np.ascontiguousarray(np.asanyarray(can.dataobj).astype(np.int16)),
                 zooms_c=np.array(can.header.get_zooms()[:3], float), aff=im.affine, shape=hu.shape, hdr=im.header.copy())
        return p, None, d, time.time() - t
    except Exception as e:  # noqa: BLE001
        return p, (repr(e) + " | " + traceback.format_exc()[-300:])[:700], None, 0.0


def save(vol, lab_c, d, out):
    import nibabel as nib
    from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
    try:
        t = time.time()
        back = ornt_transform(axcodes2ornt("RAS"), io_orientation(d["aff"]))
        lab = apply_orientation(lab_c, back).astype(np.uint8)
        if lab.shape != tuple(d["shape"]):
            raise ValueError(f"shape {lab.shape} != crop {d['shape']}")
        hdr = d["hdr"]
        qc, sc = int(hdr["qform_code"]), int(hdr["sform_code"])
        hdr.set_data_dtype(np.uint8)
        im = nib.Nifti1Image(lab, d["aff"], header=hdr)
        im.set_qform(d["aff"], code=qc if qc > 0 else 1)
        im.set_sform(d["aff"], code=sc if sc > 0 else 1)
        im.header["scl_slope"] = 1
        im.header["scl_inter"] = 0
        tmp = Path(out) / f".{vol}.tmp.nii.gz"
        nib.save(im, str(tmp))
        os.replace(tmp, Path(out) / f"{vol}.nii.gz")
        cnt = np.bincount(lab.ravel(), minlength=5)[:5]
        return vol, None, dict(n1=int(cnt[1]), n2=int(cnt[2]), n3=int(cnt[3]), n4=int(cnt[4]), save_s=round(time.time() - t, 2))
    except Exception as e:  # noqa: BLE001
        return vol, (repr(e) + " | " + traceback.format_exc()[-300:])[:700], None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--io", type=int, default=6)
    ap.add_argument("--writers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    crops, out, logs = Path(a.crops), Path(a.out), Path(a.logs)
    out.mkdir(parents=True, exist_ok=True); logs.mkdir(parents=True, exist_ok=True)
    stop = out.parent / "STOP"
    if a.ids:
        ids = S.read_ids(a.ids)
    else:
        ids = sorted(p.name[:-7] for p in crops.glob("train_*.nii.gz"))
    assert all(v.startswith("train_") for v in ids)
    todo = [v for v in ids if (crops / f"{v}.nii.gz").exists() and not (out / f"{v}.nii.gz").exists()]
    if a.limit:
        todo = todo[:a.limit]
    S.say(f"seg_crop {a.tag}: {len(ids)} ids, {len(todo)} to do, io={a.io} writers={a.writers}")
    import torch
    model = S.LVModel()
    S.say(f"model loaded on {torch.cuda.get_device_name(0)}")
    ctx = mp.get_context("spawn")
    pin = ctx.Pool(a.io)
    pw = ctx.Pool(a.writers)
    lf = open(logs / f"{a.tag}.csv", "a", newline="")
    cols = ["time", "vol", "status", "load_s", "gpu_s", "save_s", "shape", "n1", "n2", "n3", "n4", "vram_peak_mb"]
    w = csv.DictWriter(lf, fieldnames=cols, extrasaction="ignore")
    if lf.tell() == 0:
        w.writeheader()
    ff = open(logs / f"failed_{a.tag}.jsonl", "a")
    pend_in, pend_out, it = [], [], iter(todo)
    t0, n, nf, stopped, tmv = time.time(), 0, 0, False, {}

    def fill():
        nonlocal stopped
        while len(pend_in) < a.io + 4 and not stopped:
            if stop.exists():
                stopped = True
                break
            v = next(it, None)
            if v is None:
                break
            pend_in.append((v, pin.apply_async(load, (str(crops / f"{v}.nii.gz"),))))

    def drain(block=False):
        nonlocal n, nf
        while pend_out and (block or pend_out[0].ready() or len(pend_out) >= a.writers + 2):
            vol, err, res = pend_out.pop(0).get()
            tm = tmv.pop(vol, {})
            if err:
                nf += 1
                ff.write(json.dumps(dict(time=S.now(), vol=vol, stage="save", err=err)) + "\n"); ff.flush()
                continue
            n += 1
            w.writerow({**tm, **res, "time": S.now(), "vol": vol, "status": "ok"}); lf.flush()
            if n % 100 == 0:
                r = (time.time() - t0) / n
                S.say(f"{n + nf}/{len(todo)} ok {n} fail {nf}; {r:.2f} s/case")

    fill()
    while pend_in:
        vol, ar = pend_in.pop(0)
        _, err, d, ls = ar.get()
        fill()
        if err:
            nf += 1
            ff.write(json.dumps(dict(time=S.now(), vol=vol, stage="load", err=err)) + "\n"); ff.flush()
            continue
        t = time.time()
        try:
            torch.cuda.reset_peak_memory_stats()
            lab_c = model(d.pop("hu_c"), d["zooms_c"])
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            torch.cuda.empty_cache()
            nf += 1
            ff.write(json.dumps(dict(time=S.now(), vol=vol, stage="gpu", err=repr(e)[:500])) + "\n"); ff.flush()
            continue
        tmv[vol] = dict(load_s=round(ls, 2), gpu_s=round(time.time() - t, 2), shape="x".join(map(str, d["shape"])),
                        vram_peak_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20))
        pend_out.append(pw.apply_async(save, (vol, lab_c, d, str(out))))
        drain()
    drain(block=True)
    pin.close(); pw.close(); pin.join(); pw.join()
    summ = dict(tag=a.tag, n_todo=len(todo), ok=n, failed=nf, stopped=stopped, seconds=round(time.time() - t0),
                s_per_case=round((time.time() - t0) / max(n, 1), 2), finished=S.now())
    S.say(f"finished {summ}")
    json.dump(summ, open(logs / f"DONE_{a.tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
