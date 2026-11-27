#!/usr/bin/env python3
"""all5mm step 1 (CPU): raw CT-RATE volume -> SIMULATED 5 mm whole-volume NIfTI (the only image every downstream model sees).

Per case:
  1. raw CT-RATE *_fixed .nii.gz (CT-rate: /media/daikso/CTDATA, read under the shared HDD lock; Spark: HF download, deleted
     right after reading).
  2. as_closest_canonical (TotalSegmentator's own call) -> array (X, Y, Z), Z = cranio-caudal, native spacing.
  3. 5 mm simulation along Z only, = det5mm ne_stage2_copy.thick_slab() (md5 be36439556a949cf5250d5c6e310409b): linear
     upsample (torch, align_corners=False) to 0.5 mm, contiguous boxcar slabs of 10 sub-slices (slab thickness = slab
     spacing = 5.0 mm, phase 0 = slab edge at the first native voxel edge, last partial slab edge-replicated), rint.
     Implemented as the equivalent (ns x n) weight matrix W (= thick_slab applied to the identity; checked against the
     verbatim function by a5_selftest) so memory stays small.  Unlike det5mm we keep the SLABS themselves (5 mm slice spacing,
     native in-plane pixels): that is what a real 5 mm reconstruction looks like.  Each model then resamples it exactly as it
     resamples any input (TotalSegmentator change_spacing, RADAR resample to 1x1x5, OWL TS 3 mm prep).
  4. saved as vol5/<id>.npz (hu = blosc2-packed int16 HU (X,Y,Z), affine, shape; a5_prep.load_vol5 -> Nifti1Image; canonical RAS affine with 5 mm Z: slab k centred on the native-voxel-edge
     coordinate 5k + 2.5 mm), sim parameters in logs/prep5_log.csv.
Only train / dev ids of split.csv are accepted; test_locked / official valid are never opened.
usage: A5_ROOT=... python a5_prep.py --ids-file lists/ids_ct.txt --source local|hf --workers N
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import gzip
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

A = Path(os.environ.get("A5_ROOT", "/media/daikso/Tony/CT-rate/owl18/all5mm"))
CTROOT = Path(os.environ.get("A5_CT", "/media/daikso/CTDATA/CT-RATE"))      # .../dataset/{train,valid}_fixed
SPLIT = Path(os.environ.get("A5_SPLIT", str(A / "lists" / "split_traindev.csv")))
HDD_LOCK = os.environ.get("A5_HDD_LOCK", "")                                  # optional flock file shared with other readers
T_MM, FINE = 5.0, 0.5
_G = {}


def ct_rel(vol):
    sp, n, s, _ = vol.split("_")
    return Path("dataset") / ("train_fixed" if sp == "train" else "valid_fixed") / f"{sp}_{n}" / f"{sp}_{n}_{s}" / f"{vol}.nii.gz"


def slab_matrix(n, sp, T=T_MM, fine=FINE):
    """(ns, n) float64 matrix W with slabs = W @ x  (x: n native slices) == thick_slab(...)[1] (the 5 mm slabs)."""
    import torch
    import torch.nn.functional as F
    k = int(round(T / fine))
    nf = int(round(n * sp / fine))
    eye = torch.eye(n, dtype=torch.float64)[None]                     # (1, C=n, L=n): channel i = unit impulse at slice i
    f = F.interpolate(eye, size=nf, mode="linear", align_corners=False)[0].T   # (nf, n)
    ns = int(np.ceil(nf / k))
    if ns * k > nf:
        f = torch.cat([f, f[-1:].expand(ns * k - nf, n)], 0)
    return f.reshape(ns, k, n).mean(1).numpy()


def simulate(h, sp):
    """h (X, Y, Z) int16 canonical, native Z spacing sp -> (X, Y, ns) int16 5 mm slabs."""
    n = h.shape[2]
    W = slab_matrix(n, sp).astype(np.float32)
    H = np.ascontiguousarray(np.moveaxis(h, 2, 0))          # (Z, X, Y) int16, contiguous slices
    out = np.empty((W.shape[0],) + H.shape[1:], np.int16)
    for k in range(W.shape[0]):                      # W is banded: only the few native slices a slab covers
        nz = np.nonzero(W[k])[0]
        i0, i1 = int(nz.min()), int(nz.max()) + 1
        acc = np.zeros(H.shape[1:], np.float32)
        for i in range(i0, i1):
            acc += W[k, i] * H[i]
        out[k] = np.clip(np.rint(acc), -32768, 32767)
    return np.ascontiguousarray(np.moveaxis(out, 0, 2))


def slab_affine(aff, sp):
    """canonical affine (axis 2 = S) of the native grid -> affine of the slab grid (spacing 5 mm, centre of slab k at
    native continuous index -0.5 + (5k + 2.5) / sp)."""
    a2 = np.array(aff, float).copy()
    a2[:3, 3] = (aff @ np.array([0.0, 0.0, -0.5 + (T_MM / 2) / sp, 1.0]))[:3]
    a2[:3, 2] = aff[:3, 2] * (T_MM / sp)
    return a2


SIM = dict(recipe="det5mm ne_stage2_copy.thick_slab (slab output; banded weight-matrix form)", T_mm=T_MM, fine_mm=FINE, phase="slab edge at first native voxel edge",
           axis="canonical Z (S)", inplane="native", dtype="int16 rint")


def pack(a):
    import blosc2
    return np.frombuffer(blosc2.pack_array2(np.ascontiguousarray(a), cparams={"codec": blosc2.Codec.ZSTD, "clevel": 1,
                                            "filters": [blosc2.Filter.BITSHUFFLE], "nthreads": 2}), np.uint8)


BIN_BELOW_MM = 0.6      # in-plane pixels finer than this are 2x2 box-averaged (1024^2 / fine 768^2 -> ~0.7-0.9 mm)


def bin_inplane(h, aff):
    """2x2 in-plane box average when the pixel is < BIN_BELOW_MM (a 5 mm clinical reconstruction is 512^2 at ~0.6-0.9 mm;
    every model resamples to >= 1 mm in-plane anyway).  Odd last row/column dropped.  Applied ONCE per case: a5_prep bins before
    saving; load_vol5 bins only legacy (unbinned) files (11-20 fix: 133 cases with native pixels < 0.3 mm had been binned twice).
    Disabled with A5_INPLANE_BIN=0."""
    px = np.sqrt((np.asarray(aff)[:3, :2] ** 2).sum(0))
    if os.environ.get("A5_INPLANE_BIN", "1") == "0" or px.max() >= BIN_BELOW_MM:
        return h, aff
    X, Y = (h.shape[0] // 2) * 2, (h.shape[1] // 2) * 2
    v = h[:X, :Y].astype(np.float32).reshape(X // 2, 2, Y // 2, 2, h.shape[2]).mean((1, 3))
    a2 = np.array(aff, float).copy()
    a2[:3, 3] = (aff @ np.array([0.5, 0.5, 0.0, 1.0]))[:3]
    a2[:3, :2] = aff[:3, :2] * 2
    return np.clip(np.rint(v), -32768, 32767).astype(np.int16), a2


def load_vol5(path):
    """-> nib.Nifti1Image (int16, slab affine) from vol5/<id>.npz (or a legacy .nii.gz)."""
    import nibabel as nib
    path = str(path)
    if path.endswith(".nii.gz"):
        im = nib.load(path)
        h, aff = np.asarray(im.dataobj).astype(np.int16), im.affine
    else:
        import blosc2
        z = np.load(path)
        h, aff = blosc2.unpack_array2(z["hu"].tobytes()), z["affine"]
        px = np.sqrt((np.asarray(aff)[:3, :2] ** 2).sum(0)).max()
        if px > 1.5 * float(np.max(z["native_zooms"][:2])):      # already binned by a5_prep (fix 11-20: no second bin)
            img = nib.Nifti1Image(h, aff)
            img.set_qform(aff, code=1)
            img.set_sform(aff, code=1)
            return img
    h, aff = bin_inplane(h, aff)
    img = nib.Nifti1Image(h, aff)
    img.set_qform(aff, code=1)
    img.set_sform(aff, code=1)
    return img


def done5(cid):
    return (A / "vol5" / f"{cid}.npz").exists() or (A / "vol5" / f"{cid}.nii.gz").exists()


def _init(source):
    os.nice(10)
    import torch
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "2"
    _G["source"] = source


def _read(cid):
    p = (A / "raw" / ct_rel(cid)) if _G["source"] == "hf" else (CTROOT / ct_rel(cid))
    t = time.time()
    if HDD_LOCK and _G["source"] == "local":
        with open(HDD_LOCK, "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                raw = open(p, "rb").read()
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)
    else:
        raw = open(p, "rb").read()
    if _G["source"] == "hf":
        os.remove(p)
    return raw, time.time() - t


def _prep(cid):
    import nibabel as nib
    from totalsegmentator.alignment import as_closest_canonical
    tm = {}
    try:
        if (A / "STOP").exists():
            return cid, "STOP", tm
        raw, tm["read_s"] = _read(cid)
        tm["raw_mb"] = len(raw) / 2**20
        t = time.time()
        img = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
        del raw
        zooms = np.array(img.header.get_zooms()[:3], float)
        if img.ndim != 3 or not np.all(np.isfinite(zooms)) or np.any(zooms <= 0) or not np.all(np.isfinite(img.affine)):
            raise ValueError(f"bad geometry: shape={img.shape} zooms={zooms.tolist()}")
        if np.any(np.array(img.shape) * zooms > 3000):
            raise ValueError(f"implausible extent {(np.array(img.shape) * zooms).tolist()}")
        hu = np.asanyarray(img.dataobj)
        if hu.dtype != np.int16:
            hu = np.clip(np.rint(hu), -32768, 32767).astype(np.int16)
        img_c = as_closest_canonical(nib.Nifti1Image(hu, img.affine))
        del hu, img
        h = np.asarray(img_c.dataobj)
        zc = np.array(img_c.header.get_zooms()[:3], float)
        tm["dec_s"] = time.time() - t
        t = time.time()
        h5 = simulate(h, float(zc[2]))
        aff5 = slab_affine(img_c.affine, float(zc[2]))
        h5, aff5 = bin_inplane(h5, aff5)
        tm["sim_s"] = time.time() - t
        t = time.time()
        tmp = A / "vol5" / f".{cid}.tmp.npz"
        with open(tmp, "wb") as fh:                   # uncompressed container; hu = blosc2 ZSTD-1 + bitshuffle (fast, ~gzip size)
            np.savez(fh, hu=pack(h5), shape=np.array(h5.shape), affine=aff5, native_zooms=zc, sim=json.dumps(SIM))
        os.replace(tmp, A / "vol5" / f"{cid}.npz")
        tm["save_s"] = time.time() - t
        tm["shape"] = "x".join(map(str, h5.shape))
        tm["native"] = "x".join(f"{z:.3f}" for z in zc)
        tm["mb"] = (A / "vol5" / f"{cid}.npz").stat().st_size / 2**20
        return cid, None, tm
    except Exception as e:  # noqa: BLE001
        import traceback
        return cid, (repr(e) + traceback.format_exc()[-300:])[:800], tm


def hf_feed(todo, a, say):
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import hf_hub_download

    def dl(cid):
        for tr in range(4):
            try:
                hf_hub_download("ibrahimhamamci/CT-RATE", str(ct_rel(cid)), repo_type="dataset", local_dir=str(A / "raw"))
                return
            except Exception as e:  # noqa: BLE001
                say(f"download retry {tr} {cid} {repr(e)[:150]}")
                time.sleep(10)

    ex = ThreadPoolExecutor(a.dl_threads)
    it = iter(todo)
    q = [(c, ex.submit(dl, c)) for _, c in zip(range(a.dl_threads * 2), it)]
    while q:
        cid, f = q.pop(0)
        f.result()
        yield cid
        while len(list((A / "raw").glob("dataset/*/*/*/*.nii.gz"))) > a.max_raw:
            time.sleep(1)
        nxt = next(it, None)
        if nxt is not None:
            q.append((nxt, ex.submit(dl, nxt)))
    ex.shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--source", choices=["local", "hf"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dl-threads", type=int, default=12)
    ap.add_argument("--max-raw", type=int, default=40)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import pandas as pd
    sp = pd.read_csv(SPLIT, usecols=["volume", "split"])
    so = dict(zip(sp.volume, sp.split))
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    bad = [i for i in ids if so.get(i) not in ("train", "dev")]
    assert not bad, f"{len(bad)} ids not train/dev: {bad[:3]}"
    for d in ("vol5", "logs", "raw"):
        (A / d).mkdir(exist_ok=True)
    todo = [i for i in ids if not done5(i)]
    if a.limit:
        todo = todo[:a.limit]
    say = lambda m: print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)
    say(f"a5_prep: {len(ids)} ids, {len(todo)} to do, source {a.source}, workers {a.workers}, T={T_MM} fine={FINE}")
    ctx = mp.get_context("spawn")
    t0, ok, nbad, mb = time.time(), 0, 0, 0.0
    logf = open(A / "logs" / f"prep5_log{a.tag}.csv", "a")
    feed = hf_feed(todo, a, say) if a.source == "hf" else iter(todo)
    with ctx.Pool(a.workers, initializer=_init, initargs=(a.source,), maxtasksperchild=100) as pool:
        for k, (cid, err, tm) in enumerate(pool.imap_unordered(_prep, feed), 1):
            if err == "STOP":
                continue
            if err:
                nbad += 1
                with open(A / "logs" / f"prep5_failed{a.tag}.jsonl", "a") as f:
                    f.write(json.dumps({"id": cid, "err": err}) + "\n")
                say(f"FAILED {cid} {err[:200]}")
            else:
                ok += 1
                mb += tm["mb"]
                logf.write(",".join([cid] + [f"{tm.get(x, 0):.2f}" for x in ("read_s", "raw_mb", "dec_s", "sim_s", "save_s", "mb")]
                                    + [tm["shape"], tm["native"]]) + "\n")
                logf.flush()
            if k % 50 == 0 or k == len(todo) or k <= 3:
                r = (time.time() - t0) / k
                say(f"{k}/{len(todo)} ok {ok} fail {nbad}; {r:.2f} s/case; {mb / max(ok, 1):.1f} MB/case; "
                    f"ETA {dt.datetime.now() + dt.timedelta(seconds=r * (len(todo) - k)):%m-%d %H:%M}")
    present = sum(done5(i) for i in ids)
    s = dict(n_ids=len(ids), present=present, ok=ok, failed=nbad, seconds=round(time.time() - t0), finished=f"{dt.datetime.now():%F %T}")
    say(f"finished {s}")
    if not (A / "STOP").exists() and present == len(ids):
        (A / "logs" / f"DONE_prep5{a.tag}.json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
