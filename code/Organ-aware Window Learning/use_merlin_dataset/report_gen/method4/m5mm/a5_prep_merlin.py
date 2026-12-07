#!/usr/bin/env python3
"""Merlin version of CT-RATE a5_prep.py (simulated 5 mm, boxcar slab).  Algorithm functions (slab_matrix, simulate, slab_affine,
pack, bin_inplane) are VERBATIM copies of use_CT-rate_dataset/owl18/d117_5mm_full/src/a5_prep.py; only path rule (ct_rel), split/id
reading and the output mode differ.  Checked identical by selftest_merlin.py.

Output modes
  --out-dir DIR : write DIR/<id>.npz (atomic, skips existing)
  --stream      : write an uncompressed tar stream to stdout, one <id>.npz member per case plus a final _manifest_<tag>.tsv
                  (id, bytes, sha256); nothing is stored on the source host.  Logs go to stderr.
                  ssh CT-rate '... a5_prep_merlin.py --stream ...' | ssh taipei1 'tar x -C DEST'
Only train / val ids of the split csv are accepted; test is never opened.
usage: python a5_prep_merlin.py --ids-file ids.txt --split-csv split_trainval.csv (--out-dir D | --stream) --workers N
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import io
import json
import multiprocessing as mp
import os
import sys
import tarfile
import threading
import time
from pathlib import Path

import numpy as np

MROOT = Path(os.environ.get("M5_MERLIN", "/media/daikso/CTDATA/Merlin/merlinabdominalctdataset/merlin_data"))
T_MM, FINE = 5.0, 0.5
_G = {}


def ct_rel(cid):
    """Merlin: flat directory, <study id>.nii.gz (e.g. AC4215686.nii.gz)."""
    return Path(f"{cid}.nii.gz")


# ---------------- verbatim from a5_prep.py ----------------
def slab_matrix(n, sp, T=T_MM, fine=FINE):
    import torch
    import torch.nn.functional as F
    k = int(round(T / fine))
    nf = int(round(n * sp / fine))
    eye = torch.eye(n, dtype=torch.float64)[None]
    f = F.interpolate(eye, size=nf, mode="linear", align_corners=False)[0].T
    ns = int(np.ceil(nf / k))
    if ns * k > nf:
        f = torch.cat([f, f[-1:].expand(ns * k - nf, n)], 0)
    return f.reshape(ns, k, n).mean(1).numpy()


def simulate(h, sp):
    n = h.shape[2]
    W = slab_matrix(n, sp).astype(np.float32)
    H = np.ascontiguousarray(np.moveaxis(h, 2, 0))
    out = np.empty((W.shape[0],) + H.shape[1:], np.int16)
    for k in range(W.shape[0]):
        nz = np.nonzero(W[k])[0]
        i0, i1 = int(nz.min()), int(nz.max()) + 1
        acc = np.zeros(H.shape[1:], np.float32)
        for i in range(i0, i1):
            acc += W[k, i] * H[i]
        out[k] = np.clip(np.rint(acc), -32768, 32767)
    return np.ascontiguousarray(np.moveaxis(out, 0, 2))


def slab_affine(aff, sp):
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


BIN_BELOW_MM = 0.6


def bin_inplane(h, aff):
    px = np.sqrt((np.asarray(aff)[:3, :2] ** 2).sum(0))
    if os.environ.get("A5_INPLANE_BIN", "1") == "0" or px.max() >= BIN_BELOW_MM:
        return h, aff
    X, Y = (h.shape[0] // 2) * 2, (h.shape[1] // 2) * 2
    v = h[:X, :Y].astype(np.float32).reshape(X // 2, 2, Y // 2, 2, h.shape[2]).mean((1, 3))
    a2 = np.array(aff, float).copy()
    a2[:3, 3] = (aff @ np.array([0.5, 0.5, 0.0, 1.0]))[:3]
    a2[:3, :2] = aff[:3, :2] * 2
    return np.clip(np.rint(v), -32768, 32767).astype(np.int16), a2
# ---------------- end verbatim ----------------


def npz_bytes(h5, aff5, zc):
    """same container as a5_prep (np.savez of hu/shape/affine/native_zooms/sim), to memory."""
    bio = io.BytesIO()
    np.savez(bio, hu=pack(h5), shape=np.array(h5.shape), affine=aff5, native_zooms=zc, sim=json.dumps(SIM))
    return bio.getvalue()


def _init():
    os.nice(10)
    import torch
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "2"


def _prep(cid):
    import nibabel as nib
    from totalsegmentator.alignment import as_closest_canonical
    tm = {}
    try:
        c0 = time.process_time()
        t = time.time()
        raw = open(MROOT / ct_rel(cid), "rb").read()
        tm["read_s"], tm["raw_mb"] = time.time() - t, len(raw) / 2**20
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
        data = npz_bytes(h5, aff5, zc)
        tm["pack_s"] = time.time() - t
        tm["shape"] = "x".join(map(str, h5.shape))
        tm["native"] = "x".join(f"{z:.3f}" for z in zc)
        tm["mb"] = len(data) / 2**20
        tm["cpu_s"] = time.process_time() - c0
        tm["sha"] = hashlib.sha256(data).hexdigest()
        return cid, None, tm, data
    except Exception as e:  # noqa: BLE001
        import traceback
        return cid, (repr(e) + traceback.format_exc()[-300:])[:800], tm, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--split-csv", required=True, help="csv with columns id,split (only train/val rows needed)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--out-dir")
    g.add_argument("--stream", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--inflight", type=int, default=0, help="max cases held in memory (default 2*workers)")
    ap.add_argument("--tag", default="b0")
    ap.add_argument("--log", default="", help="per-case csv log path (append)")
    a = ap.parse_args()
    import pandas as pd
    sp = pd.read_csv(a.split_csv, usecols=["id", "split"])
    so = dict(zip(sp.id, sp.split))
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    bad = [i for i in ids if so.get(i) not in ("train", "val")]
    assert not bad, f"{len(bad)} ids not train/val: {bad[:3]}"
    out = Path(a.out_dir) if a.out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        ids = [i for i in ids if not (out / f"{i}.npz").exists()]
    say = lambda m: print(f"[{dt.datetime.now():%F %T}] {m}", file=sys.stderr, flush=True)
    say(f"a5_prep_merlin: {len(ids)} ids, workers {a.workers}, mode {'stream' if a.stream else 'dir'}")
    sem = threading.BoundedSemaphore(a.inflight or 2 * a.workers)

    def feed():
        for i in ids:
            sem.acquire()
            yield i

    tarf = tarfile.open(fileobj=sys.stdout.buffer, mode="w|") if a.stream else None
    logf = open(a.log, "a") if a.log else None
    man, t0, ok, nbad, tot = [], time.time(), 0, 0, 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, initializer=_init, maxtasksperchild=100) as pool:
        for k, (cid, err, tm, data) in enumerate(pool.imap_unordered(_prep, feed()), 1):
            sem.release()
            if err:
                nbad += 1
                say(f"FAILED {cid} {err[:200]}")
                continue
            if tarf:
                ti = tarfile.TarInfo(f"{cid}.npz")
                ti.size, ti.mtime = len(data), int(time.time())
                tarf.addfile(ti, io.BytesIO(data))
            else:
                tmp = out / f".{cid}.tmp.npz"
                tmp.write_bytes(data)
                os.replace(tmp, out / f"{cid}.npz")
            ok += 1
            tot += len(data)
            man.append(f"{cid}\t{len(data)}\t{tm['sha']}")
            if logf:
                logf.write(",".join([cid] + [f"{tm.get(x, 0):.2f}" for x in ("read_s", "raw_mb", "dec_s", "sim_s", "pack_s", "cpu_s", "mb")]
                                    + [tm["shape"], tm["native"]]) + "\n")
                logf.flush()
            if k % 50 == 0 or k == len(ids) or k <= 3:
                say(f"{k}/{len(ids)} ok {ok} fail {nbad}; {(time.time() - t0) / k:.2f} s/case; {tot / ok / 2**20:.1f} MB/case")
    if tarf:
        mb = ("\n".join(man) + "\n").encode()
        ti = tarfile.TarInfo(f"_manifest_{a.tag}.tsv")
        ti.size, ti.mtime = len(mb), int(time.time())
        tarf.addfile(ti, io.BytesIO(mb))
        tarf.close()
    say(f"finished ok {ok} fail {nbad} bytes {tot} seconds {time.time() - t0:.0f}")
    sys.exit(1 if nbad else 0)


if __name__ == "__main__":
    main()
