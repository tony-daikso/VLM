"""airway_emb_pilot step 1 (CT-rate CPU): native lung crop for TS lung_vessels (Dataset117), identical to the vessel path of
nodule_feats/src/extract_nod.py _prep: read CT .nii.gz (shared HDD flock owl18/hdd.lock), TS total lobe mask (owl18/masks,
resampled order 0 if the grid differs), crop to lungs + 10 mm (TS crop_to_mask semantics), as_closest_canonical.
No densitometry / HU pack / nodule path.  
Then resampled to VS = 0.703x0.703x1.0 (= Dataset117 plan spacing) exactly like extract_nod.resample_gpu (torch trilinear
align_corners=True / nearest), on CPU; HU rounded to int16.
Per case stage/<id>.npz: hu (blosc2-packed int16 (X,Y,Z) canonical on VS), lobe (blosc2-packed uint8 on VS, 1..5 = LUL LLL RUL
RML RLL), zooms_native (3,), vs (3,), bbox (3,2) native crop.  Only train/dev ids (split.csv) are accepted.  Resumable, STOP file, logs/prep_failed.jsonl.
usage: python ae_prep.py --ids-file lists/ids_pilot.txt [--workers 4]"""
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

O = Path("/media/daikso/Tony/CT-rate/owl18")
# AE_SRC=hdd (default, CT-rate: CTDATA HDD under the shared flock) | hf (Spark: download from HuggingFace ibrahimhamamci/CT-RATE
# into AE_RAW, md5-identical to the CT-rate copy (checked 11-18 on 3 volumes), file deleted right after reading)
SRC = os.environ.get("AE_SRC", "hdd")
RAW = Path(os.environ.get("AE_RAW", "/nonexistent"))
CT = RAW / "dataset" if SRC == "hf" else Path("/media/daikso/CTDATA/CT-RATE/dataset")
A = Path(os.environ.get("AE_ROOT", str(O / "airway_emb_pilot")))
MASKS = Path(os.environ.get("AE_MASKS", str(O / "masks")))
SPLIT = Path(os.environ.get("AE_SPLIT", str(O / "split.csv")))
HDD_LOCK = O / "hdd.lock"
_G = {}


def ct_path(vol):
    sp, n, s, _ = vol.split("_")
    return CT / ("train_fixed" if sp == "train" else "valid_fixed") / f"{sp}_{n}" / f"{sp}_{n}_{s}" / f"{vol}.nii.gz"


def _init(lock):
    os.nice(10)
    import subprocess
    try:
        subprocess.run(["ionice", "-c2", "-n7", "-p", str(os.getpid())], check=False)
    except OSError:
        pass
    _G["lock"] = lock
    import torch
    torch.set_num_threads(1)


def pack(a):
    import blosc2
    return np.frombuffer(blosc2.pack_array2(np.ascontiguousarray(a), cparams={"codec": blosc2.Codec.ZSTD, "clevel": 3,
                                            "filters": [blosc2.Filter.BITSHUFFLE], "nthreads": 1}), np.uint8)


VS = (0.703125, 0.703125, 1.0)


def resample_vs(h, lb, zc):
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


def _prep(cid):
    import fcntl
    import nibabel as nib
    from totalsegmentator.alignment import as_closest_canonical
    tm = {}
    try:
        if (A / "STOP").exists():
            return cid, "STOP", tm
        out = A / "stage" / f"{cid}.npz"
        t = time.time()
        if SRC == "hf":
            raw = open(ct_path(cid), "rb").read()
            os.remove(ct_path(cid))
            tm["read_s"] = time.time() - t
        else:
          with _G["lock"], open(HDD_LOCK, "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                tm["lock_wait_s"] = time.time() - t
                t = time.time()
                raw = open(ct_path(cid), "rb").read()
                tm["read_s"] = time.time() - t
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)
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
        h = np.asarray(img_c.dataobj).astype(np.int16)
        lb = np.asarray(lob_c.dataobj).astype(np.uint8)
        zc = np.array(img_c.header.get_zooms()[:3], float)
        tm["crop_s"] = time.time() - t
        t = time.time()
        # = extract_nod resample_gpu (torch trilinear align_corners=True for HU, nearest for lobes) to VS, done here on CPU
        # so that only the 0.7 mm grid is shipped; HU rounded to int16 (<= .5 HU difference vs the float GPU path)
        h, lb = resample_vs(h, lb, zc)
        tm["rs_s"] = time.time() - t
        t = time.time()
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, hu=pack(h), lobe=pack(lb), zooms_native=zc, vs=np.array(VS), bbox=np.array(bbox), shape=np.array(h.shape))
        os.replace(tmp, out)
        tm["save_s"] = time.time() - t
        tm["shape"] = "x".join(map(str, h.shape))
        tm["mb"] = out.stat().st_size / 2**20
        return cid, None, tm
    except Exception as e:  # noqa: BLE001
        import traceback
        return cid, (repr(e) + traceback.format_exc()[-300:])[:800], tm


def hf_feed(todo, a, say):
    """download ahead (dl-threads parallel, at most max-raw volumes on disk) and yield ids whose raw file is complete."""
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import hf_hub_download

    def dl(cid):
        p = ct_path(cid)
        fn = str(p.relative_to(RAW))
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
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reverse", action="store_true", help="process the ids from the end of the list")
    ap.add_argument("--dl-threads", type=int, default=12, help="hf mode: parallel downloads")
    ap.add_argument("--max-raw", type=int, default=60, help="hf mode: max downloaded raw volumes on disk (~10 GB)")
    a = ap.parse_args()
    import pandas as pd
    sp = pd.read_csv(SPLIT, usecols=["volume", "split"])
    so = dict(zip(sp.volume, sp.split))
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    bad = [i for i in ids if so.get(i) not in ("train", "dev")]
    assert not bad, f"{len(bad)} ids not train/dev: {bad[:3]}"
    (A / "stage").mkdir(exist_ok=True)
    todo = [i for i in ids if not (A / "stage" / f"{i}.npz").exists()]
    if a.reverse:
        todo = todo[::-1]
    if a.limit:
        todo = todo[:a.limit]
    say = lambda m: print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)
    say(f"ae_prep: {len(ids)} ids, {len(todo)} to do, workers {a.workers}")
    ctx = mp.get_context("spawn")
    lock = ctx.Lock()
    t0, ok, bad_n, mb = time.time(), 0, 0, 0.0
    logf = open(A / "logs" / "prep_log.csv", "a")
    with ctx.Pool(a.workers, initializer=_init, initargs=(lock,)) as pool:
        for k, (cid, err, tm) in enumerate(pool.imap_unordered(_prep, hf_feed(todo, a, say) if SRC == "hf" else todo), 1):
            if err == "STOP":
                continue
            if err:
                bad_n += 1
                with open(A / "logs" / "prep_failed.jsonl", "a") as f:
                    f.write(json.dumps({"id": cid, "err": err}) + "\n")
                say(f"FAILED {cid} {err[:200]}")
            else:
                ok += 1
                mb += tm["mb"]
                logf.write(",".join([cid] + [f"{tm.get(x, 0):.2f}" for x in ("lock_wait_s", "read_s", "crop_s", "rs_s", "save_s", "mb")] + [tm["shape"]]) + "\n")
                logf.flush()
            if k % 50 == 0 or k == len(todo) or k <= 3:
                r = (time.time() - t0) / k
                say(f"{k}/{len(todo)} ok {ok} fail {bad_n}; {r:.2f} s/case; {mb / max(ok, 1):.1f} MB/case; ETA {dt.datetime.now() + dt.timedelta(seconds=r * (len(todo) - k)):%m-%d %H:%M}")
    n_present = sum((A / "stage" / f"{i}.npz").exists() for i in ids)
    s = dict(n_ids=len(ids), present=n_present, ok=ok, failed=bad_n, seconds=round(time.time() - t0), finished=f"{dt.datetime.now():%F %T}")
    say(f"finished {s}")
    if not (A / "STOP").exists():
        (A / "logs" / "DONE_prep.json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
