"""det5mm steps 3-4: simulated 5 mm input + nnU-Net v2 raw dataset (Dataset951_CTRATE5mmNod).

imagesTr/<id>_0000.nii.gz : thick_slab(C, 1.5, 5.0) from the stage-2 code (src/ne_stage2_copy.py, unmodified):
                            z-only 5 mm boxcar slabs (spacing = thickness = 5 mm) -> back to 1.5 mm (scipy zoom order 1,
                            grid_mode) on the C grid; int16; 1.5 mm iso.
labelsTr/<id>.nii.gz      : thin-slice answer from labels15/<id>.npz on the same C grid (voxel-aligned):
                            0 background, 1 lung (TS argmax over bg/lung), 2 lung_nodule (P_nodule > .5)
                            = Dataset913's label set, so the network (incl. the 3-class head) stays identical.
NIfTI layout: C is canonical RAS (z,y,x) = NibabelIOWithReorient order, so data = C.T with affine diag(1.5,1.5,1.5)
(RAS+): Dataset913's reader (NibabelIOWithReorient) gives back exactly the C-ordered array the stage-2 code feeds TS.
A case is written only when its label npz exists (images first, label last; case done = label file exists).
usage: python s3_raw.py --ids-file lists/batch1_5k_ids.txt [--workers 12] [--wait]   (--wait: poll for labels until all done)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

D = Path(os.environ.get("DET5", str(Path.home() / "Desktop/Tony/VLM/det5mm")))
os.environ.setdefault("NE_CACHE", str(D / "cache"))
os.environ.setdefault("NE_OUT", str(D))
os.environ.setdefault("NE_SPLIT", "/nonexistent")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

DS = "Dataset951_CTRATE5mmNod"
RAW = D / "nnUNet_raw" / DS
LAB = D / "labels15"
AFF = np.diag([1.5, 1.5, 1.5, 1.0])


def _init():
    os.nice(5)
    import torch
    torch.set_num_threads(1)


def one(cid):
    import nibabel as nib
    import ne_stage2_copy as NE
    t = time.time()
    try:
        C = NE.unpack(NE.CACHE / "C" / f"{cid}.b2")
        z = np.load(LAB / f"{cid}.npz")
        mask, lung = z["mask"], z["lung"]
        assert mask.shape == C.shape, (mask.shape, C.shape)
        t1 = time.time()
        x5, slab = NE.thick_slab(C, NE.RS, 5.0)
        x5 = np.clip(x5, -32768, 32767).astype(np.int16)
        t2 = time.time()
        lab = np.where(mask > 0, 2, np.where(lung > 0, 1, 0)).astype(np.uint8)
        for arr, fn in ((x5, RAW / "imagesTr" / f"{cid}_0000.nii.gz"), (lab, RAW / "labelsTr" / f"{cid}.nii.gz")):
            img = nib.Nifti1Image(np.ascontiguousarray(arr.transpose(2, 1, 0)), AFF)
            img.header.set_data_dtype(arr.dtype)
            img.header.set_xyzt_units("mm")
            tmp = fn.with_name(fn.name.replace(".nii.gz", ".tmp.nii.gz"))
            nib.save(img, tmp)
            tmp.rename(fn)
        return cid, None, dict(load=t1 - t, thick=t2 - t1, write=time.time() - t2, n_slab=int(slab.shape[0]), nz=int(C.shape[0]))
    except Exception as e:  # noqa: BLE001
        import traceback
        return cid, (repr(e) + traceback.format_exc()[-400:])[:900], {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--wait", action="store_true")
    a = ap.parse_args()
    for s in ("imagesTr", "labelsTr"):
        (RAW / s).mkdir(parents=True, exist_ok=True)
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    assert all(i.startswith("train_") for i in ids)
    say = lambda m: print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)
    pool = mp.get_context("spawn").Pool(a.workers, initializer=_init)
    t0, n_ok, fails, tsum = time.time(), 0, [], {}
    logf = open(D / "logs" / "log_s3.jsonl", "a")
    while True:
        if (D / "STOP").exists():
            break
        done = lambda i: (RAW / "labelsTr" / f"{i}.nii.gz").exists()
        todo = [i for i in ids if not done(i) and (LAB / f"{i}.npz").exists() and i not in fails]
        for cid, err, tm in pool.imap_unordered(one, todo, chunksize=2):
            if err:
                fails.append(cid)
                say(f"FAILED {cid} {err[:300]}")
                with open(D / "logs" / "failed_s3.jsonl", "a") as ff:
                    ff.write(json.dumps({"id": cid, "err": err}) + "\n")
                continue
            n_ok += 1
            logf.write(json.dumps(dict(id=cid, **{k: round(v, 3) if isinstance(v, float) else v for k, v in tm.items()})) + "\n")
            for k, v in tm.items():
                tsum[k] = tsum.get(k, 0) + v
            if n_ok % 200 == 0:
                logf.flush()
                say(f"written {n_ok}; mean s/case " + json.dumps({k: round(v / n_ok, 2) for k, v in tsum.items()}))
        logf.flush()
        n_done = sum(done(i) for i in ids)
        if not a.wait or n_done + len(fails) >= len(ids) or ((D / "logs" / "DONE_s2.json").exists() and not todo):
            break
        time.sleep(60)
    pool.close(); pool.join()
    n_done = sum((RAW / "labelsTr" / f"{i}.nii.gz").exists() for i in ids)
    s = dict(n_ids=len(ids), n_done=n_done, written_this_run=n_ok, failed=fails, seconds=round(time.time() - t0),
             finished=f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    say(f"finished {s}")
    if n_done == len(ids):
        (D / "logs" / "DONE_s3.json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
