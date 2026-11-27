"""nod_xres det_mixft step 2 (nano5b GPU job): preprocess the THIN copy <id>_thin of each batch1_5k case into
Dataset953_CTRATEmixThinC5Nod with exactly det5v2's preprocessing code (s2_build_c5.preprocess / save_case, unchanged
copy: moved Dataset913 plans, crop_to_nonzero, CTNormalization with the 913 intensity properties, resample to
1.25 x 0.742 x 0.742 as exact per-axis skimage matrices on the GPU, foreground locations incl. the ignore rule).
Input: thin_cache/C/<id>.b2 (old ft_cache C, 1.5 mm iso, int16) + labels_thin/<id>.npz (mx_labels_thin.py on CT-rate).
Input spacing = 1.5 mm iso (the C grid). Output <PRE>/nnUNetPlans_3d_fullres/<id>_thin.{b2nd,_seg.b2nd,pkl}. Resumable.
usage: python mx_build_thin.py --ids-file ids.txt --workers 10
"""
import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2_build_c5 as B  # noqa: E402

MX = Path(os.environ["MX_DIR"])
TAG = "thin"


def one(cid):
    t0 = time.time()
    try:
        trunc = B._G["out"] / f"{cid}_{TAG}"
        if (B._G["out"] / f"{cid}_{TAG}.pkl").exists():
            return cid, None, None
        x = B.unpack(MX / "thin_cache" / "C" / f"{cid}.b2")
        lab = np.load(MX / "labels_thin" / f"{cid}.npz")["lab"]
        assert lab.shape == x.shape, (lab.shape, x.shape)
        d, s, props = B.preprocess(np.clip(x, -32768, 32767), lab, [B.RS] * 3)
        props.update(nod_xres=dict(source=cid, input="old ft_cache C (thin source, 1.5 mm iso, thick 0)", spacing=[B.RS] * 3))
        B.save_case(d, s, props, trunc)
        return cid, None, dict(id=cid, shape_thin=list(x.shape), shape_pp=list(d.shape[1:]), s=round(time.time() - t0, 2))
    except Exception as e:  # noqa: BLE001
        import traceback
        return cid, (repr(e) + traceback.format_exc()[-600:])[:1200], None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="pp_thin")
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    assert all(i.startswith("train_") for i in ids)
    ids = ids[:a.limit] if a.limit else ids
    B._init()
    B._G["out"].mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if not (B._G["out"] / f"{i}_{TAG}.pkl").exists()
            and (MX / "thin_cache" / "C" / f"{i}.b2").exists() and (MX / "labels_thin" / f"{i}.npz").exists()]
    print(f"[{dt.datetime.now():%F %T}] {len(ids)} ids, {len(todo)} to do, out {B._G['out']}", flush=True)
    log = open(MX / "logs" / f"build_{a.tag}.jsonl", "a")
    t0, n, fails = time.time(), 0, []
    pool = mp.get_context("spawn").Pool(a.workers, initializer=B._init, maxtasksperchild=100)
    for cid, err, info in pool.imap_unordered(one, todo, chunksize=1):
        if err:
            fails.append(cid)
            print(f"FAILED {cid} {err[:600]}", flush=True)
            continue
        n += 1
        log.write(json.dumps(info) + "\n")
        if n % 200 == 0 or n <= 3:
            log.flush()
            r = (time.time() - t0) / n
            print(f"[{dt.datetime.now():%F %T}] {n}/{len(todo)} {r:.2f} s/case", flush=True)
    pool.close(); pool.join()
    if fails:                                    # e.g. GPU OOM with several workers on one card: retry serially
        retry, fails = fails, []
        for cid in retry:
            cid, err, info = one(cid)
            if err:
                fails.append(cid)
                print(f"FAILED again {cid} {err[:600]}", flush=True)
            else:
                n += 1
                log.write(json.dumps(info) + "\n")
    log.close()
    done = sum((B._G["out"] / f"{i}_{TAG}.pkl").exists() for i in ids)
    s = dict(tag=a.tag, n_ids=len(ids), built=n, done=done, failed=fails, seconds=round(time.time() - t0), finished=f"{dt.datetime.now():%F %T}")
    print(json.dumps(s), flush=True)
    (MX / "logs" / f"DONE_{a.tag}.json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
