"""nod_xres det_mixft step 1 (CT-rate CPU): det5v2 answer for the THIN input copy of each batch1_5k case.

det5mix = det5v2 (Dataset952) recipe with ONE change: every training case exists twice, <id>_c5 (the unchanged Dataset952
input: C5 = 5 mm image, 5 mm-mask crop) and <id>_thin (old ft_cache C = thin source, 1.5 mm iso, thin lobe-box crop,
thick 0 = the same image the "test thin" cells see). Allowed only for the 11-26 thin-vs-5 mm comparison.

Label for <id>_thin = det5v2's own labelling function s2_build_c5.label_on_c5 (unchanged copy, md5 0e29e743...) with the
target grid = the old C grid itself: T = inv(M_oldC) @ M_oldC = identity, so the trilinear transfer is exact, every voxel
is inside the answer box (no outside-ignore), the same cleaning (.3/.7/.5, thin lobes dilated 2, in-lung .5, consolidation
30 mm / .6) and the same thresholds (1 lung, 2 P>.7, 3 .3<=P<=.7 or consolidation-like). z (and y, x) coordinates of the
target come from the same labels15 answer that det5v2 moved to the C5 grid; for the thin copy no move is needed because
labels15 was computed on this grid. Check: T must be identity to 1e-6 and lab.shape == C.shape.
Output: <OUT>/labels_thin/<id>.npz (lab uint8, info json). Resumable. Train ids only.
usage: python mx_labels_thin.py --ids-file <batch1_5k_ids.txt> --workers 8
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
import s2_build_c5 as B  # noqa: E402  (unchanged det5v2 code; env defaults = CT-rate nod5 paths, read only)

OUT = Path(os.environ.get("MX_OUT", "/media/daikso/Tony/CT-rate/owl18/nod_xres/det_mixft"))


def one(cid):
    t0 = time.time()
    f = OUT / "labels_thin" / f"{cid}.npz"
    if f.exists():
        return cid, None, None
    try:
        C = B.unpack(B.OLDC / "C" / f"{cid}.b2")
        M = B.oldC_M(cid)
        lab, rows, info, T = B.label_on_c5(cid, C.shape, M)
        assert np.abs(T - np.eye(4)).max() < 1e-6, T
        assert lab.shape == C.shape
        info.update(id=cid, shape_thin=list(C.shape), spacing_thin=[B.RS] * 3, s=round(time.time() - t0, 2))
        tmp = f.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, lab=lab, info=json.dumps(info), rows=json.dumps(rows))
        os.replace(tmp, f)
        return cid, None, info
    except Exception as e:  # noqa: BLE001
        return cid, repr(e)[:800], None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    assert all(i.startswith("train_") for i in ids), "train_* only"
    ids = ids[:a.limit] if a.limit else ids
    (OUT / "labels_thin").mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    log = open(OUT / "logs" / "labels_thin.jsonl", "a")
    t0, n, fails = time.time(), 0, []
    with mp.get_context("spawn").Pool(a.workers, initializer=os.nice, initargs=(10,)) as pool:
        for cid, err, info in pool.imap_unordered(one, ids, chunksize=4):
            if err:
                fails.append(cid)
                print(f"FAILED {cid} {err}", flush=True)
                continue
            if info:
                n += 1
                log.write(json.dumps(info) + "\n")
                if n % 250 == 0:
                    log.flush()
                    print(f"[{dt.datetime.now():%F %T}] {n} done, {(time.time() - t0) / n:.2f} s/case", flush=True)
    log.close()
    done = sum((OUT / "labels_thin" / f"{i}.npz").exists() for i in ids)
    s = dict(n_ids=len(ids), built_now=n, done=done, failed=fails, seconds=round(time.time() - t0), finished=f"{dt.datetime.now():%F %T}")
    print(json.dumps(s), flush=True)
    if done == len(ids):
        (OUT / "logs" / "DONE_labels_thin.json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
