"""pbt_wall seg, nano5 share (CT-rate CPU): produce masks/crop_int16/<vol>.nii.gz for the cases assigned to nano5
(lists/nano5.txt) with exactly seg_lv.prep (shared HDD flock, same crop, crop header descrip = full-grid geometry).
The GPU part is done on nano5 (seg_crop.py) and pasted back to the full grid here (paste_back.py).
Waits (pid only) until the fibrosis_overt_opt extraction (pid given by --wait-pid) is gone, so the HDD is not split three ways.
Resumable (done = crop exists), STOP file seg/STOP_tail, logs/crop_tail_log.csv, logs/crop_tail_failed.jsonl.
usage: python crop_tail.py --ids lists/nano5.txt --workers 3 [--wait-pid 739906]"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seg_lv as S  # noqa: E402

STOP = S.SEG / "STOP_tail"


def work(vol):
    if STOP.exists():
        return vol, "STOP", {}
    v, err, d, tm = S.prep(vol)
    if err:
        return vol, err, tm
    tm["shape"] = "x".join(map(str, d["shape"]))
    tm["bbox"] = ";".join(f"{a}-{b}" for a, b in d["bbox"])
    tm["zooms"] = "x".join(f"{z:.3f}" for z in d["zooms"])
    return vol, None, tm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--wait-pid", type=int, default=0)
    a = ap.parse_args()
    if a.wait_pid:
        while os.path.exists(f"/proc/{a.wait_pid}"):
            if STOP.exists():
                S.say("STOP_tail while waiting")
                return
            time.sleep(60)
        S.say(f"pid {a.wait_pid} gone -> start")
    ids = S.read_ids(a.ids)
    assert all(v.startswith("train_") for v in ids)
    todo = [v for v in ids if not (S.CROPD / f"{v}.nii.gz").exists() and not (S.OUTD / f"{v}.nii.gz").exists()]
    S.say(f"crop_tail: {len(ids)} ids, {len(todo)} to do, workers={a.workers}")
    logf = S.LOGD / "crop_tail_log.csv"
    cols = ["time", "vol", "status", "lock_wait_s", "read_s", "raw_mb", "gunzip_s", "crop_s", "cropsave_s", "crop_mb", "shape", "bbox", "zooms"]
    new = not logf.exists()
    lf = open(logf, "a", newline="")
    w = csv.DictWriter(lf, fieldnames=cols, extrasaction="ignore")
    if new:
        w.writeheader()
    ff = open(S.LOGD / "crop_tail_failed.jsonl", "a")
    t0, n, nf = time.time(), 0, 0
    with mp.get_context("spawn").Pool(a.workers, initializer=S._init_worker) as pool:
        for vol, err, tm in pool.imap(work, todo, chunksize=1):
            if err == "STOP":
                continue
            if err:
                nf += 1
                ff.write(json.dumps(dict(time=S.now(), vol=vol, err=err)) + "\n"); ff.flush()
                w.writerow(dict(time=S.now(), vol=vol, status="fail")); lf.flush()
                continue
            n += 1
            w.writerow({**{k: (round(v, 2) if isinstance(v, float) else v) for k, v in tm.items()}, "time": S.now(), "vol": vol, "status": "ok"})
            lf.flush()
            if n % 50 == 0:
                r = (time.time() - t0) / n
                S.say(f"{n + nf}/{len(todo)} ok {n} fail {nf}; {r:.2f} s/case")
    stopped = STOP.exists()
    summ = dict(n_todo=len(todo), ok=n, failed=nf, stopped=stopped, seconds=round(time.time() - t0), finished=S.now())
    S.say(f"finished {summ}")
    if not stopped:
        json.dump(summ, open(S.LOGD / "DONE_crop_tail.json", "w"), indent=1)


if __name__ == "__main__":
    main()
