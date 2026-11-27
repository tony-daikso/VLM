"""d117_5mm_full step 1 (CPU on the host that holds vol5): f_stage.crop -> crop5/<id>.npz (5 mm slab crop + 5 mm-TS lobe crop,
blosc2) so that a remote GPU host (nano5) only needs these small packs; f_stage.finish there is the same code as the local path.
All 5 mm asserts (z = 5.0 mm, RAS, mask grid == vol5 grid) run here.  usage: F_OUT=... python f_pack.py --ids-file x --workers 4"""
import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path(os.environ["F_OUT"])


def _one(cid):
    import f_stage as FS
    p = OUT / "crop5" / f"{cid}.npz"
    if p.exists():
        return cid, None, 0
    try:
        FS.save_crop(FS.crop(cid), p)
        return cid, None, p.stat().st_size
    except Exception as e:  # noqa: BLE001
        return cid, repr(e)[:500], 0


def _init():
    os.nice(10)
    import torch
    torch.set_num_threads(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="pack")
    a = ap.parse_args()
    (OUT / "crop5").mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    t0, ok, bad, mb = time.time(), 0, 0, 0.0
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, maxtasksperchild=200) as pool:
        for k, (cid, err, sz) in enumerate(pool.imap(_one, ids, chunksize=4), 1):
            if err:
                bad += 1
                with open(OUT / "logs" / f"failed_{a.tag}.jsonl", "a") as f:
                    f.write(json.dumps({"id": cid, "err": err}) + "\n")
            else:
                ok += 1
                mb += sz / 2**20
            if k % 200 == 0 or k == len(ids):
                print(f"[{dt.datetime.now():%F %T}] {k}/{len(ids)} ok {ok} fail {bad}; {(time.time() - t0) / k:.2f} s/case; "
                      f"{mb / max(ok, 1):.1f} MB/case", flush=True)
    (OUT / "logs" / f"DONE_{a.tag}.json").write_text(json.dumps(dict(n=len(ids), ok=ok, failed=bad, sec=round(time.time() - t0))))


if __name__ == "__main__":
    main()
