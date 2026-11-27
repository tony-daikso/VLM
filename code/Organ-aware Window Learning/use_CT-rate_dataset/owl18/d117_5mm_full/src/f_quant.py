"""d117_5mm_full step 2b (CPU, on the host that holds vol5): explicit airway quant on the 5 mm fine-tuned Dataset117 segmentation.
= d117_5mm_ft / airway_emb_5mm ae5_quant.py: airway_stats is IMPORTED unchanged (verbatim extract_nod copy), applied to
  segv = seg5/<id>.b2, lobev / lobe15 / dens5 = aux5/<id>.npz (written by f_extract from the 5 mm TS mask),
  xv = f_stage.stage(<id>) HU (all5mm vol5, 5 mm, recomputed deterministically; its lobe map is asserted equal to aux5).
Output quant5/<id>.json ({"a": airway_stats, "d": dens5}) - same format as the pilot quant5_ft; --collect -> work/quant5_raw.pkl.
usage: F_OUT=... python f_quant.py --ids-file lists/x.txt [--workers 4] [--wait TAG] [--collect]"""
import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = Path(os.environ["F_OUT"])
VS = (0.703125, 0.703125, 1.0)


def unpack(b):
    import blosc2
    return blosc2.unpack_array2(bytes(b))


def _one(cid):
    try:
        out = OUT / "quant5" / f"{cid}.json"
        if out.exists():
            return cid, None, 0.0
        t = time.time()
        import ae5_quant as Q
        import f_stage as FS
        with np.load(OUT / "aux5" / f"{cid}.npz") as z:
            lobev, lobe15 = unpack(z["lobe"]), unpack(z["lobe15"])
            dens = json.loads(str(z["dens5"]))
            sim = json.loads(str(z["sim"]))
        assert sim["T_mm"] == 5.0 and abs(sim["z_mm"] - 5.0) < 1e-3, (cid, sim)
        S = FS.stage(cid, want_dens=False)
        xv = S["hu"]
        assert np.array_equal(S["lobe"], lobev), (cid, "lobe mismatch")
        segv = unpack((OUT / "seg5" / f"{cid}.b2").read_bytes())
        assert segv.shape == xv.shape == lobev.shape, (segv.shape, xv.shape, lobev.shape)
        a = Q.airway_stats(segv, lobev, xv, lobe15, VS)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps({"a": a, "d": dens}))
        os.replace(tmp, out)
        return cid, None, time.time() - t
    except Exception as e:  # noqa: BLE001
        import traceback
        return cid, (repr(e) + traceback.format_exc()[-400:])[:900], 0.0


def _init():
    os.nice(10)
    import torch
    torch.set_num_threads(1)


def collect(ids, dst):
    import pandas as pd
    import ae5_quant as Q
    rows = []
    for i in ids:
        p = OUT / "quant5" / f"{i}.json"
        if not p.exists():
            continue
        q = json.loads(p.read_text())
        r = {"id": i}
        for g in Q.REG:
            for s in Q.ST:
                r[f"d_{g}_{s}"] = q["d"].get(g, {}).get(s, np.nan)
        for k, val in q["a"].items():
            r["a_" + k] = val
        rows.append(r)
    D = pd.DataFrame(rows).set_index("id")
    D.to_pickle(dst)
    print(f"collected {D.shape} -> {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--wait", default="", help="extract tag(s), comma-separated: keep polling until every logs/DONE_<tag>.json exists")
    ap.add_argument("--collect", default="")
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    if a.collect:
        collect(ids, a.collect)
        return
    (OUT / "quant5").mkdir(exist_ok=True)
    say = lambda m: print(f"[{dt.datetime.now():%F %T}] {m}", flush=True)
    t0, ok, bad, tried = time.time(), 0, 0, set()
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, maxtasksperchild=50) as pool:
        while True:
            fin = (not a.wait) or all((OUT / "logs" / f"DONE_{t}.json").exists() for t in a.wait.split(",")) or (OUT / "STOP").exists() \
                or (OUT / "STOP_quant").exists() or (OUT / "logs" / "QUANT_FINISH").exists()
            todo = [i for i in ids if i not in tried and not (OUT / "quant5" / f"{i}.json").exists()
                    and (OUT / "emb5x" / f"{i}.npz").exists()]
            for k, (cid, err, s) in enumerate(pool.imap_unordered(_one, todo), 1):
                tried.add(cid)
                if err:
                    bad += 1
                    with open(OUT / "logs" / "quant5_failed.jsonl", "a") as f:
                        f.write(json.dumps({"id": cid, "err": err}) + "\n")
                    say(f"FAILED {cid} {err[:200]}")
                else:
                    ok += 1
                if k % 200 == 0:
                    say(f"total ok {ok} fail {bad}; {(time.time() - t0) / max(ok + bad, 1):.2f} s/case wall")
            if fin:
                break
            time.sleep(60)
    n = sum((OUT / "quant5" / f"{i}.json").exists() for i in ids)
    say(f"finished: {n}/{len(ids)} present, ok {ok}, failed {bad}")


if __name__ == "__main__":
    main()
