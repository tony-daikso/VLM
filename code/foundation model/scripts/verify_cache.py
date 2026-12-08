"""快取整理與驗證：每資料集檔數／位元組、與 _done.tsv 對照、分層抽驗 CacheVolume（read_crop／dtype／值域／shape／全空氣）。

用法（Slurm CPU 作業內）：
  python scripts/verify_cache.py --cache-root /mnt/shared/p01/Tony/fm_cache --per-dataset 12 --out /path/cache_verify.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.data.cache import CacheVolume  # noqa: E402

ALIASES = {"radgenome", "ctrate_rexg"}


def scan_dataset(args):
    root, ds = args
    d = os.path.join(root, ds)
    n, nbytes, tmp = 0, 0, []
    files = []
    with os.scandir(d) as it:
        for e in it:
            if e.name.endswith(".fmc"):
                n += 1
                nbytes += e.stat().st_size
                files.append(e.path)
            elif ".tmp" in e.name:
                tmp.append(e.name)
    return ds, n, nbytes, tmp, files


def check_file(args):
    path, seed = args
    rec = {"path": path, "ok": True, "problems": []}
    try:
        rng = np.random.default_rng(seed)
        v = CacheVolume(path)
        rec["shape"] = list(v.shape)
        rec["size"] = os.path.getsize(path)
        m = v.meta
        if "spacing" in m and any(abs(s - 1.5) > 1e-3 for s in m["spacing"]):
            rec["problems"].append(f"spacing={m['spacing']}")
        if m.get("quantized_uint8"):
            rec["problems"].append("quantized_uint8")
        if any(s <= 0 for s in v.shape):
            rec["problems"].append("empty shape")
        mn, mx, air = 99999, -99999, 0
        for _ in range(3):
            st = []
            for s in v.shape:
                st.append(int(rng.integers(0, max(1, s - 128 + 1))) if s >= 128 else (s - 128))
            a = v.read_crop(tuple(st), (128, 128, 128))
            if a.dtype != np.int16 or a.shape != (128, 128, 128):
                rec["problems"].append(f"crop dtype/shape {a.dtype} {a.shape}")
            lo, hi = int(a.min()), int(a.max())
            mn, mx = min(mn, lo), max(mx, hi)
            if lo < -1024 or hi > 3071:
                rec["problems"].append(f"range {lo}..{hi}")
            if lo == hi:
                air += 1
        rec["crop_min"], rec["crop_max"] = mn, mx
        rec["n_const_crops"] = air
        # 整體積：用 read_all 驗 shape 與全空氣（小檔才做，避免太慢）
        if int(np.prod(v.shape)) <= 400 ** 3 and seed % 3 == 0:
            a = v.read_all()
            rec["full_checked"] = True
            if a.shape != tuple(v.shape):
                rec["problems"].append(f"read_all shape {a.shape} != {v.shape}")
            if int(a.max()) == int(a.min()):
                rec["problems"].append("whole volume constant")
            if (a > -500).mean() < 1e-4:
                rec["problems"].append(f"almost all air fg={(a > -500).mean():.2e}")
            if int(a.min()) < -1024 or int(a.max()) > 3071:
                rec["problems"].append("full range")
            hm = m.get("hu_max")
            rec["hu_max_meta_vs_data"] = [hm, int(a.max())]
    except Exception as e:  # noqa: BLE001
        rec["problems"].append(f"exception {type(e).__name__}: {e}")
    rec["ok"] = not rec["problems"]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--per-dataset", type=int, default=12)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    dss = sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.cache_root, "*")) if os.path.isdir(p) and not os.path.basename(p).startswith("_"))
    with Pool(a.workers) as pool:
        scans = pool.map(scan_dataset, [(a.cache_root, d) for d in dss])
    print("scan", round(time.time() - t0), "s", flush=True)
    out = {"datasets": {}, "problems": [], "failed": {}}
    rnd = random.Random(a.seed)
    todo = []
    for ds, n, nbytes, tmp, files in scans:
        done_rows = 0
        done_bytes = 0
        done_paths = set()
        p = os.path.join(a.cache_root, ds, "_done.tsv")
        if os.path.exists(p):
            with open(p, newline="") as f:
                for r in csv.DictReader(f, delimiter="\t"):
                    done_rows += 1
                    done_paths.add(r["path"])
                    if ds not in ALIASES:
                        done_bytes += int(r["bytes"])
        fl = glob.glob(os.path.join(a.cache_root, ds, "_failed*.tsv"))
        failed = []
        for q in fl:
            with open(q, newline="") as f:
                failed += list(csv.DictReader(f, delimiter="\t"))
        if failed:
            out["failed"][ds] = failed
        fset = set(files)
        out["datasets"][ds] = {"n_fmc": n, "bytes": nbytes, "done_rows": done_rows, "done_bytes": done_bytes,
                               "tmp_leftovers": tmp, "alias": ds in ALIASES,
                               "done_paths_missing_on_disk": sum(1 for q in done_paths if ds not in ALIASES and q not in fset),
                               "fmc_not_in_done": sum(1 for q in files if q not in done_paths)}
        if files:
            k = min(len(files), a.per_dataset)
            for q in rnd.sample(files, k):
                todo.append((q, rnd.randrange(10 ** 6)))
    print("files to check", len(todo), flush=True)
    with Pool(a.workers) as pool:
        recs = pool.map(check_file, todo, chunksize=2)
    per = {}
    for r in recs:
        ds = r["path"].split("/")[-2]
        per.setdefault(ds, {"checked": 0, "bad": 0, "full": 0})
        per[ds]["checked"] += 1
        per[ds]["full"] += int(bool(r.get("full_checked")))
        if not r["ok"]:
            per[ds]["bad"] += 1
            out["problems"].append(r)
    for ds, v in per.items():
        out["datasets"][ds].update(v)
    out["n_checked"] = len(recs)
    out["n_bad"] = len(out["problems"])
    out["n_const_crops"] = sum(r.get("n_const_crops", 0) for r in recs)
    out["seconds"] = round(time.time() - t0)
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    print("done", out["n_checked"], "bad", out["n_bad"], "const crops", out["n_const_crops"], flush=True)


if __name__ == "__main__":
    main()
