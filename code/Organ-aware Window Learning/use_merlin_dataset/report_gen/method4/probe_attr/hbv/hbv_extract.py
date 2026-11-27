#!/usr/bin/env python3
"""Read each train/val npz of m4/features/main ONCE, sequentially (manifest order), and keep only the hepatobiliary,
spleen and vascular tokens (hbv_common.EXTRACT) -> cache/tok.npy [N, T, 448] fp16, cache/meta.npz (ids, split, mask,
token table). Kidney tokens are not re-read: improve/probe/kid.npy already holds them. Test is not in the manifest
filter (train / val only). usage: nice -n 10 ionice -c2 -n7 python hbv_extract.py [--limit 200]"""
import argparse
import csv
import sys
import time

import numpy as np
from numpy.lib.format import open_memmap

sys.dont_write_bytecode = True
from hbv_common import EXTRACT, M4, OUT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=0, help="speed tests only")
    ap.add_argument("--workers", type=int, default=1, help="reader threads (files still consumed in manifest order)")
    a = ap.parse_args()
    meta = list(csv.DictReader(open(M4 / "features/token_meta.csv")))
    sel = [r for r in meta if any(r["group"] == g and (u == "*" or r["unit"] == u) for g, u in EXTRACT)]
    tix = np.array([int(r["tok"]) for r in sel])
    rows = [r for r in csv.DictReader(open(M4 / "features/manifest.csv")) if r["split"] in ("train", "val")]
    if a.limit:
        rows = rows[a.start:a.start + a.limit]
    N, T = len(rows), len(tix)
    cdir = OUT / "cache"
    cdir.mkdir(parents=True, exist_ok=True)
    tag = f"_lim{a.start}_{a.limit}" if a.limit else ""
    X = open_memmap(cdir / f"tok{tag}.npy", mode="w+", dtype=np.float16, shape=(N, T, 448))
    M = np.zeros((N, T), bool)
    t0, nb = time.time(), 0

    def rd(r):
        p = M4 / "features" / r["path"]
        z = np.load(p)
        return p.stat().st_size, z["tok"][tix], z["mask"][tix]
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(a.workers)
    for n, (sz, x, m) in enumerate(ex.map(rd, rows)):
        nb += sz
        X[n] = x
        M[n] = m
        if n % 500 == 0 or n == N - 1:
            el = time.time() - t0
            print(f"{n + 1}/{N}  {el:.0f}s  {nb / 1e6 / max(el, 1e-6):.1f} MB/s  eta {el / (n + 1) * (N - n - 1) / 60:.1f} min",
                  flush=True)
    X.flush()
    np.savez(cdir / f"meta{tag}.npz", ids=np.array([r["study_id"] for r in rows]),
             split=np.array([r["split"] for r in rows]), mask=M, tok=tix,
             group=np.array([r["group"] for r in sel]), unit=np.array([r["unit"] for r in sel]),
             window=np.array([r["window"] for r in sel]), pool=np.array([r["pool"] for r in sel]))
    print(f"done {N} cases, {T} tokens, {time.time() - t0:.0f}s; mask present {M.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
