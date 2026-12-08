#!/usr/bin/env python
"""快取格式 benchmark（結果寫成 JSON，結論見 docs/cache_benchmark.md）。

候選：npy（未壓縮、mmap）、fmc（自訂單檔分塊壓縮，多種 chunk/codec）、zarr v2 + ZipStore。
  python scripts/bench_cache.py --index ALL.parquet --out DIR [--n-crops 24] [--workers 8]
需要 zarr/numcodecs 時以 PYTHONPATH 加入 /mnt/shared/p01/Tony/foundation_model/_pylib_zarr。
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402

from fm.data import cache, preprocess as pp  # noqa: E402
from fm.data.schema import read_table  # noqa: E402

CROP = (128, 128, 128)


def fadvise_drop(path):
    try:
        fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except OSError:
        pass


def pad_crop(get, shape, start, size=CROP, pad=-1024):
    """通用：get(slices)->ndarray；越界補 pad。"""
    out = np.full(size, pad, np.int16)
    lo = [max(0, s) for s in start]
    hi = [min(n, s + z) for n, s, z in zip(shape, start, size)]
    sub = get(tuple(slice(l, h) for l, h in zip(lo, hi)))
    out[tuple(slice(l - s, h - s) for l, h, s in zip(lo, hi, start))] = sub
    return out


# ---- 各格式：write(path, arr)->bytes；open(path)->(reader, shape)；crop(reader, start)->array
class Npy:
    ext = ".npy"

    def write(self, path, arr, meta):
        np.save(path, arr)

    def open(self, path):
        a = np.load(path, mmap_mode="r")
        return a, a.shape

    def crop(self, h, shape, start):
        return pad_crop(lambda sl: np.asarray(h[sl]), shape, start)


class Fmc:
    ext = ".fmc"

    def __init__(self, chunk, cname="zstd", clevel=3):
        self.chunk, self.cname, self.clevel = chunk, cname, clevel

    def write(self, path, arr, meta):
        cache.write_volume(path, arr, meta, chunk=self.chunk, cname=self.cname, clevel=self.clevel)

    def open(self, path):
        v = cache.CacheVolume(path)
        return v, v.shape

    def crop(self, h, shape, start):
        return h.read_crop(start, CROP)


class ZarrZip:
    ext = ".zarr.zip"

    def __init__(self, chunk=(64, 64, 64), cname="zstd", clevel=3):
        self.chunk, self.cname, self.clevel = chunk, cname, clevel

    def write(self, path, arr, meta):
        import zarr
        from numcodecs import Blosc
        store = zarr.ZipStore(path, mode="w", compression=0)
        z = zarr.create(shape=arr.shape, chunks=self.chunk, dtype="i2", store=store,
                        compressor=Blosc(cname=self.cname, clevel=self.clevel, shuffle=Blosc.SHUFFLE))
        z[:] = arr
        z.attrs.update({"meta": meta})
        store.close()

    def open(self, path):
        import zarr
        store = zarr.ZipStore(path, mode="r")
        z = zarr.open(store, mode="r")
        return (store, z), z.shape

    def crop(self, h, shape, start):
        return pad_crop(lambda sl: h[1][sl], shape, start)


FORMATS = {
    "npy": Npy(),
    "fmc64_zstd3": Fmc((64, 64, 64), "zstd", 3),
    "fmc64_zstd1": Fmc((64, 64, 64), "zstd", 1),
    "fmc64_lz4": Fmc((64, 64, 64), "lz4", 5),
    "fmc32_zstd3": Fmc((32, 32, 32), "zstd", 3),
    "fmc128_zstd3": Fmc((128, 128, 128), "zstd", 3),
    "zarr64_zstd3": ZarrZip((64, 64, 64), "zstd", 3),
}


def rand_starts(shape, n, seed):
    rng = np.random.RandomState(seed)
    # 起點在 [-32, shape-96]：允許少量越界，與訓練時隨機 crop 近似
    return [tuple(int(rng.randint(-16, max(1, s - 128 + 17))) for s in shape) for _ in range(n)]


def worker_job(args):
    fmt, items, cold = args
    f = FORMATS[fmt]
    t0 = time.time()
    n = 0
    for path, shape, start in items:
        if cold:
            fadvise_drop(path)
        h, sh = f.open(path)
        f.crop(h, sh, start)
        n += 1
    return n, time.time() - t0


def pick_records(df, seed=0):
    rng = np.random.RandomState(seed)
    ok = df[df.orient_flag == "ok"]
    want = [("inspect", 2), ("merlin", 2), ("abdomenatlas", 2), ("amos22", 1), ("ctrate", 1), ("msd", 1)]
    recs = []
    for ds, n in want:
        sub = ok[ok.dataset == ds]
        if ds == "abdomenatlas":  # 同一個 tar（循序串流只付一次）
            tar = sub.img_path.iloc[0].split("!")[0]
            sub = sub[sub.img_path.str.startswith(tar)]
        idx = rng.choice(len(sub), n, replace=False)
        recs += [sub.iloc[i].to_dict() for i in idx]
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-crops", type=int, default=24)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--target", type=float, default=1.5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = read_table(a.index)
    recs = pick_records(df)
    res = {"volumes": [], "formats": {}}
    arrays = []
    # 前處理（AbdomenAtlas tar.gz 以串流取）
    tar_raw = {}
    for r in recs:
        if r["img_kind"] == "tar_nifti" and r["img_path"].split("!")[0].endswith(".gz"):
            tar = r["img_path"].split("!")[0][len("tar://"):]
            want = [x["img_path"].split("!")[1] for x in recs if x["img_path"].startswith("tar://" + tar)]
            t0 = time.time()
            tar_raw.update({(tar, n): b for n, b in pp.iter_tar_gz(tar, want)})
            res["tar_gz_stream_seconds"] = time.time() - t0
    for r in recs:
        raw = None
        if r["img_kind"] == "tar_nifti" and r["img_path"].split("!")[0].endswith(".gz"):
            tar = r["img_path"].split("!")[0][len("tar://"):]
            raw = tar_raw[(tar, r["img_path"].split("!")[1])]
        t0 = time.time()
        arr, meta = pp.preprocess_record(r, a.target, raw=raw)
        dt = time.time() - t0
        arrays.append((r, arr, meta))
        res["volumes"].append({"uid": r["uid"], "orig_shape": meta["orig_shape"], "orig_spacing": meta["orig_spacing"],
                               "out_shape": list(arr.shape), "raw_MB": arr.nbytes / 1e6, "prep_s": dt})
        print("prep", r["uid"], arr.shape, f"{dt:.1f}s", flush=True)
    # 寫入各格式
    paths = {f: [] for f in FORMATS}
    for fname, f in FORMATS.items():
        tw, tb = 0.0, 0
        for r, arr, meta in arrays:
            p = os.path.join(a.out, fname, r["uid"].replace("/", "__") + f.ext)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            if os.path.exists(p):
                os.unlink(p)
            t0 = time.time()
            f.write(p, arr, meta)
            tw += time.time() - t0
            tb += os.path.getsize(p)
            paths[fname].append((p, tuple(arr.shape)))
        raw_b = sum(x[1].nbytes for x in arrays)
        res["formats"][fname] = {"bytes": tb, "ratio_vs_raw": tb / raw_b, "write_s": tw}
        print("write", fname, tb / 1e6, "MB", f"{tw:.1f}s", flush=True)
    # 讀取：單行程 open+crop（冷/熱）、僅 crop、8 worker
    for fname, f in FORMATS.items():
        items = []
        for k, (p, shape) in enumerate(paths[fname]):
            for st in rand_starts(shape, a.n_crops, seed=k):
                items.append((p, shape, st))
        # 熱：先全讀一遍，再量測
        worker_job((fname, items, False))
        n, t = worker_job((fname, items, False))
        res["formats"][fname]["hot_open_crop_ms"] = 1000 * t / n
        # 僅 crop（檔案已開）
        hs = {p: f.open(p) for p, _ in paths[fname]}
        t0 = time.time()
        for p, shape, st in items:
            h, sh = hs[p]
            f.crop(h, sh, st)
        res["formats"][fname]["hot_crop_only_ms"] = 1000 * (time.time() - t0) / len(items)
        del hs
        # 冷（fadvise DONTNEED；Lustre 上僅能丟棄 client 端快取）
        sub = items[::4]
        n, t = worker_job((fname, sub, True))
        res["formats"][fname]["cold_open_crop_ms"] = 1000 * t / n
        # 多 worker（熱 / 冷）
        for cold in (False, True):
            chunks = [items[i::a.workers] for i in range(a.workers)]
            with mp.get_context("fork").Pool(a.workers) as pool:
                t0 = time.time()
                outs = pool.map(worker_job, [(fname, c, cold) for c in chunks])
                wall = time.time() - t0
            tot = sum(o[0] for o in outs)
            res["formats"][fname][f"mp{a.workers}_{'cold' if cold else 'hot'}_crops_per_s"] = tot / wall
        print("read", fname, {k: round(v, 2) for k, v in res["formats"][fname].items() if k.endswith(("ms", "per_s"))},
              flush=True)
    with open(os.path.join(a.out, "bench.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
