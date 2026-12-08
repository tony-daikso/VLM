"""單 worker（單行程）吞吐分解 + zstd3/lz4 解壓估算 + 重抽次數 + 資料集分佈檢查。診斷用，不改既有檔案。
用法： python scripts/profile_loader.py --samples 300 --out x.json
"""
from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import pstats
import sys
import time
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import train_mae as T  # noqa: E402
import fm.data.cache as C  # noqa: E402
import fm.data.ssl_dataset as S  # noqa: E402

TIM = defaultdict(float)
CNT = Counter()


def timed(name, fn):
    def w(*a, **k):
        t = time.perf_counter()
        r = fn(*a, **k)
        TIM[name] += time.perf_counter() - t
        CNT[name] += 1
        return r
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks-volumes", type=int, default=40)
    a = ap.parse_args()
    cfg = T.load_config(os.path.join(ROOT, "configs/train/mae_vit_b.yaml"), ["data.num_workers=0"])
    train_df, val_df, maps, info = T.load_pools(cfg)
    d = cfg["data"]
    ds = S.CTCropDataset(train_df, d["cache_root"], crop=tuple(d["crop"]), length=None,
                         dataset_temperature=d["dataset_temperature"], seed=7, hu_window=tuple(d["hu_window"]),
                         flip=True, min_foreground_frac=d["min_foreground_frac"], rank=0, world_size=1, done_paths=maps)
    res = {"pool": {"n": ds.n_available, "by_dataset": {k: int(c) for k, c in zip(ds.datasets, ds.counts)}}}

    # ---- (a) 分解計時：包裝關鍵函式 ----
    C._decompress = timed("blosc_decompress", C._decompress)
    C.os.pread = timed("pread", C.os.pread)
    C.CacheVolume.__init__ = timed("open_header", C.CacheVolume.__init__)
    C.CacheVolume.read_crop = timed("read_crop_total", C.CacheVolume.read_crop)
    C.CacheVolume._read_chunks = timed("read_chunks", C.CacheVolume._read_chunks)
    ds._normalize = timed("normalize_f32", ds._normalize)
    # 重抽次數：包 vol.read_crop 的呼叫數 vs 回傳的 crop 數
    rng = np.random.default_rng(1)
    t_all = time.perf_counter()
    outs, n_reads_before = [], 0
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(a.samples):
        s = ds._make_sample(rng)
        outs.append(s["dataset"] if s else None)
    pr.disable()
    wall = time.perf_counter() - t_all
    reads = CNT["read_crop_total"]
    res["single_proc"] = {"samples": a.samples, "wall_s": round(wall, 2), "ms_per_sample": round(1000 * wall / a.samples, 1),
                          "crops_per_s_per_core": round(a.samples / wall, 2),
                          "cores_for_540": round(540 * wall / a.samples, 1),
                          "read_crop_calls": int(reads), "mean_retries_per_sample": round(reads / a.samples, 3),
                          "chunks_decompressed_per_read": round(CNT["blosc_decompress"] / max(1, reads), 1),
                          "breakdown_ms_per_sample": {k: round(1000 * v / a.samples, 2) for k, v in TIM.items()},
                          "skipped": int(ds.runtime_skipped.value)}
    sio = io.StringIO()
    pstats.Stats(pr, stream=sio).sort_stats("cumulative").print_stats(18)
    res["cprofile_top"] = sio.getvalue()[:6000]
    res["dataset_counts_sampled"] = dict(Counter(outs).most_common())
    # ---- (b) zstd3 vs lz4 vs zstd1 解壓估算：對同批 crop 的 chunk 重新壓縮後計時 ----
    import blosc
    blosc.set_nthreads(1)
    r2 = np.random.default_rng(5)
    chunks = []
    nvol = 0
    sizes = []
    for _ in range(a.chunks_volumes):
        di = int(r2.choice(len(ds.datasets), p=ds.probs))
        uid, path, _ = ds.items[di][int(r2.integers(len(ds.items[di])))]
        v = C.CacheVolume(path)
        st = tuple(int(r2.integers(0, max(1, s - 128 + 1))) for s in v.shape)
        lo = [x // 32 for x in st]
        hi = [-(-(x + 128) // 32) for x in st]
        for k, blk in v._read_chunks(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]).items():
            chunks.append(np.ascontiguousarray(blk).tobytes())
        nvol += 1
    raw_total = sum(len(c) for c in chunks)
    res["codec_estimate"] = {"n_chunks": len(chunks), "raw_MB": round(raw_total / 1e6, 1)}
    for name, cn, cl in [("zstd3", "zstd", 3), ("zstd1", "zstd", 1), ("lz4_5", "lz4", 5), ("lz4_1", "lz4", 1), ("lz4_9", "lz4", 9)]:
        comp = [blosc.compress(c, typesize=2, clevel=cl, shuffle=blosc.SHUFFLE, cname=cn) for c in chunks]
        t = time.perf_counter()
        for _ in range(3):
            for c in comp:
                blosc.decompress(c)
        dt = (time.perf_counter() - t) / 3
        csize = sum(len(c) for c in comp)
        n_per_crop = len(chunks) / nvol
        res["codec_estimate"][name] = {"ratio": round(raw_total / csize, 2), "decomp_ms_per_crop(avg chunks)": round(1000 * dt / nvol, 2),
                                       "MB_per_s": round(raw_total / 1e6 / dt, 0)}
    res["codec_estimate"]["chunks_per_crop_unaligned"] = round(len(chunks) / nvol, 1)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "cprofile_top"}, ensure_ascii=False, indent=1))
    print(res["cprofile_top"])


if __name__ == "__main__":
    main()
