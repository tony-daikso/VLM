"""SSL 預訓練用 3D crop dataset：讀 A 實作的 CacheVolume 快取，溫度取樣資料集、前景檢查、翻轉。

介面（依 fm.data.cache.CacheVolume）：
    vol = CacheVolume(path); vol.shape (X,Y,Z); vol.meta (dict)
    vol.read_crop(start, size, pad_value=-1024) -> int16 ndarray(size)；vol.read_all()
快取位置 <cache_root>/<dataset>/<安全化 case_id>.<ext>，完成清單 <cache_root>/<dataset>/_done.tsv
（欄位 uid、path、bytes、shape、耗時）。只使用 _done.tsv 內列出的 uid，缺失者初始化時跳過並計數
(`self.n_missing`)；執行中開檔／讀取失敗亦跳過並累計於 `self.runtime_skipped`（跨 worker 共享），不丟例外。

這是 IterableDataset：每個 epoch 全體 (rank × worker) 合計產生 `length` 個樣本（None 為無限串流）。
種子 = SeedSequence([seed, epoch, rank, worker_id])，因此各 rank／worker 不同；呼叫 set_epoch(e) 以更新。
"""
from __future__ import annotations

import csv
import multiprocessing as mp
import os
import time
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

DONE_NAME = "_done.tsv"


def read_done_paths(cache_root: str, dataset: str) -> dict[str, str]:
    """讀 <cache_root>/<dataset>/_done.tsv -> {uid: 絕對路徑}。無檔案回傳空 dict。"""
    p = os.path.join(cache_root, dataset, DONE_NAME)
    out: dict[str, str] = {}
    if not os.path.exists(p):
        return out
    with open(p, newline="") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    if not rows:
        return out
    hdr = rows[0]
    if "uid" in hdr and "path" in hdr:
        iu, ip = hdr.index("uid"), hdr.index("path")
        body = rows[1:]
    else:  # 無表頭：前兩欄為 uid、path
        iu, ip, body = 0, 1, rows
    for r in body:
        if len(r) <= max(iu, ip):
            continue
        path = r[ip]
        if not os.path.isabs(path):
            for cand in (os.path.join(cache_root, path), os.path.join(cache_root, dataset, path)):
                if os.path.exists(cand):
                    path = cand
                    break
            else:
                path = os.path.join(cache_root, dataset, path)
        out[r[iu]] = path
    return out


def _default_volume_factory(path: str):
    from fm.data.cache import CacheVolume  # 延後匯入：A 的模組

    return CacheVolume(path)


def get_rank_world() -> tuple[int, int]:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))


class CTCropDataset(IterableDataset):
    def __init__(
        self,
        df: pd.DataFrame,
        cache_root: str,
        crop=(128, 128, 128),
        length: int | None = None,
        dataset_temperature: float = 0.5,
        seed: int = 0,
        hu_window=(-1000, 1000),
        flip: bool = True,
        num_crops: int = 1,
        min_foreground_frac: float = 0.1,
        include_windowed: bool = False,
        windowed_hu_range=(-1024.0, 1000.0),
        max_retries: int = 10,
        fg_hu: float = -500.0,
        volume_factory: Callable | None = None,
        rank: int | None = None,
        world_size: int | None = None,
        done_paths: dict | None = None,
    ):
        super().__init__()
        self.cache_root = cache_root
        self.crop = tuple(int(c) for c in crop)
        self.length = length
        self.T = float(dataset_temperature)
        self.seed = int(seed)
        self.hu_window = (float(hu_window[0]), float(hu_window[1]))
        self.flip = flip
        self.num_crops = int(num_crops)
        self.min_fg = float(min_foreground_frac)
        self.include_windowed = include_windowed
        self.windowed_hu_range = windowed_hu_range
        self.max_retries = int(max_retries)
        self.fg_hu = fg_hu
        self.factory = volume_factory or _default_volume_factory
        self._rank, self._world = rank, world_size
        self.epoch = 0
        self.runtime_skipped = mp.Value("l", 0)

        df = df.reset_index(drop=True)
        self.n_input = len(df)
        self.n_windowed_skipped = 0
        if "intensity_kind" in df.columns and not include_windowed:
            w = df["intensity_kind"] == "windowed_uint8"
            self.n_windowed_skipped = int(w.sum())
            df = df[~w]
        # 對每個資料集讀 _done.tsv，保留已完成者
        by_ds: dict[str, list] = {}
        self.n_missing = 0
        self.missing_by_dataset: dict[str, int] = {}
        for ds, sub in df.groupby("dataset", sort=True):
            done = done_paths.get(ds) if done_paths else read_done_paths(cache_root, ds)
            items = []
            miss = 0
            for uid in sub["uid"]:
                p = done.get(uid) if done else None
                if p is None:
                    miss += 1
                else:
                    items.append((uid, p, ds))
            if miss:
                self.missing_by_dataset[ds] = miss
                self.n_missing += miss
            if items:
                by_ds[ds] = items
        self.datasets = sorted(by_ds)
        self.items = [by_ds[d] for d in self.datasets]
        self.counts = np.array([len(x) for x in self.items], dtype=np.float64)
        if len(self.items):
            w = self.counts**self.T
            self.probs = w / w.sum()
        else:
            self.probs = np.zeros(0)

    # ---- 公開輔助 ----
    def __len__(self):
        if self.length is None:
            raise TypeError("length=None（無限串流）沒有 len")
        return self.length

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    @property
    def n_available(self) -> int:
        return int(self.counts.sum())

    def dataset_probs(self) -> dict[str, float]:
        return dict(zip(self.datasets, self.probs.tolist()))

    def _rank_world(self):
        if self._rank is not None:
            return self._rank, (self._world or 1)
        return get_rank_world()

    def worker_rng(self) -> tuple[np.random.Generator, int, int]:
        """回傳 (rng, 全域 stream 序號, stream 總數)。stream = rank × worker。"""
        rank, world = self._rank_world()
        wi = get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi is not None else (0, 1)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, rank, wid]))
        return rng, rank * nw + wid, world * nw

    # ---- crop ----
    def _normalize(self, x: np.ndarray, windowed: bool) -> np.ndarray:
        x = x.astype(np.float32)
        if windowed:
            lo, hi = self.windowed_hu_range
            x = lo + x / 255.0 * (hi - lo)
        a, b = self.hu_window
        np.clip(x, a, b, out=x)
        return (x - a) / (b - a) * 2.0 - 1.0

    def _sample_crop(self, vol, rng) -> np.ndarray | None:
        shape = tuple(int(s) for s in vol.shape)
        best, best_fg = None, -1.0
        for _ in range(self.max_retries):
            start = []
            for s, c in zip(shape, self.crop):
                lo, hi = (0, s - c) if s >= c else (s - c, 0)  # 小於 crop 時允許越界補值
                start.append(int(rng.integers(lo, hi + 1)))
            arr = vol.read_crop(tuple(start), self.crop, pad_value=-1024)
            fg = float((arr > self.fg_hu).mean())
            if fg > best_fg:
                best, best_fg = arr, fg
            if fg >= self.min_fg:
                return arr
        return best  # 都不足時用前景最多者，不丟例外

    def _make_sample(self, rng) -> dict | None:
        di = int(rng.choice(len(self.datasets), p=self.probs))
        uid, path, ds = self.items[di][int(rng.integers(len(self.items[di])))]
        try:
            vol = self.factory(path)
            kind = (getattr(vol, "meta", None) or {}).get("intensity_kind", "hu")
            windowed = kind == "windowed_uint8"
            if windowed and not self.include_windowed:
                raise RuntimeError("windowed volume skipped")
            crops = []
            for _ in range(self.num_crops):
                arr = self._sample_crop(vol, rng)
                if arr is None:
                    raise RuntimeError("no crop")
                x = self._normalize(arr, windowed)
                if self.flip:
                    for ax in range(3):
                        if rng.random() < 0.5:
                            x = np.flip(x, axis=ax)
                crops.append(torch.from_numpy(np.ascontiguousarray(x))[None])
        except Exception:
            with self.runtime_skipped.get_lock():
                self.runtime_skipped.value += 1
            return None
        out = {"image": crops[0], "uid": uid, "dataset": ds}
        if self.num_crops > 1:
            out["images"] = torch.stack(crops)  # [N,1,D,H,W]
        return out

    def __iter__(self):
        if not self.datasets:
            return
        rng, sid, nstream = self.worker_rng()
        if self.length is None:
            quota = None
        else:
            quota = self.length // nstream + (1 if sid < self.length % nstream else 0)
        n, fails = 0, 0
        while quota is None or n < quota:
            s = self._make_sample(rng)
            if s is None:
                fails += 1
                if fails > 1000 + 10 * (quota or 0):  # 全部壞掉時避免無窮迴圈
                    return
                continue
            n += 1
            yield s


def make_loader(
    dataset: CTCropDataset,
    batch_size: int = 2,
    num_workers: int = 4,
    prefetch_factor: int = 2,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    drop_last: bool = True,
) -> DataLoader:
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, drop_last=drop_last)
    if num_workers > 0:
        kw.update(prefetch_factor=prefetch_factor, persistent_workers=persistent_workers)
    return DataLoader(dataset, **kw)


def measure_throughput(loader, n_batches: int = 20, warmup: int = 2) -> dict:
    """量測 loader 吞吐量。回傳 samples/s、batches/s、每批秒數與 voxel/s。"""
    it = iter(loader)
    bs, nvox = 0, 0
    for _ in range(warmup):
        try:
            next(it)
        except StopIteration:
            break
    t0 = time.perf_counter()
    done = 0
    for _ in range(n_batches):
        try:
            b = next(it)
        except StopIteration:
            break
        x = b["image"]
        bs += x.shape[0]
        nvox += x.numel()
        done += 1
    dt = max(time.perf_counter() - t0, 1e-9)
    return {"batches": done, "samples": bs, "seconds": dt, "samples_per_s": bs / dt,
            "batches_per_s": done / dt, "voxels_per_s": nvox / dt}
