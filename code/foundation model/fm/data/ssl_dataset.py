"""SSL 預訓練用 3D crop dataset：讀 A 實作的 CacheVolume 快取，溫度取樣資料集、前景檢查、翻轉。

介面（依 fm.data.cache.CacheVolume）：
    vol = CacheVolume(path); vol.shape (X,Y,Z); vol.meta (dict)
    vol.read_crop(start, size, pad_value=-1024) -> int16 ndarray(size)；vol.read_all()
快取位置 <cache_root>/<dataset>/<安全化 case_id>.<ext>，完成清單 <cache_root>/<dataset>/_done.tsv
（欄位 uid、path、bytes、shape、耗時）。只使用 _done.tsv 內列出的 uid，缺失者初始化時跳過並計數
(`self.n_missing`)；執行中開檔／讀取失敗亦跳過並累計於 `self.runtime_skipped`（跨 worker 共享），不丟例外。

這是 IterableDataset：每個 epoch 全體 (rank × worker) 合計產生 `length` 個樣本（None 為無限串流）。
種子 = SeedSequence([seed, epoch, rank, worker_id])，因此各 rank／worker 不同；呼叫 set_epoch(e) 以更新。
注意：persistent_workers=True 時，worker 內的 dataset 是啟動時的副本，之後主程序呼叫 set_epoch 不會傳到 worker。
因此長期訓練的做法是 length=None（無限串流）、DataLoader 只建一次，並在**建構前**以 set_epoch(起始 epoch) 決定種子
（續訓時換不同的起始 epoch，就不會重播先前的取樣序列）；不依賴每個 epoch 重建 DataLoader。

效能（併入自 docs/steady_state_benchmark.md 的 1 GPU 測試）：
  - 前景檢查只看 stride=fg_stride 的子取樣（預設 4）；
  - 正規化＋翻轉＋型別轉換合成一次查表（LUT[int16 以 uint16 視圖當索引]），輸出與
    `_normalize -> flip -> astype(out_dtype)` 逐位元相同；
  - K（crops_per_volume，預設 1）：每次開檔連續產生 K 個獨立 crop 樣本；K=1 不改變取樣分佈；
  - align（預設 0 = 不對齊）：crop 起點對齊 chunk 格點，讀取量約減半，但起點離散化（改變分佈）；
  - make_loader(in_order=False)：避免單一慢 worker 造成 head-of-line 阻塞。
"""
from __future__ import annotations

import csv
import inspect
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
        K: int = 1,
        align: int = 0,
        fg_stride: int = 4,
        out_dtype: torch.dtype = torch.float32,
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
        self.K = max(1, int(K))
        self.align = int(align)
        self.fg_stride = max(1, int(fg_stride))
        self.out_dtype = out_dtype
        a, b = self.hu_window
        u = np.arange(65536, dtype=np.int32)  # 索引 = int16 的 uint16 位元型樣
        v = np.where(u >= 32768, u - 65536, u).astype(np.float32)
        lut = (np.clip(v, a, b) - a) / (b - a) * 2.0 - 1.0  # 與 _normalize 同一 float32 公式
        np_dt = {torch.float32: np.float32, torch.float16: np.float16}.get(out_dtype)
        if np_dt is None:
            raise ValueError("out_dtype 只支援 torch.float32／torch.float16")
        self._lut = lut.astype(np_dt)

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
        st = self.fg_stride
        for _ in range(self.max_retries):
            start = []
            for s, c in zip(shape, self.crop):
                lo, hi = (0, s - c) if s >= c else (s - c, 0)  # 小於 crop 時允許越界補值
                if self.align and s >= c:
                    start.append(int(rng.integers(0, hi // self.align + 1)) * self.align)
                else:
                    start.append(int(rng.integers(lo, hi + 1)))
            arr = vol.read_crop(tuple(start), self.crop, pad_value=-1024)
            fg = float((arr[::st, ::st, ::st] > self.fg_hu).mean())  # 子取樣前景比例（統計量，誤差很小）
            if fg > best_fg:
                best, best_fg = arr, fg
            if fg >= self.min_fg:
                return arr
        return best  # 都不足時用前景最多者，不丟例外

    def _to_tensor(self, arr: np.ndarray, rng, windowed: bool) -> torch.Tensor:
        """int16 crop -> 正規化＋隨機翻轉＋out_dtype 的 [1,D,H,W] tensor。

        HU 路徑用查表（逐位元等同 `_normalize -> flip -> astype(out_dtype)`）；windowed_uint8 少見，走原本的 float32 路徑。
        rng 的消耗順序（每軸一次 random，僅在 flip 時）與原版相同。"""
        if windowed:
            x = self._normalize(arr, True)
            if self.flip:
                for ax in range(3):
                    if rng.random() < 0.5:
                        x = np.flip(x, axis=ax)
            x = np.ascontiguousarray(x).astype(self._lut.dtype, copy=False)
            return torch.from_numpy(x)[None]
        v = arr.view(np.uint16)
        if self.flip:
            for ax in range(3):
                if rng.random() < 0.5:
                    v = np.flip(v, axis=ax)
        return torch.from_numpy(self._lut.take(v))[None]  # 輸出為 C 序；翻轉不另外複製 int16

    def _make_samples(self, rng, k: int | None = None) -> list:
        """選一個體積、開檔一次，連續產生 k（預設 self.K）個獨立 crop 樣本；失敗回傳 []。"""
        di = int(rng.choice(len(self.datasets), p=self.probs))
        uid, path, ds = self.items[di][int(rng.integers(len(self.items[di])))]
        try:
            t_open = time.perf_counter()
            vol = self.factory(path)
            _prof_add("open_s", time.perf_counter() - t_open)
            kind = (getattr(vol, "meta", None) or {}).get("intensity_kind", "hu")
            windowed = kind == "windowed_uint8"
            if windowed and not self.include_windowed:
                raise RuntimeError("windowed volume skipped")
            outs = []
            for _ in range(self.K if k is None else k):
                crops = []
                for _ in range(self.num_crops):
                    arr = self._sample_crop(vol, rng)
                    if arr is None:
                        raise RuntimeError("no crop")
                    crops.append(self._to_tensor(arr, rng, windowed))
                out = {"image": crops[0], "uid": uid, "dataset": ds}
                if self.num_crops > 1:
                    out["images"] = torch.stack(crops)  # [N,1,D,H,W]
                outs.append(out)
            return outs
        except Exception:
            with self.runtime_skipped.get_lock():
                self.runtime_skipped.value += 1
            return []

    def _make_sample(self, rng) -> dict | None:
        """單筆介面（相容舊用法）。"""
        s = self._make_samples(rng, 1)
        return s[0] if s else None

    def __iter__(self):
        if not self.datasets:
            return
        rng, sid, nstream = self.worker_rng()
        if self.length is None:
            quota = None
        else:
            quota = self.length // nstream + (1 if sid < self.length % nstream else 0)
        n, fails = 0, 0
        prof_path = os.environ.get("FM_PROF_LOG")
        t_start = t_last = time.perf_counter()
        t_make = 0.0
        while quota is None or n < quota:
            t0 = time.perf_counter()
            ss = self._make_samples(rng)
            t_make += time.perf_counter() - t0
            if prof_path and time.perf_counter() - t_last > 20:
                t_last = time.perf_counter()
                _prof_dump(prof_path, self._rank_world()[0], sid, n, time.perf_counter() - t_start, t_make)
            if not ss:
                fails += 1
                if fails > 1000 + 10 * (quota or 0):  # 全部壞掉時避免無窮迴圈
                    return
                continue
            for s in ss:
                if quota is not None and n >= quota:
                    break
                n += 1
                yield s


def _prof_add(k: str, v: float) -> None:
    try:
        from fm.data import cache

        cache.PROF[k] = cache.PROF.get(k, 0.0) + v
    except Exception:  # noqa: BLE001
        pass


def _prof_dump(path: str, rank: int, sid: int, n: int, wall: float, make: float) -> None:
    """worker 累計計時（FM_PROF_LOG 有設時約每 20 秒一行；分析取每個 worker 的最後一行）。
    wall = 自 worker 開始的牆鐘；make = 其中花在產生樣本的時間；wall - make = 阻塞在 yield／佇列背壓（消費端慢）。"""
    try:
        from fm.data import cache

        rec = {"rank": rank, "sid": sid, "pid": os.getpid(), "n": n, "wall_s": round(wall, 2), "make_s": round(make, 2),
               **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in cache.PROF.items()}}
        import json

        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:  # noqa: BLE001
        pass


def worker_init_single_thread(worker_id: int) -> None:
    """DataLoader worker 初始化：把行程內所有可能多執行緒的函式庫壓成 1 條（8 rank x 16+ worker 時避免 CPU 超訂）。
    torch intra-op、OpenMP／MKL／OpenBLAS（環境變數對已載入的函式庫無效，故再呼叫 API）、blosc。
    環境變數 FM_WORKER_LOG 有設時，每個 rank 的 worker 0 記一行實際執行緒設定（供驗證）。"""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    nb = None
    try:
        import blosc

        blosc.set_nthreads(int(os.environ.get("FM_BLOSC_THREADS", "1")))
        nb = blosc.set_nthreads(int(os.environ.get("FM_BLOSC_THREADS", "1")))  # 回傳舊值 = 目前設定
    except Exception:  # noqa: BLE001
        pass
    path = os.environ.get("FM_WORKER_LOG")
    if path and worker_id == 0:
        try:
            nthr = None
            with open("/proc/self/status") as f:
                for ln in f:
                    if ln.startswith("Threads:"):
                        nthr = int(ln.split()[1])
            with open(path, "a") as f:
                f.write(f"rank={os.environ.get('RANK', '0')} pid={os.getpid()} torch_threads={torch.get_num_threads()} "
                        f"blosc_nthreads={nb} OMP={os.environ.get('OMP_NUM_THREADS')} proc_threads={nthr}\n")
        except Exception:  # noqa: BLE001
            pass


def make_loader(
    dataset: CTCropDataset,
    batch_size: int = 2,
    num_workers: int = 4,
    prefetch_factor: int = 2,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    drop_last: bool = True,
    in_order: bool = False,
) -> DataLoader:
    """in_order=False（torch>=2.6）：不必依 worker 輪流順序取批，避免單一慢 worker 卡住整條管線
    （head-of-line blocking）；串流資料集不需要批次順序。舊版 torch 不支援該參數時自動忽略。"""
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, drop_last=drop_last)
    if num_workers > 0:
        kw.update(prefetch_factor=prefetch_factor, persistent_workers=persistent_workers,
                  worker_init_fn=worker_init_single_thread)
        if not in_order and "in_order" in inspect.signature(DataLoader.__init__).parameters:
            kw["in_order"] = False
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
