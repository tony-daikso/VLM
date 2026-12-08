"""【已併入主線 2026-12-08：fm/data/ssl_dataset.py 的 CTCropDataset（K／align／fg_stride／out_dtype）與 make_loader(in_order=False)；
新程式請直接用主線。本檔僅保留給舊 benchmark 腳本（bench_loader_steady.py --fast、slurm_steady_*.sbatch）重現用。】

CTCropDataset 的低 CPU 成本版本（不改原檔；以子類覆寫）。與原版的差異：

1. 前景檢查只看 stride-s 子取樣（預設 4：2M -> 32k 體素），重抽成本約降 50 倍；前景比例是統計量，子取樣誤差很小。
2. 正規化 + 翻轉 + float16 轉換合併成一次查表（LUT[int16 以 uint16 視圖當索引]），不經 float32 中間陣列；
   輸出與原版 `_normalize -> flip -> .half()` 數值逐位元相同（LUT 以同一 float32 公式預先算好再轉 float16）。
3. 每個體積連續取 crops_per_volume 個 crop（共用一次開檔／表頭讀取；每個 crop 都是獨立樣本，yield 成多筆）。
   取捨：同一個 batch（由同一 worker 連續產生）內會有同體積的多個 crop，K 小（2-4）時相關性可忽略。
4. align_chunk（預設 0=關閉）：crop 起點對齊 chunk 格點（32），128³ crop 只碰 4^3=64 個 chunk，不對齊則 5^3=125 個。
   取捨：crop 位置離散化（每軸只剩 (s-128)/32+1 個位置）；對 MAE 預訓練影響應很小，但屬資料分佈改變，預設關閉。
環境變數可覆寫預設（方便測試腳本不改 train_mae）：FM_FAST_K、FM_FAST_ALIGN、FM_FAST_FGSTRIDE。
"""
from __future__ import annotations

import os

import numpy as np
import torch

from fm.data.ssl_dataset import CTCropDataset


class FastCTCropDataset(CTCropDataset):
    def __init__(self, *args, crops_per_volume: int | None = None, align_chunk: int | None = None,
                 fg_stride: int | None = None, **kw):
        super().__init__(*args, **kw)
        self.K = int(crops_per_volume if crops_per_volume is not None else os.environ.get("FM_FAST_K", 1))
        self.align = int(align_chunk if align_chunk is not None else os.environ.get("FM_FAST_ALIGN", 0))
        self.fg_stride = int(fg_stride if fg_stride is not None else os.environ.get("FM_FAST_FGSTRIDE", 4))
        a, b = self.hu_window
        u = np.arange(65536, dtype=np.int32)  # 索引 = int16 的 uint16 位元型樣
        v = np.where(u >= 32768, u - 65536, u).astype(np.float32)
        lut = (np.clip(v, a, b) - a) / (b - a) * 2.0 - 1.0
        self._lut = lut.astype(np.float16)

    def _sample_crop(self, vol, rng):
        shape = tuple(int(s) for s in vol.shape)
        best, best_fg = None, -1.0
        st = self.fg_stride
        for _ in range(self.max_retries):
            start = []
            for s, c in zip(shape, self.crop):
                lo, hi = (0, s - c) if s >= c else (s - c, 0)
                if self.align and s >= c:
                    start.append(int(rng.integers(0, hi // self.align + 1)) * self.align)
                else:
                    start.append(int(rng.integers(lo, hi + 1)))
            arr = vol.read_crop(tuple(start), self.crop, pad_value=-1024)
            fg = float((arr[::st, ::st, ::st] > self.fg_hu).mean())
            if fg > best_fg:
                best, best_fg = arr, fg
            if fg >= self.min_fg:
                return arr
        return best

    def _to_tensor(self, arr, rng):
        v = arr.view(np.uint16)
        for ax in range(3):
            if rng.random() < 0.5 and self.flip:
                v = np.flip(v, axis=ax)
        out = self._lut.take(v)  # 索引陣列的邏輯形狀、C 序輸出（翻轉不另外複製）
        return torch.from_numpy(out)[None]

    def _make_samples(self, rng) -> list:
        di = int(rng.choice(len(self.datasets), p=self.probs))
        uid, path, ds = self.items[di][int(rng.integers(len(self.items[di])))]
        try:
            vol = self.factory(path)
            kind = (getattr(vol, "meta", None) or {}).get("intensity_kind", "hu")
            if kind == "windowed_uint8":
                raise RuntimeError("windowed volume skipped")
            outs = []
            for _ in range(self.K):
                arr = self._sample_crop(vol, rng)
                if arr is None:
                    raise RuntimeError("no crop")
                outs.append({"image": self._to_tensor(arr, rng), "uid": uid, "dataset": ds})
            return outs
        except Exception:
            with self.runtime_skipped.get_lock():
                self.runtime_skipped.value += 1
            return []

    def _make_sample(self, rng):  # 相容舊介面（val 集等單筆用途）
        s = self._make_samples(rng)
        return s[0] if s else None

    def __iter__(self):
        if not self.datasets:
            return
        rng, sid, nstream = self.worker_rng()
        quota = None if self.length is None else self.length // nstream + (1 if sid < self.length % nstream else 0)
        n, fails = 0, 0
        while quota is None or n < quota:
            ss = self._make_samples(rng)
            if not ss:
                fails += 1
                if fails > 1000 + 10 * (quota or 0):
                    return
                continue
            for s in ss:
                if quota is not None and n >= quota:
                    break
                n += 1
                yield s


def make_loader_fast(dataset, batch_size: int = 2, num_workers: int = 4, prefetch_factor: int = 2,
                     pin_memory: bool = True, persistent_workers: bool = True, drop_last: bool = True):
    """同 ssl_dataset.make_loader，但 in_order=False（torch>=2.6）：不必依 worker 輪流順序取批，
    避免單一慢 worker（冷檔、CPU 被搶）卡住整條管線（head-of-line blocking）。串流資料集不需要批次順序。"""
    from torch.utils.data import DataLoader
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, drop_last=drop_last)
    if num_workers > 0:
        kw.update(prefetch_factor=prefetch_factor, persistent_workers=persistent_workers)
        if os.environ.get("FM_FAST_INORDER", "0") != "1":
            kw["in_order"] = False
    return DataLoader(dataset, **kw)


def install():
    """把 fm.data.ssl_dataset 的 CTCropDataset／make_loader 換成快速版（train_mae.make_train_loader 於呼叫時才 import，
    所以在 train_mae 之前呼叫即可；不修改任何既有檔案）。環境變數 FM_FAST_DS=0 只換 loader、FM_FAST_LOADER=0 只換資料集。"""
    import fm.data.ssl_dataset as S
    if os.environ.get("FM_FAST_DS", "1") == "1":
        S.CTCropDataset = FastCTCropDataset
    if os.environ.get("FM_FAST_LOADER", "1") == "1":
        S.make_loader = make_loader_fast
