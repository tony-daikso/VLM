"""凍結編碼器的體積級特徵：128^3 tile 掃描整個 .fmc 體積 -> 每 tile 取指定層的 token 平均 -> 跨 tile 的 mean／max。

特徵張量 [n_layers, 2, dim]：第 1 軸為層（LAYERS 順序），第 2 軸 0=跨 tile mean、1=跨 tile max。
強度正規化與預訓練一致：clip 到 [-1000, 1000] HU -> [-1, 1]。
"""
from __future__ import annotations

import numpy as np
import torch

from fm.data.cache import CacheVolume

HU_WINDOW = (-1000.0, 1000.0)
LAYERS = (6, 9, 12)   # 1-based 層序；12 為最後 LayerNorm 後（與預訓練重建所用相同）


def normalize_hu(arr: np.ndarray, window=HU_WINDOW) -> np.ndarray:
    a, b = window
    return ((np.clip(arr.astype(np.float32), a, b) - a) / (b - a) * 2.0 - 1.0).astype(np.float16)


def axis_starts(size: int, crop: int, stride: int) -> list[int]:
    """沿一軸的 tile 起點，保證覆蓋整個軸。size<crop 時只有一個負起點（越界處以空氣補）。"""
    if size <= crop:
        return [size - crop if size < crop else 0]
    s = list(range(0, size - crop + 1, stride))
    if s[-1] != size - crop:
        s.append(size - crop)
    return s


def tile_starts(shape, crop=128, stride=128, max_tiles: int | None = None) -> list[tuple[int, int, int]]:
    xs, ys, zs = (axis_starts(int(n), crop, stride) for n in shape)
    out = [(x, y, z) for x in xs for y in ys for z in zs]
    if max_tiles is not None and len(out) > max_tiles:   # 等距抽樣（決定性）
        idx = np.linspace(0, len(out) - 1, max_tiles).round().astype(int)
        out = [out[i] for i in sorted(set(idx.tolist()))]
    return out


def fg_fraction(tile: np.ndarray, fg_hu: float = -500.0, st: int = 4) -> float:
    return float((tile[::st, ::st, ::st] > fg_hu).mean())


def load_tiles(path: str, crop: int = 128, stride: int = 128, max_tiles: int = 48, min_fg: float = 0.05):
    """讀一個 .fmc 體積 -> (tiles float16 [n,1,c,c,c] 已正規化, 起點清單, shape)。前景 <min_fg 的 tile 丟掉（至少留 1 個）。"""
    vol = CacheVolume(path)
    try:
        shape = vol.shape
        starts = tile_starts(shape, crop, stride, max_tiles=None)
        arrs, keep = [], []
        for st in starts:
            a = vol.read_crop(st, (crop,) * 3, pad_value=-1024)
            arrs.append(a)
            keep.append(fg_fraction(a))
    finally:
        vol.close()
    keep = np.asarray(keep)
    idx = np.nonzero(keep >= min_fg)[0]
    if len(idx) == 0:
        idx = np.array([int(keep.argmax())])
    if len(idx) > max_tiles:
        idx = idx[np.linspace(0, len(idx) - 1, max_tiles).round().astype(int)]
    tiles = np.stack([normalize_hu(arrs[i]) for i in idx])[:, None]
    return torch.from_numpy(tiles), [starts[i] for i in idx], shape


@torch.no_grad()
def encode_tiles(enc, tiles: torch.Tensor, device, chunk: int = 16, layers=LAYERS, amp=True) -> torch.Tensor:
    """tiles [n,1,c,c,c] -> 每 tile 每層 token 平均 [n, L, dim]（float32）。"""
    outs = []
    for i in range(0, tiles.shape[0], chunk):
        x = tiles[i:i + chunk].to(device, non_blocking=True).float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            feats, final = enc.forward_features(x, out_indices=tuple(layers))
        per = []
        for L, f in zip(layers, feats):
            per.append((final if L == enc.cfg.depth else f).float().mean(1))
        outs.append(torch.stack(per, 1))
    return torch.cat(outs, 0)


def aggregate(per_tile: torch.Tensor) -> torch.Tensor:
    """[n, L, dim] -> [L, 2, dim]（mean、max）。"""
    return torch.stack([per_tile.mean(0), per_tile.max(0).values], dim=1)
