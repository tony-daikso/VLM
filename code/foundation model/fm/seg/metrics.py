"""評估：每個資料集在其「標註群組」上的 Dice（與訓練時的 marginal 語意一致），含滑動視窗推論。"""
from __future__ import annotations

import numpy as np
import torch

from fm.eval.features import normalize_hu
from fm.eval.seg import _starts
from fm.seg.data import lut_apply
from fm.seg.labels import GroupSpec


def dice_groups(pred: np.ndarray, gt: np.ndarray, K: int) -> np.ndarray:
    """pred/gt 為群組 index 陣列（0=背景）；回傳 [K]（群組 1..K）；兩者皆缺席 -> nan。"""
    out = np.full(K, np.nan)
    for g in range(1, K + 1):
        p, t = pred == g, gt == g
        s = p.sum() + t.sum()
        if s:
            out[g - 1] = 2.0 * (p & t).sum() / s
    return out


@torch.no_grad()
def sliding_window_groups(model, vol: np.ndarray, spec: GroupSpec, device, crop=128, overlap=0.5, batch=2) -> np.ndarray:
    """滑動視窗，累加『群組機率』（G·softmax，K+1 通道，遠小於葉類數）後 argmax。回傳群組 index (X,Y,Z)。"""
    G = torch.from_numpy(spec.G).to(device)                      # [K+1, C]
    step = max(1, int(crop * (1 - overlap)))
    pad = [max(0, crop - s) for s in vol.shape]
    v = np.pad(vol, [(0, p) for p in pad], constant_values=-1024) if any(pad) else vol
    X, Y, Z = v.shape
    acc = torch.zeros((G.shape[0], X, Y, Z), dtype=torch.float16, device=device)
    cnt = torch.zeros((X, Y, Z), dtype=torch.float16, device=device)
    coords = [(x, y, z) for x in _starts(X, crop, step) for y in _starts(Y, crop, step) for z in _starts(Z, crop, step)]
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]
        xb = torch.from_numpy(np.stack([normalize_hu(v[x:x + crop, y:y + crop, z:z + crop]) for x, y, z in cs]))[:, None]
        xb = xb.to(device).float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p = model(xb).float().softmax(1)
        m = torch.einsum("kc,bcdhw->bkdhw", G, p).half()
        for (x, y, z), mm in zip(cs, m):
            acc[:, x:x + crop, y:y + crop, z:z + crop] += mm
            cnt[x:x + crop, y:y + crop, z:z + crop] += 1
    pred = (acc / cnt.clamp(min=1)).argmax(0).cpu().numpy().astype(np.uint8)
    return pred[:vol.shape[0], :vol.shape[1], :vol.shape[2]]


def eval_case(model, ct_vol: np.ndarray, native_mask: np.ndarray, spec: GroupSpec, device, **kw) -> np.ndarray:
    pred = sliding_window_groups(model, ct_vol, spec, device, **kw)
    gt = lut_apply(native_mask, spec.lut)
    return dice_groups(pred, gt, spec.K)
