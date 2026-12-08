#!/usr/bin/env python
"""MAE 重建視覺檢查：載入 checkpoint 與幾個 val crop，輸出「原圖／遮罩後／重建」三欄 PNG（軸向中間 slice，HU 視窗化）。

用法（登入節點 CPU 即可）：
  python scripts/viz_mae.py --ckpt _runs/pilot_vitb_20k/ckpt_step00001000.pt --n 4 --out _runs/pilot_vitb_20k/viz_step1000.png
  --no-ckpt 用隨機初始化權重（只驗證程式）；--paste 把可見 patch 貼回重建圖（標準 MAE 圖示）。
crop 值域為 [-1,1]（hu_window 線性映射），顯示時換回 HU 再套顯示視窗（--win，預設肺窗 -1000..400 以外請自訂）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch


def to_hu(x: np.ndarray, hu_window) -> np.ndarray:
    lo, hi = hu_window
    return (x + 1.0) / 2.0 * (hi - lo) + lo


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--no-ckpt", action="store_true")
    ap.add_argument("--config", default=str(ROOT / "configs/train/mae_vit_b.yaml"))
    ap.add_argument("--n", type=int, default=4, help="crop 數（跨資料集均勻挑）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--win", type=float, nargs=2, default=[-1000, 1000], help="顯示視窗（HU）min max")
    ap.add_argument("--paste", action="store_true", help="重建圖把可見 patch 貼回原值")
    ap.add_argument("--seed", type=int, default=4321)
    ap.add_argument("--set", nargs="+", action="extend", default=[])
    a = ap.parse_args(argv)

    import train_mae as T
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    cfg = T.load_config(a.config, a.set)
    cfg["data"]["val_volumes"] = a.n
    step = None
    model = T.build_model(cfg)
    if a.ckpt and not a.no_ckpt:
        st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        ccfg = (st.get("extra") or {}).get("cfg")
        if ccfg:
            cfg = T.load_config(a.config, a.set)  # 模型結構以 ckpt 內 cfg 為準
            cfg["model"] = ccfg["model"]
            cfg["data"]["crop"] = ccfg["data"]["crop"]
            cfg["data"]["val_volumes"] = a.n
            model = T.build_model(cfg)
        model.load_state_dict(st["model"])
        step = int(st["step"])
    model.eval()

    _, val_df, maps, info = T.load_pools(cfg)
    val_x, n_total = T.build_val_set(cfg, val_df, maps, 0, 1, torch.device("cpu"))
    if val_x is None:
        raise SystemExit("沒有可用的 val crop")
    idx = np.unique(np.linspace(0, len(val_x) - 1, min(a.n, len(val_x))).round().astype(int))
    x = val_x[idx].float()
    g = torch.Generator().manual_seed(a.seed)
    with torch.no_grad():
        loss, pred, mask = model(x, generator=g)
        patch = tuple(cfg["model"]["patch_size"])
        grid = tuple(s // p for s, p in zip(x.shape[2:], patch))
        recon = model.reconstruct(pred.float(), grid)            # [B,1,D,H,W]
        m = mask.reshape(x.shape[0], 1, *grid)
        for ax, p in enumerate(patch):
            m = m.repeat_interleave(p, dim=2 + ax)               # [B,1,D,H,W]，1=遮罩
    if a.paste:
        recon = torch.where(m > 0, recon, x)
    mse = ((recon - x) ** 2 * m).sum(dim=(1, 2, 3, 4)) / m.sum(dim=(1, 2, 3, 4)).clamp(min=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hw = cfg["data"]["hu_window"]
    zc = x.shape[2] // 2

    def disp(t):  # [D,H,W] -> 中間軸向 slice，HU 視窗化到 0..1
        s = to_hu(t[zc].numpy(), hw)
        return np.clip((s - a.win[0]) / (a.win[1] - a.win[0]), 0, 1)

    n = len(idx)
    fig, axs = plt.subplots(n, 3, figsize=(9, 3 * n), squeeze=False)
    for r in range(n):
        org = disp(x[r, 0])
        mk = org.copy()
        mm = m[r, 0, zc].numpy() > 0
        rgb = np.stack([mk] * 3, -1)
        rgb[mm] = 0.5 * rgb[mm] * 0 + np.array([0.35, 0.35, 0.35])   # 遮罩區塗灰
        rec = disp(recon[r, 0])
        for c, (im, ttl) in enumerate([(org, "original"), (rgb, "masked"), (rec, "reconstruction")]):
            ax = axs[r, c]
            ax.imshow(im, cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if r == 0:
                ax.set_title(ttl)
        axs[r, 2].text(2, 10, f"mask MSE {mse[r]:.4f}", color="yellow", fontsize=8)
    fig.suptitle(f"MAE recon step={step} mask {cfg['model']['mask_ratio']:.0%} window {a.win} HU"
                 f"{' (paste)' if a.paste else ''}  batch loss {float(loss):.4f}", fontsize=9)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print({"out": a.out, "step": step, "n": n, "loss": float(loss), "mask_mse": [round(float(v), 4) for v in mse]})


if __name__ == "__main__":
    main()
