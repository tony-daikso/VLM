"""下游驗證用的編碼器載入。

spec 格式：
  - "random:<seed>"：同架構（預設 ViT-B、128^3、patch 16^3、sincos）隨機初始化（torch.manual_seed(seed)，可重現）
  - 檔案路徑：train_mae.py 的 save_encoder 輸出（{"encoder": state_dict, "encoder_cfg": dict, ...}）；
    也接受完整 ckpt_*.pt（{"model": MAE state_dict}，取 encoder. 前綴）。
"""
from __future__ import annotations

import os

import torch

from fm.models.vit3d import ViT3D, ViT3DConfig, to_3tuple

DEFAULT_CFG = dict(name="vit_b", img_size=(128, 128, 128), patch_size=(16, 16, 16), in_chans=1,
                   pos_embed="sincos", drop_path=0.0)


def build_random_encoder(seed: int, cfg: dict | None = None) -> ViT3D:
    c = dict(DEFAULT_CFG)
    c.update(cfg or {})
    state = torch.random.get_rng_state()
    torch.manual_seed(int(seed))
    try:
        enc = ViT3D(ViT3DConfig(**c))
    finally:
        torch.random.set_rng_state(state)  # 不污染呼叫端的 RNG
    return enc


def _cfg_from_ckpt(d: dict) -> ViT3DConfig:
    ec = dict(d["encoder_cfg"])
    for k in ("img_size", "patch_size"):
        ec[k] = to_3tuple(ec[k])
    return ViT3DConfig(**ec)


def load_pretrained_encoder(path: str, map_location="cpu") -> ViT3D:
    d = torch.load(path, map_location=map_location, weights_only=False)
    if "encoder" in d:
        enc = ViT3D(_cfg_from_ckpt(d))
        enc.load_state_dict(d["encoder"])
        return enc
    if "model" in d:  # 完整 MAE ckpt
        sd = {k[len("encoder."):]: v for k, v in d["model"].items() if k.startswith("encoder.")}
        enc = ViT3D(ViT3DConfig(**DEFAULT_CFG))
        enc.load_state_dict(sd)
        return enc
    raise ValueError(f"unrecognized checkpoint format: {path}")


def load_encoder(spec: str, map_location="cpu") -> ViT3D:
    if spec.startswith("random:"):
        return build_random_encoder(int(spec.split(":", 1)[1]))
    if not os.path.exists(spec):
        raise FileNotFoundError(spec)
    return load_pretrained_encoder(spec, map_location)


def parse_encoder_args(items: list[str]) -> dict[str, str]:
    """["name=spec", ...] -> {name: spec}；不含 '=' 者以 spec 的 basename 當名稱。"""
    out = {}
    for it in items:
        if "=" in it:
            n, s = it.split("=", 1)
        else:
            n, s = os.path.basename(os.path.dirname(it)) or it, it
        out[n] = s
    return out
