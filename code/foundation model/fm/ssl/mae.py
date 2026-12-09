"""3D MAE：encoder 只處理可見 token，輕量 decoder 重建被遮罩 patch 的體素值。"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.utils.checkpoint

from fm.models.vit3d import (Block, ViT3D, ViT3DConfig, build_sincos_pos_embed_3d, patchify, unpatchify,
                             to_3tuple)


class MAE3D(nn.Module):
    def __init__(self, enc_cfg: ViT3DConfig, mask_ratio: float = 0.75, decoder_dim: int = 512,
                 decoder_depth: int = 4, decoder_heads: int = 16, norm_pix_loss: bool = False,
                 decoder_checkpoint: bool = False, grad_loss_weight: float = 0.0,
                 norm_pix_eps: float = 1e-6):
        super().__init__()
        self.grad_loss_weight = grad_loss_weight  # >0：加入 patch 內 3D 有限差分（邊緣／高頻）重建損失；預設 0＝行為不變
        self.norm_pix_eps = norm_pix_eps
        self.encoder = ViT3D(enc_cfg)
        c = self.encoder.cfg
        self.mask_ratio = mask_ratio
        self.norm_pix_loss = norm_pix_loss
        self.patch_size = c.patch_size
        self.in_chans = c.in_chans
        self.decoder_dim = decoder_dim
        self.decoder_embed = nn.Linear(c.dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.decoder_blocks = nn.ModuleList([Block(decoder_dim, decoder_heads, 4.0) for _ in range(decoder_depth)])
        self.decoder_norm = nn.LayerNorm(decoder_dim, eps=1e-6)
        pvox = math.prod(c.patch_size) * c.in_chans
        self.decoder_pred = nn.Linear(decoder_dim, pvox)
        self.decoder_checkpoint = decoder_checkpoint
        self.encoder._init(self.decoder_embed)
        for m in (*self.decoder_blocks, self.decoder_norm, self.decoder_pred):
            m.apply(self.encoder._init)

    # ---- 遮罩 ----
    def random_masking(self, B: int, N: int, device, generator: torch.Generator | None = None):
        """回傳 ids_keep [B,K]、ids_restore [B,N]、mask [B,N]（1=被遮罩）。"""
        K = max(1, int(round(N * (1 - self.mask_ratio))))
        noise = torch.rand(B, N, device=device, generator=generator)
        ids_shuffle = noise.argsort(dim=1)
        ids_restore = ids_shuffle.argsort(dim=1)
        ids_keep = ids_shuffle[:, :K]
        mask = torch.ones(B, N, device=device)
        mask[:, :K] = 0
        mask = torch.gather(mask, 1, ids_restore)
        return ids_keep, ids_restore, mask

    def forward_decoder(self, lat: torch.Tensor, ids_restore: torch.Tensor, grid) -> torch.Tensor:
        x = self.decoder_embed(lat)
        B, K, D = x.shape
        N = ids_restore.shape[1]
        full = torch.cat([x, self.mask_token.to(x.dtype).expand(B, N - K, -1)], dim=1)
        full = torch.gather(full, 1, ids_restore[..., None].expand(-1, -1, D))  # 還原順序
        pe = build_sincos_pos_embed_3d(self.decoder_dim, grid, device=x.device, dtype=x.dtype)[None]
        full = full + pe
        for blk in self.decoder_blocks:
            if self.decoder_checkpoint and self.training and torch.is_grad_enabled():
                full = torch.utils.checkpoint.checkpoint(blk, full, use_reentrant=False)
            else:
                full = blk(full)
        return self.decoder_pred(self.decoder_norm(full))  # [B,N,pvox]

    def forward(self, x: torch.Tensor, generator: torch.Generator | None = None):
        """x [B,C,D,H,W]（[-1,1] 視窗化 HU）-> (loss, pred [B,N,pvox], mask [B,N])。
        pred 為 normalize 後的目標空間（norm_pix_loss=True 時為 per-patch 標準化值）。"""
        tok, grid = self.encoder.patch_embed(x)
        B, N, _ = tok.shape
        ids_keep, ids_restore, mask = self.random_masking(B, N, x.device, generator)
        tok = tok + self.encoder.get_pos_embed(grid).to(tok.dtype)
        tok = torch.gather(tok, 1, ids_keep[..., None].expand(-1, -1, tok.shape[-1]))
        for blk in self.encoder.blocks:
            tok = self.encoder._run_block(blk, tok)
        lat = self.encoder.norm(tok)
        pred = self.forward_decoder(lat, ids_restore, grid)

        target = patchify(x, self.patch_size).to(pred.dtype)
        if self.norm_pix_loss:
            mu = target.mean(-1, keepdim=True)
            var = target.var(-1, keepdim=True)
            target = (target - mu) / (var + self.norm_pix_eps).sqrt()
        loss = ((pred.float() - target.float()) ** 2).mean(-1)  # [B,N]
        if self.grad_loss_weight > 0:
            loss = loss + self.grad_loss_weight * self._grad_mse(pred.float(), target.float())
        loss = (loss * mask).sum() / mask.sum().clamp(min=1)
        return loss, pred, mask

    def _grad_mse(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """patch 內三軸一階差分的 MSE，回傳 [B,N]（不跨 patch，避免需要鄰居資訊）。"""
        pd, ph, pw = self.patch_size
        shp = (*pred.shape[:2], pd, ph, pw, self.in_chans)
        d = (pred - target).reshape(shp)  # 差分為線性，diff(pred)-diff(target)=diff(pred-target)
        out = 0.0
        for ax in (2, 3, 4):
            g = d.narrow(ax, 1, d.shape[ax] - 1) - d.narrow(ax, 0, d.shape[ax] - 1)
            out = out + (g ** 2).mean(dim=(2, 3, 4, 5))
        return out / 3

    def reconstruct(self, pred: torch.Tensor, grid) -> torch.Tensor:
        return unpatchify(pred, self.patch_size, grid, self.in_chans)


def build_mae_from_config(cfg: dict | str | Path) -> MAE3D:
    """cfg 為 dict 或 yaml 路徑。格式見 configs/model/vit_b_mae.yaml。"""
    if not isinstance(cfg, dict):
        import yaml
        cfg = yaml.safe_load(Path(cfg).read_text())
    e = dict(cfg["encoder"])
    for k in ("img_size", "patch_size"):
        if k in e:
            e[k] = to_3tuple(e[k])
    m = dict(cfg.get("mae", {}))
    return MAE3D(ViT3DConfig(**e), **m)
