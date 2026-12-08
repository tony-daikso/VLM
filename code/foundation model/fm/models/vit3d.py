"""3D ViT 編碼器（自寫，SDPA/FlashAttention 後端，pre-norm，GELU MLP）。

- patch embedding：Conv3d，patch 可為 int 或 (pd, ph, pw)；128^3 + 16^3 -> 8x8x8 = 512 token。
- 位置編碼：3D 正弦（固定，可對任意 grid 尺寸現算）或可學習（固定 grid，需 interpolate）。
- 多尺度中間層特徵：`forward_features(x, out_indices=(3, 6, 9, 12))`（1-based 層序）。
- token 序列順序為 (d, h, w) 展平，與 `patchify` 一致。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# 名稱 -> (dim, depth, heads)
VIT_SPECS = {
    "vit_t": (192, 12, 3),   # 僅供測試/煙霧測試
    "vit_s": (384, 12, 6),
    "vit_b": (768, 12, 12),
    "vit_l": (1024, 24, 16),
}


def to_3tuple(v) -> tuple[int, int, int]:
    if isinstance(v, int):
        return (v, v, v)
    v = tuple(int(i) for i in v)
    assert len(v) == 3
    return v


@dataclass
class ViT3DConfig:
    name: str = "vit_b"
    img_size: tuple = (128, 128, 128)
    patch_size: tuple = (16, 16, 16)
    in_chans: int = 1
    dim: int | None = None       # None -> 由 name 決定
    depth: int | None = None
    heads: int | None = None
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    pos_embed: str = "sincos"    # "sincos" | "learned"
    drop_path: float = 0.0
    use_checkpoint: bool = False  # activation checkpointing

    def resolved(self) -> "ViT3DConfig":
        d, dp, h = VIT_SPECS[self.name]
        c = ViT3DConfig(**asdict(self))
        c.dim = self.dim or d
        c.depth = self.depth or dp
        c.heads = self.heads or h
        c.img_size = to_3tuple(self.img_size)
        c.patch_size = to_3tuple(self.patch_size)
        return c


def build_sincos_pos_embed_3d(dim: int, grid: Sequence[int], device=None, dtype=torch.float32) -> torch.Tensor:
    """3D 正弦位置編碼，回傳 [prod(grid), dim]。dim 切成三份（每份取偶數），餘數補 0。"""
    gd, gh, gw = grid
    d_axis = 2 * (dim // 6)
    assert d_axis > 0, "dim 太小"

    def axis_embed(n: int) -> torch.Tensor:
        pos = torch.arange(n, dtype=torch.float32, device=device)
        omega = torch.arange(d_axis // 2, dtype=torch.float32, device=device) / (d_axis / 2.0)
        omega = 1.0 / (10000 ** omega)
        out = pos[:, None] * omega[None]
        return torch.cat([out.sin(), out.cos()], dim=1)  # [n, d_axis]

    ed, eh, ew = axis_embed(gd), axis_embed(gh), axis_embed(gw)
    emb = torch.cat([
        ed[:, None, None, :].expand(gd, gh, gw, d_axis),
        eh[None, :, None, :].expand(gd, gh, gw, d_axis),
        ew[None, None, :, :].expand(gd, gh, gw, d_axis),
    ], dim=-1).reshape(gd * gh * gw, 3 * d_axis)
    if emb.shape[1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[1]))
    return emb.to(dtype)


class PatchEmbed3D(nn.Module):
    def __init__(self, patch_size, in_chans: int, dim: int):
        super().__init__()
        self.patch_size = to_3tuple(patch_size)
        self.proj = nn.Conv3d(in_chans, dim, kernel_size=self.patch_size, stride=self.patch_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        x = self.proj(x)  # [B, C, gd, gh, gw]
        grid = tuple(x.shape[2:])
        return x.flatten(2).transpose(1, 2), grid  # [B, N, C]


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, qkv_bias: bool = True):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)  # CUDA bf16/fp16 時走 FlashAttention 後端
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Mlp(nn.Module):
    def __init__(self, dim: int, ratio: float):
        super().__init__()
        h = int(dim * ratio)
        self.fc1, self.act, self.fc2 = nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class DropPath(nn.Module):
    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1 - self.p
        mask = x.new_empty(x.shape[0], *([1] * (x.ndim - 1))).bernoulli_(keep)
        return x * mask / keep


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0, qkv_bias=True, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads, qkv_bias)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, mlp_ratio)
        self.dp = DropPath(drop_path)

    def forward(self, x):
        x = x + self.dp(self.attn(self.norm1(x)))
        return x + self.dp(self.mlp(self.norm2(x)))


class ViT3D(nn.Module):
    """3D ViT 編碼器。無 cls token；全域特徵請對 token 做平均。"""

    def __init__(self, cfg: ViT3DConfig):
        super().__init__()
        cfg = cfg.resolved()
        self.cfg = cfg
        self.patch_embed = PatchEmbed3D(cfg.patch_size, cfg.in_chans, cfg.dim)
        self.grid_size = tuple(i // p for i, p in zip(cfg.img_size, cfg.patch_size))
        n = math.prod(self.grid_size)
        if cfg.pos_embed == "learned":
            self.pos_embed = nn.Parameter(torch.zeros(1, n, cfg.dim))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        else:
            self.register_buffer("pos_embed", build_sincos_pos_embed_3d(cfg.dim, self.grid_size)[None], persistent=False)
        dpr = torch.linspace(0, cfg.drop_path, cfg.depth).tolist()
        self.blocks = nn.ModuleList(
            [Block(cfg.dim, cfg.heads, cfg.mlp_ratio, cfg.qkv_bias, dpr[i]) for i in range(cfg.depth)])
        self.norm = nn.LayerNorm(cfg.dim, eps=1e-6)
        self.apply(self._init)
        w = self.patch_embed.proj.weight
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def get_pos_embed(self, grid: Sequence[int]) -> torch.Tensor:
        """回傳 [1, N, C]。grid 與訓練不同時：sincos 現算；learned 以三線性插值。"""
        grid = tuple(grid)
        if grid == self.grid_size:
            return self.pos_embed
        if self.cfg.pos_embed == "sincos":
            return build_sincos_pos_embed_3d(self.cfg.dim, grid, device=self.pos_embed.device,
                                             dtype=self.pos_embed.dtype)[None]
        pe = self.pos_embed.reshape(1, *self.grid_size, -1).permute(0, 4, 1, 2, 3)
        pe = F.interpolate(pe, size=grid, mode="trilinear", align_corners=False)
        return pe.permute(0, 2, 3, 4, 1).reshape(1, math.prod(grid), -1)

    def _run_block(self, blk, x):
        if self.cfg.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(blk, x, use_reentrant=False)
        return blk(x)

    def embed(self, x: torch.Tensor, ids_keep: torch.Tensor | None = None):
        """patch embed + pos；ids_keep [B, K] 指定只保留的 token（MAE 用）。回傳 (tokens, grid)。"""
        tok, grid = self.patch_embed(x)
        tok = tok + self.get_pos_embed(grid).to(tok.dtype)
        if ids_keep is not None:
            tok = torch.gather(tok, 1, ids_keep[..., None].expand(-1, -1, tok.shape[-1]))
        return tok, grid

    def forward(self, x: torch.Tensor, ids_keep: torch.Tensor | None = None) -> torch.Tensor:
        """x [B,C,D,H,W] -> token [B, N(或 K), dim]（已過最後 LayerNorm）。"""
        tok, _ = self.embed(x, ids_keep)
        for blk in self.blocks:
            tok = self._run_block(blk, tok)
        return self.norm(tok)

    def forward_features(self, x: torch.Tensor, out_indices: Sequence[int] = (3, 6, 9, 12),
                         to_grid: bool = False):
        """多尺度中間層特徵（供分割解碼器 skip）。out_indices 為 1-based 層序（超過 depth 者報錯）。

        回傳 (feats, final)：feats 為 list，每項 [B,N,C]（to_grid=True 則 [B,C,gd,gh,gw]，未過 norm）；
        final 為最後 LayerNorm 後的 token。
        """
        assert all(1 <= i <= self.cfg.depth for i in out_indices), f"out_indices 超出 depth={self.cfg.depth}"
        want = set(out_indices)
        tok, grid = self.embed(x)
        feats = {}
        for i, blk in enumerate(self.blocks, 1):
            tok = self._run_block(blk, tok)
            if i in want:
                feats[i] = tok
        out = [feats[i] for i in out_indices]
        if to_grid:
            out = [f.transpose(1, 2).reshape(f.shape[0], -1, *grid) for f in out]
        return out, self.norm(tok)


def patchify(x: torch.Tensor, patch_size) -> torch.Tensor:
    """[B,C,D,H,W] -> [B, N, pd*ph*pw*C]，N 順序 (d,h,w)，與 PatchEmbed3D 展平一致。"""
    pd, ph, pw = to_3tuple(patch_size)
    B, C, D, H, W = x.shape
    gd, gh, gw = D // pd, H // ph, W // pw
    x = x.reshape(B, C, gd, pd, gh, ph, gw, pw).permute(0, 2, 4, 6, 3, 5, 7, 1)
    return x.reshape(B, gd * gh * gw, pd * ph * pw * C)


def unpatchify(p: torch.Tensor, patch_size, grid, in_chans: int = 1) -> torch.Tensor:
    pd, ph, pw = to_3tuple(patch_size)
    gd, gh, gw = grid
    B = p.shape[0]
    x = p.reshape(B, gd, gh, gw, pd, ph, pw, in_chans).permute(0, 7, 1, 4, 2, 5, 3, 6)
    return x.reshape(B, in_chans, gd * pd, gh * ph, gw * pw)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
