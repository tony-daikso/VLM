"""M3 分割解碼頭與完整分割網路（編碼器 + 頭）。不修改 `fm.models.vit3d` 與 `fm.eval.seg`。

三種頭（`kind`）
- linear：只用最後層 token 的 1x1x1 卷積 + 三線性上採樣。小結構完全受限於 token 解析度（patch 16 @1.5 mm = 24 mm），僅作下界。
- unetr：ViT 中間層（z3/z6/z9）與最後層，逐級 x2 轉置卷積解碼（同 fm.eval.seg 的設計，泛化到任意 2 的冪 patch 與類別數）。
  所有 skip 都來自同一個 1/patch 解析度的 token 網格，高頻細節只靠最後的全解析度 stem。
- hybrid（建議）：unetr + 輕量 CNN 金字塔（對原影像做 1/1、1/2、1/4、1/8 的卷積特徵），在每個解碼層級 concat。
  這讓 1.5–6 mm 的小結構（結節、小血管、肋骨）有真正的高解析度路徑，ViT 只負責語意/長距離脈絡。
輸出一律是 logits [B, n_classes, D, H, W]（n_classes = 葉類 + 背景，softmax 互斥；階層與部分標註由 loss 處理）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from fm.models.vit3d import ViT3D, ViT3DConfig


def _conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout, affine=True),
                         nn.LeakyReLU(0.01, inplace=True),
                         nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout, affine=True),
                         nn.LeakyReLU(0.01, inplace=True))


def _up(cin: int, cout: int, factor: int) -> nn.Module:
    return nn.ConvTranspose3d(cin, cout, factor, stride=factor) if factor > 1 else nn.Conv3d(cin, cout, 1)


@dataclass
class SegHeadConfig:
    kind: str = "hybrid"                 # linear | unetr | hybrid
    in_dim: int = 768
    n_classes: int = 131
    patch: int = 16                      # 各軸相同的 2 的冪
    dec_ch: tuple = (256, 128, 64, 32)   # 長度 = log2(patch)，由低解析度到高解析度
    cnn_ch: tuple = (16, 32, 64, 128)    # hybrid：由 1/1 到 1/2^(L-1) 的 CNN 通道
    stem: bool = True                    # unetr：最後一級加全解析度 3x3x3 stem

    @property
    def levels(self) -> int:
        return int(round(math.log2(self.patch)))

    def validate(self):
        assert 2 ** self.levels == self.patch, "patch 需為 2 的冪"
        assert len(self.dec_ch) == self.levels, f"dec_ch 長度需為 {self.levels}"
        if self.kind == "hybrid":
            assert len(self.cnn_ch) == self.levels


class LinearHead(nn.Module):
    def __init__(self, cfg: SegHeadConfig):
        super().__init__()
        self.cfg = cfg
        self.out = nn.Conv3d(cfg.in_dim, cfg.n_classes, 1)

    def forward(self, feats, x):
        y = self.out(feats[-1])
        return F.interpolate(y, size=x.shape[2:], mode="trilinear", align_corners=False)


class DecoderHead(nn.Module):
    """unetr / hybrid。feats = [..., z_skip(淺->深), z_final]，每個 [B,C,g,g,g]；x 為輸入影像。"""

    def __init__(self, cfg: SegHeadConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        L = cfg.levels
        self.hybrid = cfg.kind == "hybrid"
        ch = cfg.dec_ch
        # ViT skip（level 1..L-1 各一個，來自 feats 由深到淺），先 1x1 投影再轉置卷積到該級解析度
        self.vproj = nn.ModuleList([nn.Conv3d(cfg.in_dim, ch[i], 1) for i in range(L - 1)])
        self.vup = nn.ModuleList([_up(ch[i], ch[i], 2 ** (i + 1)) for i in range(L - 1)])
        self.ups = nn.ModuleList()
        self.blocks = nn.ModuleList()
        prev = cfg.in_dim
        for i in range(L):
            self.ups.append(_up(prev, ch[i], 2))
            cin = ch[i] + (cfg.cnn_ch[L - 1 - i] if self.hybrid else 0)
            self.blocks.append(_conv_block(cin, ch[i]))
            prev = ch[i]
        if self.hybrid:
            self.enc = nn.ModuleList()
            c_prev = 1
            for j in range(L):   # j=0: 1/1, j=1: 1/2, ...
                stride_in = nn.Identity() if j == 0 else nn.MaxPool3d(2)
                self.enc.append(nn.Sequential(stride_in, _conv_block(c_prev, cfg.cnn_ch[j])))
                c_prev = cfg.cnn_ch[j]
            self.stem = None
        else:
            self.stem = (nn.Sequential(nn.Conv3d(1, ch[-1], 3, padding=1, bias=False),
                                       nn.InstanceNorm3d(ch[-1], affine=True), nn.LeakyReLU(0.01, inplace=True))
                         if cfg.stem else None)
        self.out = nn.Conv3d(ch[-1], cfg.n_classes, 1)

    def forward(self, feats, x):
        L = self.cfg.levels
        final = feats[-1]
        skips = list(reversed(feats[:-1]))[:L - 1]     # 深 -> 淺
        cnn = []
        if self.hybrid:
            h = x
            for e in self.enc:
                h = e(h); cnn.append(h)                # cnn[j]：1/2^j
        d = final
        for i in range(L):
            d = self.ups[i](d)
            if i < L - 1:
                d = d + self.vup[i](self.vproj[i](skips[i]))
            if self.hybrid:
                d = torch.cat([d, cnn[L - 1 - i]], 1)
            elif i == L - 1 and self.stem is not None:
                d = d + self.stem(x)
            d = self.blocks[i](d)
        return self.out(d)


def build_head(cfg: SegHeadConfig) -> nn.Module:
    cfg.validate() if cfg.kind != "linear" else None
    return LinearHead(cfg) if cfg.kind == "linear" else DecoderHead(cfg)


def resize_patch_embed(enc: ViT3D, new_patch: int) -> ViT3D:
    """把 patch 16 的編碼器改成較小 patch（如 8）：patch-embed 核以三線性插值縮小並乘 (p/p')^3 保持平滑訊號響應；
    其餘權重不變，位置編碼為 sincos（依新網格現算）。這是近似轉換（非 FlexiViT 的 PI-resize），必須微調才能用。"""
    cfg = enc.cfg
    new = ViT3DConfig(name=cfg.name, img_size=cfg.img_size, patch_size=(new_patch,) * 3, in_chans=cfg.in_chans,
                      dim=cfg.dim, depth=cfg.depth, heads=cfg.heads, mlp_ratio=cfg.mlp_ratio, qkv_bias=cfg.qkv_bias,
                      pos_embed="sincos", drop_path=cfg.drop_path, use_checkpoint=cfg.use_checkpoint)
    out = ViT3D(new)
    sd = {k: v for k, v in enc.state_dict().items() if not k.startswith("patch_embed.")}
    missing = out.load_state_dict(sd, strict=False)
    assert all(k.startswith("patch_embed.") for k in missing.missing_keys), missing
    w = enc.patch_embed.proj.weight.data
    scale = (cfg.patch_size[0] / new_patch) ** 3
    w2 = F.interpolate(w, size=(new_patch,) * 3, mode="trilinear", align_corners=False) * scale
    out.patch_embed.proj.weight.data.copy_(w2)
    out.patch_embed.proj.bias.data.copy_(enc.patch_embed.proj.bias.data)
    return out


class SegNet(nn.Module):
    """編碼器 + 分割頭。skip_layers 為 ViT 1-based 層序（淺->深），最後一個 token 取 norm 後輸出。"""

    def __init__(self, encoder: ViT3D, head_cfg: SegHeadConfig, skip_layers=(3, 6, 9), freeze: bool = False,
                 grad_ckpt: bool = False):
        super().__init__()
        self.encoder = encoder
        head_cfg.in_dim = encoder.cfg.dim
        head_cfg.patch = encoder.cfg.patch_size[0]
        n_skip = head_cfg.levels - 1
        self.skip_layers = tuple(skip_layers)[-n_skip:] if n_skip > 0 else ()
        self.head = build_head(head_cfg)
        self.freeze = freeze
        if freeze:
            for p in encoder.parameters():
                p.requires_grad_(False)
        if grad_ckpt:
            encoder.cfg.use_checkpoint = True

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.encoder.eval()
        return self

    def encode(self, x):
        ctx = torch.no_grad() if self.freeze else torch.enable_grad()
        with ctx:
            f, final = self.encoder.forward_features(x, out_indices=self.skip_layers, to_grid=True) \
                if self.skip_layers else ([], self.encoder(x))
            grid = tuple(i // p for i, p in zip(x.shape[2:], self.encoder.cfg.patch_size))
            final = final.transpose(1, 2).reshape(final.shape[0], -1, *grid)
        return list(f) + [final]

    def forward(self, x):
        return self.head(self.encode(x), x)

    def param_groups(self, lr: float, enc_lr_mult: float = 0.1, layer_decay: float = 0.9, wd: float = 1e-2):
        """頭 lr；編碼器 lr = lr*enc_lr_mult，並依層深做 layer-wise decay（淺層更小；patch_embed 最小）。
        bias/norm 不做 weight decay。"""
        groups = [{"params": [p for p in self.head.parameters()], "lr": lr, "weight_decay": wd, "name": "head"}]
        if self.freeze:
            return groups
        depth = self.encoder.cfg.depth
        def lid(n):
            if n.startswith("patch_embed"):
                return 0
            if n.startswith("blocks."):
                return int(n.split(".")[1]) + 1
            return depth + 1
        buckets = {}
        for n, p in self.encoder.named_parameters():
            nd = p.ndim <= 1 or n.endswith(".bias")
            buckets.setdefault((lid(n), nd), []).append(p)
        for (l, nd), ps in sorted(buckets.items()):
            groups.append({"params": ps, "lr": lr * enc_lr_mult * layer_decay ** (depth + 1 - l),
                           "weight_decay": 0.0 if nd else wd, "name": f"enc_l{l}{'_nd' if nd else ''}"})
        return groups
