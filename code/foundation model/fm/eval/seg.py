"""分割探針：UNETR 式輕量解碼頭（吃 ViT 的 4 個中間層）、AMOS22 資料集、Dice、滑動視窗推論。

AMOS22 類別（原始值）-> 探針類別：1 脾 2 右腎 3 左腎 6 肝 10 胰（其餘併入背景）。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fm.data.cache import CacheVolume
from fm.eval.features import normalize_hu

AMOS_ORGANS = {1: "spleen", 2: "right_kidney", 3: "left_kidney", 6: "liver", 10: "pancreas"}
ORGAN_IDS = tuple(AMOS_ORGANS)   # 對應探針類別 1..5
ORGAN_NAMES = [AMOS_ORGANS[i] for i in ORGAN_IDS]
SKIP_LAYERS = (3, 6, 9, 12)


def remap_labels(m: np.ndarray, ids=ORGAN_IDS) -> np.ndarray:
    """原始標註值 -> 0..len(ids)（0 背景）。"""
    out = np.zeros(m.shape, np.uint8)
    for k, i in enumerate(ids, 1):
        out[m == i] = k
    return out


def _block(cin, cout):
    return nn.Sequential(nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout, affine=True),
                         nn.LeakyReLU(0.01, inplace=True),
                         nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout, affine=True),
                         nn.LeakyReLU(0.01, inplace=True))


class _Up(nn.Module):
    def __init__(self, cin, cout, factor):
        super().__init__()
        self.up = nn.ConvTranspose3d(cin, cout, factor, stride=factor) if factor > 1 else nn.Conv3d(cin, cout, 1)

    def forward(self, x):
        return self.up(x)


class UNETRHead(nn.Module):
    """token 網格 [B,C,g,g,g]（g=img/patch）的 4 個層 -> 全解析度 logits。img/patch 比需為 2 的冪（128/16=8）。
    解碼：z12 上採樣 x2 與 z9 的投影相加 -> block；再 x2 與 z6；再 x2 與 z3；最後 x2 與輸入 stem（全解析度 3x3x3 卷積）。"""

    def __init__(self, in_dim=768, n_classes=6, ch=(256, 128, 64, 32), stem=True):
        super().__init__()
        c1, c2, c3, c4 = ch
        self.proj = nn.ModuleList([nn.Conv3d(in_dim, c, 1) for c in (c1, c2, c3)])   # z9,z6,z3 -> 該層解析度通道
        self.up1 = _Up(in_dim, c1, 2); self.b1 = _block(c1, c1)       # 16^3
        self.up2 = _Up(c1, c2, 2); self.b2 = _block(c2, c2)           # 32^3
        self.up3 = _Up(c2, c3, 2); self.b3 = _block(c3, c3)           # 64^3
        self.up4 = _Up(c3, c4, 2); self.b4 = _block(c4, c4)           # 128^3
        self.sk = nn.ModuleList([_Up(c1, c1, 2), _Up(c2, c2, 4), _Up(c3, c3, 8)])
        self.stem = nn.Sequential(nn.Conv3d(1, c4, 3, padding=1, bias=False), nn.InstanceNorm3d(c4, affine=True),
                                  nn.LeakyReLU(0.01, inplace=True)) if stem else None
        self.out = nn.Conv3d(c4, n_classes, 1)

    def forward(self, feats, x):
        """feats: [z3, z6, z9, z12]（各 [B,C,g,g,g]）；x: 輸入影像 [B,1,D,H,W]。"""
        z3, z6, z9, z12 = feats
        d = self.b1(self.up1(z12) + self.sk[0](self.proj[0](z9)))
        d = self.b2(self.up2(d) + self.sk[1](self.proj[1](z6)))
        d = self.b3(self.up3(d) + self.sk[2](self.proj[2](z3)))
        d = self.up4(d)
        if self.stem is not None:
            d = d + self.stem(x)
        return self.out(self.b4(d))


class SegModel(nn.Module):
    def __init__(self, encoder, n_classes=len(ORGAN_IDS) + 1, freeze=True):
        super().__init__()
        self.encoder = encoder
        self.freeze = freeze
        self.head = UNETRHead(encoder.cfg.dim, n_classes)
        if freeze:
            for p in self.encoder.parameters():
                p.requires_grad_(False)

    def feats(self, x):
        ctx = torch.no_grad() if self.freeze else torch.enable_grad()
        with ctx:
            f, final = self.encoder.forward_features(x, out_indices=SKIP_LAYERS[:3], to_grid=False)
        grid = tuple(i // p for i, p in zip(x.shape[2:], self.encoder.cfg.patch_size))
        g = [t.transpose(1, 2).reshape(t.shape[0], -1, *grid) for t in f]
        g.append(final.transpose(1, 2).reshape(final.shape[0], -1, *grid))
        k = 16 // self.encoder.cfg.patch_size[0]  # patch<16 的編碼器：平均池化回 stride-16 網格，讓解碼頭與基準可比
        if k > 1:
            g = [torch.nn.functional.avg_pool3d(t, k) for t in g]
        return g

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.encoder.eval()
        return self

    def forward(self, x):
        return self.head(self.feats(x), x)


def dice_per_class(pred: torch.Tensor | np.ndarray, gt, n_classes: int):
    """pred/gt 為整數標籤陣列；回傳 [n_classes-1]（略過背景）；該類在 gt 與 pred 皆缺席 -> nan。"""
    pred, gt = np.asarray(pred), np.asarray(gt)
    out = []
    for c in range(1, n_classes):
        p, g = pred == c, gt == c
        s = p.sum() + g.sum()
        out.append(np.nan if s == 0 else 2.0 * (p & g).sum() / s)
    return np.array(out)


def soft_dice_loss(logits, target, n_classes, eps=1e-5):
    prob = logits.float().softmax(1)
    oh = F.one_hot(target.long(), n_classes).permute(0, 4, 1, 2, 3).float()
    dims = (0, 2, 3, 4)
    inter = (prob * oh).sum(dims)
    den = prob.sum(dims) + oh.sum(dims)
    return 1.0 - ((2 * inter + eps) / (den + eps))[1:].mean()


class AmosCropDS(torch.utils.data.Dataset):
    """每次 __getitem__ 取一個 128^3 crop（p_fg 機率以隨機器官體素為中心，否則均勻隨機）。"""

    def __init__(self, items, crop=128, n_samples=10000, p_fg=0.67, seed=0, flip=True):
        self.items, self.crop, self.n, self.p_fg, self.seed, self.flip = items, crop, n_samples, p_fg, seed, flip
        self._cache, self._fg = {}, {}

    def __len__(self):
        return self.n

    def _vols(self, k):
        if k not in self._cache:
            ct, mk = self.items[k]
            self._cache[k] = (CacheVolume(ct), CacheVolume(mk))
        return self._cache[k]

    def _pts(self, k, mk):
        if k not in self._fg:
            pts = np.argwhere(np.isin(mk.read_all(), ORGAN_IDS))
            if len(pts) > 20000:
                pts = pts[np.random.default_rng(k).choice(len(pts), 20000, replace=False)]
            self._fg[k] = pts
        return self._fg[k]

    def __getitem__(self, i):
        torch.set_num_threads(1)
        rng = np.random.default_rng((self.seed, i, torch.utils.data.get_worker_info().id if torch.utils.data.get_worker_info() else 0))
        k = int(rng.integers(len(self.items)))
        ct, mk = self._vols(k)
        c = self.crop
        shape = ct.shape
        start = None
        if rng.random() < self.p_fg:
            # 以低解析度掃一次找器官體素：讀整個 mask（AMOS 約 1.5 mm 下數十 MB，已是壓縮快取）
            pts = self._pts(k, mk)
            if len(pts):
                ctr = pts[int(rng.integers(len(pts)))]
                start = [int(np.clip(ctr[a] - c // 2 + rng.integers(-c // 4, c // 4 + 1), min(0, shape[a] - c),
                                     max(0, shape[a] - c))) for a in range(3)]
        if start is None:
            start = [int(rng.integers(min(0, shape[a] - c), max(0, shape[a] - c) + 1)) for a in range(3)]
        img = ct.read_crop(start, (c,) * 3, pad_value=-1024)
        lab = remap_labels(mk.read_crop(start, (c,) * 3, pad_value=0))
        if self.flip:
            for ax in range(3):
                if rng.random() < 0.5:
                    img, lab = np.flip(img, ax), np.flip(lab, ax)
        x = torch.from_numpy(normalize_hu(np.ascontiguousarray(img)))[None]
        return x, torch.from_numpy(np.ascontiguousarray(lab))


def _starts(size, crop, step):
    if size <= crop:
        return [size - crop]
    s = list(range(0, size - crop + 1, step))
    if s[-1] != size - crop:
        s.append(size - crop)
    return s


@torch.no_grad()
def sliding_window(model, vol: np.ndarray, device, crop=128, overlap=0.5, batch=4, n_classes=6):
    """vol int16 (X,Y,Z)。回傳整數預測 (X,Y,Z)。高斯加權省略，用均勻權重平均 softmax。"""
    step = max(1, int(crop * (1 - overlap)))
    pad = [max(0, crop - s) for s in vol.shape]
    v = np.pad(vol, [(0, p) for p in pad], constant_values=-1024) if any(pad) else vol
    X, Y, Z = v.shape
    acc = torch.zeros((n_classes, X, Y, Z), dtype=torch.float16, device=device)
    cnt = torch.zeros((X, Y, Z), dtype=torch.float16, device=device)
    coords = [(x, y, z) for x in _starts(X, crop, step) for y in _starts(Y, crop, step) for z in _starts(Z, crop, step)]
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]
        xb = torch.from_numpy(np.stack([normalize_hu(v[x:x + crop, y:y + crop, z:z + crop]) for x, y, z in cs]))[:, None].to(device).float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p = model(xb).float().softmax(1).half()
        for (x, y, z), pp in zip(cs, p):
            acc[:, x:x + crop, y:y + crop, z:z + crop] += pp
            cnt[x:x + crop, y:y + crop, z:z + crop] += 1
    pred = (acc / cnt.clamp(min=1)).argmax(0).cpu().numpy().astype(np.uint8)
    return pred[:vol.shape[0], :vol.shape[1], :vol.shape[2]]


def label_to_cache_grid(raw: np.ndarray, affine: np.ndarray, target=(1.5, 1.5, 1.5)) -> np.ndarray:
    """標註（檔案原軸序）-> RAS -> 最近鄰重採樣到 target；與 preprocess.preprocess_array 對影像的處理同格點（label 不插值）。"""
    from fm.data.preprocess import resample, to_ras
    ras, a = to_ras(np.asarray(raw), affine)
    sp = tuple(float(np.linalg.norm(a[:3, i])) for i in range(3))
    if all(abs(s - t) < 1e-4 for s, t in zip(sp, target)):
        return np.ascontiguousarray(ras)
    return resample(ras, sp, target, order=0)
