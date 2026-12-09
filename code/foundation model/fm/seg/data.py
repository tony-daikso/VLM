"""分割訓練資料：讀 `.fmc` 影像 + 對齊後的原生 id mask（同樣是 `.fmc`、RAS、同格點），經資料集 LUT 轉成群組 index。

資料表（csv/parquet）欄位：uid, dataset, label_set（DATASETS 的鍵）, ct（.fmc 路徑）, mask（.fmc 路徑，原生 id）, split。
mask 必須已與 ct 同格點（由 `scripts/m3_build_masks.py` 用 `align.mask_to_ct_grid` 產生；形狀不符的樣本在建表時就剔除）。

增強：只做 crop 位置隨機與輕量強度擾動。**不做翻轉**：左右類別（kidney_left/right、肋骨、肺葉…）一翻就標籤錯置，
要做得先把群組 index 依左右互換，且肝/脾等不對稱器官會變成不真實解剖，風險大於收益。
（備註：既有 `fm.eval.seg.AmosCropDS` 預設對三軸翻轉且不交換左右標籤，屬已知小缺陷，未更動。）
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch

from fm.data.cache import CacheVolume
from fm.eval.features import normalize_hu
from fm.seg.labels import DATASETS, GroupSpec


def select_training_items(rows: list[dict], datasets: dict | None = None, heldout_uids: set[str] | None = None) -> tuple[list[dict], dict]:
    """依授權/切分政策過濾。rows 需含 uid, label_set, split；可選 flags（license_flags 的 list）。
    規則：policy.train=False 的資料集整個剔除；只留 split=='train'；policy.heldout_splits 內的 split 剔除；
    uid 在 heldout_uids（下游驗證集與其重複影像）者剔除；split 為 test_locked/test 一律剔除；flags 含 no_val_for_train 剔除。"""
    ds = datasets or DATASETS
    kept, rep = [], {}
    def drop(why):
        rep[why] = rep.get(why, 0) + 1
    for r in rows:
        pol = ds[r["label_set"]]["policy"]
        if not pol.get("train", False):
            drop("policy_no_train"); continue
        if r["split"] != "train" or r["split"] in pol.get("heldout_splits", []):
            drop(f"split_{r['split']}"); continue
        if heldout_uids and r["uid"] in heldout_uids:
            drop("heldout_uid"); continue
        if "no_val_for_train" in (r.get("flags") or []):
            drop("flag_no_val_for_train"); continue
        kept.append(r)
    rep["kept"] = len(kept)
    return kept, rep


def lut_apply(mask: np.ndarray, lut: np.ndarray) -> np.ndarray:
    m = np.asarray(mask)
    m = np.where((m >= 0) & (m < len(lut)), m, 0)
    return lut[m]


class SegCropDS(torch.utils.data.Dataset):
    """每次取一個 crop³ 區塊。p_fg 機率以「隨機選一個有出現的群組、再隨機選其一個體素」為中心（類別平衡取樣，利於稀有類）。"""

    def __init__(self, items: list[dict], specs: dict[str, GroupSpec], crop=128, n_samples=10000, p_fg=0.7, seed=0,
                 intensity_aug=True, pts_per_class=256, lru=64):
        self.items, self.specs, self.crop, self.n, self.p_fg, self.seed = items, specs, crop, n_samples, p_fg, seed
        self.aug, self.ppc, self.lru = intensity_aug, pts_per_class, lru
        self._vol, self._pts = OrderedDict(), OrderedDict()

    def __len__(self):
        return self.n

    def _vols(self, k):
        if k not in self._vol:
            self._vol[k] = (CacheVolume(self.items[k]["ct"]), CacheVolume(self.items[k]["mask"]))
            while len(self._vol) > self.lru:
                self._vol.popitem(last=False)
        return self._vol[k]

    def _points(self, k, mk, lut, rng):
        if k not in self._pts:
            g = lut_apply(mk.read_all(), lut)[::2, ::2, ::2]   # 2x 降採樣找前景點（117 類時全解析度逐類掃描太慢）
            pts = {}
            for c in np.unique(g):
                if c == 0:
                    continue
                p = np.argwhere(g == c) * 2
                if len(p) > self.ppc:
                    p = p[rng.choice(len(p), self.ppc, replace=False)]
                pts[int(c)] = p
            self._pts[k] = pts
            while len(self._pts) > self.lru * 4:
                self._pts.popitem(last=False)
        return self._pts[k]

    def __getitem__(self, i):
        torch.set_num_threads(1)
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng((self.seed, i, wi.id if wi else 0))
        k = int(rng.integers(len(self.items)))
        it = self.items[k]
        spec = self.specs[it["label_set"]]
        ct, mk = self._vols(k)
        c, shape = self.crop, ct.shape
        start = None
        if rng.random() < self.p_fg:
            pts = self._points(k, mk, spec.lut, rng)
            if pts:
                cls = list(pts)[int(rng.integers(len(pts)))]
                ctr = pts[cls][int(rng.integers(len(pts[cls])))]
                start = [int(np.clip(ctr[a] - c // 2 + rng.integers(-c // 4, c // 4 + 1), min(0, shape[a] - c),
                                     max(0, shape[a] - c))) for a in range(3)]
        if start is None:
            start = [int(rng.integers(min(0, shape[a] - c), max(0, shape[a] - c) + 1)) for a in range(3)]
        img = ct.read_crop(start, (c,) * 3, pad_value=-1024)
        lab = lut_apply(mk.read_crop(start, (c,) * 3, pad_value=0), spec.lut)
        x = normalize_hu(np.ascontiguousarray(img))
        if self.aug:
            x = np.clip(x * rng.uniform(0.95, 1.05) + rng.uniform(-0.05, 0.05), -1, 1).astype(np.float32)
        return {"x": torch.from_numpy(x)[None], "y": torch.from_numpy(np.ascontiguousarray(lab)).long(),
                "label_set": it["label_set"]}


def collate_groups(batch: list[dict], specs: dict[str, GroupSpec]) -> dict:
    """堆疊影像/目標，並把各樣本的群組矩陣 G 填充到相同 K。回傳 loss 需要的所有張量。"""
    B = len(batch)
    sp = [specs[b["label_set"]] for b in batch]
    Kmax = max(s.K for s in sp) + 1
    C = sp[0].G.shape[1]
    G = torch.zeros(B, Kmax, C)
    kv = torch.zeros(B, Kmax, dtype=torch.bool)
    for i, s in enumerate(sp):
        G[i, :s.K + 1] = torch.from_numpy(s.G)
        kv[i, 1:s.K + 1] = True
    return {"x": torch.stack([b["x"] for b in batch]), "y": torch.stack([b["y"] for b in batch]), "G": G, "k_valid": kv,
            "sample_weight": torch.tensor([s.weight for s in sp]), "bg_weight": torch.tensor([s.bg_weight for s in sp])}
