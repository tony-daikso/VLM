"""mask 與影像對齊（方向/軸序）與多檔 binary mask 合成。

原則：**永遠以各自 NIfTI header 的 affine 重排到 RAS**（`to_ras`），z 軸用 axcodes 判斷，不假設 axis 2；
header 不可信的資料集（Merlin Plus、ReXGroundingCT、RadGenome）才走 `ALIGN_POLICY` 的手動翻轉，
且一律用 `verify_alignment`（以 mask 內 CT HU 是否落在軟組織範圍）驗證，不通過者標為 mismatch，不入訓練。
"""
from __future__ import annotations

import itertools

import numpy as np

# 資料集的對齊政策。flip 是「在 RAS 重排後，對 mask 再翻轉的軸」(0=x,1=y,2=z)。
# 以下來自 PLAN §3.3 與 adapter 註記；尚未用實檔核對（待 taipei1 可連線時以 verify_alignment 抽樣確認）。
ALIGN_POLICY = {
    "default": {"mode": "affine", "flip": ()},
    # Merlin Plus：mask 為 LAI，薄切 CT 為 LAS -> 薄切需翻 z；對 5 mm npz（RAS）需翻 x 與 z。
    "merlinplus@thin": {"mode": "affine", "flip": (2,), "needs_verify": True},
    "merlinplus@npz5mm": {"mode": "affine", "flip": (0, 2), "needs_verify": True,
                          "post": "z 降採樣到 5 mm 時用 any（保留小腫瘤），不可 nearest"},
    # ReXGroundingCT／RadGenome：header 為占位值，格點是原始薄切格點；需翻 X、Y；面內 2x2 binning、z 合併（any/平均）
    "ctrate_rexg": {"mode": "assume_ct_grid", "flip": (0, 1), "needs_verify": True,
                    "post": "對 5 mm 版：面內 2x2 binning + z any；多通道 (F,H,W,D) 逐通道處理"},
    "radgenome": {"mode": "assume_ct_grid", "flip": (0, 1), "needs_verify": True},
    # CancerVerse：至少 618 例軸向置換；影像與標註同樣置換 -> header 對兩者一致，走 affine 即可
    "cancerverse": {"mode": "affine", "flip": (), "note": "z 不在 axis 2；兩者以各自 affine 重排即可"},
    # KiTS：axcodes IPL（z 在 axis 0）；VerSe 有矢狀向體積 -> 皆由 affine 處理
    "kits": {"mode": "affine", "flip": ()},
    "verse": {"mode": "affine", "flip": ()},
}


def policy_for(key: str) -> dict:
    return ALIGN_POLICY.get(key, ALIGN_POLICY["default"])


def apply_flip(mask: np.ndarray, axes) -> np.ndarray:
    for a in axes:
        mask = np.flip(mask, a)
    return np.ascontiguousarray(mask)


def mask_to_ct_grid(mask: np.ndarray, mask_affine: np.ndarray, ct_shape_ras, target_spacing=(1.5, 1.5, 1.5),
                    flip=()) -> np.ndarray:
    """mask（檔案原軸序）-> RAS -> 手動翻轉（若有）-> 最近鄰重採樣到快取格點；形狀須等於快取影像（否則 ValueError）。
    連續 id mask 用最近鄰（label 不插值）；二元小目標請改用 `downsample_any`。"""
    from fm.data.preprocess import resample, to_ras
    ras, aff = to_ras(np.asarray(mask), mask_affine)
    ras = apply_flip(ras, flip)
    sp = tuple(float(np.linalg.norm(aff[:3, i])) for i in range(3))
    if not all(abs(s - t) < 1e-4 for s, t in zip(sp, target_spacing)):
        ras = resample(ras, sp, target_spacing, order=0)
    if tuple(ras.shape) != tuple(ct_shape_ras):
        raise ValueError(f"mask {ras.shape} != CT {tuple(ct_shape_ras)}")
    return ras


def downsample_any(mask: np.ndarray, factors) -> np.ndarray:
    """二元 mask 以 block-any 降採樣（保留小腫瘤）；尺寸不整除時尾端補 0。"""
    f = tuple(int(x) for x in factors)
    pad = [(0, (-s) % k) for s, k in zip(mask.shape, f)]
    m = np.pad(mask.astype(bool), pad)
    sh = []
    for s, k in zip(m.shape, f):
        sh += [s // k, k]
    return m.reshape(sh).any(axis=(1, 3, 5))


def compose_binary_masks(masks: dict[str, np.ndarray], ids: dict[str, int], priority: list[str] | None = None) -> np.ndarray:
    """把「每類一檔、互相重疊」的 binary mask 合成單一 int16 id 體積。
    priority：先寫入者優先序低、後寫入者覆蓋（建議 器官 -> 肝段/胰部位 -> 腫瘤/病灶，即小的/細的後寫）。
    名稱不在 priority 者先寫（依 ids 順序）。"""
    shape = next(iter(masks.values())).shape
    out = np.zeros(shape, np.int16)
    order = [n for n in ids if n in masks and n not in (priority or [])] + [n for n in (priority or []) if n in masks]
    for n in order:
        out[np.asarray(masks[n]) > 0] = ids[n]
    return out


def normalize_mask_values(m: np.ndarray, allowed: set[int] | None = None, binary: bool = False) -> np.ndarray:
    """檢查/正規化值域：binary=True 時 >0 -> 1；否則要求落在 allowed（例如 Merlin Plus gallbladder 出現 0/1/2）。"""
    if binary:
        return (m > 0).astype(np.int16)
    vals = set(np.unique(m).tolist())
    if allowed is not None and not vals <= allowed:
        raise ValueError(f"mask 值域 {sorted(vals)} 超出 {sorted(allowed)}")
    return m.astype(np.int16)


def soft_tissue_fraction(ct: np.ndarray, mask: np.ndarray, lo=-30, hi=250) -> float:
    sel = ct[mask > 0]
    return float("nan") if sel.size == 0 else float(((sel >= lo) & (sel <= hi)).mean())


def verify_alignment(ct: np.ndarray, mask: np.ndarray, margin: float = 0.15, lo=-30, hi=250) -> dict:
    """對 8 種翻轉組合計算「mask 內 HU 落在軟組織範圍」的比例（僅適用器官 mask：肝/脾/腎/心…）。
    回傳 best_flip、current(不翻)比例、best 比例；current 與 best 差 < margin 且 best 不是 () 時視為不確定。
    ct/mask 形狀需相同（建議先降到小尺寸再算，如 strided 4x）。"""
    assert ct.shape == mask.shape
    res = {}
    for flips in itertools.chain.from_iterable(itertools.combinations(range(3), r) for r in range(4)):
        res[flips] = soft_tissue_fraction(ct, apply_flip(mask, flips), lo, hi)
    best = max(res, key=lambda k: -1 if np.isnan(res[k]) else res[k])
    cur = res[()]
    return {"best_flip": best, "current_frac": cur, "best_frac": res[best],
            "ok": best == () or (res[best] - cur) < margin, "all": {str(k): v for k, v in res.items()}}
