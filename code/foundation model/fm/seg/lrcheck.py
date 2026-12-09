"""左右一致性自動檢查：RAS 陣列中 +x 指向患者右側，因此右側結構的質心 x 應大於對應左側結構。

方向錯置（某資料集 L/R 相反、mask 被翻轉）時 marginal loss 不會報錯，只會教出相反標籤，所以建表時必須檢查。
成對關係由 GroupSpec 的葉集合推得：把群組內每個葉名 left<->right 互換後，若恰好等於另一個群組的葉集合即為一對
（例：AMOS 'right kidney' 與 'left kidney'、TS 的 rib_left_3 與 rib_right_3）。
"""
from __future__ import annotations

import numpy as np

from fm.seg.labels import GroupSpec, LabelSpace


def _swap(name: str) -> str:
    if "_left" in name:
        return name.replace("_left", "_right")
    if "_right" in name:
        return name.replace("_right", "_left")
    return name


def lr_pairs(spec: GroupSpec, space: LabelSpace) -> list[tuple[int, int]]:
    """回傳 [(左群組 idx, 右群組 idx)]；只考慮直接葉（非宿主病灶/血管吸收的葉）以避免吸收造成誤配。"""
    sets = {}
    for g in range(1, spec.K + 1):
        leaves = frozenset(space.leaf_names[c - 1] for c in np.where(spec.G[g])[0]
                           if space.nodes[space.leaf_names[c - 1]].host is None)
        sets[g] = leaves
    out = []
    for g, s in sets.items():
        if not s or not any("_left" in x for x in s):
            continue
        sw = frozenset(_swap(x) for x in s)
        for h, s2 in sets.items():
            if h != g and s2 == sw:
                out.append((g, h))
    return out


def check_lr(native_mask: np.ndarray, spec: GroupSpec, space: LabelSpace, min_vox: int = 50) -> list[dict]:
    """native_mask 為 RAS 對齊的原生 id 體積（x 為第 0 軸）。回傳每一對的質心 x 與 ok（右 > 左）。"""
    from fm.seg.data import lut_apply
    g = lut_apply(native_mask, spec.lut)
    res = []
    for gl, gr in lr_pairs(spec, space):
        xl = np.nonzero((g == gl).any(axis=(1, 2)))[0]
        xr = np.nonzero((g == gr).any(axis=(1, 2)))[0]
        cl = _cx(g, gl); cr = _cx(g, gr)
        if cl is None or cr is None or (g == gl).sum() < min_vox or (g == gr).sum() < min_vox:
            continue
        res.append({"left": spec.group_names[gl], "right": spec.group_names[gr], "cx_left": cl, "cx_right": cr, "ok": bool(cr > cl)})
    return res


def _cx(g, k):
    m = g == k
    n = int(m.sum())
    if n == 0:
        return None
    return float((m.sum(axis=(1, 2)) * np.arange(m.shape[0])).sum() / n)
