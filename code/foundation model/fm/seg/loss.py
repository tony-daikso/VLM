"""部分標註（partial label）的 marginal 損失：把輸出機率依各資料集的群組合併後再算 CE + Dice。

給定 softmax 機率 p[B,C,...]（C=葉類+背景）與每個樣本的群組矩陣 G[B,K+1,C]（G[b,g,c]=1 若葉 c 屬群組 g；
g=0 是「背景 ∪ 該資料集沒標註的所有葉」），群組機率 m[b,g]=Σ_c G[b,g,c]·p[b,c]。
目標是原生標籤經 LUT 後的群組 index（0..K）。
- 資料集沒標的器官 → 在 g=0 內與背景合併，不會被當成「這裡不是該器官」去懲罰（Shi et al. 2021 marginal loss / Fang & Yan 的合併做法）。
- 階層（liver ⊃ tumor）與「吸收宿主病灶」已寫進 G，不需額外特例。
- Dice 只對該樣本的有效群組（1..K，不含填充）計算；g=0 不進 Dice。
- 樣本權重（偽標註 < 人工）與 bg_weight（病灶不完整標註時降低背景的 CE 權重）逐樣本套用。
"""
from __future__ import annotations

import torch


def group_probs(logits: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    """logits [B,C,D,H,W]，G [B,K,C] -> 群組機率 [B,K,D,H,W]（fp32）。"""
    p = logits.float().softmax(1)
    return torch.einsum("bkc,bcdhw->bkdhw", G.to(p.dtype), p)


def marginal_seg_loss(logits: torch.Tensor, target: torch.Tensor, G: torch.Tensor, k_valid: torch.Tensor,
                      sample_weight: torch.Tensor | None = None, bg_weight: torch.Tensor | None = None,
                      dice_w: float = 1.0, ce_w: float = 1.0, eps: float = 1e-5):
    """target [B,D,H,W] long（群組 index）；k_valid [B,K] bool（g=0 與填充群組為 False 的 Dice 遮罩由此算：g>=1 且 < K_b+1）。"""
    B, K = G.shape[:2]
    m = group_probs(logits, G)                                   # [B,K,...]
    tgt = target.long()
    pt = m.gather(1, tgt[:, None])[:, 0].clamp_min(1e-6)         # [B,D,H,W]
    sw = torch.ones(B, device=logits.device) if sample_weight is None else sample_weight.to(logits.device).float()
    bw = torch.ones(B, device=logits.device) if bg_weight is None else bg_weight.to(logits.device).float()
    w = sw.view(B, 1, 1, 1) * torch.where(tgt == 0, bw.view(B, 1, 1, 1), torch.ones_like(pt))
    ce = (-(pt.log()) * w).sum() / w.sum().clamp_min(1e-6)
    # Dice（不展開 one-hot：inter 用 scatter_add）
    flat_t = tgt.reshape(B, -1)
    inter = torch.zeros(B, K, device=logits.device).scatter_add_(1, flat_t, pt.reshape(B, -1))
    tcnt = torch.zeros(B, K, device=logits.device).scatter_add_(1, flat_t, torch.ones_like(flat_t, dtype=torch.float))
    psum = m.sum((2, 3, 4))
    dice = (2 * inter + eps) / (psum + tcnt + eps)
    kv = k_valid.to(dice.device).float()
    per_sample = 1 - (dice * kv).sum(1) / kv.sum(1).clamp_min(1)
    has = (kv.sum(1) > 0).float()
    dl = (per_sample * sw * has).sum() / (sw * has).sum().clamp_min(1e-6)
    return {"loss": ce_w * ce + dice_w * dl, "ce": ce.detach(), "dice_loss": dl.detach()}
