import numpy as np
import torch
import torch.nn.functional as F

from fm.seg.loss import marginal_seg_loss

C = 5   # 0 背景, 1 spleen, 2 liver_par, 3 liver_tum, 4 kidney


def _G(rows):
    """rows: 每個群組包含哪些葉 index；g=0 為補集。"""
    cov = set(c for r in rows for c in r)
    g0 = [1.0 if c not in cov else 0.0 for c in range(C)]
    G = [g0] + [[1.0 if c in r else 0.0 for c in range(C)] for r in rows]
    return torch.tensor(G)[None]


def _batch(G, tgt, logits):
    kv = torch.zeros(1, G.shape[1], dtype=torch.bool); kv[0, 1:] = True
    return marginal_seg_loss(logits, tgt, G, kv)


def test_reduces_to_ce_when_fully_labelled():
    torch.manual_seed(0)
    lg = torch.randn(1, C, 4, 4, 4)
    G = _G([[1], [2], [3], [4]])
    tgt = torch.randint(0, C, (1, 4, 4, 4))
    out = _batch(G, tgt, lg)
    assert torch.allclose(out["ce"], F.cross_entropy(lg, tgt), atol=1e-5)


def test_unlabelled_organs_are_not_penalised():
    # 資料集只標 spleen；體素 target=背景(g=0)，網路強烈預測 liver（資料集沒標）-> CE 應≈0
    lg = torch.zeros(1, C, 2, 2, 2); lg[:, 2] = 20.0
    out = _batch(_G([[1]]), torch.zeros(1, 2, 2, 2, dtype=torch.long), lg)
    assert out["ce"] < 1e-3
    # 但預測 spleen 在 g=0 的體素必須被懲罰
    lg2 = torch.zeros(1, C, 2, 2, 2); lg2[:, 1] = 20.0
    assert _batch(_G([[1]]), torch.zeros(1, 2, 2, 2, dtype=torch.long), lg2)["ce"] > 5


def test_hierarchy_parent_group_accepts_child_leaf():
    # 群組「liver」= 葉 2+3；網路預測 liver_tumor(3) 於 target=liver 的體素 -> 無損
    lg = torch.zeros(1, C, 2, 2, 2); lg[:, 3] = 20.0
    out = _batch(_G([[2, 3]]), torch.ones(1, 2, 2, 2, dtype=torch.long), lg)
    assert out["ce"] < 1e-3 and out["dice_loss"] < 1e-2
    # 同一預測若資料集把 tumor 單獨標為群組 2，則 target=liver(g=1) 會被罰
    out2 = _batch(_G([[2], [3]]), torch.ones(1, 2, 2, 2, dtype=torch.long), lg)
    assert out2["ce"] > 5


def test_padding_groups_ignored_and_weights():
    torch.manual_seed(1)
    G = torch.zeros(2, 4, C)
    G[0, :2] = _G([[1]])[0]                                   # 樣本0: K=1
    G[1] = _G([[1], [2], [4]])[0]                             # 樣本1: K=3
    kv = torch.tensor([[0, 1, 0, 0], [0, 1, 1, 1]], dtype=torch.bool)
    lg = torch.randn(2, C, 4, 4, 4, requires_grad=True)
    tgt = torch.zeros(2, 4, 4, 4, dtype=torch.long); tgt[:, :2] = 1
    o = marginal_seg_loss(lg, tgt, G, kv, sample_weight=torch.tensor([1.0, 0.5]), bg_weight=torch.tensor([1.0, 0.3]))
    assert torch.isfinite(o["loss"]) and 0 <= o["dice_loss"] <= 1
    o["loss"].backward()
    assert lg.grad is not None and torch.isfinite(lg.grad).all()


def test_perfect_prediction_low_loss_and_loss_decreases():
    tgt = torch.zeros(1, 4, 4, 4, dtype=torch.long); tgt[:, :2] = 1
    G = _G([[1]])
    w = torch.zeros(1, C, 4, 4, 4, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.3)
    first = None
    for _ in range(60):
        o = _batch(G, tgt, w); opt.zero_grad(); o["loss"].backward(); opt.step()
        first = first if first is not None else o["loss"].item()
    assert o["loss"].item() < first * 0.2
