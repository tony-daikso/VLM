import numpy as np
import pytest
import torch

from fm.data.cache import write_volume
from fm.data.preprocess import preprocess_array
from fm.eval.encoder_io import build_random_encoder
from fm.eval.seg import (AmosCropDS, ORGAN_IDS, SegModel, UNETRHead, dice_per_class, label_to_cache_grid,
                         remap_labels, sliding_window, soft_dice_loss)

TINY = dict(name="vit_t", img_size=(32, 32, 32), patch_size=(16, 16, 16), dim=48, depth=12, heads=3)
NC = len(ORGAN_IDS) + 1


def test_remap():
    m = np.array([0, 1, 2, 3, 4, 6, 10, 15])
    assert remap_labels(m).tolist() == [0, 1, 2, 3, 0, 4, 5, 0]


def test_dice():
    g = np.zeros((4, 4, 4), np.uint8); g[:2] = 1
    p = g.copy()
    d = dice_per_class(p, g, 3)
    assert d[0] == 1.0 and np.isnan(d[1])          # 類別 2 兩者皆缺 -> nan
    p2 = np.zeros_like(g)
    assert dice_per_class(p2, g, 3)[0] == 0.0


def test_head_shapes_and_loss():
    h = UNETRHead(48, NC, ch=(16, 8, 8, 8))
    g = 2
    feats = [torch.randn(2, 48, g, g, g) for _ in range(4)]
    x = torch.randn(2, 1, 32, 32, 32)
    out = h(feats, x)
    assert out.shape == (2, NC, 32, 32, 32)
    y = torch.randint(0, NC, (2, 32, 32, 32))
    loss = soft_dice_loss(out, y, NC)
    assert torch.isfinite(loss) and 0 <= loss.item() <= 1
    loss.backward()


def test_frozen_encoder_gets_no_grad():
    enc = build_random_encoder(0, TINY)
    m = SegModel(enc, NC, freeze=True)
    m.head = UNETRHead(48, NC, ch=(16, 8, 8, 8))
    m.train()
    assert not enc.training                       # frozen 時 encoder 保持 eval
    out = m(torch.randn(1, 1, 32, 32, 32))
    out.mean().backward()
    assert all(p.grad is None for p in enc.parameters())
    assert any(p.grad is not None for p in m.head.parameters())
    m2 = SegModel(build_random_encoder(0, TINY), NC, freeze=False)
    m2.head = UNETRHead(48, NC, ch=(16, 8, 8, 8))
    m2(torch.randn(1, 1, 32, 32, 32)).mean().backward()
    assert any(p.grad is not None for p in m2.encoder.parameters())


def test_sliding_window_shape_and_consistency():
    enc = build_random_encoder(0, TINY)
    m = SegModel(enc, NC, freeze=True)
    m.head = UNETRHead(48, NC, ch=(16, 8, 8, 8))
    m.eval()
    vol = (np.random.default_rng(0).normal(0, 300, (50, 40, 36))).astype(np.int16)
    pred = sliding_window(m, vol, torch.device("cpu"), crop=32, overlap=0.5, batch=3, n_classes=NC)
    assert pred.shape == vol.shape and pred.max() < NC


def test_label_grid_matches_image_grid():
    """標註與影像用同一 affine 時，重採樣後形狀必須與 preprocess_array 對影像的輸出一致；且軸向翻轉相同。"""
    rng = np.random.default_rng(0)
    img = rng.integers(-500, 500, (30, 24, 20)).astype(np.int16)
    lab = rng.integers(0, 3, (30, 24, 20)).astype(np.uint8)
    aff = np.diag([-2.0, -2.0, 3.0, 1.0])         # LPS 方向 + 非等向
    ct, _ = preprocess_array(img, aff, (1.5, 1.5, 1.5))
    lb = label_to_cache_grid(lab, aff)
    assert lb.shape == ct.shape and set(np.unique(lb)) <= {0, 1, 2}
    # 等向 1.5 mm 時只做翻轉：與 RAS 影像逐點對應
    aff2 = np.diag([-1.5, 1.5, 1.5, 1.0])
    ct2, _ = preprocess_array(img, aff2, (1.5,) * 3)
    lb2 = label_to_cache_grid(lab, aff2)
    assert np.array_equal(lb2, lab[::-1]) and np.array_equal(ct2, img[::-1])


def test_amos_ds_fg_sampling(tmp_path):
    ct = np.full((40, 40, 40), -500, np.int16)
    mk = np.zeros((40, 40, 40), np.int16); mk[20:30, 20:30, 20:30] = 6
    write_volume(str(tmp_path / "c.fmc"), ct, {}); write_volume(str(tmp_path / "m.fmc"), mk, {}, fill=0)
    ds = AmosCropDS([(str(tmp_path / "c.fmc"), str(tmp_path / "m.fmc"))], crop=32, n_samples=20, p_fg=1.0, seed=0)
    n_fg = 0
    for i in range(20):
        x, y = ds[i]
        assert x.shape == (1, 32, 32, 32) and y.shape == (32, 32, 32) and x.dtype == torch.float16
        n_fg += int((y == 4).any())               # 肝（原始 6）-> 類別 4
    assert n_fg == 20
