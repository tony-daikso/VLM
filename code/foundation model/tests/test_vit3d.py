import torch
import pytest

from fm.models.vit3d import (ViT3D, ViT3DConfig, build_sincos_pos_embed_3d, patchify, unpatchify, VIT_SPECS)


def small(**kw):
    d = dict(name="vit_t", img_size=(32, 32, 32), patch_size=(16, 16, 16), dim=48, depth=4, heads=3)
    d.update(kw)
    return ViT3D(ViT3DConfig(**d))


def test_shapes_and_specs():
    m = small()
    y = m(torch.randn(2, 1, 32, 32, 32))
    assert y.shape == (2, 8, 48)
    assert VIT_SPECS["vit_b"] == (768, 12, 12) and VIT_SPECS["vit_l"][1] == 24


def test_anisotropic_patch():
    m = small(img_size=(16, 32, 32), patch_size=(8, 16, 16))
    assert m(torch.randn(1, 1, 16, 32, 32)).shape == (1, 8, 48)


def test_pos_embed_other_size_sincos():
    m = small()
    y = m(torch.randn(1, 1, 48, 32, 64))  # grid 3x2x4 = 24
    assert y.shape == (1, 24, 48)
    pe = build_sincos_pos_embed_3d(48, (2, 2, 2))
    assert pe.shape == (8, 48) and torch.isfinite(pe).all()
    assert len({tuple(r.tolist()) for r in pe}) == 8  # 各位置互異
    # 與訓練 grid 相同時 pos 前 prefix 一致（sincos 與 grid 大小無關的軸向性質）
    assert build_sincos_pos_embed_3d(1024, (8, 8, 8)).shape == (512, 1024)  # 1024 不被 6 整除亦可


def test_pos_embed_learned_interpolates():
    m = small(pos_embed="learned")
    assert m(torch.randn(1, 1, 64, 32, 32)).shape == (1, 16, 48)


def test_ids_keep():
    m = small()
    ids = torch.tensor([[0, 3, 5], [1, 2, 7]])
    assert m(torch.randn(2, 1, 32, 32, 32), ids_keep=ids).shape == (2, 3, 48)


def test_multiscale_features():
    m = small(depth=4)
    feats, last = m.forward_features(torch.randn(1, 1, 32, 32, 32), out_indices=(1, 2, 3, 4))
    assert len(feats) == 4 and all(f.shape == (1, 8, 48) for f in feats)
    feats, _ = m.forward_features(torch.randn(1, 1, 32, 32, 32), out_indices=(2, 4), to_grid=True)
    assert feats[0].shape == (1, 48, 2, 2, 2)
    with pytest.raises(AssertionError):
        m.forward_features(torch.randn(1, 1, 32, 32, 32), out_indices=(3, 6, 9, 12))


def test_checkpointing_same_grad():
    torch.manual_seed(0)
    a = small(use_checkpoint=False)
    b = small(use_checkpoint=True)
    b.load_state_dict(a.state_dict())
    x = torch.randn(1, 1, 32, 32, 32)
    a(x).sum().backward()
    b(x).sum().backward()
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.allclose(pa.grad, pb.grad, atol=1e-4)


def test_patchify_roundtrip_and_order():
    x = torch.randn(2, 1, 32, 16, 48)
    p = patchify(x, (16, 16, 16))
    assert p.shape == (2, 6, 4096)
    assert torch.equal(unpatchify(p, (16, 16, 16), (2, 1, 3)), x)
    # token 順序與 conv 展平一致：第 1 個 token = grid (0,0,1)
    assert torch.equal(p[0, 1], x[0, 0, :16, :16, 16:32].reshape(-1))
