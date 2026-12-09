import pytest
import torch

from fm.models.vit3d import ViT3D, ViT3DConfig
from fm.seg.head import SegHeadConfig, SegNet, resize_patch_embed

NC = 7


def tiny(patch=16, img=32, depth=12):
    return ViT3D(ViT3DConfig(name="vit_t", img_size=(img,) * 3, patch_size=(patch,) * 3, dim=48, depth=depth, heads=3))


def cfg(kind, patch):
    L = {16: 4, 8: 3}[patch]
    return SegHeadConfig(kind=kind, n_classes=NC, dec_ch=(16, 8, 8, 4)[-L:] if L == 4 else (16, 8, 4),
                         cnn_ch=(4, 8, 8, 16)[:L] if L == 4 else (4, 8, 16))


@pytest.mark.parametrize("kind", ["linear", "unetr", "hybrid"])
@pytest.mark.parametrize("patch", [16, 8])
def test_shapes_and_backward(kind, patch):
    enc = tiny(patch=patch, img=32)
    net = SegNet(enc, cfg(kind, patch))
    x = torch.randn(2, 1, 32, 32, 32)
    y = net(x)
    assert y.shape == (2, NC, 32, 32, 32) and torch.isfinite(y).all()
    y.mean().backward()
    assert any(p.grad is not None for p in net.head.parameters())
    assert any(p.grad is not None for p in enc.parameters())


def test_frozen_encoder_no_grad_and_eval():
    enc = tiny()
    net = SegNet(enc, cfg("hybrid", 16), freeze=True)
    net.train()
    assert not enc.training
    net(torch.randn(1, 1, 32, 32, 32)).mean().backward()
    assert all(p.grad is None for p in enc.parameters())
    assert len(net.param_groups(1e-3)) == 1


def test_layerwise_lr_decay():
    enc = tiny(depth=12)
    net = SegNet(enc, cfg("unetr", 16))
    g = {x["name"]: x["lr"] for x in net.param_groups(1e-3, enc_lr_mult=0.1, layer_decay=0.8)}
    assert g["head"] == 1e-3
    assert g["enc_l0"] < g["enc_l6"] < g["enc_l12"] < g["enc_l13_nd"]
    assert abs(g["enc_l13_nd"] - 1e-4) < 1e-12
    # 所有編碼器參數恰好出現一次
    n = sum(len(x["params"]) for x in net.param_groups(1e-3)[1:])
    assert n == len(list(enc.parameters()))


def test_resize_patch_embed_runs_and_keeps_weights():
    enc = tiny(patch=16, img=32)
    e8 = resize_patch_embed(enc, 8)
    assert e8.grid_size == (4, 4, 4) and e8.patch_embed.proj.weight.shape[-1] == 8
    assert torch.equal(e8.blocks[3].attn.qkv.weight, enc.blocks[3].attn.qkv.weight)
    # 常數輸入時兩者 patch-embed 響應量級接近
    x = torch.full((1, 1, 32, 32, 32), 0.5)
    a = enc.patch_embed(x)[0].mean(); b = e8.patch_embed(x)[0].mean()
    assert abs(a - b) < 0.2 * (abs(a) + 1e-3) + 0.05
    net = SegNet(e8, cfg("hybrid", 8))
    assert net(torch.randn(1, 1, 32, 32, 32)).shape == (1, NC, 32, 32, 32)
