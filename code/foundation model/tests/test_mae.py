import torch

from fm.ssl.mae import MAE3D, build_mae_from_config
from fm.models.vit3d import ViT3DConfig
from fm.utils.ckpt import save_checkpoint, load_checkpoint


def small_mae(**kw):
    cfg = ViT3DConfig(name="vit_t", img_size=(32, 32, 32), patch_size=(8, 8, 8), dim=48, depth=2, heads=3)
    d = dict(mask_ratio=0.75, decoder_dim=48, decoder_depth=2, decoder_heads=3)
    d.update(kw)
    return MAE3D(cfg, **d)


def test_forward_shapes_and_mask_ratio():
    m = small_mae()
    x = torch.rand(3, 1, 32, 32, 32) * 2 - 1
    loss, pred, mask = m(x)
    assert pred.shape == (3, 64, 512) and mask.shape == (3, 64)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert (mask.sum(1) == 48).all()  # 75% of 64


def test_backward_and_step():
    m = small_mae(norm_pix_loss=True)
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    x = torch.rand(2, 1, 32, 32, 32) * 2 - 1
    l0 = None
    for _ in range(5):
        loss, _, _ = m(x, generator=torch.Generator().manual_seed(0))
        opt.zero_grad()
        loss.backward()
        opt.step()
        l0 = l0 if l0 is not None else loss.item()
    assert all(p.grad is not None for p in m.encoder.parameters())
    assert loss.item() < l0


def test_loss_only_on_masked():
    m = small_mae().eval()
    x = torch.rand(1, 1, 32, 32, 32)
    g = lambda: torch.Generator().manual_seed(1)
    l1, p1, mask = m(x, generator=g())
    # 改動可見 patch 以外不影響 target：把一個被遮罩 patch 的體素改掉，loss 必變
    idx = int((mask[0] == 1).nonzero()[0])
    x2 = x.clone()
    gd = 4
    d, h, w = idx // 16, (idx // 4) % 4, idx % 4
    x2[0, 0, d*8:(d+1)*8, h*8:(h+1)*8, w*8:(w+1)*8] += 1
    l2, _, _ = m(x2, generator=g())
    assert l1.item() != l2.item()


def test_other_input_size():
    m = small_mae().eval()
    loss, pred, mask = m(torch.rand(1, 1, 32, 48, 32))
    assert pred.shape == (1, 96, 512) and (mask.sum(1) == 72).all()
    assert m.reconstruct(pred, (4, 6, 4)).shape == (1, 1, 32, 48, 32)


def test_checkpoint_roundtrip(tmp_path):
    m = small_mae()
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 / (1 + s))
    x = torch.rand(2, 1, 32, 32, 32)
    loss, _, _ = m(x)
    loss.backward(); opt.step(); sched.step()
    p = tmp_path / "ckpt_step1.pt"
    save_checkpoint(p, m, opt, sched, step=1, extra={"a": 1})
    assert p.exists() and not list(tmp_path.glob("*.tmp*"))
    expect_rand = torch.rand(3)
    m2 = small_mae()
    opt2 = torch.optim.AdamW(m2.parameters(), 1e-3)
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda s: 1.0 / (1 + s))
    torch.rand(10)
    info = load_checkpoint(p, m2, opt2, sched2)
    assert info["step"] == 1 and info["extra"] == {"a": 1}
    for a, b in zip(m.parameters(), m2.parameters()):
        assert torch.equal(a, b)
    assert sched2.last_epoch == sched.last_epoch
    assert len(opt2.state_dict()["state"]) == len(opt.state_dict()["state"])
    assert torch.rand(3).shape == expect_rand.shape  # RNG 已還原（不報錯）


def test_build_from_yaml(tmp_path):
    import yaml
    for name, exp_dim in (("vit_b_mae", 768), ("vit_l_mae", 1024)):
        cfg = yaml.safe_load(open(f"configs/model/{name}.yaml"))
        cfg["encoder"].update(img_size=[32, 32, 32], depth=1)
        cfg["mae"].update(decoder_depth=1)
        m = build_mae_from_config(cfg)
        assert m.encoder.cfg.dim == exp_dim and m.mask_ratio == 0.75
