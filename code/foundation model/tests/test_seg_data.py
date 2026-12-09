import numpy as np
import torch

from fm.data.cache import write_volume
from fm.models.vit3d import ViT3D, ViT3DConfig
from fm.seg.data import SegCropDS, collate_groups, lut_apply, select_training_items
from fm.seg.head import SegHeadConfig, SegNet
from fm.seg.labels import LabelSpace, NODES, resolve_dataset
from fm.seg.loss import marginal_seg_loss
from fm.seg.metrics import dice_groups

S1 = LabelSpace(NODES, 1)


def test_select_training_items_policies():
    rows = [dict(uid="a", label_set="amos22", split="train"), dict(uid="b", label_set="amos22", split="val"),
            dict(uid="c", label_set="flare_task4_pubann", split="train"), dict(uid="d", label_set="kits", split="test_locked"),
            dict(uid="e", label_set="kits", split="train"), dict(uid="f", label_set="kits", split="train", flags=["no_val_for_train"]),
            dict(uid="g", label_set="kits", split="train")]
    kept, rep = select_training_items(rows, heldout_uids={"g"})
    assert [r["uid"] for r in kept] == ["a", "e"]
    assert rep["policy_no_train"] == 1 and rep["split_val"] == 1 and rep["heldout_uid"] == 1 and rep["split_test_locked"] == 1


def test_lut_apply_out_of_range():
    lut = np.array([0, 1, 2], np.int16)
    assert lut_apply(np.array([0, 1, 2, 7, -1]), lut).tolist() == [0, 1, 2, 0, 0]


def test_dice_groups():
    g = np.zeros((4, 4, 4), np.uint8); g[:2] = 1
    d = dice_groups(g, g, 2)
    assert d[0] == 1.0 and np.isnan(d[1])


def _make_case(tmp, name, shape=(48, 48, 48), seed=0):
    rng = np.random.default_rng(seed)
    ct = np.full(shape, -900, np.int16)
    ct[8:30, 8:30, 8:30] = 50          # "liver"
    ct[30:40, 30:40, 30:40] = 200      # "spleen"
    ct += rng.integers(-10, 10, shape).astype(np.int16)
    mk = np.zeros(shape, np.int16); mk[8:30, 8:30, 8:30] = 6; mk[30:40, 30:40, 30:40] = 1   # AMOS: 6 肝, 1 脾
    p1, p2 = str(tmp / f"{name}_ct.fmc"), str(tmp / f"{name}_mk.fmc")
    write_volume(p1, ct, {"case": name}); write_volume(p2, mk, {"case": name}, fill=0)
    return {"uid": f"amos22/{name}", "label_set": "amos22", "ct": p1, "mask": p2, "split": "train"}


def test_end_to_end_tiny_training_loss_decreases(tmp_path):
    items = [_make_case(tmp_path, f"c{i}", seed=i) for i in range(2)]
    specs = {"amos22": resolve_dataset("amos22", S1)}
    ds = SegCropDS(items, specs, crop=32, n_samples=64, seed=0)
    dl = torch.utils.data.DataLoader(ds, batch_size=4, num_workers=0, collate_fn=lambda b: collate_groups(b, specs))
    b0 = next(iter(dl))
    assert b0["x"].shape == (4, 1, 32, 32, 32) and b0["G"].shape == (4, 16, S1.n_classes)
    assert b0["y"].max() <= 15 and (b0["y"] > 0).any()

    torch.manual_seed(0)
    enc = ViT3D(ViT3DConfig(name="vit_t", img_size=(32,) * 3, patch_size=(16,) * 3, dim=48, depth=4, heads=3))
    net = SegNet(enc, SegHeadConfig(kind="hybrid", n_classes=S1.n_classes, dec_ch=(16, 16, 8, 8), cnn_ch=(4, 8, 8, 16)),
                 skip_layers=(1, 2, 3))
    opt = torch.optim.AdamW(net.param_groups(3e-3, enc_lr_mult=0.3), weight_decay=0)
    losses = []
    for step, b in enumerate(dl):
        o = marginal_seg_loss(net(b["x"]), b["y"], b["G"], b["k_valid"], b["sample_weight"], b["bg_weight"])
        opt.zero_grad(); o["loss"].backward(); opt.step(); losses.append(o["loss"].item())
        if step >= 15:
            break
    assert np.mean(losses[-4:]) < np.mean(losses[:4])
