"""scripts/train_mae.py 的單元測試：合成資料 CPU 小模型 — loss 下降、續訓一致、encoder-only 權重、lr 排程、日誌欄位。"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("train_mae", ROOT / "scripts" / "train_mae.py")
tm = importlib.util.module_from_spec(_spec)
sys.modules["train_mae"] = tm
_spec.loader.exec_module(tm)


def tiny_cfg(tmp_path, **train_over):
    cfg = tm.load_config(None, [
        "run_name=t", "model.name=vit_t", "model.dim=48", "model.depth=2", "model.heads=3",
        "model.patch_size=[8,8,8]", "model.decoder_dim=48", "model.decoder_depth=2", "model.decoder_heads=3",
        "data.crop=[32,32,32]", "data.val_volumes=8", "data.num_workers=0",
        "train.batch_size_per_gpu=4", "train.steps_per_epoch=3", "train.total_steps=12", "train.log_every=1",
        "train.val_every=100", "train.save_every=2", "train.milestone_every=4", "train.val_batch_size=4",
        "optim.base_lr=1e-3", "optim.lr_ref_batch=4", "optim.warmup_steps=2", "optim.grad_clip=1.0",
        f"train.out_root={tmp_path}"])
    cfg["train"].update(train_over)
    return cfg


class A:
    def __init__(self, **kw):
        self.synthetic, self.resume, self.max_steps = True, "none", 0
        self.out_root, self.time_limit_min, self.dry_run_data = None, None, 0
        self.__dict__.update(kw)


def read_log(run_dir):
    return [json.loads(l) for l in (Path(run_dir) / "log.jsonl").read_text().splitlines()]


def step_recs(run_dir):
    return {r["step"]: r for r in read_log(run_dir) if "loss" in r and "event" not in r}


def test_lr_schedule():
    cfg = tm.load_config(None, ["optim.base_lr=1e-3", "optim.lr_ref_batch=4", "optim.warmup_steps=10",
                                "train.total_steps=110", "train.batch_size_per_gpu=4"])
    assert tm.peak_lr(cfg, 8) == pytest.approx(1e-3 * 32 / 4)  # 全域 batch 32 -> 8x
    pk = tm.peak_lr(cfg, 1)
    assert tm.lr_at(0, cfg, 1) == pytest.approx(pk / 10)
    assert tm.lr_at(9, cfg, 1) == pytest.approx(pk)
    assert tm.lr_at(110, cfg, 1) == pytest.approx(pk * 0.01)
    assert pk * 0.01 < tm.lr_at(60, cfg, 1) < pk


def test_param_groups_no_decay_on_1d(tmp_path):
    m = tm.build_model(tiny_cfg(tmp_path))
    g = tm.param_groups(m, 0.05)
    assert all(p.ndim >= 2 for p in g[0]["params"]) and g[1]["weight_decay"] == 0.0
    assert sum(len(x["params"]) for x in g) == len(list(m.parameters()))


def test_train_loss_decreases_and_artifacts(tmp_path):
    cfg = tiny_cfg(tmp_path, total_steps=30, steps_per_epoch=10)
    cfg["optim"]["warmup_steps"] = 3
    res = tm.train(cfg, A())
    run = Path(res["run_dir"])
    recs = step_recs(run)
    steps = sorted(recs)
    assert steps[0] == 2 and steps[-1] == 30  # 第 1 步為暖機，不計入統計
    first = recs[steps[0]]["loss"]
    last = sum(recs[s]["loss"] for s in steps[-3:]) / 3
    assert last < first
    for k in ("loss", "lr", "samples_per_s", "data_wait_frac", "step_ms", "grad_norm", "gpu_util_1min"):
        assert k in recs[30]
    assert (run / "config.yaml").exists() and (run / "run_info.json").exists()
    assert (run / "encoder_final.pt").exists()
    assert any(r.get("event") == "val" for r in read_log(run))
    assert len(list(run.glob("ckpt_step*.pt"))) <= 3  # prune 保留最近 3 個
    assert list(run.glob("ckpt_ms*.pt"))  # 里程碑保留


def test_resume_continues_step_and_lr(tmp_path):
    cfg = tiny_cfg(tmp_path, total_steps=12, steps_per_epoch=5)
    r1 = tm.train(cfg, A(max_steps=6))
    run = Path(r1["run_dir"])
    ck = sorted(run.glob("ckpt_step*.pt"))[-1]
    st = torch.load(ck, weights_only=False)
    assert st["step"] == 6 and st["extra"]["epoch"] >= 1
    assert st["scheduler"]["last_epoch"] == 6
    (run / "log.jsonl").unlink()
    r2 = tm.train(cfg, A(resume="auto"))
    recs = read_log(run)
    assert [r for r in recs if r.get("event") == "resume"][0]["step"] == 6
    sr = step_recs(run)
    assert min(sr) == 8 and max(sr) == 12  # 續訓第 1 步（step 7）為暖機
    assert r2["step"] == 12
    # 日誌的 lr 是該步 optimizer 結束後 sched.step() 的值 = lr_at(step)
    for s in (8, 12):
        assert sr[s]["lr"] == pytest.approx(tm.lr_at(s, cfg, 1))


def test_resume_lr_matches_uninterrupted(tmp_path):
    cfg = tiny_cfg(tmp_path, total_steps=12, steps_per_epoch=5)
    a = tm.train(dict(cfg, run_name="a"), A())
    la = {s: r["lr"] for s, r in step_recs(a["run_dir"]).items()}
    cb = dict(cfg, run_name="b")
    tm.train(cb, A(max_steps=6))
    tm.train(cb, A(resume="auto"))
    lb = {s: r["lr"] for s, r in step_recs(Path(tmp_path) / "b").items()}
    for s in (8, 10, 12):
        assert lb[s] == pytest.approx(la[s])


def test_encoder_only_weights_loadable(tmp_path):
    from fm.models.vit3d import ViT3D, ViT3DConfig
    cfg = tiny_cfg(tmp_path, total_steps=4, steps_per_epoch=4)
    r = tm.train(cfg, A())
    st = torch.load(Path(r["run_dir"]) / "encoder_final.pt", weights_only=False)
    assert st["step"] == 4
    ec = dict(st["encoder_cfg"])
    ec["img_size"], ec["patch_size"] = tuple(ec["img_size"]), tuple(ec["patch_size"])
    enc = ViT3D(ViT3DConfig(**ec))
    enc.load_state_dict(st["encoder"])
    assert enc(torch.rand(1, 1, 32, 32, 32)).shape == (1, 64, 48)
    assert not any(k.startswith("decoder") for k in st["encoder"])


def test_time_limit_stops_early_and_saves(tmp_path):
    cfg = tiny_cfg(tmp_path, total_steps=1000, steps_per_epoch=100, sync_every=2)
    r = tm.train(cfg, A(time_limit_min=1e-6))
    assert r["stop_reason"] == "time_limit_or_signal" and r["step"] < 1000
    assert (Path(r["run_dir"]) / "encoder_latest.pt").exists()
    assert list(Path(r["run_dir"]).glob("ckpt_step*.pt"))


def test_low_util_watch():
    w = tm.LowUtilWatch(thr=70, minutes=5, wait_thr=0.2)
    assert not w.update(30, 0.5, now=0)
    assert not w.update(30, 0.5, now=200)
    assert w.update(30, 0.5, now=301)       # 連續 5 分鐘 -> 警告
    assert not w.update(30, 0.5, now=302)   # 警告後重新計時
    assert not w.update(90, 0.5, now=400)   # 使用率恢復 -> 重置
    assert not w.update(30, 0.05, now=700)  # 資料等待比例低 -> 不算資料瓶頸


def test_done_union_and_pool_missing(tmp_path):
    """_done.s*.tsv 分片與目錄掃描：已存在的 .fmc 算完成，不存在的算缺失。"""
    import pandas as pd
    root = tmp_path / "cache"
    (root / "dsA").mkdir(parents=True)
    (root / "dsA" / "c1.fmc").write_bytes(b"x")
    (root / "dsA" / "_done.s0.tsv").write_text("uid\tpath\tbytes\ndsA/c2\t%s\t1\ndsA/c3\ttruncated" % (root / "dsA" / "c2.fmc"))
    df = pd.DataFrame({"uid": ["dsA/c1", "dsA/c2", "dsA/c3", "dsA/c4"], "dataset": "dsA",
                       "case_id": ["c1", "c2", "c3", "c4"]})
    m = tm.build_done_maps(df, str(root))["dsA"]
    assert set(m) == {"dsA/c1", "dsA/c2"}  # c3 路徑被截斷（非 .fmc）忽略，c4 不存在


def test_defaults_and_data_wait_excludes_h2d():
    assert tm.DEFAULT_CFG["train"]["steps_per_epoch"] == 5000
    assert tm.DEFAULT_CFG["data"]["K"] == 1 and tm.DEFAULT_CFG["data"]["align"] == 0
    import inspect
    src = inspect.getsource(tm.train)
    i = src.index("w_wait += time.perf_counter() - tw")
    j = src.index('x = batch["image"].to(device')
    assert i < j  # 等待時間在 .to(device) 之前結算


def test_train_loader_infinite_persistent_and_resume_seed(tmp_path, monkeypatch):
    """真實資料路徑（假 CacheVolume）：無限串流、persistent、float16；不同起始 epoch 種子不同。"""
    import numpy as np
    import pandas as pd
    import fm.data.ssl_dataset as S

    class Vol:
        def __init__(self, p):
            self.shape, self.meta = (40, 40, 40), {}

        def read_crop(self, start, size, pad_value=-1024):
            return np.full(size, 100, np.int16)
    monkeypatch.setattr(S, "_default_volume_factory", Vol)
    df = pd.DataFrame({"uid": [f"a/{i}" for i in range(20)], "dataset": "a", "case_id": [str(i) for i in range(20)]})
    maps = {"a": {u: "x" for u in df["uid"]}}
    cfg = tiny_cfg(tmp_path)
    cfg["data"]["num_workers"] = 0
    ds, loader = tm.make_train_loader(cfg, df, maps, None, 0, 1, epoch=0)
    assert ds.length is None
    it = iter(loader)
    b = next(it)
    assert b["image"].dtype == torch.float16 and b["image"].shape == (4, 1, 32, 32, 32)
    for _ in range(20):
        next(it)  # 超過 steps_per_epoch(3) 也不會結束
    ds2, l2 = tm.make_train_loader(cfg, df, maps, None, 0, 1, epoch=7)
    assert list(next(iter(l2))["uid"]) != list(next(iter(tm.make_train_loader(cfg, df, maps, None, 0, 1, epoch=0)[1]))["uid"])
    # 有限長度（dry-run 用）
    ds3, l3 = tm.make_train_loader(cfg, df, maps, 8, 0, 1)
    assert ds3.length == 8 and len(list(l3)) == 2
