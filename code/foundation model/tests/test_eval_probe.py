import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from fm.data.cache import cache_path, write_volume
from fm.eval.encoder_io import build_random_encoder, load_encoder, parse_encoder_args
from fm.eval.features import aggregate, axis_starts, encode_tiles, load_tiles, normalize_hu, tile_starts
from fm.eval.inspect_data import build_inspect_table
from fm.eval.probe import auc_ci, fit_probe, predict, sample_subset
from fm.models.vit3d import ViT3D

TINY = dict(name="vit_t", img_size=(32, 32, 32), patch_size=(16, 16, 16), dim=48, depth=12, heads=3)


def test_random_encoder_deterministic_and_rng_safe():
    torch.manual_seed(123)
    a0 = torch.rand(1).item()
    torch.manual_seed(123)
    e1 = build_random_encoder(0, TINY)
    assert torch.rand(1).item() == a0   # 呼叫端 RNG 未被改動
    e1b = build_random_encoder(0, TINY)
    e2 = build_random_encoder(1, TINY)
    w = lambda e: e.blocks[0].attn.qkv.weight
    assert torch.equal(w(e1), w(e1b)) and not torch.equal(w(e1), w(e2))


def test_load_encoder_roundtrip(tmp_path):
    from dataclasses import asdict
    e = build_random_encoder(3, TINY)
    p = tmp_path / "encoder_final.pt"
    torch.save({"encoder": e.state_dict(), "encoder_cfg": asdict(e.cfg), "step": 1, "pretrain_cfg": {}}, p)
    e2 = load_encoder(str(p))
    assert torch.equal(e.patch_embed.proj.weight, e2.patch_embed.proj.weight)
    assert isinstance(load_encoder("random:0"), ViT3D)
    with pytest.raises(FileNotFoundError):
        load_encoder(str(tmp_path / "nope.pt"))
    assert parse_encoder_args(["a=random:1", "/x/run1/encoder_final.pt"]) == {"a": "random:1", "run1": "/x/run1/encoder_final.pt"}


def test_tile_coverage():
    for size in (50, 128, 129, 300, 340):
        s = axis_starts(size, 128, 128)
        covered = np.zeros(size, bool)
        for st in s:
            covered[max(0, st):min(size, st + 128)] = True
        assert covered.all(), size
    assert axis_starts(50, 128, 128) == [-78]
    t = tile_starts((300, 300, 300), 128, 128, max_tiles=5)
    assert len(t) == 5 and len(set(t)) == 5


def test_normalize_hu():
    v = normalize_hu(np.array([-3000, -1000, 0, 1000, 4000], np.int16))
    assert np.allclose(v.astype(np.float32), [-1, -1, 0, 1, 1])


def _write(path, arr):
    write_volume(str(path), arr.astype(np.int16), {"spacing": [1.5] * 3})


def test_load_tiles_and_encode(tmp_path):
    arr = np.full((70, 40, 36), -1000, np.int16)
    arr[10:60, 5:35, 5:30] = 40       # 軟組織區塊（前景）
    p = tmp_path / "v.fmc"
    _write(p, arr)
    tiles, starts, shape = load_tiles(str(p), crop=32, stride=32, max_tiles=48, min_fg=0.05)
    assert tiles.shape[1:] == (1, 32, 32, 32) and tiles.dtype == torch.float16 and len(starts) == tiles.shape[0]
    enc = build_random_encoder(0, TINY).eval()
    pt = encode_tiles(enc, tiles, torch.device("cpu"), chunk=4, layers=(6, 9, 12), amp=False)
    assert pt.shape == (tiles.shape[0], 3, 48)
    ag = aggregate(pt)
    assert ag.shape == (3, 2, 48) and (ag[:, 1] >= ag[:, 0] - 1e-6).all()


def test_load_tiles_all_background_keeps_one(tmp_path):
    p = tmp_path / "bg.fmc"
    _write(p, np.full((40, 40, 40), -1024, np.int16))
    tiles, starts, _ = load_tiles(str(p), crop=32, stride=32, min_fg=0.05)
    assert tiles.shape[0] == 1


def test_sample_subset_by_patient():
    pid = np.repeat(np.arange(100), 3)
    idx = sample_subset(pid, 60, seed=1)
    assert len(idx) == 60 and (np.diff(idx) > 0).all()
    assert np.array_equal(idx, sample_subset(pid, 60, seed=1))
    assert not np.array_equal(idx, sample_subset(pid, 60, seed=2))
    assert len(sample_subset(pid, 0 + 10 ** 6, seed=0)) == 300
    assert len(np.unique(pid[idx])) <= 21   # 約 20 個 patient 的所有樣本（截斷）


def test_probe_separable_and_random():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    X = rng.normal(size=(400, 20)); X[:, 0] += 2.5 * y
    m = fit_probe(X[:300], y[:300], seed=0)
    auc, lo, hi = auc_ci(y[300:], predict(m, X[300:]))
    assert auc > 0.9 and lo <= auc <= hi
    Xr = rng.normal(size=(400, 20))
    m = fit_probe(Xr[:300], y[:300], seed=0)
    assert abs(auc_ci(y[300:], predict(m, Xr[300:]))[0] - 0.5) < 0.2


def _mk_index(tmp_path, rows):
    cr = tmp_path / "cache"
    recs = []
    for r in rows:
        recs.append(dict(uid=f"inspect/{r['c']}", dataset="inspect", case_id=r["c"], patient_id=r["p"], split=r["s"],
                         orient_flag=r.get("o", "ok"), shape=json.dumps([100, 100, r.get("z", 100)]),
                         notes=f"impression_id={r['i']}; CTPA"))
        if r.get("cache", True):
            os.makedirs(os.path.dirname(cache_path(str(cr), "inspect", r["c"])), exist_ok=True)
            open(cache_path(str(cr), "inspect", r["c"]), "wb").write(b"x")
    pd.DataFrame(recs).to_parquet(tmp_path / "ALL.parquet")
    lab = pd.DataFrame({"impression_id": [str(r["i"]) for r in rows], "pe_positive": [str(r.get("y", 0)) for r in rows]})
    lab.to_csv(tmp_path / "labels.tsv", sep="\t", index=False)
    return str(tmp_path / "ALL.parquet"), str(cr), str(tmp_path / "labels.tsv")


def test_inspect_table_filters(tmp_path):
    rows = [dict(c="a", p="1", s="train", i=1, y=1), dict(c="b", p="2", s="val", i=2),
            dict(c="t", p="3", s="test", i=3),                      # test 永不回傳
            dict(c="z", p="4", s="train", i=4, o="z_invalid"),
            dict(c="m", p="5", s="train", i=5, cache=False),
            dict(c="l", p="6", s="train", i=6, z=10),               # 定位片
            dict(c="d", p="7", s="train", i=7, y=1)]
    idx, cr, lp = _mk_index(tmp_path, rows)
    d, st = build_inspect_table(idx, cr, labels_path=lp)
    assert set(d.case_id) == {"a", "b", "d"} and set(d.split) == {"train", "val"}
    assert st["cache_missing"] == 1 and st["z_too_small"] == 1 and st["train"]["pos"] == 2


def test_inspect_patient_leak_detected(tmp_path):
    rows = [dict(c="a", p="1", s="train", i=1), dict(c="b", p="1", s="val", i=2)]
    idx, cr, lp = _mk_index(tmp_path, rows)
    with pytest.raises(AssertionError):
        build_inspect_table(idx, cr, labels_path=lp)
