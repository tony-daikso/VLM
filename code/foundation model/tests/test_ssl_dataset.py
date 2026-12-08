import os
from collections import Counter

import numpy as np
import pandas as pd
import pytest
import torch

from fm.data.ssl_dataset import CTCropDataset, make_loader, measure_throughput, read_done_paths


class FakeCacheVolume:
    """記憶體風格的假 CacheVolume（以 .npy 當儲存，跨 spawn 也可用）。介面同 fm.data.cache.CacheVolume。"""

    def __init__(self, path):
        self._a = np.load(path)
        self.shape = tuple(self._a.shape)
        self.meta = {}

    def read_crop(self, start, size, pad_value=-1024):
        out = np.full(size, pad_value, dtype=np.int16)
        src, dst = [], []
        for s, c, n in zip(start, size, self.shape):
            lo, hi = max(s, 0), min(s + c, n)
            if hi <= lo:
                return out
            src.append(slice(lo, hi))
            dst.append(slice(lo - s, hi - s))
        out[tuple(dst)] = self._a[tuple(src)]
        return out

    def read_all(self):
        return self._a


def body_volume(shape, rng):
    a = np.full(shape, -1000, np.int16)
    a[4:-4, 4:-4, 4:-4] = rng.integers(-200, 300, size=tuple(s - 8 for s in shape))
    return a


def build(tmp_path, counts, shape=(40, 40, 40), missing=None, bad=None):
    """counts: {dataset: n}；missing: 不寫入 _done 的 uid 集合；bad: 寫入 _done 但檔案不存在的 uid 集合。"""
    rng = np.random.default_rng(0)
    rows = []
    for ds, n in counts.items():
        d = tmp_path / ds
        d.mkdir(exist_ok=True)
        done = ["uid\tpath\tbytes\tshape\tsec"]
        for i in range(n):
            uid = f"{ds}/c{i}"
            p = d / f"c{i}.npy"
            rows.append(dict(uid=uid, dataset=ds, case_id=f"c{i}"))
            if missing and uid in missing:
                continue
            if not (bad and uid in bad):
                np.save(p, body_volume(shape, rng))
            done.append(f"{uid}\t{p}\t0\t{shape}\t0")
        (d / "_done.tsv").write_text("\n".join(done) + "\n")
    return pd.DataFrame(rows), str(tmp_path)


def mkds(df, root, **kw):
    kw.setdefault("crop", (16, 16, 16))
    kw.setdefault("volume_factory", FakeCacheVolume)
    return CTCropDataset(df, root, **kw)


def test_shapes_range_keys(tmp_path):
    df, root = build(tmp_path, {"a": 3, "b": 3})
    ds = mkds(df, root, length=6, num_crops=2)
    out = list(ds)
    assert len(out) == 6
    for s in out:
        x = s["image"]
        assert x.shape == (1, 16, 16, 16) and x.dtype == torch.float32
        assert -1.0 <= x.min() and x.max() <= 1.0
        assert s["images"].shape == (2, 1, 16, 16, 16)
        assert s["uid"].startswith(s["dataset"] + "/")


def test_window_scaling(tmp_path):
    df, root = build(tmp_path, {"a": 1})
    ds = mkds(df, root, length=1, flip=False, hu_window=(-1000, 1000), min_foreground_frac=0.0, crop=(40, 40, 40))
    x = next(iter(ds))["image"][0].numpy()
    a = np.load(tmp_path / "a" / "c0.npy").astype(np.float32)
    np.testing.assert_allclose(x, np.clip(a, -1000, 1000) / 1000.0, atol=1e-6)
    ds = mkds(df, root, length=1, flip=False, hu_window=(-200, 300), min_foreground_frac=0.0, crop=(40, 40, 40))
    x = next(iter(ds))["image"][0].numpy()
    assert x.min() == -1.0 and x.max() <= 1.0


def test_temperature_sampling_ratio(tmp_path):
    df, root = build(tmp_path, {"big": 64, "small": 4}, shape=(20, 20, 20))
    ds = mkds(df, root, length=None, crop=(8, 8, 8), dataset_temperature=0.5)
    p = ds.dataset_probs()
    assert p["big"] / p["small"] == pytest.approx(4.0)  # sqrt(64/4)
    ds1 = mkds(df, root, dataset_temperature=1.0)
    assert ds1.dataset_probs()["big"] / ds1.dataset_probs()["small"] == pytest.approx(16.0)
    ds0 = mkds(df, root, dataset_temperature=0.0)
    assert ds0.dataset_probs()["big"] == pytest.approx(0.5)
    # 經驗比例
    ds = mkds(df, root, length=4000, crop=(8, 8, 8), seed=1)
    c = Counter(s["dataset"] for s in ds)
    frac_big = c["big"] / 4000
    assert abs(frac_big - p["big"]) < 0.03


def test_rank_and_worker_seeds_differ(tmp_path):
    df, root = build(tmp_path, {"a": 20})
    seqs = []
    for rank in range(3):
        ds = mkds(df, root, length=30, rank=rank, world_size=3, seed=7)
        seqs.append([s["uid"] for s in ds])
        assert len(seqs[-1]) == 10  # 30 / 3 ranks
    assert len({tuple(s) for s in seqs}) == 3
    # 同 rank、同 epoch 可重現；換 epoch 不同
    a = [s["uid"] for s in mkds(df, root, length=10, rank=0, world_size=1, seed=7)]
    b = [s["uid"] for s in mkds(df, root, length=10, rank=0, world_size=1, seed=7)]
    assert a == b
    ds = mkds(df, root, length=10, rank=0, world_size=1, seed=7)
    ds.set_epoch(1)
    assert [s["uid"] for s in ds] != a


def test_dataloader_workers_distinct_streams(tmp_path):
    df, root = build(tmp_path, {"a": 50})
    ds = mkds(df, root, length=64, seed=3, rank=0, world_size=1)
    loader = make_loader(ds, batch_size=4, num_workers=2, pin_memory=False, persistent_workers=False)
    uids = []
    n = 0
    for b in loader:
        assert b["image"].shape == (4, 1, 16, 16, 16)
        uids += list(b["uid"])
        n += 1
    assert n == 16 and len(uids) == 64
    # 兩個 worker 各 32 個、不同種子 → 前 32 個序列不同（以 batch 交錯，故比較奇偶 batch 區塊）
    w0 = [u for i, u in enumerate(uids) if (i // 4) % 2 == 0]
    w1 = [u for i, u in enumerate(uids) if (i // 4) % 2 == 1]
    assert w0 != w1


def test_missing_and_bad_files_skipped(tmp_path):
    miss = {"a/c0", "a/c1"}
    bad = {"a/c2"}
    df, root = build(tmp_path, {"a": 6, "b": 2}, missing=miss, bad=bad)
    ds = mkds(df, root, length=60)
    assert ds.n_missing == 2 and ds.missing_by_dataset == {"a": 2}
    out = list(ds)
    assert len(out) == 60
    assert not ({s["uid"] for s in out} & (miss | bad))
    assert ds.runtime_skipped.value > 0  # 壞檔被跳過並計數，沒有例外
    # 整個資料集沒有 _done.tsv
    os.remove(tmp_path / "b" / "_done.tsv")
    ds = mkds(df, root, length=10)
    assert "b" not in ds.datasets and ds.n_missing == 4


def test_all_missing_does_not_hang(tmp_path):
    df, root = build(tmp_path, {"a": 3}, bad={"a/c0", "a/c1", "a/c2"})
    assert list(mkds(df, root, length=5)) == []
    df2 = df.iloc[:0]
    assert list(mkds(df2, root, length=5)) == []


def test_foreground_retry(tmp_path):
    # 體積只有小區塊有組織：小 crop 多半落在空氣；retry 後前景比例應明顯高於不 retry
    d = tmp_path / "a"
    d.mkdir()
    a = np.full((64, 64, 64), -1000, np.int16)
    a[20:44, 20:44, 20:44] = 100
    np.save(d / "c0.npy", a)
    (d / "_done.tsv").write_text(f"uid\tpath\nA/c0\t{d / 'c0.npy'}\n".replace("A/", "a/"))
    df = pd.DataFrame([dict(uid="a/c0", dataset="a", case_id="c0")])
    def mean_fg(**kw):
        ds = mkds(df, str(tmp_path), length=100, crop=(16, 16, 16), flip=False, seed=0, **kw)
        return np.mean([(s["image"] > (-500 + 1000) / 1000 * 2 - 1).float().mean().item() for s in ds])
    no_retry = mean_fg(max_retries=1, min_foreground_frac=0.5)
    retry = mean_fg(max_retries=30, min_foreground_frac=0.5)
    assert retry > no_retry + 0.1


def test_crop_larger_than_volume_pads(tmp_path):
    df, root = build(tmp_path, {"a": 2}, shape=(10, 10, 10))
    s = next(iter(mkds(df, root, length=1, crop=(16, 16, 16), min_foreground_frac=0.0)))
    assert s["image"].shape == (1, 16, 16, 16)


def test_windowed_skipped_by_default(tmp_path):
    df, root = build(tmp_path, {"a": 3, "w": 3})
    df["intensity_kind"] = np.where(df["dataset"] == "w", "windowed_uint8", "hu")
    ds = mkds(df, root, length=20)
    assert ds.datasets == ["a"] and ds.n_windowed_skipped == 3
    ds = mkds(df, root, length=20, include_windowed=True)
    assert ds.datasets == ["a", "w"]
    assert all(-1 <= s["image"].min() and s["image"].max() <= 1 for s in ds)


def test_read_done_paths_relative_and_headerless(tmp_path):
    d = tmp_path / "x"
    d.mkdir()
    (d / "v.npy").write_bytes(b"")
    (d / "_done.tsv").write_text("x/v\tv.npy\t1\n")
    assert read_done_paths(str(tmp_path), "x") == {"x/v": str(d / "v.npy")}


def test_throughput_function(tmp_path):
    df, root = build(tmp_path, {"a": 5})
    ds = mkds(df, root, length=None)
    r = measure_throughput(make_loader(ds, batch_size=2, num_workers=0, pin_memory=False), n_batches=5, warmup=1)
    assert r["batches"] == 5 and r["samples"] == 10 and r["samples_per_s"] > 0


# ---- 併入的快速路徑：LUT 位元相同、K、align、out_dtype、in_order、persistent ----
def test_lut_bitwise_equal_to_normalize_flip_half(tmp_path):
    df, root = build(tmp_path, {"a": 1}, shape=(24, 24, 24))
    for window in [(-1000, 1000), (-200, 300)]:
        for dt in (torch.float32, torch.float16):
            ds = mkds(df, root, length=1, hu_window=window, out_dtype=dt, crop=(16, 16, 16), min_foreground_frac=0.0, seed=5)
            rng = np.random.default_rng(11)
            arr = np.random.default_rng(1).integers(-1500, 3500, size=(16, 16, 16)).astype(np.int16)
            got = ds._to_tensor(arr, rng, False)[0].numpy()
            r2 = np.random.default_rng(11)
            x = ds._normalize(arr, False)
            for ax in range(3):
                if r2.random() < 0.5:
                    x = np.flip(x, axis=ax)
            ref = np.ascontiguousarray(x).astype(np.float16 if dt == torch.float16 else np.float32)
            assert got.dtype == ref.dtype and got.tobytes() == ref.tobytes()


def test_K_crops_per_volume_and_num_crops_compat(tmp_path):
    df, root = build(tmp_path, {"a": 5})
    ds = mkds(df, root, length=12, K=3)
    out = list(ds)
    assert len(out) == 12
    uids_ = [s["uid"] for s in out]
    assert all(uids_[i] == uids_[i + 1] == uids_[i + 2] for i in range(0, 12, 3))  # 同體積連續 K 個
    assert all("images" not in s for s in out)
    ds = mkds(df, root, length=4, K=2, num_crops=2)
    assert all(s["images"].shape == (2, 1, 16, 16, 16) for s in ds)
    # 預設 K=1、align=0
    d0 = mkds(df, root)
    assert d0.K == 1 and d0.align == 0


def test_align_start_positions(tmp_path):
    class Rec:
        shape = (80, 80, 80)
        meta = {}
        starts = []

        def read_crop(self, start, size, pad_value=-1024):
            Rec.starts.append(tuple(start))
            return np.zeros(size, np.int16)
    df, root = build(tmp_path, {"a": 1}, shape=(8, 8, 8))
    ds = mkds(df, root, align=8, crop=(16, 16, 16), min_foreground_frac=0.0, volume_factory=lambda p: Rec())
    rng = np.random.default_rng(0)
    for _ in range(50):
        ds._sample_crop(Rec(), rng)
    assert all(a % 8 == 0 for st in Rec.starts for a in st) and any(a > 0 for st in Rec.starts for a in st)
    Rec.starts.clear()
    ds = mkds(df, root, align=0, crop=(16, 16, 16), min_foreground_frac=0.0)
    for _ in range(50):
        ds._sample_crop(Rec(), rng)
    assert any(a % 8 for st in Rec.starts for a in st)


def test_out_dtype_float16_and_loader_in_order_persistent(tmp_path):
    df, root = build(tmp_path, {"a": 20})
    ds = mkds(df, root, length=None, seed=2, out_dtype=torch.float16)
    loader = make_loader(ds, batch_size=4, num_workers=2, pin_memory=False, persistent_workers=True)
    assert loader.persistent_workers
    if hasattr(loader, "in_order"):
        assert loader.in_order is False
    it = iter(loader)
    for _ in range(10):  # 無限串流：單一 iterator 可一直取
        b = next(it)
        assert b["image"].dtype == torch.float16 and b["image"].shape == (4, 1, 16, 16, 16)
    loader2 = make_loader(ds, batch_size=4, num_workers=2, pin_memory=False, persistent_workers=False, in_order=True)
    if hasattr(loader2, "in_order"):
        assert loader2.in_order is True
    del it, loader, loader2


def test_epoch_in_seed_set_before_workers_start(tmp_path):
    df, root = build(tmp_path, {"a": 30})
    def first(epoch):
        ds = mkds(df, root, length=None, seed=4, rank=0, world_size=1)
        ds.set_epoch(epoch)
        l = make_loader(ds, batch_size=4, num_workers=1, pin_memory=False, persistent_workers=True)
        return list(next(iter(l))["uid"])
    assert first(0) == first(0)
    assert first(0) != first(3)  # 續訓以不同起始 epoch 建構 -> 不重播
