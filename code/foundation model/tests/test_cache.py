import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.data import cache  # noqa: E402

META = {"uid": "t/a", "dataset": "t", "spacing": [1.5, 1.5, 1.5], "orig_spacing": [0.7, 0.7, 5.0],
        "orig_shape": [10, 10, 10], "orig_axcodes": "RAS", "target_spacing": [1.5, 1.5, 1.5],
        "flags": ["thick_z"], "hu_min": -2048.0, "hu_max": 3000.0}


def vol(shape=(70, 53, 41), seed=0):
    rng = np.random.RandomState(seed)
    a = rng.randint(-1024, 3071, size=shape).astype(np.int16)
    a[:20] = -1024
    return a


CODECS = [c for c in ("blosc", "zlib", "raw") if c != "blosc" or cache._blosc is not None]


@pytest.mark.parametrize("codec", CODECS)
@pytest.mark.parametrize("chunk", [(64, 64, 64), (32, 32, 32), (16, 64, 8)])
def test_roundtrip_exact(tmp_path, codec, chunk):
    a = vol()
    p = str(tmp_path / "a.fmc")
    r = cache.write_volume(p, a, META, chunk=chunk, codec=codec)
    assert r["path"] == p and r["shape"] == list(a.shape) and r["bytes"] == os.path.getsize(p)
    v = cache.CacheVolume(p)
    assert v.shape == a.shape
    assert v.meta["uid"] == "t/a" and v.meta["flags"] == ["thick_z"] and "created" in v.meta
    assert v.spacing == (1.5, 1.5, 1.5)
    out = v.read_all()
    assert out.dtype == np.int16 and np.array_equal(out, a)


def test_no_tmp_left_and_atomic(tmp_path):
    p = str(tmp_path / "sub" / "a.fmc")
    cache.write_volume(p, vol((8, 8, 8)), META)
    assert os.listdir(tmp_path / "sub") == ["a.fmc"]
    with pytest.raises(ValueError):
        cache.write_volume(p, vol((8, 8, 8)).astype(np.float32), META)
    assert os.listdir(tmp_path / "sub") == ["a.fmc"]


def test_crop_inside_matches_slice(tmp_path):
    a = vol()
    p = str(tmp_path / "a.fmc")
    cache.write_volume(p, a, META, chunk=(32, 32, 32))
    v = cache.CacheVolume(p)
    rng = np.random.RandomState(1)
    for _ in range(20):
        size = (int(rng.randint(1, 40)),) * 3
        st = tuple(int(rng.randint(0, s - z + 1)) for s, z in zip(a.shape, size))
        sl = tuple(slice(s, s + z) for s, z in zip(st, size))
        assert np.array_equal(v.read_crop(st, size), a[sl])


def test_crop_out_of_bounds_padding(tmp_path):
    a = vol((20, 21, 22))
    p = str(tmp_path / "a.fmc")
    cache.write_volume(p, a, META, chunk=(8, 8, 8))
    v = cache.CacheVolume(p)
    out = v.read_crop((-5, 10, 15), (12, 20, 12), pad_value=-777)
    ref = np.full((12, 20, 12), -777, np.int16)
    ref[5:12, 0:11, 0:7] = a[0:7, 10:21, 15:22]
    assert out.shape == (12, 20, 12) and out.dtype == np.int16
    assert np.array_equal(out, ref)
    # 完全在外面
    assert (v.read_crop((100, 0, 0), (4, 4, 4)) == -1024).all()
    assert (v.read_crop((-10, -10, -10), (5, 5, 5)) == -1024).all()
    # 大於體積
    big = v.read_crop((-10, -10, -10), (40, 40, 40))
    assert np.array_equal(big[10:30, 10:31, 10:32], a)
    assert (big[:10] == -1024).all()


def test_single_voxel_and_pickle_free_fork(tmp_path):
    a = vol((9, 9, 9))
    p = str(tmp_path / "a.fmc")
    cache.write_volume(p, a, META, chunk=(4, 4, 4))
    v = cache.CacheVolume(p)
    assert v.read_crop((3, 4, 5), (1, 1, 1))[0, 0, 0] == a[3, 4, 5]
    pid = os.fork()
    if pid == 0:
        ok = np.array_equal(v.read_crop((0, 0, 0), (9, 9, 9)), a)
        os._exit(0 if ok else 1)
    _, st = os.waitpid(pid, 0)
    assert os.WEXITSTATUS(st) == 0
    assert np.array_equal(v.read_all(), a)


def test_safe_case_id():
    assert cache.safe_case_id("train_1_a_1") == "train_1_a_1"
    s = cache.safe_case_id("a/b c")
    assert "/" not in s and " " not in s
    assert cache.safe_case_id("a/b") != cache.safe_case_id("a_b")
