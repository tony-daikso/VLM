import os
import sys

import nibabel as nib
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.data import nifti_utils as nu  # noqa: E402


def make_affine(axcodes, zooms):
    """依目標 axcodes（陣列各軸朝向）與各軸 zoom 建 affine。"""
    ornt = nib.orientations.axcodes2ornt(axcodes)  # 相對 RAS
    a = np.zeros((4, 4))
    a[3, 3] = 1
    for i, (ras_axis, flip) in enumerate(ornt):
        a[int(ras_axis), i] = flip * zooms[i]
    return a


def save(tmp_path, axcodes, zooms, shape=(8, 9, 10), name="a.nii.gz", dtype=np.int16, inter=None):
    aff = make_affine(axcodes, zooms)
    lo, hi = (0, 1300) if inter is not None else (-1000, 300)
    data = np.random.RandomState(0).randint(lo, hi, shape).astype(dtype)
    img = nib.Nifti1Image(data, aff)
    for i in range(3):
        img.header["pixdim"][i + 1] = zooms[i]
    p = str(tmp_path / name)
    nib.save(img, p)
    if inter is not None:
        patch_scl(p, 1.0, inter)
    return p


def patch_scl(p, slope, inter):
    """nibabel 存整數資料時會清掉 scl，直接改寫 header 的 scl_slope(112)/scl_inter(116)。"""
    import gzip
    import struct
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rb") as f:
        b = bytearray(f.read())
    b[112:120] = struct.pack("<ff", slope, inter)
    with op(p, "wb") as f:
        f.write(bytes(b))


@pytest.mark.parametrize("ax,z", [("LAS", 2), ("RAI", 2), ("LAI", 2), ("SLA", 0), ("LSA", 1), ("IPL", 0)])
def test_find_z_axis(ax, z):
    a = make_affine(ax, (1, 1, 1))
    assert "".join(nib.aff2axcodes(a)) == ax
    assert nu.find_z_axis(a, (5, 5, 5)) == z


def test_z_spacing_from_affine():
    a = make_affine("LAS", (0.7, 0.8, 5.0))
    assert nu.z_spacing_from_affine(a, 2) == pytest.approx(5.0)
    a = make_affine("SLA", (3.0, 0.7, 0.8))
    z = nu.find_z_axis(a)
    assert z == 0 and nu.z_spacing_from_affine(a, z) == pytest.approx(3.0)


def test_read_header_scl(tmp_path):
    p = save(tmp_path, "LAS", (0.8, 0.8, 5), inter=-1024)
    h = nu.read_header(p)
    assert h["shape"] == [8, 9, 10] and h["axcodes"] == "LAS"
    assert h["scl_inter"] == -1024 and h["scl_slope"] == 1
    assert nu.read_header(str(tmp_path / "nope.nii.gz")) is None


def hdr_for(ax, zooms, shape=(64, 64, 40)):
    a = make_affine(ax, zooms)
    return {"affine": a, "axcodes": "".join(nib.aff2axcodes(a)), "shape": list(shape)}


def test_classify_ok_variants():
    assert nu.classify_orientation(hdr_for("LAS", (0.8, 0.8, 5))) == "ok"
    assert nu.classify_orientation(hdr_for("LAI", (0.8, 0.8, 1.25))) == "ok"
    # z 軸在 axis 0 與 1，spacing 正常（z 軸被正確識別）
    h = hdr_for("SLA", (5.0, 0.8, 0.8))
    assert nu.analyze_orientation(h)["z_axis"] == 0
    assert nu.classify_orientation(h) == "ok"
    h = hdr_for("LSP", (0.8, 5.0, 0.8))
    assert nu.analyze_orientation(h)["z_axis"] == 1


def test_classify_z_invalid():
    assert nu.classify_orientation(hdr_for("LAS", (0.8, 0.8, 22))) == "z_invalid"
    assert nu.classify_orientation(hdr_for("LAS", (0.8, 0.8, 460))) == "z_invalid"
    assert nu.classify_orientation(hdr_for("LAS", (0.8, 0.8, 0.05))) == "z_invalid"


def test_classify_affine_suspect():
    # BIMCV 型：affine 把 axis1 標成 S（平面大小的 spacing），axis2 標成 P 帶有厚度
    assert nu.classify_orientation(hdr_for("LSP", (0.7, 0.7, 5.0))) == "affine_suspect"
    assert nu.classify_orientation(hdr_for("PSR", (0.7, 0.7, 5.0))) == "affine_suspect"
    # 第 3 軸與平面相近的 LSP 也要標記
    assert nu.classify_orientation(hdr_for("LSP", (0.7, 0.7, 0.7))) == "affine_suspect"


def test_classify_unreadable():
    assert nu.classify_orientation(None) == "unreadable"


def test_hu_sample_stats_applies_scl(tmp_path):
    # raw 值 0..~1300，加 scl_inter -1024 後應落在 HU 合理範圍
    shape = (16, 16, 12)
    rng = np.random.RandomState(1)
    raw = rng.randint(0, 1300, shape).astype(np.int16)
    raw[:4] = 0  # 空氣 (-1024)
    img = nib.Nifti1Image(raw, make_affine("LAS", (1, 1, 5)))
    p = str(tmp_path / "h.nii.gz")
    nib.save(img, p)
    patch_scl(p, 1.0, -1024.0)
    s = nu.hu_sample_stats(p, n_slices=6)
    assert s["ok"] and s["min"] == -1024 and s["air_frac"] > 0.2
    assert s["hu_ok"], s
    # 忽略 scl 的 raw 版本（median > 400 之類）— 以未縮放 inter=0 檔案檢查不合理判斷
    img2 = nib.Nifti1Image((raw.astype(np.int32) + 5000).astype(np.int16), make_affine("LAS", (1, 1, 5)))
    p2 = str(tmp_path / "bad.nii.gz")
    nib.save(img2, p2)
    s2 = nu.hu_sample_stats(p2, n_slices=6)
    assert not s2["hu_ok"] and "median_out_of_range" in s2["reasons"]


def test_hu_sample_z_axis_not_2(tmp_path):
    p = save(tmp_path, "SLA", (5.0, 0.8, 0.8), shape=(6, 20, 20), inter=-1024)
    s = nu.hu_sample_stats(p, n_slices=4)
    assert s["ok"] and s["n_slices"] == 4


def test_read_npz_meta(tmp_path):
    p = str(tmp_path / "a.npz")
    np.savez_compressed(p, image=np.zeros((10, 20, 30), np.int16), spacing=np.array([1.0, 1.0, 5.0]))
    m = nu.read_npz_meta(p)
    assert m["shape"] == [10, 20, 30] and m["main_key"] == "image"
    assert m["spacing"] == [1.0, 1.0, 5.0] and m["affine"] is None
    assert nu.read_npz_meta(str(tmp_path / "x.npz")) is None
