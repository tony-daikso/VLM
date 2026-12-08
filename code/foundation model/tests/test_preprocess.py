import gzip
import io
import os
import struct
import sys
import tarfile
import zipfile

import nibabel as nib
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.data import preprocess as pp  # noqa: E402


def lps_affine(zooms=(1.0, 1.0, 1.0), origin=(5.0, -3.0, 7.0)):
    a = np.diag([-zooms[0], -zooms[1], zooms[2], 1.0])  # 陣列軸 = L, P, S
    a[:3, 3] = origin
    return a


def write_nii(path, raw, aff, slope=1.0, inter=0.0, gz=True):
    """寫 int16 NIfTI，並直接修補 header 的 scl_slope/scl_inter（避開 nibabel 存檔時重算）。"""
    img = nib.Nifti1Image(raw, aff)
    img.header.set_data_dtype(np.int16)
    buf = io.BytesIO()
    img.to_file_map({"header": nib.FileHolder(fileobj=buf), "image": nib.FileHolder(fileobj=buf)})
    b = bytearray(buf.getvalue())
    b[112:116] = struct.pack("<f", slope)
    b[116:120] = struct.pack("<f", inter)
    data = bytes(b)
    if gz:
        data = gzip.compress(data, 1)
    with open(path, "wb") as f:
        f.write(data)
    return data


def rec_for(path, kind="nifti", **kw):
    r = {"uid": "t/a", "dataset": "t", "case_id": "a", "img_path": path, "img_kind": kind,
         "orient_flag": "ok", "member_offset": -1, "member_size": -1}
    r.update(kw)
    return r


def rnd(shape=(12, 10, 8), lo=0, hi=1500, seed=0):
    return np.random.RandomState(seed).randint(lo, hi, shape).astype(np.int16)


# ---------------------------------------------------------------- HU ----
@pytest.mark.parametrize("inter", [-1024.0, -8192.0, 0.0])
def test_scl_inter_restored(tmp_path, inter):
    raw = rnd(lo=0, hi=3000)
    p = str(tmp_path / "a.nii.gz")
    write_nii(p, raw, np.eye(4), 1.0, inter)
    arr, sp, aff, info = pp.load_volume(rec_for(p))
    ref = np.clip(raw.astype(np.int32) + int(inter), pp.HU_MIN, pp.HU_MAX)
    assert arr.dtype == np.int16 and np.array_equal(arr, ref)
    assert info["scl_inter"] == inter


def test_scl_slope_float_and_padding_clip(tmp_path):
    raw = rnd(lo=0, hi=2000)
    raw[0, 0, 0] = -8192      # padding
    raw[1, 1, 1] = -3024
    raw[2, 2, 2] = -2048
    raw[3, 3, 3] = 32000      # 極大值
    p = str(tmp_path / "a.nii")
    write_nii(p, raw, np.eye(4), 1.0, 0.0, gz=False)
    arr, _, _, info = pp.load_volume(rec_for(p))
    assert arr[0, 0, 0] == arr[1, 1, 1] == arr[2, 2, 2] == pp.HU_MIN
    assert arr[3, 3, 3] == pp.HU_MAX
    assert "low_values_clipped" in info["flags"] and "high_values_clipped" in info["flags"]
    assert info["hu_min"] == -8192
    p2 = str(tmp_path / "b.nii.gz")
    write_nii(p2, raw, np.eye(4), 0.5, -100.0)
    a2, _, _, _ = pp.load_volume(rec_for(p2))
    ref = np.clip(np.rint(raw.astype(np.float32) * 0.5 - 100.0), pp.HU_MIN, pp.HU_MAX)
    assert np.array_equal(a2, ref.astype(np.int16))


def test_skip_flags(tmp_path):
    p = str(tmp_path / "a.nii.gz")
    write_nii(p, rnd(), np.eye(4))
    for f in ("affine_suspect", "z_invalid", "unreadable"):
        assert pp.skip_reason(rec_for(p, orient_flag=f)) == f"orient_{f}"
        with pytest.raises(pp.Skip) as e:
            pp.load_volume(rec_for(p, orient_flag=f))
        assert e.value.reason == f"orient_{f}"
    assert pp.skip_reason(rec_for(p)) is None
    assert pp.skip_reason(rec_for("rar:///x.rar!a.bin", kind="rar_other")) == "unsupported:rar"


# ---------------------------------------------------------------- RAS ----
def test_to_ras_voxel_correspondence():
    arr = rnd((7, 9, 11))
    aff = lps_affine((0.8, 0.9, 2.5))
    ras, aff2 = pp.to_ras(arr, aff)
    assert "".join(nib.aff2axcodes(aff2)) == "RAS"
    rng = np.random.RandomState(3)
    for _ in range(50):
        ijk = np.array([rng.randint(s) for s in arr.shape])
        world = aff @ np.append(ijk, 1)
        ijk2 = np.rint(np.linalg.inv(aff2) @ world)[:3].astype(int)
        assert arr[tuple(ijk)] == ras[tuple(ijk2)]
    assert ras.shape == arr.shape


def test_to_ras_axis_permutation():
    # 陣列軸 = (S, L, P)：z 不在第 3 軸，spacing 以 affine 為準
    a = np.zeros((4, 4))
    a[2, 0] = 3.0     # axis0 -> +S, 3 mm
    a[0, 1] = -0.7    # axis1 -> L
    a[1, 2] = -0.7    # axis2 -> P
    a[3, 3] = 1
    arr = rnd((6, 7, 8))
    ras, aff2 = pp.to_ras(arr, a)
    assert ras.shape == (7, 8, 6)
    sp = [np.linalg.norm(aff2[:3, i]) for i in range(3)]
    assert np.allclose(sp, [0.7, 0.7, 3.0])
    assert np.array_equal(ras, np.transpose(arr, (1, 2, 0))[::-1, ::-1])


def test_load_returns_native_spacing_from_affine(tmp_path):
    p = str(tmp_path / "a.nii.gz")
    aff = lps_affine((0.7, 0.8, 2.5))
    img = nib.Nifti1Image(rnd(), aff)
    img.header["pixdim"][3] = 99.0   # 不可信
    nib.save(img, p)
    _, sp, _, _ = pp.load_volume(rec_for(p))
    assert np.allclose(sp, (0.7, 0.8, 2.5))


# ----------------------------------------------------------- resample ----
def test_resample_shape_and_constant():
    a = np.full((40, 40, 10), 100, np.int16)
    out = pp.resample(a, (0.75, 0.75, 5.0), 1.5)
    assert out.shape == (20, 20, 33) and out.dtype == np.float32
    assert np.allclose(out, 100.0, atol=1e-3)
    assert pp.resampled_shape((40, 40, 10), (0.75, 0.75, 5.0), 1.5) == (20, 20, 33)


def test_resample_linear_ramp_z_only():
    # 厚層：只有 z 需要升採樣，面內 spacing 已等於 target
    z = (np.arange(10) + 0.5) * 5.0
    a = np.broadcast_to(z, (6, 6, 10)).astype(np.float32).copy()
    out = pp.resample(a, (1.5, 1.5, 5.0), 1.5)
    assert out.shape == (6, 6, 33)
    zo = (np.arange(33) + 0.5) * 1.5
    inner = (zo > z[0]) & (zo < z[-1])
    assert np.allclose(out[0, 0][inner], zo[inner], atol=1e-3)
    assert np.allclose(out[:, :, 0], out[0, 0, 0])   # 面內不變


def test_resample_antialias_downsample():
    # 棋盤格高頻在降採樣後應被抹平（均值保持）
    a = np.indices((32, 32, 32)).sum(0) % 2
    out = pp.resample(a.astype(np.float32), (0.5, 0.5, 0.5), 1.5)
    assert abs(out.mean() - 0.5) < 0.05 and out.std() < 0.3


def test_resample_order0_labels():
    lab = np.zeros((20, 20, 6), np.uint8)
    lab[5:10, 5:10, 2:4] = 3
    out = pp.resample(lab, (1.0, 1.0, 5.0), 1.5, order=0)
    assert out.dtype == np.uint8 and set(np.unique(out)) <= {0, 3} and (out == 3).any()
    assert out.shape == pp.resampled_shape(lab.shape, (1.0, 1.0, 5.0), 1.5)


def test_preprocess_array_pipeline(tmp_path):
    raw = rnd((30, 30, 8), lo=-500, hi=500)
    aff = lps_affine((0.75, 0.75, 5.0))
    out, ex = pp.preprocess_array(raw, aff, 1.5)
    assert out.dtype == np.int16 and out.shape == (15, 15, 27)
    assert np.allclose(ex["spacing_ras"], (0.75, 0.75, 5.0))
    assert out.min() >= pp.HU_MIN and out.max() <= pp.HU_MAX


def test_preprocess_record_meta(tmp_path):
    p = str(tmp_path / "a.nii.gz")
    write_nii(p, rnd((30, 30, 8), lo=0, hi=3000), lps_affine((0.75, 0.75, 5.0)), 1.0, -1024.0)
    arr, meta = pp.preprocess_record(rec_for(p), 1.5)
    assert arr.shape == (15, 15, 27)
    import json
    json.dumps(meta)
    for k in ("uid", "dataset", "spacing", "orig_spacing", "orig_shape", "orig_axcodes", "target_spacing",
              "flags", "hu_min", "hu_max"):
        assert k in meta
    assert "thick_z" in meta["flags"] and meta["orig_axcodes"] == "LPS"


# ------------------------------------------------------ 壓縮檔／串流 ----
def test_zip_nifti(tmp_path):
    raw = rnd()
    aff = lps_affine()
    zp = str(tmp_path / "a.zip")
    p = str(tmp_path / "x.nii.gz")
    data = write_nii(p, raw, aff, 1.0, -1024.0)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
        z.writestr("d/x.nii.gz", data)
    a1, _, _, _ = pp.load_volume(rec_for(p))
    a2, _, _, _ = pp.load_volume(rec_for(f"zip://{zp}!d/x.nii.gz", kind="zip_nifti"))
    assert np.array_equal(a1, a2)


def test_tar_offset_and_stream_consistent(tmp_path):
    d = {}
    for n in ("m1", "m2", "m3"):
        p = str(tmp_path / f"{n}.nii.gz")
        d[n] = write_nii(p, rnd(seed=len(n) + ord(n[-1])), lps_affine(), 1.0, -1024.0)
    tp = str(tmp_path / "a.tar")
    with tarfile.open(tp, "w") as t:
        for n, b in d.items():
            ti = tarfile.TarInfo(f"{n}/ct.nii.gz")
            ti.size = len(b)
            t.addfile(ti, io.BytesIO(b))
    tgz = str(tmp_path / "a.tar.gz")
    with tarfile.open(tgz, "w:gz") as t:
        for n, b in d.items():
            ti = tarfile.TarInfo(f"./{n}/ct.nii.gz")
            ti.size = len(b)
            t.addfile(ti, io.BytesIO(b))
    with tarfile.open(tp) as t:
        ent = {m.name: (m.offset_data, m.size) for m in t.getmembers()}
    # 未壓縮 tar：member_offset／member_size 隨機讀取
    arrs = {}
    for n in d:
        off, size = ent[f"{n}/ct.nii.gz"]
        arrs[n], _, _, _ = pp.load_volume(rec_for(f"tar://{tp}!{n}/ct.nii.gz", kind="tar_nifti",
                                                  member_offset=off, member_size=size))
        # 沒有 offset 時用 tar_index
        a_idx, _, _, _ = pp.load_volume(rec_for(f"tar://{tp}!{n}/ct.nii.gz", kind="tar_nifti"))
        assert np.array_equal(arrs[n], a_idx)
    # tar.gz 循序串流：與 offset 讀取一致；只回傳 wanted 且提前結束
    got = dict(pp.iter_tar_gz(tgz, ["m3/ct.nii.gz", "m1/ct.nii.gz"]))
    assert set(got) == {"m1/ct.nii.gz", "m3/ct.nii.gz"}
    assert all(got[f"{n}/ct.nii.gz"] == d[n] for n in ("m1", "m3"))
    for n in ("m1", "m3"):
        a, _, _, _ = pp.load_volume(rec_for(f"tar://{tgz}!{n}/ct.nii.gz", kind="tar_nifti"),
                                    raw=got[f"{n}/ct.nii.gz"])
        assert np.array_equal(a, arrs[n])
        a_slow, _, _, _ = pp.load_volume(rec_for(f"tar://{tgz}!{n}/ct.nii.gz", kind="tar_nifti"))
        assert np.array_equal(a_slow, arrs[n])
    assert len(list(pp.iter_tar_gz(tgz))) == 3


# ---------------------------------------------------------------- npz ----
def test_npz_blosc2_int16(tmp_path):
    blosc2 = pytest.importorskip("blosc2")
    h = rnd((10, 12, 5), lo=-1200, hi=2000)
    aff = np.diag([0.7, 0.7, 5.0, 1.0])
    p = str(tmp_path / "a.npz")
    np.savez(p, hu=np.frombuffer(blosc2.pack_array2(h), dtype=np.uint8), shape=np.array(h.shape),
             affine=aff, native_zooms=np.array([0.7, 0.7, 1.0]), sim=np.array("x"))
    arr, sp, _, info = pp.load_volume(rec_for(p, kind="npz"))
    assert np.array_equal(arr, np.clip(h, pp.HU_MIN, pp.HU_MAX)) and info["quantized_uint8"] is False
    assert np.allclose(sp, (0.7, 0.7, 5.0))


def test_npz_uint8_quantized_skipped(tmp_path):
    h = np.random.RandomState(0).randint(0, 255, (4, 5, 6)).astype(np.uint8)
    p = str(tmp_path / "q.npz")
    np.savez(p, hu=h.ravel(), shape=np.array(h.shape), affine=np.eye(4))
    with pytest.raises(pp.Skip) as e:
        pp.load_volume(rec_for(p, kind="npz"))
    assert "quantized" in e.value.reason


# ------------------------------------------------------ mhd／nrrd／dicom ----
def test_metaimage_in_zip(tmp_path):
    h = rnd((6, 7, 5), lo=-1000, hi=500)
    raw_bytes = np.asfortranarray(h).ravel(order="F").astype("<i2").tobytes()
    mhd = ("ObjectType = Image\nNDims = 3\nBinaryData = True\nBinaryDataByteOrderMSB = False\n"
           "TransformMatrix = 1 0 0 0 1 0 0 0 1\nOffset = 0 0 0\nElementSpacing = 0.7 0.7 2.5\n"
           "DimSize = 6 7 5\nElementType = MET_SHORT\nElementDataFile = s.raw\n")
    zp = str(tmp_path / "a.zip")
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("sub/s.mhd", mhd)
        z.writestr("sub/s.raw", raw_bytes)
    arr, sp, aff, _ = pp.load_volume(rec_for(f"zip://{zp}!sub/s.mhd", kind="other"))
    assert np.array_equal(arr, h) and np.allclose(sp, (0.7, 0.7, 2.5))


def test_nrrd_raw(tmp_path):
    h = rnd((6, 7, 5), lo=-1000, hi=500)
    head = ("NRRD0004\ntype: short\ndimension: 3\nspace: left-posterior-superior\nsizes: 6 7 5\n"
            "space directions: (0.7,0,0) (0,0.7,0) (0,0,2.5)\nkinds: domain domain domain\nendian: little\n"
            "encoding: raw\nspace origin: (0,0,0)\n\n").encode()
    p = str(tmp_path / "a.nrrd")
    with open(p, "wb") as f:
        f.write(head + h.ravel(order="F").astype("<i2").tobytes())
    arr, sp, _, _ = pp.load_volume(rec_for(p, kind="other"))
    assert np.array_equal(arr, h) and np.allclose(sp, (0.7, 0.7, 2.5))


def test_dicom_dir(tmp_path):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    d = tmp_path / "dcm"
    d.mkdir()
    vol = rnd((5, 6, 4), lo=0, hi=2000)       # (rows, cols, n) 先放進 slices
    slices = [rnd((5, 6), lo=0, hi=2000, seed=k) for k in range(4)]
    for k, px in enumerate(slices):
        fm = FileMetaDataset()
        fm.TransferSyntaxUID = ExplicitVRLittleEndian
        fm.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        fm.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(str(d / f"{k:03d}.dcm"), {}, file_meta=fm, preamble=b"\0" * 128)
        ds.Rows, ds.Columns = 5, 6
        ds.PixelSpacing = [0.8, 0.9]
        ds.SliceThickness = 2.0
        ds.ImagePositionPatient = [0, 0, 2.0 * k]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.Modality = "CT"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.RescaleSlope = 1
        ds.RescaleIntercept = -1024
        ds.PixelData = px.astype("<u2").tobytes()
        ds.save_as(str(d / f"{k:03d}.dcm"), enforce_file_format=True) if hasattr(ds, "save_as") else None
    arr, sp, aff, info = pp.load_volume(rec_for(str(d), kind="dicom_dir"))
    ref = np.clip(np.stack(slices).transpose(2, 1, 0).astype(np.int32) - 1024, pp.HU_MIN, pp.HU_MAX)
    assert arr.shape == (6, 5, 4) and np.array_equal(arr, ref)
    assert np.allclose(sp, (0.9, 0.8, 2.0))


def test_banded_equals_dense():
    rng = np.random.RandomState(0)
    a = rng.randn(23, 17, 9).astype(np.float32)
    for ax, (n, m, s, t) in enumerate([(23, 11, 0.5, 1.5), (17, 30, 3.0, 1.5), (9, 27, 5.0, 1.5)]):
        W = pp._weights_linear(n, m, s, t)
        got = pp._apply_axis(a, ax, W)
        ref = np.moveaxis(np.tensordot(W, a, axes=([1], [ax])), 0, ax)
        assert got.shape == ref.shape and np.allclose(got, ref, atol=1e-5)
