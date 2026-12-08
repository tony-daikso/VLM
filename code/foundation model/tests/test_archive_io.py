"""archive_io（zip／tar／tar.gz／rar4／MHD／NRRD／DICOM）、契約放寬與去重的單元測試。

  PYTHONPATH=<專案>:<專案>/_pylib python -m pytest -q tests/test_archive_io.py
"""
import gzip
import importlib.util
import io
import os
import struct
import sys
import tarfile
import zipfile

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fm.data import archive_io as aio  # noqa: E402
from fm.data import dedup, nifti_utils as nu, qc, schema  # noqa: E402
from test_nifti_utils import make_affine, save  # noqa: E402


def rec(case, path, kind, ds="d", **kw):
    r = dict(dataset=ds, case_id=case, patient_id=case, img_path=path, img_kind=kind, label_sources=[],
             report_ref=None, region="chest", split="train", license_flags=[], notes="")
    r.update(kw)
    return schema.normalize_record(r)


# ------------------------------------------------------------- schema (A) ---
def test_schema_kinds_and_uris():
    ok = [("/a/b.nii.gz", "nifti"), ("/a/b.npz", "npz"), ("zip:///a/b.zip!x/ct.nii.gz", "zip_nifti"),
          ("tar:///a/b.tar.gz!x/ct.nii.gz", "tar_nifti"), ("rar:///a/b.rar!x.mhd", "rar_other"),
          ("rar:///a/b.rar!x.mhd", "other"), ("zip:///a/b.zip!x.mhd", "other"), ("zip:///a/b.zip!dir/", "dicom_dir"),
          ("/a/dicom_dir", "dicom_dir"), ("/a/x.mha", "other")]
    for p, k in ok:
        assert schema.validate_record(rec("a", p, k)) == [], (p, k)
    bad = [("zip://rel/b.zip!x", "zip_nifti", "img_path_bad_uri"),
           ("zip:///a/b.zip", "zip_nifti", "img_path_bad_uri"),   # 缺 !inner
           ("rel/x.nii.gz", "nifti", "img_path_not_absolute"),
           ("http://a/b", "nifti", "img_path_not_absolute"),
           ("/a/b.tar.gz", "tar_nifti", "kind_path_mismatch:tar_nifti"),
           ("zip:///a/b.zip!x", "tar_nifti", "kind_path_mismatch:tar_nifti"),
           ("zip:///a/b.zip!x.nii.gz", "nifti", "kind_path_mismatch:nifti"),
           ("/a/b.nii.gz", "foo", "bad_img_kind:foo")]
    for p, k, e in bad:
        assert e in schema.validate_record(rec("a", p, k)), (p, k)


# ----------------------------------------------------------------- NIfTI ----
def _same_hdr(a, b):
    assert a["shape"] == b["shape"] and a["axcodes"] == b["axcodes"] and a["dtype"] == b["dtype"]
    assert np.allclose(a["zooms"], b["zooms"]) and np.allclose(a["affine"], b["affine"])
    assert a["scl_slope"] == b["scl_slope"] and a["scl_inter"] == b["scl_inter"]


@pytest.mark.parametrize("stored", [False, True])
def test_zip_nifti_header_and_scl(tmp_path, stored):
    p = save(tmp_path, "LAS", (0.7, 0.8, 2.5), shape=(30, 40, 20), inter=-1024)
    zp = str(tmp_path / "a.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED) as z:
        z.write(p, "sub/x/ct.nii.gz")
        z.writestr("other.txt", "x")
    ref = nu.read_header(p)
    hdr, _ = aio.read_nifti_header_any(f"zip://{zp}!sub/x/ct.nii.gz")
    _same_hdr(hdr, ref)
    assert hdr["scl_inter"] == -1024 and hdr["scl_slope"] == 1.0
    r = qc.annotate_record(rec("a", f"zip://{zp}!sub/x/ct.nii.gz", "zip_nifti"))
    assert r["hdr_ok"] and r["orient_flag"] == "ok" and r["z_axis"] == 2 and "hu_not_sampled" in r["qc_notes"]
    assert "scl(slope=1,inter=-1024)" in r["qc_notes"] and len(r["affine_fp"]) == 16
    # 缺成員 → unreadable
    r = qc.annotate_record(rec("b", f"zip://{zp}!nope.nii.gz", "zip_nifti"))
    assert r["orient_flag"] == "unreadable" and r["qc_notes"].startswith("zip_member_missing")
    r = qc.annotate_record(rec("c", f"zip://{tmp_path}/missing.zip!a.nii.gz", "zip_nifti"))
    assert r["orient_flag"] == "unreadable" and "zip_unreadable" in r["qc_notes"]


def test_zip_uncompressed_nii_and_axis_permuted(tmp_path):
    aff = make_affine("LSP", (0.7, 5.0, 0.7))
    img = nib.Nifti1Image(np.zeros((8, 6, 7), np.int16), aff)
    p = str(tmp_path / "ct.nii")
    nib.save(img, p)
    zp = str(tmp_path / "a.zip")
    with zipfile.ZipFile(zp, "w") as z:
        z.write(p, "CT.nii")
    r = qc.annotate_record(rec("a", f"zip://{zp}!CT.nii", "zip_nifti"))
    assert r["axcodes"] == "LSP" and r["z_axis"] == 1 and r["z_spacing"] == pytest.approx(5.0)


def test_nifti2_and_big_endian_header_bytes(tmp_path):
    aff = make_affine("LPS", (0.9, 0.9, 3.0))
    d = np.zeros((5, 6, 7), np.int16)
    n2 = nib.Nifti2Image(d, aff)
    raw = io.BytesIO()
    n2.header.write_to(raw)
    h = aio.parse_nifti_bytes(gzip.compress(raw.getvalue() + b"\0" * 100))
    assert h["fmt"] == "nifti2" and h["shape"] == [5, 6, 7] and h["axcodes"] == "LPS"
    assert h["zooms"][2] == pytest.approx(3.0)
    # NIfTI-1 big endian + scl
    n1 = nib.Nifti1Image(d, aff)
    n1.header.set_data_dtype(np.int16)
    hb = n1.header.as_byteswapped(">")
    raw = io.BytesIO()
    hb.write_to(raw)
    b = bytearray(raw.getvalue())
    struct.pack_into(">f", b, 112, 2.0)
    struct.pack_into(">f", b, 116, -1000.0)
    h = aio.parse_nifti_bytes(bytes(b))
    assert h["fmt"] == "nifti1" and h["scl_slope"] == 2.0 and h["scl_inter"] == -1000.0 and h["axcodes"] == "LPS"
    # nan slope → 1/0
    struct.pack_into(">f", b, 112, float("nan"))
    h = aio.parse_nifti_bytes(bytes(b))
    assert h["scl_slope"] == 1.0 and h["scl_inter"] == 0.0
    with pytest.raises(aio.ArchiveError):
        aio.parse_nifti_bytes(b"\0" * 400)
    with pytest.raises(aio.ArchiveError):
        aio.parse_nifti_bytes(b"\0" * 10)


# ------------------------------------------------------------------- tar ----
def _make_tar(tmp_path, gz, names_axes):
    paths = {}
    for i, (name, ax, zooms) in enumerate(names_axes):
        paths[name] = save(tmp_path, ax, zooms, shape=(10 + i, 9, 8), name=f"m{i}.nii.gz", inter=-1024)
    tp = str(tmp_path / ("a.tar.gz" if gz else "a.tar"))
    with tarfile.open(tp, "w:gz" if gz else "w") as t:
        t.add(str(tmp_path), arcname="skipme", recursive=False)
        for name, p in paths.items():
            t.add(p, arcname=name)
        info = tarfile.TarInfo("note.txt")
        info.size = 3
        t.addfile(info, io.BytesIO(b"abc"))
    return tp, paths


SPEC = [("BDMAP_1/ct.nii.gz", "RAS", (0.7, 0.7, 1.5)), ("BDMAP_2/ct.nii.gz", "IPL", (3.0, 0.5, 0.5)),
        ("BDMAP_3/ct.nii.gz", "LAS", (0.8, 0.8, 5.0))]


def test_tar_uncompressed_random_access_and_offsets(tmp_path):
    tp, paths = _make_tar(tmp_path, False, SPEC)
    with tarfile.open(tp) as t:
        want = {m.name: (m.offset_data, m.size) for m in t.getmembers() if m.isfile()}
    assert not aio.is_gz_tar(tp)
    for name, ax, zooms in SPEC[::-1]:   # 反向存取（隨機）
        r = qc.annotate_record(rec(name, f"tar://{tp}!{name}", "tar_nifti"))
        ref = nu.read_header(paths[name])
        assert r["axcodes"] == ref["axcodes"] and r["shape"] == ref["shape"]
        assert (r["member_offset"], r["member_size"]) == want[name]
    assert qc.annotate_record(rec("x", f"tar://{tp}!zzz", "tar_nifti"))["qc_notes"].startswith("tar_member_missing")


def test_tar_gz_stream_and_manifest_group(tmp_path):
    tp, paths = _make_tar(tmp_path, True, SPEC)
    assert aio.is_gz_tar(tp)
    got = {n: (o, s, h) for n, o, s, h in aio.stream_tar_gz(tp, None)}
    assert set(got) == {n for n, _, _ in SPEC} | {"note.txt"}
    # 提前結束：只要第一個目標
    assert [n for n, *_ in aio.stream_tar_gz(tp, ["BDMAP_2/ct.nii.gz"])] == ["BDMAP_2/ct.nii.gz"]
    # offset 與解壓後 tar 相同
    raw = gzip.decompress(open(tp, "rb").read())
    for n, (off, size, head) in got.items():
        if n.endswith(".nii.gz"):
            assert raw[off:off + 16] == head[:16] and size >= len(head)
    # 單筆慢路徑
    r = qc.annotate_record(rec("a", f"tar://{tp}!BDMAP_2/ct.nii.gz", "tar_nifti"))
    assert r["axcodes"] == "IPL" and r["z_axis"] == 0 and r["member_offset"] == got["BDMAP_2/ct.nii.gz"][0]
    # build_manifest 的分組串流（含 missing 成員、partial 快取）
    spec = importlib.util.spec_from_file_location("build_manifest", os.path.join(ROOT, "scripts", "build_manifest.py"))
    bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm)
    items = [(i, rec(n, f"tar://{tp}!{n}", "tar_nifti")) for i, (n, _, _) in enumerate(SPEC)]
    items.append((9, rec("ghost", f"tar://{tp}!ghost/ct.nii.gz", "tar_nifti")))
    partial = str(tmp_path / "_partial" / "p.pkl")
    kind, ds, res, meta = bm.run_task(("tar", "d", tp, items, partial, False))
    out = dict(res)
    assert kind == "tar" and meta["found"] == 3 and not meta["cached"]
    assert out[0]["axcodes"] == "RAS" and out[2]["z_spacing"] == pytest.approx(5.0)
    assert out[9]["orient_flag"] == "unreadable" and out[9]["qc_notes"] == "tar_member_not_found"
    assert os.path.exists(partial)
    kind, ds, res2, meta2 = bm.run_task(("tar", "d", tp, items, partial, True))
    assert meta2["cached"] and dict(res2)[1]["axcodes"] == "IPL"


# -------------------------------------------------------------- MetaImage ----
MHD = """ObjectType = Image
NDims = 3
BinaryData = True
BinaryDataByteOrderMSB = False
CompressedData = False
TransformMatrix = {tm}
Offset = {off}
CenterOfRotation = 0 0 0
AnatomicalOrientation = RAI
ElementSpacing = {sp}
DimSize = {dims}
ElementType = MET_SHORT
ElementDataFile = x.raw
"""


def test_metaimage_orientation_and_zip(tmp_path):
    txt = MHD.format(tm="1 0 0 0 1 0 0 0 1", off="-200 -190 -400", sp="0.7 0.7 2.5", dims="512 512 121")
    h = aio.parse_metaimage(txt)
    assert h["shape"] == [512, 512, 121] and h["axcodes"] == "LPS" and h["dtype"] == "int16"
    assert h["zooms"] == pytest.approx([0.7, 0.7, 2.5]) and h["affine"][0, 3] == 200 and h["affine"][2, 3] == -400
    # LNDb 風格：z 軸翻轉
    h = aio.parse_metaimage(MHD.format(tm="1 0 0 0 1 0 0 0 -1", off="0 0 0", sp="0.6 0.6 1", dims="10 10 10"))
    assert h["axcodes"] == "LPI"
    # 軸向置換：第 3 軸沿 P、第 2 軸沿 S
    h = aio.parse_metaimage(MHD.format(tm="1 0 0 0 0 1 0 1 0", off="0 0 0", sp="0.6 3 0.6", dims="10 10 10"))
    r = nu.analyze_orientation(h)
    assert h["axcodes"] == "LSP" and r["z_axis"] == 1 and r["z_spacing"] == pytest.approx(3.0)
    zp = str(tmp_path / "s.zip")
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("subset0/a.mhd", txt)
        z.writestr("subset0/a.raw", b"\0" * 10)
    r = qc.annotate_record(rec("a", f"zip://{zp}!subset0/a.mhd", "other"))
    assert r["hdr_ok"] and r["orient_flag"] == "ok" and r["z_spacing"] == pytest.approx(2.5)
    assert r["shape"] == [512, 512, 121] and "hu_not_sampled" in r["qc_notes"]
    p = tmp_path / "b.mha"   # 真實檔案 .mha
    p.write_text(txt)
    assert qc.annotate_record(rec("b", str(p), "other"))["axcodes"] == "LPS"
    with pytest.raises(aio.ArchiveError):
        aio.parse_metaimage("NDims = 3\n")


# ------------------------------------------------------------------- NRRD ----
NRRD = """NRRD0004
# comment
type: short
dimension: 3
space: {space}
sizes: 1024 1024 202
space directions: (0.55,0,0) (0,0.55,0) (0,0,2)
kinds: domain domain domain
endian: little
encoding: gzip
space origin: (-100.5,-120.25,-300)

"""


def test_nrrd_spaces(tmp_path):
    h = aio.parse_nrrd(NRRD.format(space="left-posterior-superior"))
    assert h["shape"] == [1024, 1024, 202] and h["axcodes"] == "LPS" and h["dtype"] == "int16"
    assert h["affine"][0, 3] == pytest.approx(100.5) and h["zooms"][2] == pytest.approx(2.0)
    assert aio.parse_nrrd(NRRD.format(space="right-anterior-superior"))["axcodes"] == "RAS"
    assert aio.parse_nrrd(NRRD.format(space="left-anterior-superior"))["axcodes"] == "LAS"
    # 4D：第一軸非空間（none）
    t4 = NRRD.replace("dimension: 3", "dimension: 4").replace("sizes: 1024 1024 202", "sizes: 3 64 64 20").replace(
        "space directions: (0.55,0,0)", "space directions: none (0.55,0,0)").replace(
        "(0,0,2)", "(0,0,2)").format(space="left-posterior-superior")
    h = aio.parse_nrrd(t4)
    assert h["shape"] == [64, 64, 20] and h["ndim"] == 4
    # 無 space directions → 有 shape 但方向未知
    h = aio.parse_nrrd("NRRD0004\ntype: float\ndimension: 3\nsizes: 4 5 6\nspacings: 1 1 3\n\n")
    assert h["affine"] is None and h["shape"] == [4, 5, 6]
    zp = str(tmp_path / "h.zip")
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("HaN-Seg/set_1/case_01/case_01_IMG_CT.nrrd", NRRD.format(space="left-posterior-superior").encode() + b"\x1f\x8b" * 10)
    r = qc.annotate_record(rec("a", f"zip://{zp}!HaN-Seg/set_1/case_01/case_01_IMG_CT.nrrd", "other"))
    assert r["hdr_ok"] and r["axcodes"] == "LPS" and r["z_spacing"] == pytest.approx(2.0) and r["orient_flag"] == "ok"
    r = qc.annotate_record(rec("b", str(tmp_path / "n.nrrd"), "other"))
    assert r["orient_flag"] == "unreadable"


# ------------------------------------------------------------------ DICOM ----
def _write_dcm_series(d, n=6, dz=2.5, flip=False, prefix="s"):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    os.makedirs(d, exist_ok=True)
    paths = []
    for i in range(n):
        fm = FileMetaDataset()
        fm.TransferSyntaxUID = ExplicitVRLittleEndian
        fm.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        fm.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(None, {}, file_meta=fm, preamble=b"\0" * 128)
        ds.Modality = "CT"
        ds.Rows, ds.Columns = 8, 6
        ds.PixelSpacing = [0.7, 0.9]     # row spacing 0.7, column spacing 0.9
        ds.SliceThickness = 3.0
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        z = (n - 1 - i if flip else i) * dz
        ds.ImagePositionPatient = [-10.0, -20.0, z]
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
        ds.SeriesInstanceUID = generate_uid()   # 每張不同（模擬 LUMOS 匿名化）
        ds.PixelData = np.zeros((8, 6), np.int16).tobytes()
        p = os.path.join(d, f"{prefix}_{i + 1:03d}.Dcm")
        ds.save_as(p, enforce_file_format=True)
        paths.append(p)
    return paths


def test_dicom_dir_real_and_zip(tmp_path):
    pytest.importorskip("pydicom")
    d = str(tmp_path / "case1")
    paths = _write_dcm_series(d, n=7, dz=2.5)
    r = qc.annotate_record(rec("a", d, "dicom_dir"))
    assert r["hdr_ok"] and r["shape"] == [6, 8, 7]
    assert r["spacing"] == pytest.approx([0.9, 0.7, 2.5]) and r["z_spacing"] == pytest.approx(2.5)
    assert r["axcodes"] == "LPS" and r["z_axis"] == 2 and r["orient_flag"] == "ok"
    assert "dcm_files=7" in r["qc_notes"] and "multi_series_suspect" not in r["qc_notes"]
    assert r["scl_inter"] == -1024
    # zip 內資料夾
    zp = str(tmp_path / "d.zip")
    with zipfile.ZipFile(zp, "w") as z:
        for p in paths:
            z.write(p, "lumos_ct_001/" + os.path.basename(p))
        z.writestr("lumos_ct_001/readme.txt", "x")
        z.writestr("lumos_ct_002/s_001.Dcm", b"garbage")
    r = qc.annotate_record(rec("c", f"zip://{zp}!lumos_ct_001/", "dicom_dir"))
    assert r["hdr_ok"] and r["shape"] == [6, 8, 7] and r["z_spacing"] == pytest.approx(2.5)
    r = qc.annotate_record(rec("d", f"zip://{zp}!lumos_ct_002/", "dicom_dir"))
    assert r["orient_flag"] == "unreadable" and "dicom" in r["qc_notes"]
    r = qc.annotate_record(rec("e", f"zip://{zp}!lumos_ct_009/", "dicom_dir"))
    assert r["qc_notes"].startswith("dicom_no_files")


def test_dicom_reverse_order_direction(tmp_path):
    pytest.importorskip("pydicom")
    d = str(tmp_path / "rev")
    _write_dcm_series(d, n=5, dz=3.0, flip=True)   # 檔名遞增、z 遞減
    r = qc.annotate_record(rec("a", d, "dicom_dir"))
    assert r["axcodes"] == "LPI" and r["z_spacing"] == pytest.approx(3.0) and r["orient_flag"] == "ok"


# -------------------------------------------------------------------- RAR4 ---
def _rar4(path, entries):
    """entries: [(name, data, method)]；產生最小 RAR4（無壓縮實作；method!=0x30 時資料只是佔位）。"""
    out = bytearray(b"Rar!\x1a\x07\x00")
    out += struct.pack("<HBHH", 0, 0x73, 0, 13) + b"\0" * 6
    for name, data, method in entries:
        nb = name.encode()
        hsize = 7 + 25 + len(nb)
        out += struct.pack("<HBHH", 0, 0x74, 0x8000, hsize)
        out += struct.pack("<IIBIIBBHI", len(data), len(data), 0, 0, 0, 29, method, len(nb), 0) + nb + data
    out += struct.pack("<HBHH", 0, 0x7B, 0x4000, 7)
    with open(path, "wb") as f:
        f.write(out)


def test_rar4_store_and_compressed(tmp_path):
    txt = MHD.format(tm="1 0 0 0 1 0 0 0 -1", off="0 0 0", sp="0.6 0.6 1.0", dims="512 512 300").encode()
    rp = str(tmp_path / "d.rar")
    _rar4(rp, [("LNDb-0001.mhd", txt, 0x30), ("LNDb-0001.raw", b"\0" * 64, 0x30),
               ("LNDb-0002.mhd", b"\xde\xad" * 50, 0x33)])
    r = qc.annotate_record(rec("a", f"rar://{rp}!LNDb-0001.mhd", "other"))
    assert r["hdr_ok"] and r["shape"] == [512, 512, 300] and r["axcodes"] == "LPI" and r["z_spacing"] == pytest.approx(1.0)
    r = qc.annotate_record(rec("b", f"rar://{rp}!LNDb-0002.mhd", "other"))
    assert r["orient_flag"] == "unreadable" and "rar_compressed_no_unrar" in r["qc_notes"] and not r["hdr_ok"]
    r = qc.annotate_record(rec("c", f"rar://{rp}!none.mhd", "rar_other"))
    assert "rar_member_missing" in r["qc_notes"]
    junk = str(tmp_path / "j.rar")
    open(junk, "wb").write(b"not a rar")
    assert "not_rar4" in qc.annotate_record(rec("d", f"rar://{junk}!x.mhd", "other"))["qc_notes"]


# ------------------------------------------------------------------ dedup ----
def _row(ds, cid, shape=(512, 512, 100), fp="abc", notes="", ok=True):
    return dict(uid=f"{ds}/{cid}", dataset=ds, case_id=cid, hdr_ok=ok, shape=list(shape), spacing=[0.7, 0.7, 1.5],
                dtype="int16", affine_fp=fp, notes=notes)


def test_dedup_candidates():
    df = pd.DataFrame([
        _row("a", "1", fp="X"), _row("b", "9", fp="X"), _row("c", "5", fp="X"),     # 3 個資料集同指紋
        _row("a", "2", fp="Y"), _row("a", "3", fp="Y"),                              # 同資料集 → 不算
        _row("a", "4", fp="Z"), _row("b", "7", fp="Z", shape=(512, 512, 101)),       # shape 不同
        _row("a", "5", fp="", ok=False),
        _row("ts1", "s1", fp="P", notes="dup_group=ts_v1_v2; x"), _row("ts2", "s9", fp="Q", notes="dup_group=ts_v1_v2"),
        _row("ts2", "s8", fp="R", notes="dup_group=lonely"),
        _row("pants", "PanTS_1", fp="S"), _row("fp", "c1", fp="T", notes="train_unlabel; dup_of=pants:PanTS_1"),
        _row("fp", "c2", fp="U", notes="dup_of=kits:case_00001"), _row("fp", "c3", fp="V", notes="src=AMOS"),
    ])
    cand, st = dedup.find_candidates(df)
    fpg = cand[cand.basis == "header_fp"]
    assert sorted(fpg.uid) == ["a/1", "b/9", "c/5"] and (fpg.n_datasets == 3).all()
    assert st["header_fp_groups"] == 1
    g = cand[cand.basis == "notes_dup_group"]
    assert sorted(g.uid) == ["ts1/s1", "ts2/s9"] and st["notes_dup_group_groups"] == 1
    o = cand[cand.basis == "notes_dup_of"]
    assert sorted(o.uid) == ["fp/c1", "pants/PanTS_1"]
    assert st["notes_dup_of_target_missing_records"] == 1 and st["notes_src_records"] == 1
    assert st["notes_src_values"] == {"AMOS": 1}


def test_affine_fingerprint_rounding():
    a = make_affine("RAS", (0.7, 0.7, 1.5))
    b = a.copy()
    b[0, 3] += 0.001
    assert qc.affine_fingerprint(a) == qc.affine_fingerprint(b)
    b[0, 3] += 1.0
    assert qc.affine_fingerprint(a) != qc.affine_fingerprint(b)


def test_hu_sample_npz(tmp_path):
    p = str(tmp_path / "a.npz")
    np.savez_compressed(p, image=np.random.RandomState(0).randint(-1000, 300, (64, 64, 20)).astype(np.int16))
    s = nu.hu_sample_npz(p)
    assert s["ok"] and s["hu_ok"] and s["n_slices"] == 16
    assert nu.hu_sample_npz(str(tmp_path / "none.npz"))["ok"] is False


def test_npz_flat_uint8_with_shape_key(tmp_path):
    """CT-RATE 5 mm npz：hu 為攤平 uint8，真 shape 在 'shape' 鍵，spacing 由 affine 推。"""
    p = str(tmp_path / "c.npz")
    aff = make_affine("RAS", (0.6, 0.6, 5.0))
    np.savez(p, hu=np.zeros(8 * 9 * 5, np.uint8), shape=np.array([8, 9, 5]), affine=aff,
             native_zooms=np.array([0.6, 0.6, 1.0]), sim=np.array("{}"))
    r = qc.annotate_record(rec("c", p, "npz"))
    assert r["shape"] == [8, 9, 5] and r["z_axis"] == 2 and r["z_spacing"] == pytest.approx(5.0)
    assert r["spacing"] == pytest.approx([0.6, 0.6, 5.0]) and "npz_spacing_from_affine" in r["qc_notes"]
    s = nu.hu_sample_npz(p)
    assert s["ok"] and s["hu_ok"] and s["note"] == "uint8_quantized_not_judged"
