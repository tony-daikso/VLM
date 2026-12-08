"""前處理：讀體積 -> HU(int16, clip) -> RAS -> 重採樣到等向 spacing -> int16。

主要入口
  skip_reason(rec)                      -> None | "orient_affine_suspect" | "unsupported:..." ...（不處理的原因）
  load_volume(rec, raw=None)            -> (arr_int16_HU, spacing_xyz, affine, info)   # 檔案原軸序、尚未 RAS
  to_ras(arr, affine)                   -> (arr_ras, affine_ras)
  resample(arr, spacing, target, order) -> ndarray       # 抗混疊線性（order=1）或最近鄰（order=0，給 label）
  preprocess_record(rec, target, raw=None) -> (arr_int16, meta)   # 完整流程（cache.write_volume 的輸入）
  iter_tar_gz(tar_path, wanted_members) -> yield (name, bytes)    # tar.gz 循序串流（批次建構用）

規則
  - HU 一律以 dataobj.get_unscaled() 取原始值，再套 dataobj.slope/inter（NIfTI scl 修正必須套用）。
  - clip 到 [HU_MIN, HU_MAX]=[-1024, 3071]；-2048/-3024/-8192 等 padding 因此一律變成空氣 -1024。
  - 軸向與厚度只信 affine（nib.io_orientation），不看 pixdim[3]。
  - 預設只處理 manifest orient_flag == 'ok'。
  - CT-RATE npz 的 'hu' 是 blosc2 打包的 int16 HU（不是 uint8 視窗量化）；只有當 blosc2 解不開而資料又是
    uint8 時才視為視窗量化，標 info['quantized_uint8']=True 並因視窗未知而 skip。
"""
from __future__ import annotations

import gzip
import io
import math
import os
import tarfile
import time
import zipfile
import zlib
from typing import Iterable, Iterator

import numpy as np

from fm.data import archive_io as aio

HU_MIN = -1024
HU_MAX = 3071
DEFAULT_TARGET = (1.5, 1.5, 1.5)
OK_FLAGS = ("ok",)
_SLAB_ELEMS = 1 << 26   # 重採樣單次處理的元素數上限（約 256 MB float32）


class Skip(Exception):
    """此記錄不處理。reason 供 pool 篩選／_failed.tsv 對照。"""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


# ---------------------------------------------------------------- 篩選 ----
def _fmt_of_rec(rec) -> str:
    kind = rec["img_kind"]
    if kind == "npz":
        return "npz"
    if kind == "dicom_dir":
        return "dicom"
    _s, _a, inner = aio.split_uri(rec["img_path"])
    name = inner if _s else rec["img_path"]
    low = name.lower()
    if low.endswith((".nii.gz", ".nii")):
        return "nifti"
    if low.endswith((".mhd", ".mha")):
        return "metaimage"
    if low.endswith((".nrrd", ".nhdr")):
        return "nrrd"
    return "unknown"


def skip_reason(rec, allow_flags: Iterable[str] = OK_FLAGS) -> str | None:
    """None 表示可處理；否則回傳原因字串。"""
    flag = rec.get("orient_flag", "unreadable")
    if flag not in tuple(allow_flags):
        return f"orient_{flag}"
    kind = rec["img_kind"]
    if kind == "rar_other":
        return "unsupported:rar"
    fmt = _fmt_of_rec(rec)
    if fmt == "unknown":
        return "unsupported:unknown_format"
    if fmt == "metaimage" and rec["img_path"].lower().endswith(".mha"):
        pass  # .mha 資料內嵌，仍可讀
    if fmt == "nrrd" and rec["img_path"].lower().endswith(".nhdr"):
        return "unsupported:nhdr_detached"
    return None


# ---------------------------------------------------------- 位元組取得 ----
def iter_tar_gz(tar_path: str, wanted_members: Iterable[str] | None = None) -> Iterator[tuple[str, bytes]]:
    """對 tar.gz 做一次循序串流，逐一 yield (member_name, 完整位元組)。
    wanted_members 給定時只回傳這些名稱，全部找到即提前結束。名稱已去掉前導 './'。"""
    wanted = None if wanted_members is None else set(wanted_members)
    remaining = None if wanted is None else set(wanted)
    with open(tar_path, "rb", buffering=1 << 20) as raw:
        gz = gzip.GzipFile(fileobj=raw, mode="rb")
        with tarfile.open(fileobj=gz, mode="r|", bufsize=1 << 20) as tf:
            for m in tf:
                if not m.isfile():
                    continue
                name = m.name[2:] if m.name.startswith("./") else m.name
                if wanted is not None and name not in wanted:
                    continue
                f = tf.extractfile(m)
                data = f.read() if f is not None else b""
                yield name, data
                if remaining is not None:
                    remaining.discard(name)
                    if not remaining:
                        return


def _read_tar_member(arch: str, inner: str, rec) -> bytes:
    if aio.is_gz_tar(arch):
        for _n, data in iter_tar_gz(arch, [inner]):
            return data
        raise Skip("tar_member_missing")
    off, size = int(rec.get("member_offset", -1)), int(rec.get("member_size", -1))
    if off < 0 or size < 0:
        idx = aio.tar_index(arch)
        ent = idx.get(inner) or idx.get("./" + inner)
        if ent is None:
            raise Skip("tar_member_missing")
        off, size = ent
    with open(arch, "rb") as f:
        f.seek(off)
        data = f.read(size)
    if len(data) != size:
        raise Skip("tar_member_truncated")
    return data


def read_member_bytes(path: str, rec=None) -> bytes:
    """讀 img_path 指向的整個檔案內容（一般路徑／zip://／tar://）。"""
    rec = rec or {}
    scheme, arch, inner = aio.split_uri(path)
    if scheme is None:
        with open(path, "rb") as f:
            return f.read()
    if scheme == "zip":
        try:
            return aio._zip(arch).read(inner)
        except KeyError:
            raise Skip("zip_member_missing")
    if scheme == "tar":
        return _read_tar_member(arch, inner, rec)
    raise Skip(f"unsupported:{scheme}")


# ----------------------------------------------------------- HU 縮放 ----
def apply_scaling(raw: np.ndarray, slope: float = 1.0, inter: float = 0.0,
                  lo: int = HU_MIN, hi: int = HU_MAX) -> tuple[np.ndarray, dict]:
    """raw 值 -> HU（slope/inter）-> clip[lo,hi] -> int16；分塊處理以限制記憶體。
    回傳 (int16 陣列, {'hu_min','hu_max'(clip 前), 'n_low'(< lo 的體素數)})。NaN 視為 lo。"""
    if not math.isfinite(slope) or slope == 0:
        slope, inter = 1.0, 0.0
    if not math.isfinite(inter):
        inter = 0.0
    out = np.empty(raw.shape, dtype=np.int16)
    is_int = np.issubdtype(raw.dtype, np.integer)
    int_ok = is_int and slope == 1.0 and float(inter).is_integer()
    mn, mx, nlow = np.inf, -np.inf, 0
    step = max(1, _SLAB_ELEMS // max(1, int(np.prod(raw.shape[1:], dtype=np.int64))))
    for i in range(0, raw.shape[0], step):
        s = np.asarray(raw[i:i + step])
        if int_ok:
            v = s.astype(np.int32)
            if inter:
                v += int(inter)
        else:
            v = s.astype(np.float32) * np.float32(slope) + np.float32(inter)
            v = np.nan_to_num(v, nan=float(lo), posinf=float(hi), neginf=float(lo))
        mn = min(mn, float(v.min()))
        mx = max(mx, float(v.max()))
        nlow += int((v < lo).sum())
        np.clip(v, lo, hi, out=v)
        out[i:i + step] = np.rint(v).astype(np.int16) if not int_ok else v.astype(np.int16)
    return out, {"hu_min": mn, "hu_max": mx, "n_low": nlow}


# ------------------------------------------------------------ 各格式載入 ----
def _nifti_raw(source) -> tuple[np.ndarray, float, float, np.ndarray]:
    """source: 路徑 str 或 bytes（可為 gzip）。回傳 (raw, slope, inter, affine)；raw 為未縮放原始陣列。"""
    import nibabel as nib
    if isinstance(source, (bytes, bytearray)):
        buf = bytes(source)
        if buf[:2] == b"\x1f\x8b":
            buf = gzip.decompress(buf)
        sz = int.from_bytes(buf[:4], "little")
        if sz not in (348, 540):
            sz = int.from_bytes(buf[:4], "big")
        cls = nib.Nifti2Image if sz == 540 else nib.Nifti1Image
        img = cls.from_bytes(buf)
    else:
        img = nib.load(source)
    prox = img.dataobj
    slope = getattr(prox, "slope", 1.0)
    inter = getattr(prox, "inter", 0.0)
    slope = 1.0 if slope is None or not math.isfinite(slope) else float(slope)
    inter = 0.0 if inter is None or not math.isfinite(inter) else float(inter)
    raw = prox.get_unscaled() if hasattr(prox, "get_unscaled") else np.asanyarray(prox)
    return np.asanyarray(raw), slope, inter, np.asarray(img.affine, dtype=float)


def _first_vol(raw: np.ndarray, info: dict) -> np.ndarray:
    if raw.ndim > 3:
        info["flags"].append(f"ndim{raw.ndim}_first_vol")
        raw = raw[(slice(None),) * 3 + (0,) * (raw.ndim - 3)]
    return raw


_MET_NP = {"MET_CHAR": "i1", "MET_UCHAR": "u1", "MET_SHORT": "i2", "MET_USHORT": "u2", "MET_INT": "i4",
           "MET_UINT": "u4", "MET_FLOAT": "f4", "MET_DOUBLE": "f8", "MET_LONG": "i4", "MET_ULONG": "u4"}
_NRRD_NP = {"int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2", "int32": "i4", "uint32": "u4",
            "float32": "f4", "float64": "f8"}


def _load_metaimage(rec, hdr_text_bytes: bytes):
    text = hdr_text_bytes.decode("latin-1")
    hdr = aio.parse_metaimage(text)
    kv = {}
    for line in text.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            kv[k.strip().lower()] = v.strip()
    et = kv.get("elementtype", "")
    if et not in _MET_NP:
        raise Skip(f"unsupported:mhd_type_{et}")
    if hdr["ndim"] > 3:
        raise Skip("unsupported:mhd_ndim>3")
    big = kv.get("elementbyteordermsb", kv.get("binarydatabyteordermsb", "false")).lower() == "true"
    dt = np.dtype(("<" if not big else ">") + _MET_NP[et])
    compressed = kv.get("compresseddata", "false").lower() == "true"
    edf = kv.get("elementdatafile", "")
    if edf.upper() == "LOCAL":
        # .mha：資料緊接在 header 行之後
        idx = hdr_text_bytes.find(b"ElementDataFile")
        eol = hdr_text_bytes.find(b"\n", idx) + 1
        data = hdr_text_bytes[eol:]
    else:
        scheme, arch, inner = aio.split_uri(rec["img_path"])
        if scheme is None:
            p = os.path.join(os.path.dirname(rec["img_path"]), edf)
            data = read_member_bytes(p)
        else:
            sib = os.path.join(os.path.dirname(inner), edf).replace("\\", "/")
            data = read_member_bytes(f"{scheme}://{arch}!{sib}", rec)
    if compressed:
        data = zlib.decompress(data)
    dims = hdr["shape"]
    n = int(np.prod(dims, dtype=np.int64))
    if len(data) < n * dt.itemsize:
        raise Skip("mhd_data_short")
    raw = np.frombuffer(data, dtype=dt, count=n).reshape(dims[::-1]).transpose(2, 1, 0)
    return raw, hdr


def _load_nrrd(rec, data: bytes):
    i = data.find(b"\n\n")
    j = data.find(b"\r\n\r\n")
    if i < 0 or (0 <= j < i):
        i, skip = j, 4
    else:
        skip = 2
    if i < 0:
        raise Skip("nrrd_no_header_end")
    head_text = data[:i].decode("latin-1")
    body = data[i + skip:]
    hdr = aio.parse_nrrd(head_text)
    kv = {}
    for line in head_text.split("\n")[1:]:
        k, sep, v = line.partition(":")
        if sep and not v.startswith("="):
            kv[k.strip().lower()] = v.strip()
    if "data file" in kv or "datafile" in kv:
        raise Skip("unsupported:nrrd_detached")
    if hdr["ndim"] != 3:
        raise Skip(f"unsupported:nrrd_ndim={hdr['ndim']}")
    enc = kv.get("encoding", "raw").lower()
    if enc in ("gzip", "gz"):
        body = zlib.decompress(body, 16 + zlib.MAX_WBITS)
    elif enc != "raw":
        raise Skip(f"unsupported:nrrd_encoding_{enc}")
    np_t = _NRRD_NP.get(hdr["dtype"])
    if np_t is None:
        raise Skip(f"unsupported:nrrd_type_{hdr['dtype']}")
    endian = kv.get("endian", "little").lower()
    dt = np.dtype(("<" if endian == "little" else ">") + np_t)
    dims = hdr["shape"]
    n = int(np.prod(dims, dtype=np.int64))
    if len(body) < n * dt.itemsize:
        raise Skip("nrrd_data_short")
    raw = np.frombuffer(body, dtype=dt, count=n).reshape(dims[::-1]).transpose(2, 1, 0)
    return raw, hdr


def _load_dicom_dir(rec):
    import pydicom
    hdr, _ = aio.read_dicom_dir_header(rec["img_path"])
    opener, names = aio._list_dicom_files(rec["img_path"])
    rows, cols = hdr["shape"][1], hdr["shape"][0]
    out = np.empty((len(names), rows, cols), dtype=np.int32)
    slopes, inters = set(), set()
    for k, nm in enumerate(names):
        with opener(nm) as f:
            ds = pydicom.dcmread(f, force=True)
        px = ds.pixel_array
        if px.shape != (rows, cols):
            raise Skip("dicom_mixed_matrix")
        # 各切片的 slope/inter 不同時逐片還原成 HU（DICOM 通常一致）
        sl = float(getattr(ds, "RescaleSlope", 1.0))
        it = float(getattr(ds, "RescaleIntercept", 0.0))
        slopes.add(sl)
        inters.add(it)
        out[k] = px if (sl == 1.0 and it == 0.0) else np.rint(px.astype(np.float32) * sl + it)
    raw = out.transpose(2, 1, 0)
    return raw, hdr, (slopes, inters)


def _load_npz(rec):
    with np.load(rec["img_path"]) as z:
        keys = list(z.files)
        hu = z["hu"] if "hu" in keys else z[max(keys, key=lambda k: z[k].size)]
        aff = np.asarray(z["affine"], dtype=float) if "affine" in keys else None
        shape = [int(x) for x in z["shape"]] if "shape" in keys else None
    if aff is None:
        raise Skip("npz_no_affine")
    info_extra = {"npz_native_zooms": None}
    try:
        import blosc2
        arr = blosc2.unpack_array2(np.asarray(hu).tobytes())
        info_extra["quantized_uint8"] = False
    except Exception:  # noqa: BLE001
        if hu.dtype == np.uint8 and shape is not None and hu.size == int(np.prod(shape)):
            info_extra["quantized_uint8"] = True
            raise Skip("unsupported:npz_uint8_quantized_unknown_window")
        raise Skip("npz_unpack_failed")
    return arr, aff, info_extra


def load_volume(rec, raw: bytes | None = None):
    """依 rec 載入體積。回傳 (arr, spacing_xyz, affine, info)。
    arr：int16 HU，已 clip 到 [HU_MIN, HU_MAX]，軸序為檔案原軸序（尚未 RAS）。
    spacing_xyz：沿「陣列三個軸」的體素間距（affine 欄向量長度，mm）。
    raw：選用，已取得的成員位元組（tar.gz 串流、批次建構時傳入）。
    info: {'format','flags','hu_min','hu_max','n_low','scl_slope','scl_inter','quantized_uint8','orig_shape','orig_axcodes'}。
    不可處理時丟 Skip(reason)。"""
    import nibabel as nib
    why = skip_reason(rec)
    if why is not None:
        raise Skip(why)
    fmt = _fmt_of_rec(rec)
    info: dict = {"format": fmt, "flags": [], "quantized_uint8": False, "scl_slope": 1.0, "scl_inter": 0.0}
    path = rec["img_path"]
    scheme, _arch, _inner = aio.split_uri(path)
    slope, inter = 1.0, 0.0
    try:
        if fmt == "nifti":
            src = raw if raw is not None else (path if scheme is None else read_member_bytes(path, rec))
            arr_raw, slope, inter, aff = _nifti_raw(src)
            arr_raw = _first_vol(arr_raw, info)
        elif fmt == "npz":
            arr_raw, aff, extra = _load_npz(rec)
            info.update(extra)
        elif fmt == "metaimage":
            data = raw if raw is not None else read_member_bytes(path, rec)
            arr_raw, hdr = _load_metaimage(rec, data if not path.lower().endswith(".mhd") else data[:65536])
            aff = hdr["affine"]
        elif fmt == "nrrd":
            data = raw if raw is not None else read_member_bytes(path, rec)
            arr_raw, hdr = _load_nrrd(rec, data)
            aff = hdr["affine"]
            if aff is None:
                raise Skip("nrrd_no_affine")
        elif fmt == "dicom":
            arr_raw, hdr, (sl, it) = _load_dicom_dir(rec)
            aff = hdr["affine"]
            if len(sl) > 1 or len(it) > 1:
                info["flags"].append("dicom_varying_rescale_applied_per_slice")
            info["dicom_note"] = ";".join(hdr.get("extra_notes", []))
            # 已逐片還原為 HU，之後不再縮放
        else:
            raise Skip("unsupported:" + fmt)
    except Skip:
        raise
    except (OSError, ValueError, EOFError, zlib.error, zipfile.BadZipFile, tarfile.TarError, nib.filebasedimages.ImageFileError) as e:
        raise Skip(f"read_error:{type(e).__name__}")
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ in ("ArchiveError",):
            raise Skip(f"read_error:{getattr(e, 'note', 'archive')}")
        raise
    if arr_raw.ndim != 3:
        raise Skip(f"ndim={arr_raw.ndim}")
    info["orig_shape"] = [int(x) for x in arr_raw.shape]
    info["orig_axcodes"] = "".join(nib.aff2axcodes(aff))
    info["scl_slope"], info["scl_inter"] = slope, inter
    if fmt == "npz":
        # CT-RATE 5 mm npz 為 int16 HU；仍走統一的 clip
        arr, st = apply_scaling(arr_raw, 1.0, 0.0)
    else:
        arr, st = apply_scaling(arr_raw, slope, inter)
    del arr_raw
    info.update(st)
    if st["hu_min"] < HU_MIN:
        info["flags"].append("low_values_clipped")
    if st["hu_max"] > HU_MAX:
        info["flags"].append("high_values_clipped")
    spacing = tuple(float(np.linalg.norm(aff[:3, i])) for i in range(3))
    return arr, spacing, aff, info


# -------------------------------------------------------------- RAS ----
def to_ras(arr: np.ndarray, affine: np.ndarray):
    """與 nib.as_closest_canonical 相同的規範化，回傳 (arr_ras, affine_ras)。arr 為可為 view（呼叫端需要時再 copy）。"""
    import nibabel as nib
    from nibabel.orientations import (apply_orientation, axcodes2ornt, inv_ornt_aff, io_orientation,
                                      ornt_transform)
    aff = np.asarray(affine, dtype=float)
    cur = io_orientation(aff)
    xfm = ornt_transform(cur, axcodes2ornt(("R", "A", "S")))
    out = apply_orientation(arr, xfm)
    new_aff = aff @ inv_ornt_aff(xfm, arr.shape)
    return out, new_aff


# ---------------------------------------------------------- 重採樣 ----
def _target3(target) -> tuple[float, float, float]:
    if np.isscalar(target):
        return (float(target),) * 3
    t = tuple(float(x) for x in target)
    assert len(t) == 3
    return t


def resampled_shape(shape, spacing, target) -> tuple[int, int, int]:
    t = _target3(target)
    return tuple(max(1, int(round(n * s / tt))) for n, s, tt in zip(shape, spacing, t))


def _weights_linear(n: int, m: int, s: float, t: float) -> np.ndarray:
    """(m, n) 抗混疊 tent 權重：支撐半寬 = max(s, t)（單位 mm）。輸出體素 j 中心在 (j+.5)t，輸入 i 在 (i+.5)s。"""
    xo = (np.arange(m) + 0.5) * t
    xi = (np.arange(n) + 0.5) * s
    sup = max(s, t)
    w = np.maximum(0.0, 1.0 - np.abs(xo[:, None] - xi[None, :]) / sup)
    sm = w.sum(1, keepdims=True)
    empty = sm[:, 0] <= 1e-12
    if empty.any():  # 理論上不會發生；保險起見改最近鄰
        j = np.nonzero(empty)[0]
        w[j, np.clip(np.floor(xo[j] / s).astype(int), 0, n - 1)] = 1.0
        sm = w.sum(1, keepdims=True)
    return (w / sm).astype(np.float32)


def _nearest_index(n: int, m: int, s: float, t: float) -> np.ndarray:
    xo = (np.arange(m) + 0.5) * t
    return np.clip(np.floor(xo / s).astype(np.int64), 0, n - 1)


def _band(W: np.ndarray):
    """稠密 (m,n) 權重 -> 帶狀表示：start (m,)、weights (m,bw)；第 t 個 tap 取輸入索引 start+t（越界夾到邊界、權重為 0）。"""
    nz = W > 0
    first = nz.argmax(1)
    last = W.shape[1] - 1 - nz[:, ::-1].argmax(1)
    bw = int((last - first).max()) + 1
    n = W.shape[1]
    idx = np.clip(first[:, None] + np.arange(bw)[None, :], 0, n - 1)
    w = np.take_along_axis(W, idx, axis=1)
    w[(first[:, None] + np.arange(bw)[None, :]) > last[:, None]] = 0.0
    return idx, w.astype(np.float32)


def _apply_axis(a: np.ndarray, axis: int, W: np.ndarray) -> np.ndarray:
    """沿 axis 套用 (m,n) 權重（以帶狀 tap 迴圈實作，比稠密矩陣乘快一個數量級）。回傳 float32。"""
    m = W.shape[0]
    idx, w = _band(W)
    oshape = list(a.shape)
    oshape[axis] = m
    out = np.empty(oshape, dtype=np.float32)
    others = [i for i in range(3) if i != axis]
    ca = max(others, key=lambda i: a.shape[i])   # 沿此軸分塊
    per = max(1, int(np.prod(a.shape, dtype=np.int64) // a.shape[ca]))
    step = max(1, _SLAB_ELEMS // (4 * per))
    bshape = [1, 1, 1]
    bshape[axis] = m
    for i in range(0, a.shape[ca], step):
        sl = [slice(None)] * 3
        sl[ca] = slice(i, i + step)
        slab = np.asarray(a[tuple(sl)])
        acc = None
        for t in range(idx.shape[1]):
            wt = w[:, t].reshape(bshape)
            tap = np.take(slab, idx[:, t], axis=axis).astype(np.float32, copy=False)
            tap *= wt
            if acc is None:
                acc = tap
            else:
                acc += tap
        out[tuple(sl)] = acc
    return out


def resample(arr: np.ndarray, spacing, target, order: int = 1) -> np.ndarray:
    """重採樣到 target spacing（標量或三元），軸序不變。
    order=1：每軸抗混疊線性（降採樣時帶寬隨 target 加大，不會混疊；升採樣=一般線性）。厚層（z 大）自然只在該軸升採樣。
    order=0：最近鄰（label 用，保留整數值與 dtype）。
    輸出 spacing 恰為 target；shape = round(n*s/t)。order=1 回傳 float32。"""
    arr = np.asarray(arr)
    assert arr.ndim == 3
    sp = tuple(float(x) for x in spacing)
    tg = _target3(target)
    out_shape = resampled_shape(arr.shape, sp, tg)
    if order == 0:
        out = arr
        for ax in range(3):
            if out_shape[ax] == arr.shape[ax] and abs(sp[ax] - tg[ax]) < 1e-6:
                continue
            idx = _nearest_index(arr.shape[ax], out_shape[ax], sp[ax], tg[ax])
            out = np.take(out, idx, axis=ax)
        return np.ascontiguousarray(out)
    if order != 1:
        raise ValueError("order must be 0 or 1")
    axes = [ax for ax in range(3) if not (out_shape[ax] == arr.shape[ax] and abs(sp[ax] - tg[ax]) < 1e-6)]
    # 先處理縮減最多的軸（讓中間陣列最小），升採樣的軸最後
    axes.sort(key=lambda ax: out_shape[ax] / arr.shape[ax])
    out = arr
    for ax in axes:
        W = _weights_linear(arr.shape[ax], out_shape[ax], sp[ax], tg[ax])
        out = _apply_axis(out, ax, W)
    if not axes:
        out = arr.astype(np.float32)
    return out


# ------------------------------------------------------------ 完整流程 ----
def preprocess_array(arr: np.ndarray, affine: np.ndarray, target=DEFAULT_TARGET):
    """已載入的 int16 HU（原軸序）-> RAS -> 重採樣 -> int16。回傳 (arr_out, {'orig_spacing_ras','z_thickness',...})。"""
    ras, aff = to_ras(arr, affine)
    sp = tuple(float(np.linalg.norm(aff[:3, i])) for i in range(3))
    tg = _target3(target)
    if all(abs(a - b) < 1e-4 for a, b in zip(sp, tg)):
        out = np.ascontiguousarray(ras)
    else:
        f = resample(ras, sp, tg, order=1)
        np.clip(f, HU_MIN, HU_MAX, out=f)
        out = np.rint(f).astype(np.int16)
        del f
    return out, {"spacing_ras": sp, "affine_ras": aff}


def preprocess_record(rec, target=DEFAULT_TARGET, raw: bytes | None = None):
    """完整前處理。回傳 (arr_int16 (X,Y,Z) RAS, meta)；meta 可直接交給 cache.write_volume（需 JSON 可序列化）。
    不處理時丟 Skip。"""
    t0 = time.time()
    arr, spacing, aff, info = load_volume(rec, raw=raw)
    out, extra = preprocess_array(arr, aff, target)
    sp_ras = extra["spacing_ras"]
    tg = _target3(target)
    flags = list(info["flags"])
    if sp_ras[2] > 3.0:
        flags.append("thick_z")
    meta = {
        "uid": rec["uid"],
        "dataset": rec["dataset"],
        "spacing": list(tg),
        "orig_spacing": [float(x) for x in sp_ras],
        "orig_shape": info["orig_shape"],
        "orig_axcodes": info["orig_axcodes"],
        "target_spacing": list(tg),
        "flags": flags,
        "hu_min": float(info["hu_min"]),
        "hu_max": float(info["hu_max"]),
        "scl_slope": info["scl_slope"],
        "scl_inter": info["scl_inter"],
        "quantized_uint8": bool(info.get("quantized_uint8", False)),
        "format": info["format"],
        "z_thickness": float(sp_ras[2]),
        "preprocess_seconds": round(time.time() - t0, 3),
    }
    return out, meta
