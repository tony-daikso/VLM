"""壓縮檔內影像與其他格式（MetaImage／NRRD／DICOM）的 header 讀取。只讀 header，不整檔解壓。

支援的 img_path：
  <abs>                       一般檔案
  zip://<abs zip>!<inner>     zip（central directory 隨機存取，只解壓前 ~16 KB）
  tar://<abs tar>!<inner>     未壓縮 tar：以 offset 隨機存取；tar.gz：只能循序串流（見 stream_tar_gz，
                              build_manifest 會依 tar 分組各做一次串流）
  rar://<abs rar>!<inner>     RAR4：僅「store」（未壓縮）可讀；壓縮的標 rar_compressed_no_unrar

格式：NIfTI-1／NIfTI-2（含 .gz，位元組層級解析）、MetaImage（.mhd/.mha）、NRRD（.nrrd/.nhdr）、DICOM 資料夾。
所有 reader 回傳與 nifti_utils.read_header 相同鍵的 dict：
  shape, ndim, zooms, affine(4x4, RAS+ 約定, 與 nibabel 一致), axcodes, dtype, scl_slope, scl_inter
無法讀取時丟 ArchiveError(note)，note 會寫進 qc_notes。
"""
from __future__ import annotations

import gzip
import io
import math
import os
import re
import struct
import tarfile
import zipfile
import zlib
from typing import Any, Iterator

import numpy as np

HEAD_READ = 16384          # 讀成員前這麼多 bytes（壓縮檔內的 .nii.gz 前 16 KB 已遠超 540 bytes header）
TEXT_HEAD = 65536          # MHD／NRRD 文字 header 上限
NIFTI_MAX_HEADER = 540
SCHEMES = ("zip", "tar", "rar")


class ArchiveError(Exception):
    def __init__(self, note: str):
        super().__init__(note)
        self.note = note


# ------------------------------------------------------------------ uri ----
def split_uri(path: str):
    """回傳 (scheme|None, archive, inner)。"""
    for s in SCHEMES:
        p = s + "://"
        if path.startswith(p):
            arch, sep, inner = path[len(p):].partition("!")
            if not sep or not arch:
                raise ArchiveError("bad_uri")
            return s, arch, inner
    return None, path, ""


def is_gz_tar(archive: str) -> bool:
    low = archive.lower()
    if low.endswith((".tar.gz", ".tgz")):
        return True
    if low.endswith(".tar"):
        return False
    try:
        with open(archive, "rb") as f:
            return f.read(2) == b"\x1f\x8b"
    except OSError:
        return False


# --------------------------------------------------------------- caches ----
_ZIPS: dict = {}
_TARS: dict = {}
_RARS: dict = {}


def _zip(path: str) -> zipfile.ZipFile:
    pid = os.getpid()
    ent = _ZIPS.get(path)
    if ent is None or ent[0] != pid:
        if len(_ZIPS) >= 24:
            _ZIPS.pop(next(iter(_ZIPS)))
        try:
            z = zipfile.ZipFile(path)
        except (OSError, zipfile.BadZipFile):
            raise ArchiveError("zip_unreadable")
        _ZIPS[path] = ent = (pid, z)
    return ent[1]


def tar_index(path: str) -> dict:
    """未壓縮 tar：{name: (offset_data, size)}。"""
    pid = os.getpid()
    ent = _TARS.get(path)
    if ent is None or ent[0] != pid:
        try:
            with tarfile.open(path, "r:") as t:
                idx = {m.name: (m.offset_data, m.size) for m in t.getmembers() if m.isfile()}
        except (OSError, tarfile.TarError):
            raise ArchiveError("tar_unreadable")
        if len(_TARS) >= 12:
            _TARS.pop(next(iter(_TARS)))
        _TARS[path] = ent = (pid, idx)
    return ent[1]


def rar4_index(path: str) -> dict:
    """走訪 RAR4 檔頭：{name: {method, flags, data_off, pack, unp}}。不解壓。"""
    pid = os.getpid()
    ent = _RARS.get(path)
    if ent is not None and ent[0] == pid:
        return ent[1]
    idx: dict = {}
    try:
        with open(path, "rb") as f:
            magic = f.read(8)
            if magic.startswith(b"Rar!\x1a\x07\x01"):
                raise ArchiveError("rar5_unsupported")
            if not magic.startswith(b"Rar!\x1a\x07\x00"):
                raise ArchiveError("not_rar4")
            pos = 7
            while True:
                f.seek(pos)
                h = f.read(7)
                if len(h) < 7:
                    break
                _crc, htype, flags, hsize = struct.unpack("<HBHH", h)
                if hsize < 7:
                    break
                add = 0
                if htype == 0x74:  # file header
                    rest = f.read(25)
                    if len(rest) < 25:
                        break
                    pack, unp = struct.unpack("<II", rest[0:8])
                    method = rest[18]
                    namesize = struct.unpack("<H", rest[19:21])[0]
                    if flags & 0x100:
                        hi = f.read(8)
                        pack += struct.unpack("<I", hi[0:4])[0] << 32
                        unp += struct.unpack("<I", hi[4:8])[0] << 32
                    nm = f.read(namesize).decode("utf-8", "replace").replace("\\", "/")
                    is_dir = (flags & 0xE0) == 0xE0
                    if not is_dir:
                        idx[nm] = {"method": method, "flags": flags, "data_off": pos + hsize,
                                   "pack": pack, "unp": unp}
                    add = pack
                elif flags & 0x8000:
                    ab = f.read(4)
                    if len(ab) < 4:
                        break
                    add = struct.unpack("<I", ab)[0]
                if htype == 0x7B:
                    break
                pos += hsize + add
    except OSError:
        raise ArchiveError("rar_unreadable")
    if len(_RARS) >= 12:
        _RARS.pop(next(iter(_RARS)))
    _RARS[path] = (pid, idx)
    return idx


# ------------------------------------------------------- raw member head ----
def stream_tar_gz(path: str, targets=None, head_bytes: int = HEAD_READ) -> Iterator[tuple]:
    """對 tar.gz 做一次循序串流。逐一 yield (name, offset_data, size, head)：
    head = 該成員資料的前 head_bytes bytes（對 .nii.gz 成員即壓縮串流的前段），其餘資料略過、不寫暫存檔。
    offset_data 是「解壓後 tar 串流」內的位置（tar.gz 無法用它隨機存取，僅供記錄）。
    targets 給定時只回傳這些名稱，且全部找到即提前結束。"""
    targets = None if targets is None else set(targets)
    remaining = None if targets is None else set(targets)
    with open(path, "rb", buffering=1 << 20) as raw:
        gz = gzip.GzipFile(fileobj=raw, mode="rb")
        with tarfile.open(fileobj=gz, mode="r|", bufsize=1 << 20) as tf:
            for m in tf:
                if not m.isfile():
                    continue
                name = m.name[2:] if m.name.startswith("./") else m.name
                if targets is not None and name not in targets:
                    continue
                f = tf.extractfile(m)
                head = f.read(min(head_bytes, m.size)) if f is not None else b""
                yield name, m.offset_data, m.size, head
                if remaining is not None:
                    remaining.discard(name)
                    if not remaining:
                        return


def read_member_head(path: str, n: int = HEAD_READ) -> tuple[bytes, dict]:
    """讀 img_path 指向檔案的前 n bytes（壓縮檔內則為該成員資料本身的前 n bytes）。
    回傳 (bytes, info)；info 可含 member_offset／member_size。"""
    scheme, arch, inner = split_uri(path)
    if scheme is None:
        try:
            with open(path, "rb") as f:
                return f.read(n), {}
        except OSError:
            raise ArchiveError("file_unreadable")
    if scheme == "zip":
        z = _zip(arch)
        try:
            with z.open(inner) as f:
                return f.read(n), {}
        except KeyError:
            raise ArchiveError("zip_member_missing")
        except (zipfile.BadZipFile, zlib.error, NotImplementedError, EOFError):
            raise ArchiveError("zip_member_unreadable")
    if scheme == "tar":
        if is_gz_tar(arch):  # 慢路徑：整條串流到目標為止（只為單筆查詢／測試；批次請用 build_manifest 的分組串流）
            try:
                for _name, off, size, head in stream_tar_gz(arch, [inner], n):
                    return head, {"member_offset": off, "member_size": size}
            except (OSError, tarfile.TarError, EOFError, zlib.error):
                raise ArchiveError("tar_gz_stream_error")
            raise ArchiveError("tar_member_missing")
        idx = tar_index(arch)
        ent = idx.get(inner) or idx.get("./" + inner)
        if ent is None:
            raise ArchiveError("tar_member_missing")
        off, size = ent
        try:
            with open(arch, "rb") as f:
                f.seek(off)
                return f.read(min(n, size)), {"member_offset": off, "member_size": size}
        except OSError:
            raise ArchiveError("tar_unreadable")
    if scheme == "rar":
        e = rar4_index(arch).get(inner)
        if e is None:
            raise ArchiveError("rar_member_missing")
        if e["flags"] & 0x04:
            raise ArchiveError("rar_encrypted")
        if e["flags"] & 0x03:
            raise ArchiveError("rar_split_volume")
        if e["method"] != 0x30:
            raise ArchiveError("rar_compressed_no_unrar")
        try:
            with open(arch, "rb") as f:
                f.seek(e["data_off"])
                return f.read(min(n, e["pack"])), {"member_offset": e["data_off"], "member_size": e["pack"]}
        except OSError:
            raise ArchiveError("rar_unreadable")
    raise ArchiveError("bad_scheme")


# ----------------------------------------------------------------- NIfTI ----
def _gunzip_head(raw: bytes, need: int) -> bytes:
    if raw[:2] == b"\x1f\x8b":
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            return d.decompress(raw, need)
        except zlib.error:
            raise ArchiveError("gzip_corrupt")
    return raw[:need]


def parse_nifti_bytes(raw: bytes) -> dict[str, Any]:
    """由（可能為 gzip 的）NIfTI 前段位元組解析 header（NIfTI-1／2、任一 endianness）。"""
    import nibabel as nib
    buf = _gunzip_head(raw, NIFTI_MAX_HEADER)
    if len(buf) < 348:
        raise ArchiveError("nifti_header_short")
    end = None
    ver = 0
    for e in ("<", ">"):
        sz = struct.unpack(e + "i", buf[:4])[0]
        if sz in (348, 540):
            end, ver = e, (1 if sz == 348 else 2)
            break
    if end is None:
        raise ArchiveError("not_nifti")
    if ver == 1:
        if buf[344:348] not in (b"n+1\x00", b"ni1\x00"):
            raise ArchiveError("bad_nifti_magic")
        h = nib.Nifti1Header(binaryblock=buf[:348], endianness=end, check=False)
        slope = struct.unpack(end + "f", buf[112:116])[0]
        inter = struct.unpack(end + "f", buf[116:120])[0]
    else:
        if len(buf) < 540:
            raise ArchiveError("nifti2_header_short")
        if buf[4:8] not in (b"n+2\x00", b"ni2\x00"):
            raise ArchiveError("bad_nifti_magic")
        h = nib.Nifti2Header(binaryblock=buf[:540], endianness=end, check=False)
        slope = struct.unpack(end + "d", buf[176:184])[0]
        inter = struct.unpack(end + "d", buf[184:192])[0]
    # 與 nibabel 語意一致：slope 為 0／nan → 視為無縮放；inter 為 nan → 0
    if not math.isfinite(slope) or slope == 0:
        slope, inter = 1.0, 0.0
    elif not math.isfinite(inter):
        inter = 0.0
    dshape = h.get_data_shape()
    if len(dshape) < 3:
        raise ArchiveError(f"ndim={len(dshape)}")
    aff = np.asarray(h.get_best_affine(), dtype=float)
    try:
        dtype = str(h.get_data_dtype())
    except Exception:  # noqa: BLE001
        dtype = "unknown"
    return {
        "shape": [int(x) for x in dshape[:3]], "ndim": len(dshape),
        "zooms": [float(x) for x in h.get_zooms()[:3]], "affine": aff,
        "axcodes": "".join(nib.aff2axcodes(aff)), "dtype": dtype,
        "scl_slope": float(slope), "scl_inter": float(inter),
        "fmt": f"nifti{ver}",
    }


def read_nifti_header_any(path: str, head: bytes | None = None) -> tuple[dict, dict]:
    """(hdr, info)。head 給定（已由 tar.gz 串流取得）則不再讀檔。"""
    info: dict = {}
    if head is None:
        head, info = read_member_head(path, HEAD_READ)
    return parse_nifti_bytes(head), info


# ------------------------------------------------------------- MetaImage ----
_MET_DTYPE = {
    "MET_CHAR": "int8", "MET_UCHAR": "uint8", "MET_SHORT": "int16", "MET_USHORT": "uint16",
    "MET_INT": "int32", "MET_UINT": "uint32", "MET_LONG": "int32", "MET_ULONG": "uint32",
    "MET_LONG_LONG": "int64", "MET_ULONG_LONG": "uint64", "MET_FLOAT": "float32", "MET_DOUBLE": "float64",
}
_RAS_FROM_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def _axcodes(aff):
    import nibabel as nib
    return "".join(nib.aff2axcodes(aff))


def parse_metaimage(text: str) -> dict[str, Any]:
    """MetaImage 文字 header。TransformMatrix 每一列為一個影像軸在 LPS 世界座標的方向（ITK 慣例）；
    內部轉成 RAS+（x、y 取負）以與 nibabel 的 axcodes 一致。"""
    kv: dict[str, str] = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        k, _, v = line.partition("=")
        kv[k.strip().lower()] = v.strip()
        if k.strip().lower() == "elementdatafile":
            break
    if "dimsize" not in kv:
        raise ArchiveError("mhd_no_dimsize")
    nd = int(kv.get("ndims", len(kv["dimsize"].split())))
    dims = [int(x) for x in kv["dimsize"].split()]
    if nd < 3 or len(dims) < 3:
        raise ArchiveError(f"ndim={nd}")
    sp = [float(x) for x in (kv.get("elementspacing") or kv.get("elementsize") or " ".join(["1"] * nd)).split()]
    tm = kv.get("transformmatrix") or kv.get("rotation")
    R = np.eye(nd)
    if tm:
        vals = [float(x) for x in tm.split()]
        if len(vals) == nd * nd:
            R = np.asarray(vals).reshape(nd, nd)   # 第 i 列 = 軸 i 的方向
    off = kv.get("offset") or kv.get("position") or kv.get("origin") or " ".join(["0"] * nd)
    off = [float(x) for x in off.split()]
    A = np.eye(4)
    for i in range(3):
        A[:3, i] = R[i, :3] * sp[i]
    A[:3, 3] = off[:3]
    aff = _RAS_FROM_LPS @ A
    et = kv.get("elementtype", "")
    return {
        "shape": dims[:3], "ndim": nd, "zooms": [float(np.linalg.norm(aff[:3, i])) for i in range(3)],
        "affine": aff, "axcodes": _axcodes(aff), "dtype": _MET_DTYPE.get(et, et or "unknown"),
        "scl_slope": 1.0, "scl_inter": 0.0, "fmt": "metaimage",
        "extra_notes": (["mhd_declared_spacing=" + ",".join(f"{x:g}" for x in sp[:3])]
                        + (["mhd_ndims=%d" % nd] if nd > 3 else [])),
    }


# ------------------------------------------------------------------ NRRD ----
_NRRD_DTYPE = {
    "signed char": "int8", "int8": "int8", "int8_t": "int8", "uchar": "uint8", "unsigned char": "uint8",
    "uint8": "uint8", "uint8_t": "uint8", "short": "int16", "short int": "int16", "signed short": "int16",
    "signed short int": "int16", "int16": "int16", "int16_t": "int16", "ushort": "uint16",
    "unsigned short": "uint16", "unsigned short int": "uint16", "uint16": "uint16", "uint16_t": "uint16",
    "int": "int32", "signed int": "int32", "int32": "int32", "int32_t": "int32", "uint": "uint32",
    "unsigned int": "uint32", "uint32": "uint32", "uint32_t": "uint32", "float": "float32",
    "double": "float64", "longlong": "int64", "int64": "int64", "uint64": "uint64",
}
_VEC = re.compile(r"\(([^)]*)\)")


def parse_nrrd(text: str) -> dict[str, Any]:
    lines = text.split("\n")
    if not lines or not lines[0].startswith("NRRD"):
        raise ArchiveError("not_nrrd")
    kv: dict[str, str] = {}
    for line in lines[1:]:
        line = line.rstrip("\r")
        if line.strip() == "":
            break
        if line.startswith("#"):
            continue
        if ":=" in line:
            continue
        k, sep, v = line.partition(":")
        if sep:
            kv[k.strip().lower()] = v.strip()
    if "sizes" not in kv:
        raise ArchiveError("nrrd_no_sizes")
    sizes = [int(x) for x in kv["sizes"].split()]
    notes: list[str] = []
    dirs_raw = kv.get("space directions")
    if dirs_raw:
        toks = []
        for part in re.split(r"\s+(?=\(|none)", dirs_raw.strip()):
            part = part.strip()
            if part == "none":
                toks.append(None)
            else:
                m = _VEC.match(part)
                toks.append([float(x) for x in m.group(1).split(",")] if m else None)
        spatial = [i for i, t in enumerate(toks) if t is not None]
        if len(spatial) < 3:
            raise ArchiveError("nrrd_ndim<3")
        sp_sizes = [sizes[i] for i in spatial][:3]
        if len(spatial) > 3 or len(sizes) > len(spatial):
            notes.append(f"nrrd_dim={len(sizes)}")
        vecs = [np.asarray(toks[i], float) for i in spatial[:3]]
        orig_s = kv.get("space origin")
        origin = np.zeros(3)
        if orig_s:
            m = _VEC.search(orig_s)
            if m:
                origin = np.asarray([float(x) for x in m.group(1).split(",")], float)
        A = np.eye(4)
        for i in range(3):
            A[:3, i] = vecs[i]
        A[:3, 3] = origin
        space = kv.get("space", "").lower()
        if space in ("left-posterior-superior", "lps"):
            aff = _RAS_FROM_LPS @ A
        elif space in ("left-anterior-superior", "las"):
            aff = np.diag([-1.0, 1.0, 1.0, 1.0]) @ A
        elif space in ("right-anterior-superior", "ras", "scanner-xyz", "scanner-xyz-time", "3d-right-handed"):
            aff = A
        else:
            aff = _RAS_FROM_LPS @ A
            notes.append("nrrd_space_unspecified_assumed_LPS")
        zooms = [float(np.linalg.norm(aff[:3, i])) for i in range(3)]
        axc = _axcodes(aff)
    else:
        sp_sizes = sizes[:3]
        aff, axc = None, ""
        if "spacings" in kv:
            zooms = [float(x) for x in kv["spacings"].split()[:3]]
        else:
            zooms = [1.0, 1.0, 1.0]
        notes.append("nrrd_no_space_directions")
    return {
        "shape": sp_sizes, "ndim": len(sizes), "zooms": zooms, "affine": aff, "axcodes": axc,
        "dtype": _NRRD_DTYPE.get(kv.get("type", "").lower(), kv.get("type", "unknown")),
        "scl_slope": 1.0, "scl_inter": 0.0, "fmt": "nrrd", "extra_notes": notes,
    }


def read_text_header_any(path: str, fmt: str) -> tuple[dict, dict]:
    raw, info = read_member_head(path, TEXT_HEAD)
    text = raw.decode("latin-1")
    hdr = parse_metaimage(text) if fmt == "metaimage" else parse_nrrd(text)
    return hdr, info


# ----------------------------------------------------------------- DICOM ----
_DCM_TAGS = ["Rows", "Columns", "PixelSpacing", "SliceThickness", "ImagePositionPatient",
             "ImageOrientationPatient", "Modality", "BitsAllocated", "PixelRepresentation",
             "RescaleSlope", "RescaleIntercept", "SeriesInstanceUID", "SpacingBetweenSlices"]


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def _is_dcm_name(name: str) -> bool:
    b = os.path.basename(name)
    if not b or b.startswith(".") or b.upper() == "DICOMDIR":
        return False
    low = b.lower()
    return low.endswith((".dcm", ".dicom", ".ima")) or "." not in b


def _list_dicom_files(path: str):
    """回傳 (opener(name)->file-like, 排序後 names)。"""
    scheme, arch, inner = split_uri(path)
    if scheme == "zip":
        z = _zip(arch)
        pre = inner if inner.endswith("/") or inner == "" else inner + "/"
        names = [n for n in z.namelist() if n.startswith(pre) and not n.endswith("/") and _is_dcm_name(n)
                 and "__MACOSX" not in n]
        return (lambda n: z.open(n)), sorted(names, key=_natural_key)
    if scheme is None:
        names = []
        for dp, _dn, fns in os.walk(path):
            for fn in fns:
                if _is_dcm_name(fn):
                    names.append(os.path.join(dp, fn))
        return (lambda n: open(n, "rb")), sorted(names, key=_natural_key)
    raise ArchiveError(f"dicom_in_{scheme}_unsupported")


def _read_dcm(opener, name):
    import pydicom
    with opener(name) as f:
        return pydicom.dcmread(f, stop_before_pixels=True, specific_tags=_DCM_TAGS, force=True)


def read_dicom_dir_header(path: str) -> tuple[dict, dict]:
    """讀資料夾（或 zip 內資料夾）的 DICOM：只讀第一、第二與最後一個檔（依自然排序）的 header。"""
    try:
        import pydicom  # noqa: F401
    except ImportError:
        raise ArchiveError("dicom_unsupported_no_pydicom")
    opener, names = _list_dicom_files(path)
    n = len(names)
    if n == 0:
        raise ArchiveError("dicom_no_files")
    pick = [0] + ([1] if n > 1 else []) + ([n - 1] if n > 2 else [])
    try:
        ds = [_read_dcm(opener, names[i]) for i in pick]
    except Exception as e:  # noqa: BLE001
        raise ArchiveError(f"dicom_read_error:{type(e).__name__}")
    d0 = ds[0]
    for need in ("Rows", "Columns", "PixelSpacing", "ImagePositionPatient", "ImageOrientationPatient"):
        if not hasattr(d0, need):
            raise ArchiveError(f"dicom_missing_{need}")
    notes = [f"dcm_files={n}"]
    rows, cols = int(d0.Rows), int(d0.Columns)
    ps = [float(x) for x in d0.PixelSpacing]
    iop = np.asarray([float(x) for x in d0.ImageOrientationPatient], float)
    rowc, colc = iop[:3], iop[3:]
    normal = np.cross(rowc, colc)
    ipp = [np.asarray([float(x) for x in d.ImagePositionPatient], float) for d in ds if hasattr(d, "ImagePositionPatient")]
    if len(ipp) >= 2:
        last = ipp[-1]
        total = float(np.dot(last - ipp[0], normal))
        zs = abs(total) / (n - 1) if n > 1 else float("nan")
        step1 = float(np.dot(ipp[1] - ipp[0], normal))
        if abs(abs(step1) - zs) > 0.1 * max(zs, 1e-6):
            notes.append(f"z_uneven_or_unsorted(step1={abs(step1):.3g},mean={zs:.3g})")
        kdir = normal * (1.0 if total >= 0 else -1.0)
    else:
        st = getattr(d0, "SpacingBetweenSlices", None) or getattr(d0, "SliceThickness", None)
        zs = float(st) if st is not None else float("nan")
        kdir = normal
        notes.append("single_slice" if n == 1 else "z_from_SliceThickness")
    # 注意：LUMOS 每張切片的 SeriesInstanceUID 都不同（匿名化造成），不能用 UID 判多序列；改看方向是否一致
    if any(hasattr(d, "ImageOrientationPatient")
           and np.abs(np.asarray([float(x) for x in d.ImageOrientationPatient]) - iop).max() > 1e-3 for d in ds[1:]):
        notes.append("multi_series_suspect(iop_differs)")
    if len({(int(d.Rows), int(d.Columns)) for d in ds}) > 1:
        notes.append("mixed_matrix_size")
    mod = str(getattr(d0, "Modality", ""))
    if mod and mod != "CT":
        notes.append(f"modality={mod}")
    st = getattr(d0, "SliceThickness", None)
    if st is not None:
        notes.append(f"SliceThickness={float(st):g}")
    # affine（DICOM 為 LPS → 轉 RAS）：i=column 軸（沿 rowc、間距 PixelSpacing[1]），j=row 軸（沿 colc、PixelSpacing[0]）
    A = np.eye(4)
    A[:3, 0] = rowc * ps[1]
    A[:3, 1] = colc * ps[0]
    A[:3, 2] = kdir * (zs if math.isfinite(zs) else 1.0)
    A[:3, 3] = ipp[0] if ipp else 0.0
    aff = _RAS_FROM_LPS @ A
    bits = int(getattr(d0, "BitsAllocated", 16) or 16)
    signed = int(getattr(d0, "PixelRepresentation", 1) or 0) == 1
    dtype = f"{'int' if signed else 'uint'}{bits}"
    try:
        slope = float(getattr(d0, "RescaleSlope", 1.0))
        inter = float(getattr(d0, "RescaleIntercept", 0.0))
    except (TypeError, ValueError):
        slope, inter = 1.0, 0.0
    return {
        "shape": [cols, rows, n], "ndim": 3, "zooms": [ps[1], ps[0], zs], "affine": aff,
        "axcodes": _axcodes(aff), "dtype": dtype, "scl_slope": slope, "scl_inter": inter,
        "fmt": "dicom", "extra_notes": notes,
    }, {}


# ------------------------------------------------------------- dispatcher ----
def _fmt_of(inner: str) -> str:
    low = inner.lower()
    if low.endswith((".nii.gz", ".nii")):
        return "nifti"
    if low.endswith((".mhd", ".mha")):
        return "metaimage"
    if low.endswith((".nrrd", ".nhdr")):
        return "nrrd"
    return "unknown"


def read_any(path: str, kind: str, head: bytes | None = None) -> tuple[dict, dict]:
    """依 img_kind／副檔名讀 header。回傳 (hdr, info)；失敗丟 ArchiveError。
    head：tar.gz 分組串流已取得的成員前段位元組。"""
    if kind == "dicom_dir":
        return read_dicom_dir_header(path)
    _s, _a, inner = split_uri(path)
    fmt = _fmt_of(inner if _s else path)
    if kind in ("nifti", "tar_nifti", "zip_nifti") or fmt == "nifti":
        return read_nifti_header_any(path, head)
    if fmt in ("metaimage", "nrrd"):
        return read_text_header_any(path, fmt)
    raise ArchiveError(f"unsupported_format:{os.path.basename(inner or path)[-12:]}")
