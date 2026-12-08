"""單檔分塊壓縮體積快取（.fmc）：一個體積一個檔，可隨機讀任意 crop，不必整檔解壓。

檔案佈局（little-endian）
  0   : magic b"FMC1"
  4   : uint32 H（JSON header 位元組數）
  8   : JSON header（utf-8）：{shape, chunk, dtype, codec, cname, clevel, fill, meta, nchunks, table_off, data_off}
  ... : 補零到 8 的倍數 = table_off
  table_off : nchunks 個 (uint64 offset, uint32 size) 小端項目（offset 為檔案絕對位置），chunk 依 C 序（z 最快）排列
  data_off  : chunk 資料（每塊獨立壓縮；邊緣塊為實際大小，不補齊）

介面（B 的 dataloader 依此）
  write_volume(path, arr, meta, ...) -> {'path','bytes','shape'}   原子寫入（.tmp -> os.replace）
  CacheVolume(path): .shape .meta .spacing；read_crop(start, size, pad_value=-1024)；read_all()
軸序為 (X,Y,Z)（RAS 規範化後 nibabel 陣列順序）。dtype 固定 int16。
"""
from __future__ import annotations

import json
import os
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

MAGIC = b"FMC1"
DEFAULT_CHUNK = (32, 32, 32)
DEFAULT_CODEC = "blosc"
DEFAULT_CNAME = "zstd"
DEFAULT_CLEVEL = 3
DTYPE = np.dtype("<i2")
EXT = ".fmc"

try:  # python-blosc（ctft 環境已有）；沒有時退回 zlib
    import blosc as _blosc
    _blosc.set_nthreads(int(os.environ.get("FM_BLOSC_THREADS", "1")))
except Exception:  # noqa: BLE001
    _blosc = None


_POOL = None
_POOL_PID = None
# 行程內累計計時（診斷用；開銷僅數十次 perf_counter／crop）：open_s 開檔＋讀表頭、pread_s 讀檔牆鐘、decomp_s 解壓、nbytes 讀取量
PROF = {"open_s": 0.0, "pread_s": 0.0, "decomp_s": 0.0, "nbytes": 0, "n_read_crop": 0, "n_pread": 0}


def _io_pool():
    """FM_IO_THREADS>=2 時，同一個行程內並行發出多個 pread（os.pread 釋放 GIL），隱藏 Lustre 的 RPC 延遲；預設 0=關閉。
    執行緒池依 pid 延後建立（fork 後的 dataloader worker 各自一個）。"""
    global _POOL, _POOL_PID
    n = int(os.environ.get("FM_IO_THREADS", "0"))
    if n < 2:
        return None
    if _POOL is None or _POOL_PID != os.getpid():
        _POOL, _POOL_PID = ThreadPoolExecutor(max_workers=n), os.getpid()
    return _POOL


def _compress(buf: bytes, codec: str, cname: str, clevel: int) -> bytes:
    if codec == "blosc":
        return _blosc.compress(buf, typesize=2, clevel=clevel, shuffle=_blosc.SHUFFLE, cname=cname)
    if codec == "zlib":
        return zlib.compress(buf, clevel)
    if codec == "raw":
        return buf
    raise ValueError(codec)


def _decompress(buf: bytes, codec: str) -> bytes:
    if codec == "blosc":
        return _blosc.decompress(buf)
    if codec == "zlib":
        return zlib.decompress(buf)
    return buf


def _grid(shape, chunk):
    return tuple(-(-s // c) for s, c in zip(shape, chunk))


def write_volume(path: str, arr: np.ndarray, meta: dict, chunk=DEFAULT_CHUNK, codec: str | None = None,
                 cname: str = DEFAULT_CNAME, clevel: int = DEFAULT_CLEVEL, fill: int = -1024) -> dict:
    """寫 int16 (X,Y,Z) 陣列。meta 需可 JSON 序列化；缺 created 時自動補。"""
    arr = np.asarray(arr)
    if arr.ndim != 3:
        raise ValueError("arr must be 3D (X,Y,Z)")
    if arr.dtype != np.int16:
        raise ValueError(f"arr must be int16, got {arr.dtype}")
    if codec is None:
        codec = DEFAULT_CODEC if _blosc is not None else "zlib"
    if codec == "blosc" and _blosc is None:
        raise RuntimeError("python-blosc not available")
    meta = dict(meta)
    meta.setdefault("created", time.strftime("%Y-%m-%dT%H:%M:%S"))
    shape = tuple(int(x) for x in arr.shape)
    chunk = tuple(int(c) for c in chunk)
    gx, gy, gz = _grid(shape, chunk)
    n = gx * gy * gz
    blobs = []
    for i in range(gx):
        for j in range(gy):
            for k in range(gz):
                blk = arr[i * chunk[0]:(i + 1) * chunk[0], j * chunk[1]:(j + 1) * chunk[1],
                          k * chunk[2]:(k + 1) * chunk[2]]
                blobs.append(_compress(np.ascontiguousarray(blk, dtype=DTYPE).tobytes(), codec, cname, clevel))
    hdr = {"shape": list(shape), "chunk": list(chunk), "dtype": "<i2", "codec": codec, "cname": cname,
           "clevel": clevel, "fill": int(fill), "nchunks": n, "meta": meta, "table_off": 0, "data_off": 0}
    # table_off/data_off 位數固定（補空白）以便一次定位
    def enc(h):
        return json.dumps(h, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    hdr["table_off"] = hdr["data_off"] = 10 ** 11
    base = len(enc(hdr))
    # 暫以最大位數估算，再回填真值；長度不同時以空白補齊到相同位元組數
    h_len = base
    table_off = (8 + h_len + 7) // 8 * 8
    data_off = table_off + 12 * n
    hdr["table_off"], hdr["data_off"] = table_off, data_off
    hb = enc(hdr)
    hb = hb + b" " * (h_len - len(hb))
    assert len(hb) == h_len and len(enc(hdr)) <= h_len
    table = bytearray()
    off = data_off
    for b in blobs:
        table += struct.pack("<QI", off, len(b))
        off += len(b)
    tmp = f"{path}.tmp.{os.getpid()}"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    try:
        with open(tmp, "wb") as f:
            f.write(MAGIC)
            f.write(struct.pack("<I", h_len))
            f.write(hb)
            f.write(b"\0" * (table_off - 8 - h_len))
            f.write(bytes(table))
            for b in blobs:
                f.write(b)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return {"path": path, "bytes": int(off), "shape": list(shape)}


class CacheVolume:
    """隨機存取 .fmc。fork 安全（fd 依 pid 重開）；可用 with 或 close()。"""

    def __init__(self, path: str):
        self.path = path
        self._fd = None
        self._pid = None
        with open(path, "rb") as f:
            head = f.read(8)
            if head[:4] != MAGIC:
                raise ValueError(f"not an fmc file: {path}")
            (hl,) = struct.unpack("<I", head[4:8])
            hdr = json.loads(f.read(hl).decode("utf-8"))
            f.seek(hdr["table_off"])
            tb = f.read(12 * hdr["nchunks"])
        self._hdr = hdr
        self.shape = tuple(hdr["shape"])
        self.meta = hdr["meta"]
        self.chunk = tuple(hdr["chunk"])
        self._codec = hdr["codec"]
        self._fill = hdr["fill"]
        self._grid = _grid(self.shape, self.chunk)
        t = np.frombuffer(tb, dtype=np.dtype([("off", "<u8"), ("size", "<u4")]))
        self._off = t["off"].astype(np.int64)
        self._size = t["size"].astype(np.int64)

    # -- 便利屬性
    @property
    def spacing(self):
        return tuple(self.meta.get("spacing", ()))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def close(self):
        if self._fd is not None and self._pid == os.getpid():
            try:
                os.close(self._fd)
            except OSError:
                pass
        self._fd = None

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def _get_fd(self):
        if self._fd is None or self._pid != os.getpid():
            self._fd = os.open(self.path, os.O_RDONLY)
            self._pid = os.getpid()
        return self._fd

    def _cshape(self, ci, cj, ck):
        c, s = self.chunk, self.shape
        return (min(c[0], s[0] - ci * c[0]), min(c[1], s[1] - cj * c[1]), min(c[2], s[2] - ck * c[2]))

    def _read_chunks(self, ci0, ci1, cj0, cj1, ck0, ck1):
        """讀 chunk 索引範圍（含 ci0..ci1-1），回傳 {(i,j,k): ndarray}。沿 z 連續的 chunk 合併成一次 pread；
        多個 (i,j) 的 pread 可由 FM_IO_THREADS 個執行緒並行發出（只改 I/O 排程，結果相同）。"""
        fd = self._get_fd()
        gy, gz = self._grid[1], self._grid[2]
        runs = []  # (i, j, start, end, contiguous)
        for i in range(ci0, ci1):
            for j in range(cj0, cj1):
                lin0 = (i * gy + j) * gz + ck0
                lin1 = (i * gy + j) * gz + ck1
                start = int(self._off[lin0])
                end = int(self._off[lin1 - 1] + self._size[lin1 - 1])
                contig = int(self._off[lin1 - 1]) - start == int(self._size[lin0:lin1 - 1].sum())
                runs.append((i, j, start, end, contig))
        pool = _io_pool()
        t0 = time.perf_counter()
        if pool is not None and len(runs) > 1:
            bufs = list(pool.map(lambda r: os.pread(fd, r[3] - r[2], r[2]) if r[4] else None, runs))
        else:
            bufs = [os.pread(fd, r[3] - r[2], r[2]) if r[4] else None for r in runs]
        t1 = time.perf_counter()
        PROF["pread_s"] += t1 - t0
        PROF["n_pread"] += len(runs)
        PROF["nbytes"] += sum(r[3] - r[2] for r in runs)
        PROF["n_read_crop"] += 1
        out = {}
        for (i, j, start, end, contig), buf in zip(runs, bufs):
            for k in range(ck0, ck1):
                lin = (i * gy + j) * gz + k
                if contig:
                    a = int(self._off[lin]) - start
                    raw = _decompress(buf[a:a + int(self._size[lin])], self._codec)
                else:  # 理論上不會發生（寫入時連續）
                    raw = _decompress(os.pread(fd, int(self._size[lin]), int(self._off[lin])), self._codec)
                out[(i, j, k)] = np.frombuffer(raw, dtype=DTYPE).reshape(self._cshape(i, j, k))
        PROF["decomp_s"] += time.perf_counter() - t1
        return out

    def read_crop(self, start, size, pad_value: int = -1024) -> np.ndarray:
        """回傳 int16 (size)；start 可為負或超出邊界，越界處以 pad_value 補。"""
        start = tuple(int(x) for x in start)
        size = tuple(int(x) for x in size)
        out = np.full(size, pad_value, dtype=np.int16)
        lo = [max(0, start[a]) for a in range(3)]
        hi = [min(self.shape[a], start[a] + size[a]) for a in range(3)]
        if any(h <= l for l, h in zip(lo, hi)):
            return out
        c = self.chunk
        r = [(lo[a] // c[a], -(-hi[a] // c[a])) for a in range(3)]
        blocks = self._read_chunks(r[0][0], r[0][1], r[1][0], r[1][1], r[2][0], r[2][1])
        for (i, j, k), blk in blocks.items():
            b0 = (i * c[0], j * c[1], k * c[2])
            s_lo = [max(lo[a], b0[a]) for a in range(3)]
            s_hi = [min(hi[a], b0[a] + blk.shape[a]) for a in range(3)]
            out[s_lo[0] - start[0]:s_hi[0] - start[0],
                s_lo[1] - start[1]:s_hi[1] - start[1],
                s_lo[2] - start[2]:s_hi[2] - start[2]] = blk[
                s_lo[0] - b0[0]:s_hi[0] - b0[0],
                s_lo[1] - b0[1]:s_hi[1] - b0[1],
                s_lo[2] - b0[2]:s_hi[2] - b0[2]]
        return out

    def read_all(self) -> np.ndarray:
        return self.read_crop((0, 0, 0), self.shape)


def safe_case_id(case_id: str) -> str:
    """case_id -> 檔名安全字串（保留英數 . _ -，其餘換成 _；過長者截斷並加雜湊以免撞名）。"""
    import hashlib
    import re
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", case_id).strip("._") or "case"
    if len(s) > 120 or s != case_id:
        h = hashlib.md5(case_id.encode("utf-8")).hexdigest()[:8]
        s = (s[:100] + "_" + h) if s != case_id or len(s) > 120 else s
    return s


# 同一影像出現在多個 manifest 資料集（CT-RATE npz 家族）時，檔案只存一份，放在 owner 資料集目錄下
ALIAS_OWNER = {"radgenome": "ctrate", "ctrate_rexg": "ctrate"}


def cache_path(cache_root: str, dataset: str, case_id: str) -> str:
    """<cache_root>/<dataset>/<case_id 安全化>.fmc；別名資料集（ALIAS_OWNER）指向 owner 的檔案。
    B 的 dataloader 以此由 (dataset, case_id) 推得路徑，不必讀 _done.tsv。"""
    ds = ALIAS_OWNER.get(dataset, dataset)
    return os.path.join(cache_root, ds, safe_case_id(case_id) + EXT)
