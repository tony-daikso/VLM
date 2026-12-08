"""只讀 NIfTI header 的純函式（nibabel）。不假設 axis 2 是 z，不用 pixdim[3]。"""
from __future__ import annotations

import math
import zipfile
from typing import Any

import numpy as np

SI_CODES = ("S", "I")
Z_MAX_MM = 20.0
Z_MIN_MM = 0.1
ANISO_RATIO = 5.0


def read_header(path: str) -> dict[str, Any] | None:
    """讀 header（不載入資料）。失敗回 None。"""
    import nibabel as nib
    try:
        img = nib.load(path)
        h = img.header
        aff = np.asarray(img.affine, dtype=float)
        # 注意：nib.load 後 img.header 的 scl 已被清成 nan，真正的值在 dataobj 上
        slope = getattr(img.dataobj, "slope", None)
        inter = getattr(img.dataobj, "inter", None)
        slope = 1.0 if slope is None or (isinstance(slope, float) and math.isnan(slope)) else float(slope)
        inter = 0.0 if inter is None or (isinstance(inter, float) and math.isnan(inter)) else float(inter)
        return {
            "shape": [int(x) for x in img.shape[:3]],
            "ndim": len(img.shape),
            "zooms": [float(x) for x in h.get_zooms()[:3]],
            "affine": aff,
            "axcodes": "".join(nib.aff2axcodes(aff)),
            "dtype": str(h.get_data_dtype()),
            "scl_slope": slope,
            "scl_inter": inter,
        }
    except Exception:
        return None


def find_z_axis(affine, shape=None) -> int:
    """以 aff2axcodes 找 S/I 軸在陣列的哪個 axis；找不到回 -1。"""
    import nibabel as nib
    try:
        codes = nib.aff2axcodes(np.asarray(affine, dtype=float))
    except Exception:
        return -1
    for i, c in enumerate(codes):
        if c in SI_CODES:
            return i
    return -1


def z_spacing_from_affine(affine, axis: int) -> float:
    """affine 該軸方向向量長度。"""
    if axis is None or axis < 0:
        return float("nan")
    return float(np.linalg.norm(np.asarray(affine, dtype=float)[:3, axis]))


def axis_spacings(affine) -> list[float]:
    a = np.asarray(affine, dtype=float)
    return [float(np.linalg.norm(a[:3, i])) for i in range(3)]


def analyze_orientation(hdr: dict | None) -> dict[str, Any]:
    """回傳 {orient_flag, z_axis, z_spacing, plane_spacing, notes}。"""
    if hdr is None:
        return {"orient_flag": "unreadable", "z_axis": -1, "z_spacing": float("nan"),
                "plane_spacing": None, "notes": ["unreadable"]}
    aff = hdr["affine"]
    ax = hdr["axcodes"]
    sp = axis_spacings(aff)
    z = find_z_axis(aff, hdr.get("shape"))
    notes: list[str] = []
    if z < 0:
        return {"orient_flag": "affine_suspect", "z_axis": -1, "z_spacing": float("nan"),
                "plane_spacing": None, "notes": ["no_SI_axis"]}
    zs = sp[z]
    others = [i for i in range(3) if i != z]
    plane = [sp[i] for i in others]
    flag = "ok"
    if not (Z_MIN_MM <= zs <= Z_MAX_MM) or not math.isfinite(zs):
        flag = "z_invalid"
        notes.append(f"z_spacing={zs:.3g}")
    else:
        lo, hi = min(plane), max(plane)
        # 某個「平面軸」的 spacing 遠大於另一平面軸 → 厚度軸被標成平面（軸向置換）
        if lo > 0 and hi / lo >= ANISO_RATIO:
            flag = "affine_suspect"
            notes.append(f"plane_axis_aniso={hi / lo:.1f}")
        # LSP/PSR 類：S 不在第 3 軸，第 3 軸被標成 P/A/L/R，且 affine 認定的 z spacing 與平面相近
        elif z != 2 and ax[2] in ("P", "A", "L", "R"):
            pm = float(np.mean(plane))
            if pm > 0 and zs / pm < 2.0:
                flag = "affine_suspect"
                notes.append(f"S_not_axis2({ax}),z~plane")
    if z != 2 and flag == "ok":
        notes.append(f"z_axis={z}")
    return {"orient_flag": flag, "z_axis": z, "z_spacing": zs,
            "plane_spacing": plane, "notes": notes}


def classify_orientation(hdr: dict | None) -> str:
    return analyze_orientation(hdr)["orient_flag"]


def hu_sample_stats(path: str, n_slices: int = 16, seed: int = 0) -> dict[str, Any]:
    """沿 z 軸均勻抽樣 n_slices 張切片（只讀這些切片），算 HU 統計。nibabel 切片讀取自動套 scl。"""
    import nibabel as nib
    try:
        img = nib.load(path)
        hdr = read_header(path)
        z = find_z_axis(img.affine) if hdr else -1
        if z < 0 or img.ndim < 3:
            z = 2
        nz = img.shape[z]
        idx = np.unique(np.linspace(0, nz - 1, min(n_slices, nz)).round().astype(int))
        vals = []
        for i in idx:
            sl = [slice(None)] * img.ndim
            sl[z] = int(i)
            a = np.asanyarray(img.dataobj[tuple(sl)], dtype=np.float32)
            vals.append(a.ravel()[:: max(1, a.size // 200000)])
        v = np.concatenate(vals)
        v = v[np.isfinite(v)]
        p1, med, p99 = np.percentile(v, [1, 50, 99])
        out = {
            "min": float(v.min()), "max": float(v.max()), "median": float(med),
            "p1": float(p1), "p99": float(p99),
            "air_frac": float((v < -900).mean()), "n_slices": int(len(idx)), "ok": True,
        }
        reasons = hu_reasons(out)
        out["hu_ok"] = len(reasons) == 0
        out["reasons"] = ";".join(reasons)
        return out
    except Exception as e:
        return {"ok": False, "hu_ok": False, "reasons": f"error:{type(e).__name__}"}


def hu_reasons(s: dict) -> list[str]:
    """合理性判斷：回傳可疑原因（空 = 合理 HU）。min<-3100 多半是 padding（記錄但不算不合理）。"""
    r = []
    if s["median"] < -1100 or s["median"] > 400:
        r.append("median_out_of_range")
    if s["p99"] > 3500:
        r.append("p99_too_high")
    if s["max"] <= 1.5 and s["min"] >= -0.5:
        r.append("looks_normalized_0_1")
    if s["p1"] < -3100:
        r.append("heavy_low_padding")
    return r


def read_npz_meta(path: str) -> dict[str, Any] | None:
    """讀 npz 內各鍵的 shape／dtype（只讀 .npy header）。內含 spacing/affine（小陣列）則一併取用。"""
    try:
        arrays: dict[str, tuple] = {}
        small: dict[str, np.ndarray] = {}
        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                if not name.endswith(".npy"):
                    continue
                key = name[:-4]
                with zf.open(name) as f:
                    ver = np.lib.format.read_magic(f)
                    if ver == (1, 0):
                        shape, _, dt = np.lib.format.read_array_header_1_0(f)
                    else:
                        shape, _, dt = np.lib.format.read_array_header_2_0(f)
                arrays[key] = (tuple(int(x) for x in shape), str(dt))
                if int(np.prod(shape, dtype=np.int64)) <= 64 and key.lower() in (
                        "spacing", "affine", "zooms", "pixdim", "voxel_size", "shape"):
                    with zf.open(name) as f:
                        small[key.lower()] = np.lib.format.read_array(f)
        if not arrays:
            return None
        main = max(arrays, key=lambda k: int(np.prod(arrays[k][0], dtype=np.int64)))
        meta = {"keys": list(arrays), "arrays": arrays, "main_key": main,
                "shape": list(arrays[main][0]), "dtype": arrays[main][1],
                "spacing": None, "affine": None}
        for k in ("spacing", "zooms", "pixdim", "voxel_size"):
            if k in small and small[k].size >= 3:
                meta["spacing"] = [float(x) for x in small[k].ravel()[-3:]] if small[k].size > 3 else [float(x) for x in small[k].ravel()]
                break
        if "affine" in small and small["affine"].shape == (4, 4):
            meta["affine"] = small["affine"].astype(float)
        # CT-RATE 5 mm npz：影像存成攤平的 uint8（鍵 hu），真正的 3D shape 在 'shape' 鍵
        sh = small.get("shape")
        if sh is not None and sh.size == 3 and int(np.prod(sh, dtype=np.int64)) == int(
                np.prod(arrays[main][0], dtype=np.int64)):
            meta["flat_shape"] = list(arrays[main][0])
            meta["shape"] = [int(x) for x in sh.ravel()]
        return meta
    except Exception:
        return None


def hu_sample_npz(path: str, n_slices: int = 16) -> dict[str, Any]:
    """npz 的 HU 抽樣：載入最大的陣列（5 mm 版很小），沿最長軸以外的第 3 軸均勻抽 n_slices 張。
    注意 npz 內值若已正規化（如 0-1），hu_reasons 會標 looks_normalized_0_1。"""
    try:
        with np.load(path) as z:
            keys = list(z.files)
            main = max(keys, key=lambda k: int(np.prod(z[k].shape, dtype=np.int64)) if hasattr(z[k], "shape") else 0)
            a = z[main]
            if a.ndim == 1 and "shape" in keys and int(np.prod(z["shape"], dtype=np.int64)) == a.size:
                a = a.reshape([int(x) for x in z["shape"]])
        if a.dtype == np.uint8:   # CT-RATE 5 mm 版為視窗量化的 uint8，不是 HU，無法判斷 HU 合理性
            return {"ok": True, "hu_ok": True, "reasons": "", "note": "uint8_quantized_not_judged",
                    "min": float(a.min()), "max": float(a.max()), "median": float(np.median(a)), "key": main}
        if a.ndim < 3:
            return {"ok": False, "hu_ok": False, "reasons": "npz_ndim<3"}
        zax = int(np.argmin(a.shape[-3:])) + (a.ndim - 3)  # 最薄的軸視為 z
        nz = a.shape[zax]
        idx = np.unique(np.linspace(0, nz - 1, min(n_slices, nz)).round().astype(int))
        vals = []
        for i in idx:
            sl = [slice(None)] * a.ndim
            sl[zax] = int(i)
            s = np.asarray(a[tuple(sl)], dtype=np.float32)
            vals.append(s.ravel()[:: max(1, s.size // 200000)])
        v = np.concatenate(vals)
        v = v[np.isfinite(v)]
        p1, med, p99 = np.percentile(v, [1, 50, 99])
        out = {"min": float(v.min()), "max": float(v.max()), "median": float(med), "p1": float(p1),
               "p99": float(p99), "air_frac": float((v < -900).mean()), "n_slices": int(len(idx)),
               "ok": True, "key": main}
        reasons = hu_reasons(out)
        out["hu_ok"] = len(reasons) == 0
        out["reasons"] = ";".join(reasons)
        return out
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "hu_ok": False, "reasons": f"error:{type(e).__name__}"}
