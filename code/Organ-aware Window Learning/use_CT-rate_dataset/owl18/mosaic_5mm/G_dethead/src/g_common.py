"""G 組（mosaic_5mm/G_dethead）共用：路徑、5 mm 血統守門、vol5／mask 讀取（hdd.lock flock）。

純 5 mm 規則：
  影像只可來自 all5mm vol5（CT-rate all5mm/vol5，或 Spark all5mm/{vol5_rerun,vol5_redo,vol5} 經 Mac 串流 tar 的位元組複本，
  放在 G_dethead/work/vol5_spark/home/daikso_spark/Desktop/Tony/all5mm/...，md5 另有核對）；
  mask 只可來自 all5mm/features/masks（TotalSegmentator total --fast 跑在 vol5 上）；
  d117 偵測輸出只可來自 d117_5mm_full/out（5 mm 微調 Dataset117，推論輸入 vol5、裁切框來自 5 mm mask）。
audit hook 擋：CTDATA 原始影像、owl18/masks（薄切 TS）、ft_cache、airway_emb_5mm、pbt_wall5、det5mm、舊 mosaic_attenuation_analysis、
test_locked、官方 valid、任何 thin／deprecated 產物。"""
import fcntl
import gzip
import io
import json
import os
import sys
import time

import numpy as np

HOST = os.environ.get("G_HOST", "ctrate")
if HOST == "spark":
    # Spark: vol5 是 Spark all5mm 原檔；mask 是 nod5/masks5（all5mm 5 mm TS mask 的 md5 相同複本）或 B 組 byte copy；
    # d117 seg5／aux5 由 CT-rate d117_5mm_full/out 串流 tar 複製到 G_dethead/work/d117_out（md5 在 lineage 記錄後核對）
    T_ = os.path.expanduser("~/Desktop/Tony")
    O = T_ + "/CT-rate/owl18"
    G = T_ + "/mosaic_5mm/G_dethead"
    A5 = T_ + "/all5mm"
    # from_ct = CT-rate all5mm／d117_5mm_full 原檔經串流 tar（路徑結構保留）複製到 Spark，md5 由 g_lineage 對 CT-rate 原檔核對
    FC = G + "/work/from_ct/media/daikso/Tony/CT-rate/owl18"
    MASK5_DIRS = [T_ + "/nod5/masks5", T_ + "/mosaic_5mm/B_hetero/work/masks_from_ct_all5mm", FC + "/all5mm/features/masks"]
    VOL5_DIRS = [A5 + "/vol5_rerun", A5 + "/vol5_redo", A5 + "/vol5", FC + "/all5mm/vol5"]
    D117 = G + "/work/d117_out"
    D117_ALT = FC + "/d117_5mm_full/out"
    LOCK = None
    SPLIT = G + "/work/split.csv"
else:
    O = "/media/daikso/Tony/CT-rate/owl18"
    G = O + "/mosaic_5mm/G_dethead"
    A5 = O + "/all5mm"
    MASK5_DIRS = [A5 + "/features/masks"]
    VOL5_DIRS = [A5 + "/vol5"] + [G + "/work/vol5_spark/home/daikso_spark/Desktop/Tony/all5mm/" + d for d in ("vol5_rerun", "vol5_redo", "vol5")]
    D117 = O + "/d117_5mm_full/out"
    D117_ALT = D117
    LOCK = O + "/hdd.lock"
    SPLIT = O + "/split.csv"
MASK5 = MASK5_DIRS[0]
MASK_OK = ("/all5mm/features/masks/", "/nod5/masks5/", "/B_hetero/work/masks_from_ct_all5mm/")
FORBID = ("/CTDATA", "/owl18/masks/", "ft_cache", "crop_int16", "valid_fixed", "test_locked", "/masks_thin", "nodule_feats",
          "mosaic_attenuation_analysis", "owl_probe/full", "/opt6/v6", "airway_emb_5mm", "pbt_wall5", "/det5mm/", "nodule_enc",
          "emb_thin", "seg_thin", "out_thin", "deprecated", "quant_raw.pkl", "valid_reports", "validation_")


def _audit(ev, args):
    if ev != "open" or not args:
        return
    p = args[0]
    if isinstance(p, (bytes, os.PathLike)):
        p = os.fsdecode(p)
    if isinstance(p, str) and not ("site-packages" in p or p.startswith(("/usr/", "/proc/", "/sys/", "/dev/"))):
        for f in FORBID:
            if f in p:
                raise PermissionError(f"G guard: forbidden path opened: {p}")


def install_guard():
    sys.addaudithook(_audit)


def read_locked(paths):
    t = time.time()
    if LOCK is None:
        return [open(p, "rb").read() for p in paths], 0.0, time.time() - t
    with open(LOCK, "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            w = time.time() - t
            b = [open(p, "rb").read() for p in paths]
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    return b, w, time.time() - t - w


def vol5_candidates(cid):
    return [os.path.join(d, cid + e) for d in VOL5_DIRS for e in (".npz", ".nii.gz") if os.path.exists(os.path.join(d, cid + e))]


def load_vol5_mask(cid):
    """-> H (X,Y,Z) int16 RAS, M (X,Y,Z) uint8, zooms, affine, lineage dict.  Asserts z = 5 mm and identical grid."""
    import nibabel as nib
    sys.path.insert(0, A5 + "/src")
    import a5_prep
    import hashlib
    mps = [os.path.join(d, cid + ".nii.gz") for d in MASK5_DIRS]
    mp_ = next((p for p in mps if os.path.exists(p)), mps[0])
    assert any(t in mp_ for t in MASK_OK), mp_
    cands = vol5_candidates(cid)
    if not cands:
        raise FileNotFoundError(f"no vol5 for {cid}")
    bl, wait, rd = read_locked([mp_] + cands)
    mmd5 = hashlib.md5(bl[0]).hexdigest()
    m = nib.Nifti1Image.from_bytes(gzip.decompress(bl[0]))
    maff = np.asarray(m.affine, float)
    mz = np.sqrt((maff[:3, :3] ** 2).sum(0))
    assert abs(mz[2] - 5.0) < 1e-3, (cid, "mask z", mz)
    tried = []
    for p, b in zip(cands, bl[1:]):
        assert "/all5mm/vol5" in p, p
        ext = ".npz" if p.endswith(".npz") else ".nii.gz"
        tmp = f"/dev/shm/g5_{os.getpid()}{ext}"
        with open(tmp, "wb") as fh:
            fh.write(b)
        try:
            im = a5_prep.load_vol5(tmp)
        finally:
            os.remove(tmp)
        aff = np.asarray(im.affine, float)
        ok = tuple(im.shape) == tuple(m.shape) and np.abs(aff - maff).max() < 1e-3
        tried.append((p, ok))
        if not ok:
            continue
        z = np.sqrt((aff[:3, :3] ** 2).sum(0))
        assert abs(z[2] - 5.0) < 1e-3, (cid, "image z", z)
        assert nib.aff2axcodes(aff) == ("R", "A", "S"), (cid, nib.aff2axcodes(aff))
        sim_T = None
        if ext == ".npz":
            zz = np.load(io.BytesIO(b))
            if "sim" in zz.files:
                sim_T = float(json.loads(str(zz["sim"])).get("T_mm", np.nan))
                assert abs(sim_T - 5.0) < 1e-6, (cid, "sim T", sim_T)
        H = np.asarray(im.dataobj).astype(np.int16)
        M = np.asarray(m.dataobj).astype(np.uint8)
        lin = {"img": p, "img_zooms": [float(v) for v in z], "mask": mp_, "mask_zooms": [float(v) for v in mz], "mask_md5": mmd5, "same_grid": True,
               "sim_T_mm": sim_T, "lock_wait_s": round(wait, 2), "read_s": round(rd, 2)}
        return H, M, z, aff, lin
    raise ValueError(f"no vol5 matching the 5 mm mask grid: {tried}")


def crop_box(M, zooms):
    """= d117_5mm_full f_stage.crop bbox: 5 mm TS lungs (10..14) + 10 mm per axis."""
    lung = (M >= 10) & (M <= 14)
    addon = (np.array([10, 10, 10]) / zooms).astype(int)
    nz = np.nonzero(lung)
    return [[max(0, int(w.min()) - int(a_)), min(int(n_), int(w.max()) + 1 + int(a_))] for w, a_, n_ in zip(nz, addon, lung.shape)]
