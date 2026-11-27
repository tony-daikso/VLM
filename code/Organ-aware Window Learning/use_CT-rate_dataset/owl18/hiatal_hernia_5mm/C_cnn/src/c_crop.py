#!/usr/bin/env python3
"""食道裂孔疝氣 5 mm 重做 C：裂孔局部 crop（純 5 mm 血統）。

輸入（只有這兩樣）：
  - all5mm vol5/<id>.npz|.nii.gz  = a5_prep 模擬 5 mm slab（boxcar 5.0 mm），讀法 a5_prep.load_vol5（md5 98202402…）
  - 5 mm TS total --fast mask      = all5mm/features/masks/<id>.nii.gz（CT-rate）或其 Spark 複本 nod5/masks5（md5 另行全量比對）
程式內 assert（任何一項失敗 → 該例記為錯誤，不產生 crop）：
  - vol5 的 sim 參數 T_mm == 5.0、z 間距（affine 第 3 欄長度）== 5.0 mm、方向 RAS
  - mask z 間距 == 5.0 mm、shape 與 vol5 相同、affine 差 < 1e-3（= TS 跑在 vol5 上，同網格）
  - id 必須是 split_traindev.csv 的 train/dev（test_locked、官方 valid 不讀）
crop：以 5 mm mask 的食道（label 15）最低 slab 為 z 錨點，食道最低兩片 slab 的 in-plane 質心為中心。
  z：24 片原生 5 mm slab（錨點下 7 片～上 16 片，共 120 mm），不做 z 內插；
  in-plane：72×72 @ 2 mm（144×144 mm，map_coordinates 雙線性；label 最近鄰）。
  無食道 → 以胃（label 6）最高 slab 為錨點（flag fb_sto）；兩者皆無 → 體積中心（flag fb_none）。
輸出：<out>/crops_hu_<tag>.npy int16 (N,24,72,72)、crops_lab_<tag>.npy uint8（1 食道 2 胃 3 心 4 肺 5 肝 6 主動脈）、
      crops_meta_<tag>.csv（lineage 欄位：vol_dz、mask_dz、shape、affine 最大差、sim_T、native_dz、flag）。
usage: OMP_NUM_THREADS=2 nice -n 10 python c_crop.py --ids ids.txt --vol5 DIR [DIR2 ...] --masks DIR --a5src DIR --split CSV --out DIR --tag T --workers N
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

DZ, DY, DX = 24, 72, 72
BELOW = 7            # slabs below the anchor slab
PX = 2.0             # in-plane mm
LMAP = np.zeros(256, np.uint8)
LMAP[15] = 1; LMAP[6] = 2; LMAP[51] = 3; LMAP[[10, 11, 12, 13, 14]] = 4; LMAP[5] = 5; LMAP[52] = 6
G = {}


def init(a5src, vol_dirs, mask_dir):
    os.nice(0)
    sys.path.insert(0, a5src)
    import a5_prep  # noqa
    G["a5"] = a5_prep; G["vol"] = vol_dirs; G["mask"] = mask_dir


def find_vol(cid):
    for d in G["vol"]:
        for ext in (".npz", ".nii.gz"):
            p = os.path.join(d, cid + ext)
            if os.path.exists(p):
                return p
    return None


def crop(cid):
    import nibabel as nib
    from scipy.ndimage import map_coordinates
    meta = {"volume": cid}
    try:
        vp = find_vol(cid)
        if vp is None:
            return cid, None, None, dict(meta, err="no vol5")
        meta["vol_path"] = vp
        if vp.endswith(".npz"):
            z = np.load(vp)
            sim = json.loads(str(z["sim"]))
            meta["sim_T"] = float(sim["T_mm"]); meta["native_dz"] = float(z["native_zooms"][2])
            assert abs(sim["T_mm"] - 5.0) < 1e-6, f"sim T {sim['T_mm']}"
        else:
            meta["sim_T"] = np.nan; meta["native_dz"] = np.nan   # legacy .nii.gz：已由 a5_prep 產生，z 間距下方 assert
        img = G["a5"].load_vol5(vp)
        A = np.asarray(img.dataobj).astype(np.int16); aff = np.asarray(img.affine, float)
        m = nib.load(os.path.join(G["mask"], cid + ".nii.gz"))
        M = np.asarray(m.dataobj).astype(np.uint8); maff = np.asarray(m.affine, float)
        cl = np.sqrt((aff[:3, :3] ** 2).sum(0)); mcl = np.sqrt((maff[:3, :3] ** 2).sum(0))
        meta["vol_dz"] = cl[2]; meta["mask_dz"] = mcl[2]; meta["px"] = cl[0]
        meta["affdiff"] = float(np.abs(aff - maff).max()); meta["shape"] = "x".join(map(str, A.shape))
        assert abs(cl[2] - 5.0) < 1e-3, f"vol dz {cl[2]}"
        assert abs(mcl[2] - 5.0) < 1e-3, f"mask dz {mcl[2]}"
        assert A.shape == M.shape, f"shape {A.shape} vs {M.shape}"
        assert meta["affdiff"] < 1e-3, f"affine diff {meta['affdiff']}"
        assert aff[0, 0] > 0 and aff[1, 1] > 0 and aff[2, 2] > 0, "not RAS"
        e = np.where((M == 15).any((0, 1)))[0]
        if len(e):
            eb = int(e.min()); flag = "eso"
            sel = M[:, :, eb:eb + 2] == 15
        else:
            s = np.where((M == 6).any((0, 1)))[0]
            if len(s):
                eb = int(s.max()); flag = "fb_sto"; sel = M[:, :, eb:eb + 1] == 6
            else:
                eb = A.shape[2] // 2; flag = "fb_none"; sel = None
        if sel is not None:
            xx, yy, _ = np.where(sel); cx, cy = xx.mean(), yy.mean()
        else:
            cx, cy = (A.shape[0] - 1) / 2, (A.shape[1] - 1) / 2
        meta.update(flag=flag, anchor_slab=eb, nslab=A.shape[2], cx=cx, cy=cy)
        # in-plane target grid (mm offsets) -> voxel index via inverse of the in-plane 2x2 block
        off = (np.arange(DX) - (DX - 1) / 2) * PX
        oy, ox = np.meshgrid(off, off, indexing="ij")             # rows = A/P (y), cols = R/L (x)
        B = np.linalg.inv(aff[:2, :2])
        ix = cx + B[0, 0] * ox + B[0, 1] * oy
        iy = cy + B[1, 0] * ox + B[1, 1] * oy
        H = np.full((DZ, DY, DX), -1024, np.int16); L = np.zeros((DZ, DY, DX), np.uint8)
        z0 = eb - BELOW
        for k in range(DZ):
            zi = z0 + k
            if 0 <= zi < A.shape[2]:
                H[k] = np.rint(map_coordinates(A[:, :, zi].astype(np.float32), [ix, iy], order=1, cval=-1024)).astype(np.int16)
                L[k] = LMAP[map_coordinates(M[:, :, zi], [ix, iy], order=0, cval=0)]
        meta["z_cov"] = float(np.mean([(0 <= z0 + k < A.shape[2]) for k in range(DZ)]))
        meta["eso_vox"] = int((L == 1).sum()); meta["sto_vox"] = int((L == 2).sum())
        return cid, H, L, meta
    except Exception as ex:  # noqa: BLE001
        return cid, None, None, dict(meta, err=repr(ex)[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True); ap.add_argument("--vol5", nargs="+", required=True)
    ap.add_argument("--masks", required=True); ap.add_argument("--a5src", required=True)
    ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    if a.limit:
        ids = ids[:a.limit]
    sp = pd.read_csv(a.split)
    so = dict(zip(sp.volume, sp.split))
    bad = [i for i in ids if so.get(i) not in ("train", "dev")]
    assert not bad, f"non train/dev ids: {bad[:3]}"
    os.makedirs(a.out, exist_ok=True)
    N = len(ids)
    Hm = np.lib.format.open_memmap(f"{a.out}/crops_hu_{a.tag}.npy", "w+", np.int16, (N, DZ, DY, DX))
    Lm = np.lib.format.open_memmap(f"{a.out}/crops_lab_{a.tag}.npy", "w+", np.uint8, (N, DZ, DY, DX))
    pos = {c: i for i, c in enumerate(ids)}; metas = [None] * N
    t = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.a5src, a.vol5, a.masks)) as p:
        for k, (cid, h, l, meta) in enumerate(p.imap_unordered(crop, ids, chunksize=4)):
            i = pos[cid]; meta["row"] = i; meta["ok"] = h is not None; metas[i] = meta
            if h is not None:
                Hm[i] = h; Lm[i] = l
            if (k + 1) % 500 == 0:
                ne = sum(1 for m in metas if m is not None and not m["ok"])
                print(f"{k + 1}/{N} {time.time() - t:.0f}s err {ne}", flush=True)
    Hm.flush(); Lm.flush()
    md = pd.DataFrame(metas); md.to_csv(f"{a.out}/crops_meta_{a.tag}.csv", index=False)
    print("done", int(md.ok.sum()), "/", N, "flags", md.flag.value_counts().to_dict() if "flag" in md else {},
          "errors", md[~md.ok].err.value_counts().head(5).to_dict() if (~md.ok).any() else {}, f"{time.time() - t:.0f}s", flush=True)
    open(f"{a.out}/DONE_crop_{a.tag}", "w").write(f"{int(md.ok.sum())}/{N}\n")


if __name__ == "__main__":
    main()
