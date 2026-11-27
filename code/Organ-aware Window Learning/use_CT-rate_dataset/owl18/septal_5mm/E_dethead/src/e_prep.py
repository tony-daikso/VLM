#!/usr/bin/env python3
"""E_dethead 步驟 1（CPU）：5 mm vol5 + 5 mm TS mask -> 肺部 2.5D crop 快取（只讀純 5 mm）。
逐例：
  image = all5mm/vol5/<id>.npz|.nii.gz（a5_prep.load_vol5；路徑 assert 在 all5mm/vol5）
  mask  = all5mm/features/masks/<id>.nii.gz（TS total fast on vol5）；assert 同 shape、z=5 mm、affine 差 ≤1e-3
  lung = TS 標籤 10–14（肺葉）；z 範圍 = 有肺的 slab（±1）；平面內 bbox = 全部 slab 的肺聯集 + 8 mm
  平面內重採樣到 384×384（px = max(0.8 mm, bbox 長邊/384)，等向，置中補邊），影像雙線性、mask 最近鄰
  存 uint8：img = clip(HU, -1024, 251) 每 5 HU 一階；lob = 0（非肺）/1..5（肺葉）；dpl = 到肺表面平面內距離（mm，clip 0..60）
不讀標籤。只接受 split.csv 的 train/dev id。/media 讀檔在 owl18/hdd.lock 下。
usage: python e_prep.py --ids-file f --workers 4"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse, fcntl, io, json, sys, time, gzip, multiprocessing as mp
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e_common import *  # noqa
install_guard()
sys.path.insert(0, A5 + "/src")

OUT = 384
PXMIN = 0.8


def pack(a):
    import blosc2
    return np.frombuffer(blosc2.pack_array2(np.ascontiguousarray(a), cparams={"codec": blosc2.Codec.ZSTD, "clevel": 1,
                         "filters": [blosc2.Filter.BITSHUFFLE], "nthreads": 1}), np.uint8)


def unpack(z, k):
    a = z[k]
    if a.dtype == np.uint8 and a.ndim == 1:
        import blosc2
        return blosc2.unpack_array2(a.tobytes())
    return a


def read_locked(paths):
    t = time.time()
    if not HDD_LOCK:
        return [open(p, "rb").read() for p in paths], 0.0
    with open(HDD_LOCK, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            w = time.time() - t
            b = [open(p, "rb").read() for p in paths]
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    return b, w


def one(cid):
    import nibabel as nib, torch, a5_prep
    from scipy.ndimage import distance_transform_edt
    torch.set_num_threads(1)
    out = f"{CROPS}/{cid}.npz"
    if os.path.exists(out):
        return cid, "skip", {}
    mp_ = f"{MASK5}/{cid}.nii.gz"
    vps = [f"{d}/{cid}{e}" for d in VOL_DIRS for e in (".npz", ".nii.gz") if os.path.exists(f"{d}/{cid}{e}")]
    if not vps or not os.path.exists(mp_):
        return cid, "missing", {}
    assert os.path.dirname(mp_) == MASK5 and all(os.path.dirname(v) in VOL_DIRS for v in vps)
    t = time.time()
    wait = 0.0
    (bm,), w = read_locked([mp_]); wait += w
    mi = nib.Nifti1Image.from_bytes(gzip.decompress(bm))
    m = np.asarray(mi.dataobj)
    used = None
    for vpath in vps:                     # 以 mask 幾何相符的 5 mm 影像為準（redo/rerun 版優先）
        (bv,), w = read_locked([vpath]); wait += w
        if vpath.endswith(".npz"):
            import blosc2
            z = np.load(io.BytesIO(bv))
            h, aff = blosc2.unpack_array2(z["hu"].tobytes()), z["affine"]
            px = np.sqrt((np.asarray(aff)[:3, :2] ** 2).sum(0)).max()
            if not px > 1.5 * float(np.max(z["native_zooms"][:2])):
                h, aff = a5_prep.bin_inplane(h, aff)
        else:
            im = nib.Nifti1Image.from_bytes(gzip.decompress(bv))
            h, aff = np.asarray(im.dataobj).astype(np.int16), im.affine
            h, aff = a5_prep.bin_inplane(h, aff)
        if h.shape == m.shape and np.abs(np.asarray(aff) - mi.affine).max() <= 1e-3:
            used = vpath
            break
    if used is None:
        return cid, "geom_mismatch", {}
    vp = [used]
    zv = float(np.sqrt((np.asarray(aff)[:3, 2] ** 2).sum())); zm = float(mi.header.get_zooms()[2])
    assert abs(zv - 5.0) < 1e-3 and abs(zm - 5.0) < 1e-3, (zv, zm)
    pxy = np.sqrt((np.asarray(aff)[:3, :2] ** 2).sum(0))
    lob = np.zeros(m.shape, np.uint8)
    for i, k in enumerate(range(10, 15)):
        lob[m == k] = i + 1
    lung = lob > 0
    zs = np.where(lung.sum((0, 1)) > 50)[0]
    if len(zs) < 3:
        return cid, "nolung", {}
    z0, z1 = max(zs.min() - 1, 0), min(zs.max() + 2, m.shape[2])
    xy = lung.any(2)
    xs, ys = np.where(xy)
    mg = [int(round(8 / pxy[0])), int(round(8 / pxy[1]))]
    x0, x1 = max(xs.min() - mg[0], 0), min(xs.max() + mg[0] + 1, m.shape[0])
    y0, y1 = max(ys.min() - mg[1], 0), min(ys.max() + mg[1] + 1, m.shape[1])
    ext = max((x1 - x0) * pxy[0], (y1 - y0) * pxy[1])
    pout = max(PXMIN, ext / OUT)
    nx, ny = int(round((x1 - x0) * pxy[0] / pout)), int(round((y1 - y0) * pxy[1] / pout))
    nx, ny = min(nx, OUT), min(ny, OUT)
    H = torch.from_numpy(np.ascontiguousarray(h[x0:x1, y0:y1, z0:z1].transpose(2, 0, 1)).astype(np.float32))[:, None]
    L = torch.from_numpy(np.ascontiguousarray(lob[x0:x1, y0:y1, z0:z1].transpose(2, 0, 1)).astype(np.float32))[:, None]
    Hr = torch.nn.functional.interpolate(H, size=(nx, ny), mode="bilinear", align_corners=False)[:, 0].numpy()
    Lr = torch.nn.functional.interpolate(L, size=(nx, ny), mode="nearest")[:, 0].numpy().astype(np.uint8)
    S = Hr.shape[0]
    img = np.zeros((S, OUT, OUT), np.uint8); lb = np.zeros((S, OUT, OUT), np.uint8)
    ox, oy = (OUT - nx) // 2, (OUT - ny) // 2
    img[:, ox:ox + nx, oy:oy + ny] = np.clip((np.clip(Hr, -1024, 251) + 1024) / 5.0, 0, 255).round().astype(np.uint8)
    lb[:, ox:ox + nx, oy:oy + ny] = Lr
    dpl = np.zeros((S, OUT, OUT), np.uint8)
    for k in range(S):
        if lb[k].any():
            dpl[k] = np.clip(distance_transform_edt(lb[k] > 0) * pout, 0, 60).round().astype(np.uint8)
    tmp = f"{CROPS}/.{cid}.tmp.npz"
    with open(tmp, "wb") as f:
        np.savez(f, img=pack(img), lob=pack(lb), dpl=pack(dpl), px=np.float32(pout), z0=np.int32(z0), nz=np.int32(m.shape[2]),
                            src_img=vp[0], src_mask=mp_)
    os.replace(tmp, out)
    return cid, "ok", {"wait": wait, "s": time.time() - t, "S": S, "px": pout}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    import pandas as pd
    sp = pd.read_csv(os.environ.get("E_SPLIT", O + "/split.csv"), index_col="volume")
    ok_ids = set(sp.index[sp.split.isin(["train", "dev"])])
    assert all(i in ok_ids for i in ids), "non train/dev id"
    os.nice(10)
    t0 = time.time(); n = 0; st = {}
    log = open(E + "/logs/prep_cases.jsonl", "a")
    with mp.get_context("fork").Pool(a.workers) as pool:
        for cid, s, info in pool.imap_unordered(one, ids, chunksize=4):
            n += 1; st[s] = st.get(s, 0) + 1
            log.write(json.dumps({"id": cid, "st": s, **{k: float(v) for k, v in info.items()}}) + "\n")
            if n % 200 == 0:
                log.flush()
                el = time.time() - t0
                print(time.strftime("%F %T"), n, st, f"{el / n:.2f} s/case wall, ETA {(len(ids) - n) * el / n / 60:.0f} min", flush=True)
    print("DONE", st, round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
