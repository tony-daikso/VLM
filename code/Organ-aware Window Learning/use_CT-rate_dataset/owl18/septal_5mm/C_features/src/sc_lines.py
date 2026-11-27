#!/usr/bin/env python3
"""小葉間隔增厚：間隔線專用特徵 pilot（純 5 mm，CPU only）。

Inputs（唯讀，與 mosaic_5mm/B_hetero mh5_extract.py 相同的讀檔與血統檢查）:
  image : all5mm vol5/<id>.npz|.nii.gz via a5_prep.load_vol5（raw CT -> canonical -> det5mm thick_slab 5 mm boxcar；
          薄切只在 a5_prep 這一步用來產生模擬 5 mm）
  mask  : all5mm features/masks/<id>.nii.gz（TotalSegmentator total fast 跑在 5 mm 影像上）
逐例 assert：影像 z＝5.0、mask z＝5.0、同 shape、affine 差 ≤1e-3、影像路徑在 all5mm/vol5、mask 在 all5mm/features/masks。
audit hook 擋薄切路徑（/CTDATA、owl18/masks/、ft_cache …）、test_locked、官方 valid。/media 讀檔在 owl18/hdd.lock 下。

特徵（全部在 5 mm 網格、平面內計算；z 不做濾波，因為 5 mm boxcar 已經在 z 平均）：
  lung  = TS 肺葉 10–14；平面內侵蝕 2 px；z 方向去掉每側最上、最下 1 個 slab（胸壁／橫膈部分容積）
  dist  = 到肺表面的平面內距離（mm，未侵蝕肺 mask 的 2D EDT）；shell10 ＝ ≤10 mm、shell20 ＝ 10–20 mm、core ＝ >20 mm
  basal = 肺體積下 1/3（z）
  Hessian 線濾波（2D，σ＝0.75、1.25 mm，scale-normalised σ²）：亮線 L＝max(0, −λ_big − |λ_small|)（HU）
    方向：線方向＝λ_small 的特徵向量；胸膜法向＝dist 的梯度；|cos|>0.8 → 垂直胸膜的短線（典型間隔線／Kerley B），
    |cos|<0.3 → 平行胸膜（胸膜下曲線）
  ridge mask＝L > t（t＝40、80 HU）且 −900 < HU < −100（去掉大血管核心與空氣）
  毛玻璃（GGO）區＝3 mm 平滑後 −750 < HU < −350
  crazy-paving 紋理：GGO 區內的 L 平均、ridge 比例、帶通（G0.7 − G3 mm）標準差
  網格（polygon）：每張 slice 在 GGO∪shell10 內，ridge 補集的封閉小區塊數（面積 30–600 mm²，不碰邊界）每 10 cm² 肺
  雜訊：主動脈（TS 52，侵蝕 3 px）內帶通（H − G1.5 mm）標準差 → 線強度另外以雜訊正規化
不讀標籤。只接受 train id。輸出 jsonl（純量＋lineage）。
usage: python sc_lines.py --ids-file f --out o.jsonl --mask-dir M --vol-dirs D --a5-src S [--workers N] [--lock L]"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse, fcntl, gzip, hashlib, io, json, sys, time, multiprocessing as mp
import numpy as np

FORBID = ("/CTDATA", "/owl18/masks/", "ft_cache", "crop_int16", "valid_fixed", "test_locked", "/masks_thin", "nodule_feats",
          "mosaic_attenuation_analysis", "quant_raw", "airway_emb_5mm", "pbt_wall5", "/deprecated/")
_G = {}


def _audit(ev, args):
    if ev != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    p = os.fsdecode(os.fspath(args[0])) if isinstance(args[0], (bytes, os.PathLike)) else args[0]
    for f in FORBID:
        if f in p:
            raise PermissionError(f"sc_lines guard: forbidden path opened: {p}")


def read_bytes(paths):
    lk = _G.get("lock"); t = time.time()
    if lk and any(p.startswith("/media/") for p in paths):
        with open(lk, "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                w = time.time() - t
                b = [open(p, "rb").read() for p in paths]
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
    else:
        w = 0.0
        b = [open(p, "rb").read() for p in paths]
    return b, w, time.time() - t - w


def load_case(cid):
    import nibabel as nib
    import a5_prep
    mp_ = os.path.join(_G["mask_dir"], cid + ".nii.gz")
    assert "/all5mm/features/masks" in mp_, f"mask dir not all5mm 5 mm TS: {mp_}"
    cands = [os.path.join(d, cid + e) for d in _G["vol_dirs"] for e in (".npz", ".nii.gz") if os.path.exists(os.path.join(d, cid + e))]
    if not cands:
        raise FileNotFoundError("no vol5 file")
    bl, wait, rd = read_bytes([mp_] + cands)
    m = nib.Nifti1Image.from_bytes(gzip.decompress(bl[0]))
    mz = [float(v) for v in m.header.get_zooms()[:3]]
    assert abs(mz[2] - 5.0) < 1e-3, f"mask z spacing {mz}"
    tried = []
    for p, b in zip(cands, bl[1:]):
        assert "/all5mm/vol5" in p, f"image not all5mm vol5: {p}"
        ext = ".npz" if p.endswith(".npz") else ".nii.gz"
        tmp = f"/dev/shm/sclines_{os.getpid()}{ext}"
        with open(tmp, "wb") as fh:
            fh.write(b)
        try:
            im = a5_prep.load_vol5(tmp)
            ok = im.shape == m.shape and np.allclose(im.affine, m.affine, atol=1e-3)
            tried.append((p, ok))
            if not ok:
                continue
            iz = [float(v) for v in im.header.get_zooms()[:3]]
            assert abs(iz[2] - 5.0) < 1e-3, f"image z spacing {iz}"
            sim_T = None
            if ext == ".npz":
                z = np.load(io.BytesIO(b))
                if "sim" in z.files:
                    sim_T = float(json.loads(str(z["sim"])).get("T_mm", np.nan))
                    assert abs(sim_T - 5.0) < 1e-6, f"sim T {sim_T}"
            H = np.asarray(im.dataobj).astype(np.int16).transpose(2, 1, 0)    # (z, y, x)
            M = np.asarray(m.dataobj).astype(np.uint8).transpose(2, 1, 0)
            lin = {"img": p, "img_zooms": iz, "mask": mp_, "mask_zooms": mz, "mask_md5": hashlib.md5(bl[0]).hexdigest(),
                   "same_grid": True, "sim_T_mm": sim_T, "lock_wait_s": round(wait, 2), "read_s": round(rd, 2)}
            return H, M, iz, lin
        finally:
            os.remove(tmp)
    raise ValueError(f"no vol5 image matching the 5 mm mask grid: {tried}")


def g2(a, s, order=(0, 0)):
    from scipy import ndimage as ndi
    return ndi.gaussian_filter(a, sigma=(0, s, s), order=(0,) + tuple(order), mode="nearest")


def features(H, M, sp):
    from scipy import ndimage as ndi
    px = float(np.mean(sp[:2]))
    f = {"px_mm": px, "nz": int(H.shape[0])}
    lung0 = (M >= 10) & (M <= 14)
    zs = np.where(lung0.any((1, 2)))[0]
    if len(zs) < 6:
        raise ValueError("lung too small")
    z0, z1 = zs[0], zs[-1] + 1
    ys = np.where(lung0.any((0, 2)))[0]; xs = np.where(lung0.any((0, 1)))[0]
    pad = 8
    y0, y1 = max(ys[0] - pad, 0), min(ys[-1] + 1 + pad, H.shape[1])
    x0, x1 = max(xs[0] - pad, 0), min(xs[-1] + 1 + pad, H.shape[2])
    Hc = H[z0:z1, y0:y1, x0:x1].astype(np.float32)
    L0 = lung0[z0:z1, y0:y1, x0:x1]
    # noise (aorta) on full grid before crop
    ao = M == 52
    if ao.sum() > 500:
        aoe = ndi.binary_erosion(ao, structure=np.ones((1, 7, 7), bool))
        if aoe.sum() > 200:
            zz = np.where(aoe.any((1, 2)))[0]
            Ha = H[zz].astype(np.float32)
            bp = Ha - g2(Ha, 1.5 / px)
            f["noise_sd"] = float(np.std(bp[aoe[zz]]))
            f["aorta_hu"] = float(np.median(Ha[aoe[zz]]))
    noise = f.get("noise_sd", np.nan)
    # lung region: erode 2 px in-plane, drop top/bottom slab
    lung = ndi.binary_erosion(L0, structure=np.ones((1, 5, 5), bool))
    lung[0] = False; lung[-1] = False
    if lung.sum() < 1000:
        raise ValueError("eroded lung too small")
    dist = np.stack([ndi.distance_transform_edt(L0[k]) for k in range(L0.shape[0])]) * px
    nzl = lung.sum()
    f["lung_ml"] = float(L0.sum() * px * px * sp[2] / 1000)
    cz = np.cumsum(lung.sum((1, 2))); zl = np.searchsorted(cz, cz[-1] / 3.0)       # lower third (RAS: z up -> low index = inferior)
    basal = np.zeros_like(lung); basal[:zl + 1] = True
    shell10 = lung & (dist <= 10); shell20 = lung & (dist > 10) & (dist <= 20); core = lung & (dist > 20)
    sm3 = g2(Hc, 3.0 / px)
    ggo = lung & (sm3 > -750) & (sm3 < -350)
    f["hu_p50"] = float(np.median(Hc[lung])); f["ggo_frac"] = float(ggo.sum() / nzl)
    f["ggo_frac_shell10"] = float((ggo & shell10).sum() / max(shell10.sum(), 1))
    f["ggo_frac_basal"] = float((ggo & basal).sum() / max((lung & basal).sum(), 1))
    bp = Hc - g2(Hc, 3.0 / px); bp = g2(bp, 0.7 / px) if px < 0.7 else bp
    hu_ok = (Hc > -900) & (Hc < -100)
    # pleural normal from distance gradient
    gy = np.gradient(dist, axis=1); gx = np.gradient(dist, axis=2)
    gn = np.sqrt(gx * gx + gy * gy) + 1e-6
    nx, ny = gx / gn, gy / gn
    regions = {"lung": lung, "shell10": shell10, "shell20": shell20, "core": core, "ggo": ggo,
               "shell10_basal": shell10 & basal, "ggo_shell10": ggo & shell10, "lung_basal": lung & basal,
               "nonggo_shell10": shell10 & ~ggo}
    for s_mm in (0.75, 1.25):
        s = s_mm / px
        hyy = g2(Hc, s, (2, 0)); hxx = g2(Hc, s, (0, 2)); hxy = g2(Hc, s, (1, 1))
        hyy *= s * s; hxx *= s * s; hxy *= s * s
        tr = hxx + hyy; d = np.sqrt((hxx - hyy) ** 2 + 4 * hxy * hxy)
        l1 = 0.5 * (tr - d); l2 = 0.5 * (tr + d)                               # l1 <= l2 ; bright line: l1 << 0, |l2| small
        Lr = np.maximum(0.0, -l1 - np.abs(l2))
        # line direction = eigenvector of l2 (along the ridge); eigvec of l1 = (hxy, l1 - hxx) -> direction normal to line
        vx, vy = hxy, l1 - hxx
        vn = np.sqrt(vx * vx + vy * vy) + 1e-9
        cos_n = np.abs((vx * nx + vy * ny) / vn)                               # |cos(line-normal, pleura-normal)|
        # line is perpendicular to pleura  <=> line-normal is perpendicular to pleura-normal  <=> cos_n small
        tag = f"s{int(s_mm * 100)}"
        for t in (40, 80):
            rid = (Lr > t) & hu_ok
            for rn in ("lung", "shell10", "shell20", "core", "ggo", "shell10_basal", "ggo_shell10", "nonggo_shell10"):
                R = regions[rn]; nR = R.sum()
                f[f"{tag}_t{t}_rid_{rn}"] = float((rid & R).sum() / nR) if nR > 50 else np.nan
            for rn in ("shell10", "shell10_basal"):
                R = regions[rn] & rid; nR = R.sum()
                if nR > 20:
                    f[f"{tag}_t{t}_perp_{rn}"] = float((cos_n[R] < 0.3).mean())
                    f[f"{tag}_t{t}_par_{rn}"] = float((cos_n[R] > 0.8).mean())
                    f[f"{tag}_t{t}_perpfrac_{rn}"] = float(((cos_n < 0.3) & R).sum() / max(regions[rn].sum(), 1))
        for rn in ("lung", "shell10", "ggo", "shell10_basal", "ggo_shell10", "lung_basal"):
            R = regions[rn]
            if R.sum() > 50:
                v = Lr[R]
                f[f"{tag}_Lmean_{rn}"] = float(v.mean()); f[f"{tag}_Lp90_{rn}"] = float(np.percentile(v, 90))
                if np.isfinite(noise) and noise > 0:
                    f[f"{tag}_Lmean_n_{rn}"] = float(v.mean() / noise)
        if s_mm == 0.75:
            # polygon / arcade count: enclosed small components of the ridge complement in ggo|shell10, per slice
            rid = (Lr > 40) & hu_ok
            area_px = (px * px)
            npoly = 0; nregion = 0.0
            dom_all = ggo | shell10
            for k in range(Lr.shape[0]):
                dom = dom_all[k]
                if dom.sum() < 200:
                    continue
                comp, nc = ndi.label(dom & ~rid[k])
                if nc == 0:
                    continue
                sizes = ndi.sum(np.ones_like(comp), comp, index=np.arange(1, nc + 1)) * area_px
                touch = np.unique(comp[ndi.binary_dilation(~dom) & (comp > 0)])
                ok = (sizes >= 30) & (sizes <= 600)
                ok[touch[touch > 0] - 1] = False
                npoly += int(ok.sum()); nregion += dom.sum() * area_px
            f["poly_per10cm2"] = float(npoly / max(nregion, 1) * 1000)
    for rn in ("lung", "shell10", "ggo", "ggo_shell10", "shell10_basal"):
        R = regions[rn]
        if R.sum() > 50:
            v = bp[R]
            f[f"bp_sd_{rn}"] = float(v.std())
            if np.isfinite(noise) and noise > 0:
                f[f"bp_sd_n_{rn}"] = float(v.std() / noise)
            f[f"hu_mean_{rn}"] = float(Hc[R].mean())
    return f


def one(cid):
    try:
        t = time.time()
        H, M, sp, lin = load_case(cid)
        f = features(H, M, sp)
        f = {"volume": cid, **f, "lineage": lin, "host": _G["host"], "sec": round(time.time() - t, 2)}
        return json.dumps({k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in f.items()})
    except Exception as e:  # noqa: BLE001
        return json.dumps({"volume": cid, "error": repr(e)[:400], "host": _G.get("host")})


def init(mask_dir, vol_dirs, a5_src, lock, host):
    sys.path.insert(0, a5_src)
    _G.update(mask_dir=mask_dir, vol_dirs=vol_dirs, lock=lock, host=host)
    sys.addaudithook(_audit)
    try:
        os.nice(10)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--mask-dir", required=True); ap.add_argument("--vol-dirs", required=True); ap.add_argument("--a5-src", required=True)
    ap.add_argument("--workers", type=int, default=3); ap.add_argument("--lock", default="")
    ap.add_argument("--host", default=os.uname()[1]); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    assert all(i.startswith("train_") for i in ids), "refused non-train ids"
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try:
                d = json.loads(l)
                if "error" not in d:
                    done.add(d["volume"])
            except Exception:
                pass
    todo = [i for i in ids if i not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(time.strftime("%F %T"), len(ids), "ids", len(todo), "todo", flush=True)
    t0 = time.time(); n = 0; nerr = 0
    with mp.get_context("fork").Pool(a.workers, initializer=init, initargs=(a.mask_dir, a.vol_dirs.split(","), a.a5_src, a.lock, a.host),
                                     maxtasksperchild=50) as pool, open(a.out, "a") as fh:
        for r in pool.imap_unordered(one, todo, chunksize=1):
            fh.write(r + "\n"); n += 1; nerr += '"error"' in r
            if n % 25 == 0 or n <= 2:
                fh.flush(); el = time.time() - t0
                print(time.strftime("%F %T"), n, f"err {nerr}", f"{el / n:.2f} s/case wall, ETA {(len(todo) - n) * el / n / 60:.0f} min", flush=True)
    print(time.strftime("%F %T"), "finished", n, "errors", nerr, flush=True)


if __name__ == "__main__":
    main()
