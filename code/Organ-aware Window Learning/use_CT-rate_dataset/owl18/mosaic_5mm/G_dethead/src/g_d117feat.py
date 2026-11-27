#!/usr/bin/env python3
"""G 組 偵測頭特徵 1：5 mm 微調 Dataset117（d117_5mm_full）的血管／氣道分割 × vol5 局部 HU 殘差（馬賽克衰減），純 5 mm。

輸入（全部 5 mm 血統；g_common 有 audit hook 與 assert）：
  vol5   all5mm vol5（a5_prep.load_vol5），z = 5.0 mm assert，與 mask 同網格 assert
  mask   all5mm/features/masks（TS total --fast 跑在 vol5 上）
  seg5   d117_5mm_full/out/seg5/<id>.b2：0 bg 1 氣道管腔 2 氣道壁 3 動脈 4 靜脈，VS 格點 0.703×0.703×1.0 mm，
         = 5 mm 微調 Dataset117 跑在「vol5 裁切 → in-plane 雙線性 → slab 線性內插到 1 mm」上（推論輸入 5 mm）
  aux5   d117_5mm_full/out/aux5/<id>.npz：meta.bbox5（vol5 格點上的裁切框）。本程式用 5 mm mask 重算同一裁切框並 assert 相同，
         seg5 形狀 assert = round(n5 × zoom / VS)、z = 5 × slab 數，確保 seg5 與這份 vol5／mask 綁定。
VS → vol5 裁切格點的對應：z：VS 切片 k → slab k // 5（back_from_slab grid_mode 的 slab 中心）；
in-plane：i → rint(i (n5 − 1)/(N_vs − 1))（inplane_vs 的 align_corners=True）。每個 5 mm 體素得到各類別的 VS 體素比例。
中心線口徑：每個 slab 中央的 VS 切片（k = 5s + 2）上，動脈＋靜脈 2D 距離轉換（0.703 mm 像素）的局部極大值＝中心線點，值＝半徑。

HU 殘差 R2：照 B 組 mh5_extract（侵蝕肺、HU 門檻＋帶通血管、2 mm 區塊、S8 減 side × z 三分位 × AP 十分位中位數），
但實質另外排除 d117 血管／氣道比例 > 0.25 的體素（血管部分容積更乾淨）。

特徵（前綴 g_）：
  區域血管（不用 HU）：動脈／靜脈／全部血管體積分率（全肺、周邊 ≤20 mm、中央、各肺葉、左右 × 上中下），周邊／中央比、
    肺葉間與區域間變異係數、左右不對稱；氣道壁／管腔比；中心線密度與半徑分佈（p25/50/75、細血管比例）。
  與 HU 殘差的關係：8 mm 平滑的血管密度、動脈、靜脈、中心線密度、細血管密度、平均半徑、氣道比例，在最低 10%／20% 殘差區塊
    與最高 10%／20% 區塊的比值、相關係數；低衰減區塊血管密度低於同區中位數的比例（馬賽克灌流指數）；區域層級（6 區）
    S8 中位數 vs 血管密度斜率；以血管密度校正後的殘差 SD。
不讀標籤。只接受 train／dev id。輸出 jsonl（可續跑）。
usage: python g_d117feat.py --ids-file f --out o.jsonl [--workers 4]"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLOSC_NTHREADS"):
    os.environ.setdefault(_k, "2")
import argparse, io, json, sys, time, multiprocessing as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g_common as GC  # noqa: E402

VS = (0.703125, 0.703125, 1.0)
LOB = {10: "LUL", 11: "LLL", 12: "RUL", 13: "RML", 14: "RLL"}


def load_d117(cid):
    import blosc2
    import hashlib
    root = GC.D117 if os.path.exists(f"{GC.D117}/seg5/{cid}.b2") else GC.D117_ALT
    (bs, ba) = GC.read_locked([f"{root}/seg5/{cid}.b2", f"{root}/aux5/{cid}.npz"])[0]
    load_d117.root = root
    load_d117.md5 = hashlib.md5(bs).hexdigest()
    seg = blosc2.unpack_array2(bs)
    z = np.load(io.BytesIO(ba))
    meta = json.loads(str(z["meta"])); sim = json.loads(str(z["sim"]))
    assert sim.get("thin") is False and abs(float(sim["T_mm"]) - 5.0) < 1e-6 and abs(float(sim["z_mm"]) - 5.0) < 1e-3, (cid, sim)
    return seg, meta, sim


def agg_map(n5, nvs):
    """VS index -> 5 mm crop index (align_corners=True), and reduceat starts."""
    if nvs == 1:
        idx = np.zeros(1, np.int64)
    else:
        idx = np.rint(np.arange(nvs) * (n5 - 1) / (nvs - 1)).astype(np.int64)
    starts = np.r_[0, np.nonzero(np.diff(idx))[0] + 1]
    return idx, starts, idx[starts]


def agg(a, mx, my, nz):
    """a (NX, NY, 5 nz) -> sums on the 5 mm crop grid (nx, ny, nz)."""
    nx, ny = mx[3], my[3]
    a = a.reshape(a.shape[0], a.shape[1], nz, 5).sum(-1, dtype=np.float32)
    a = np.add.reduceat(a, mx[1], axis=0)
    out = np.zeros((nx, a.shape[1], nz), np.float32); out[mx[2]] = a
    a = np.add.reduceat(out, my[1], axis=1)
    out2 = np.zeros((nx, ny, nz), np.float32); out2[:, my[2]] = a
    return out2


def nconv(h, w, sig_vox):
    from scipy import ndimage as ndi
    a = ndi.gaussian_filter(h * w, sig_vox, mode="constant", truncate=3.0)
    b = ndi.gaussian_filter(w, sig_vox, mode="constant", truncate=3.0)
    return np.where(b > 0.15, a / np.maximum(b, 1e-3), np.nan).astype(np.float32)


def blockred(a, k):
    z, y, x = a.shape
    a = a[:, : y // k * k, : x // k * k]
    return a.reshape(z, y // k, k, x // k, k).sum((2, 4))


def rstats(r, pre, f):
    r = r[np.isfinite(r)]
    if r.size < 200:
        return
    q = np.percentile(r, [5, 25, 75, 95])
    f[pre + "sd"] = float(r.std()); f[pre + "iqr"] = float(q[2] - q[1]); f[pre + "p5"] = float(q[0]); f[pre + "p95"] = float(q[3])
    for t in (30, 50):
        f[pre + f"lo{t}"] = float((r < -t).mean()); f[pre + f"hi{t}"] = float((r > t).mean())


def safe_ratio(a, b):
    return float(a / b) if (np.isfinite(a) and np.isfinite(b) and b > 0) else np.nan


def features(cid):
    from scipy import ndimage as ndi
    t0 = time.time()
    H, M, zooms, aff, lin = GC.load_vol5_mask(cid)
    seg, meta, sim = load_d117(cid)
    bbox = GC.crop_box(M, zooms)
    assert bbox == [list(map(int, b)) for b in meta["bbox5"]], (cid, "bbox mismatch", bbox, meta["bbox5"])
    sl = tuple(slice(a, b) for a, b in bbox)
    Hc = H[sl]; Mc = M[sl]
    nx, ny, nz = Hc.shape
    assert [nx, ny, nz] == list(meta["shape5"]), (cid, "shape5")
    NX, NY, NZ = seg.shape
    assert NX == int(round(nx * zooms[0] / VS[0])) and NY == int(round(ny * zooms[1] / VS[1])) and NZ == 5 * nz, (cid, "seg5 grid", seg.shape, Hc.shape)
    assert np.allclose(np.asarray(meta["zooms5"]), zooms, atol=1e-4), (cid, "zooms5")
    lin.update(seg5=f"{load_d117.root}/seg5/{cid}.b2", seg5_shape=list(seg.shape), d117_bbox_match=True, d117_sim_thin=sim.get("thin"),
               seg5_md5=load_d117.md5)
    t_load = time.time() - t0
    mx = agg_map(nx, NX) + (nx,); my = agg_map(ny, NY) + (ny,)
    cx = np.bincount(mx[0], minlength=nx).astype(np.float32); cy = np.bincount(my[0], minlength=ny).astype(np.float32)
    ones = np.broadcast_to((cx[:, None] * cy[None, :] * 5.0)[:, :, None], (nx, ny, nz))
    fr = {}
    for nm, c in (("lum", 1), ("wall", 2), ("art", 3), ("vein", 4)):
        fr[nm] = agg((seg == c).view(np.uint8) if seg.dtype == np.uint8 else (seg == c).astype(np.uint8), mx, my, nz) / np.maximum(ones, 1)
    # centre-line points on the slab-centre VS slices (2-D EDT, 0.703 mm pixels)
    vess = (seg == 3) | (seg == 4); art = seg == 3
    ncl = np.zeros((nx, ny, nz), np.float32); rsum = np.zeros_like(ncl); nsm = np.zeros_like(ncl); nlg = np.zeros_like(ncl)
    ncl_a = np.zeros_like(ncl); rsum_a = np.zeros_like(ncl)
    radii_all = []
    for s in range(nz):
        k = 5 * s + 2
        v = vess[:, :, k]
        if not v.any():
            continue
        xs = np.nonzero(v.any(1))[0]; ys = np.nonzero(v.any(0))[0]
        x0, x1 = max(xs[0] - 2, 0), xs[-1] + 3; y0, y1 = max(ys[0] - 2, 0), ys[-1] + 3
        vb = v[x0:x1, y0:y1]
        e = ndi.distance_transform_edt(vb, sampling=VS[:2]).astype(np.float32)
        pk = (e > 0) & (e >= ndi.maximum_filter(e, size=3))
        ii, jj = np.nonzero(pk)
        r = e[ii, jj]
        ii = ii + x0; jj = jj + y0
        x5 = mx[0][ii]; y5 = my[0][jj]
        fl = x5 * ny + y5
        bc = lambda wt=None: np.bincount(fl, weights=wt, minlength=nx * ny).reshape(nx, ny)
        ia = art[ii, jj, k]
        ncl[:, :, s] = bc(); rsum[:, :, s] = bc(r); nsm[:, :, s] = bc((r < 1.2).astype(np.float64))
        nlg[:, :, s] = bc((r > 2.5).astype(np.float64)); ncl_a[:, :, s] = bc(ia.astype(np.float64)); rsum_a[:, :, s] = bc(r * ia)
        radii_all.append(np.c_[x5, y5, np.full(len(r), s), r, ia])
    del vess, art, seg
    RA = np.concatenate(radii_all) if radii_all else np.zeros((0, 5), np.float32)
    t_seg = time.time() - t0 - t_load

    # ---------------- everything below in (z, y, x) like B 組
    T = lambda a: np.ascontiguousarray(a.transpose(2, 1, 0))
    Hz = T(Hc).astype(np.float32); Mz = T(Mc)
    FA, FV, FL, FW = T(fr["art"]), T(fr["vein"]), T(fr["lum"]), T(fr["wall"])
    NCL, RSUM, NSM, NLG, NCLA = T(ncl), T(rsum), T(nsm), T(nlg), T(ncl_a)
    sx, sy, sz = float(zooms[0]), float(zooms[1]), float(zooms[2])
    f = {"sx": sx, "sz": sz, "nz": int(nz)}
    lung0 = (Mz >= 10) & (Mz <= 14)
    vml = sx * sy * sz / 1000.0
    lung_ml = float(lung0.sum() * vml); f["lung_ml"] = lung_ml
    FVES = FA + FV; FAW = FL + FW
    # distance to the lung surface (mm) on the 5 mm grid
    dist = ndi.distance_transform_edt(lung0, sampling=(sz, sy, sx)).astype(np.float32)
    per = lung0 & (dist <= 20.0); cen = lung0 & (dist > 20.0)

    def msum(a, m):
        return float(a[m].sum())

    def vfr(a, m):
        n = m.sum()
        return float(a[m].mean()) if n > 50 else np.nan

    for nm, a in (("ves", FVES), ("art", FA), ("vein", FV), ("lum", FL), ("wall", FW)):
        f[f"vf_{nm}"] = vfr(a, lung0); f[f"vf_{nm}_per"] = vfr(a, per); f[f"vf_{nm}_cen"] = vfr(a, cen)
    f["pc_ves"] = safe_ratio(f["vf_ves_per"], f["vf_ves_cen"]); f["pc_art"] = safe_ratio(f["vf_art_per"], f["vf_art_cen"])
    f["av_ratio"] = safe_ratio(f["vf_art"], f["vf_vein"]); f["av_ratio_per"] = safe_ratio(f["vf_art_per"], f["vf_vein_per"])
    for tag, m in (("", lung0), ("_per", per), ("_cen", cen)):
        sl_, sw_ = msum(FL, m), msum(FW, m)
        f[f"wl_ratio{tag}"] = safe_ratio(sw_, sl_); f[f"wa_pct{tag}"] = safe_ratio(sw_, sw_ + sl_)
    lv = {}
    for code, nm in LOB.items():
        m = Mz == code
        lv[nm] = vfr(FVES, m); f[f"vf_ves_{nm}"] = lv[nm]
        f[f"vf_ves_per_{nm}"] = vfr(FVES, m & per); f[f"vf_art_{nm}"] = vfr(FA, m)
    lvv = np.array([v for v in lv.values() if np.isfinite(v)])
    f["lobe_vf_cv"] = float(lvv.std() / lvv.mean()) if len(lvv) >= 4 and lvv.mean() > 0 else np.nan
    f["lobe_vf_minmax"] = float(lvv.min() / lvv.max()) if len(lvv) >= 4 and lvv.max() > 0 else np.nan
    left = (Mz == 10) | (Mz == 11); right = (Mz >= 12) & (Mz <= 14)
    for tag, m in (("", lung0), ("_per", per)):
        a, b = vfr(FVES, left & m), vfr(FVES, right & m)
        f[f"lr_logratio{tag}"] = float(abs(np.log(a / b))) if np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0 else np.nan
    # side x z-tercile vessel fraction
    zs = np.arange(lung0.shape[0])[:, None, None]
    zone6 = np.zeros(lung0.shape, np.int8) - 1
    for si, m_side in enumerate((right, left)):
        zz = np.nonzero(m_side.any((1, 2)))[0]
        if len(zz) == 0:
            continue
        z0, z1 = zz.min(), zz.max()
        terc = np.minimum(((zs - z0) * 3) // max(z1 - z0 + 1, 1), 2)
        zone6 = np.where(m_side, si * 3 + terc, zone6).astype(np.int8)
    zv = [vfr(FVES, zone6 == k) for k in range(6)]
    zv = np.array([v for v in zv if np.isfinite(v)])
    f["zone_vf_cv"] = float(zv.std() / zv.mean()) if len(zv) >= 4 and zv.mean() > 0 else np.nan
    # centre-line statistics
    clung = lung0[RA[:, 2].astype(int), RA[:, 1].astype(int), RA[:, 0].astype(int)] if len(RA) else np.zeros(0, bool)
    RAl = RA[clung]
    nslab_ml = lung_ml / 5.0          # centre-line points are sampled on one VS slice per 5 mm slab
    if len(RAl) > 100:
        r = RAl[:, 3]
        cper = per[RAl[:, 2].astype(int), RAl[:, 1].astype(int), RAl[:, 0].astype(int)]
        f["cl_per_ml"] = float(len(r) / max(nslab_ml, 1e-3))
        f["cl_r_p25"], f["cl_r_p50"], f["cl_r_p75"] = [float(v) for v in np.percentile(r, [25, 50, 75])]
        f["cl_r_mean"] = float(r.mean()); f["cl_small_frac"] = float((r < 1.2).mean()); f["cl_large_frac"] = float((r > 2.5).mean())
        if cper.sum() > 50:
            rp = r[cper]
            f["cl_per_r_p50"] = float(np.median(rp)); f["cl_per_r_mean"] = float(rp.mean()); f["cl_per_small_frac"] = float((rp < 1.2).mean())
            f["cl_per_frac"] = float(cper.mean())
        ra = r[RAl[:, 4] > 0]
        if len(ra) > 50:
            f["cl_art_r_p50"] = float(np.median(ra)); f["cl_art_r_mean"] = float(ra.mean()); f["cl_art_small_frac"] = float((ra < 1.2).mean())

    # ---------------- HU residual R2 (B 組 recipe + d117 vessel/airway exclusion)
    st_ip = np.zeros((3, 3, 3), bool); st_ip[1] = ndi.generate_binary_structure(2, 1)
    it = max(1, int(round(2.0 / sx)))
    L = ndi.binary_erosion(lung0, structure=st_ip, iterations=it)
    st_z = np.zeros((3, 3, 3), bool); st_z[:, 1, 1] = True
    L = ndi.binary_erosion(L, structure=st_z, iterations=1)
    hl = Hz[lung0]
    p50 = float(np.percentile(hl, 50)); f["lung_p50"] = p50
    tv = float(np.clip(p50 + 250.0, -650.0, -400.0))
    g1 = ndi.gaussian_filter(Hz, (0.0, 0.5 / sy, 0.5 / sx)); bg = ndi.gaussian_filter(Hz, (0.0, 4.0 / sy, 4.0 / sx))
    res = g1 - bg; del g1, bg
    rl = res[L]
    mad = float(np.median(np.abs(rl - np.median(rl)))) * 1.4826
    tr = float(np.clip(4.0 * mad, 60.0, 180.0))
    vessHU = (Hz > tv) | ((res > tr) & (Hz > -880.0))
    vessHU = ndi.binary_dilation(vessHU, structure=st_ip, iterations=1)
    del res
    dves = (FVES + FAW) > 0.25
    par = L & ~vessHU & ~dves & ~(Hz < -980)
    f["par_frac2"] = float(par.sum() / max(L.sum(), 1))
    if par.sum() < 2000:
        raise ValueError("too few parenchyma voxels")
    b = max(1, int(round(2.0 / sx)))
    cnt = blockred(par.astype(np.float32), b); hs = blockred(np.where(par, Hz, 0).astype(np.float32), b)
    Lf = L.astype(np.float32); lcnt = blockred(Lf, b)
    w = cnt / float(b * b); lw = lcnt / float(b * b)
    hb = np.where(cnt > 0, hs / np.maximum(cnt, 1), 0).astype(np.float32)
    lobe_b = np.zeros(cnt.shape, np.uint8); best = np.zeros(cnt.shape, np.float32)
    for code in LOB:
        c = blockred((L & (Mz == code)).astype(np.float32), b)
        upd = c > best; lobe_b[upd] = code; best[upd] = c[upd]
    gz = (sz, sy * b, sx * b)
    sig = lambda s_: tuple(s_ / g for g in gz)
    S8 = nconv(hb, w, sig(8.0))
    # vessel / airway / centre-line density maps on the block grid (within eroded lung), smoothed 8 mm
    dens = {}
    for nm, a in (("ves", FVES), ("art", FA), ("vein", FV), ("aw", FAW), ("wall", FW)):
        dens[nm] = nconv(np.where(lcnt > 0, blockred(a * Lf, b) / np.maximum(lcnt, 1), 0).astype(np.float32), lw, sig(8.0))
    for nm, a in (("cl", NCL), ("cls", NSM), ("cll", NLG), ("cla", NCLA)):
        dens[nm] = nconv(np.where(lcnt > 0, blockred(a * Lf, b) / np.maximum(lcnt, 1), 0).astype(np.float32), lw, sig(8.0))
    ncl_b = nconv(blockred(NCL * Lf, b).astype(np.float32), lw, sig(8.0)); rs_b = nconv(blockred(RSUM * Lf, b).astype(np.float32), lw, sig(8.0))
    dens["rbar"] = np.where(ncl_b > 1e-3, rs_b / np.maximum(ncl_b, 1e-6), np.nan).astype(np.float32)
    P = (w >= 0.5) & (lobe_b > 0)
    Z, Y, X = np.nonzero(P)
    lb = lobe_b[P]; side = (lb <= 11).astype(np.int64)
    zone = np.zeros(Z.shape, np.int64)
    for s_ in (0, 1):
        m_ = side == s_
        if m_.sum() == 0:
            continue
        z0, z1 = Z[m_].min(), Z[m_].max()
        zone[m_] = np.minimum(((Z[m_] - z0) * 3) // max(z1 - z0 + 1, 1), 2)
    y0, y1 = Y.min(), Y.max(); apd = np.minimum(((Y - y0) * 10) // max(y1 - y0 + 1, 1), 9)
    s8 = S8[P]; ok = np.isfinite(s8)
    key = (side * 3 + zone) * 10 + apd
    R = np.full(s8.shape, np.nan, np.float32)
    for kk in np.unique(key):
        sel = (key == kk) & ok
        if sel.sum() >= 30:
            R[sel] = s8[sel] - np.median(s8[sel])
    rstats(R, "R2_", f)
    f["n_blocks"] = int(np.isfinite(R).sum())
    D = {k: v[P] for k, v in dens.items()}
    okR = np.isfinite(R)
    if okR.sum() > 500:
        q10, q20, q80, q90 = np.percentile(R[okR], [10, 20, 80, 90])
        for nm, d in D.items():
            okv = okR & np.isfinite(d)
            if okv.sum() < 500:
                continue
            Rv, dv = R[okv], d[okv]
            for lo_t, hi_t, tg in ((q10, q90, "10"), (q20, q80, "20")):
                lo = Rv <= lo_t; hi = Rv >= hi_t
                f[f"c_{nm}_ratio{tg}"] = safe_ratio(dv[lo].mean(), dv[hi].mean())
            f[f"c_{nm}_corr"] = float(np.corrcoef(Rv, dv)[0, 1]) if dv.std() > 0 else np.nan
            rk = lambda a: np.argsort(np.argsort(a)).astype(np.float64)
            f[f"c_{nm}_spear"] = float(np.corrcoef(rk(Rv), rk(dv))[0, 1]) if dv.std() > 0 else np.nan
            lo30 = Rv < -30
            f[f"c_{nm}_lo30d"] = float(dv[lo30].mean() - dv.mean()) if lo30.sum() > 30 else np.nan
        # mosaic perfusion index: lucent blocks whose vessel density is below their zone-key median
        d = D["ves"]; okv = okR & np.isfinite(d)
        zrel = np.full(d.shape, np.nan, np.float32)
        for kk in np.unique(side * 3 + zone):
            sel = okv & ((side * 3 + zone) == kk)
            if sel.sum() >= 50:
                med = np.median(d[sel]); sd_ = d[sel].std() + 1e-6
                zrel[sel] = (d[sel] - med) / sd_
        okz = np.isfinite(zrel) & okR
        for t in (30, 50):
            lo = okz & (R < -t); hi = okz & (R > t)
            f[f"mpi_lo{t}_below"] = float((zrel[lo] < 0).mean()) if lo.sum() > 30 else np.nan
            f[f"mpi_lo{t}_z"] = float(zrel[lo].mean()) if lo.sum() > 30 else np.nan
            f[f"mpi_hi{t}_z"] = float(zrel[hi].mean()) if hi.sum() > 30 else np.nan
            # joint: fraction of lung blocks both lucent and vessel-poor
            f[f"mpi_joint{t}"] = float((lo & (zrel < -0.5)).sum() / max(okz.sum(), 1))
        if okz.sum() > 500:
            beta = np.polyfit(zrel[okz], R[okz], 1)
            f["R_on_vz_slope"] = float(beta[0]); f["R_adj_sd"] = float((R[okz] - np.polyval(beta, zrel[okz])).std())
        # zone level (6 zones): lucent zones have fewer vessels?
        zs8 = []; zvd = []
        for kk in range(6):
            sel = ok & ((side * 3 + zone) == kk) & np.isfinite(d)
            if sel.sum() > 100:
                zs8.append(np.median(s8[sel])); zvd.append(d[sel].mean())
        if len(zs8) >= 5 and np.std(zs8) > 0:
            f["zone_s8_vd_slope"] = float(np.polyfit(np.array(zs8) / 100.0, np.array(zvd), 1)[0])
            f["zone_s8_vd_corr"] = float(np.corrcoef(zs8, zvd)[0, 1])
        # lobe level: lobe mean S8 vs lobe vessel density
        ls8 = []; lvd = []
        for code in LOB:
            sel = ok & (lb == code) & np.isfinite(d)
            if sel.sum() > 100:
                ls8.append(np.mean(s8[sel])); lvd.append(d[sel].mean())
        if len(ls8) >= 4 and np.std(ls8) > 0:
            f["lobe_s8_vd_corr"] = float(np.corrcoef(ls8, lvd)[0, 1])
        # airway-adjacent air trapping: R in blocks with high airway density vs low
        da = D["aw"]; oka = okR & np.isfinite(da)
        if oka.sum() > 500:
            qa = np.percentile(da[oka], 80)
            f["R_near_aw"] = float(R[oka & (da >= qa)].mean()); f["R_far_aw"] = float(R[oka & (da < np.percentile(da[oka], 20))].mean())
    f["t_load"] = round(t_load, 2); f["t_seg"] = round(t_seg, 2); f["sec"] = round(time.time() - t0, 2)
    return f, lin


def one(cid):
    try:
        f, lin = features(cid)
        d = {"volume": cid, **f, "lineage": lin, "host": os.uname()[1]}
        return json.dumps({k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in d.items()})
    except Exception as e:  # noqa: BLE001
        import traceback
        return json.dumps({"volume": cid, "error": repr(e)[:300], "tb": traceback.format_exc()[-600:]})


def init():
    GC.install_guard()
    try:
        os.nice(10)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    GC.install_guard()
    import pandas as pd
    sp = pd.read_csv(GC.SPLIT, index_col="volume")
    okids = set(sp.index[sp.split.isin(["train", "dev"])])
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    assert all(i in okids for i in ids), "refused: non train/dev id"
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
    t0 = time.time(); n = nerr = 0
    stop = os.path.join(os.path.dirname(os.path.abspath(a.out)), "STOP")
    with mp.get_context("fork").Pool(a.workers, initializer=init, maxtasksperchild=50) as pool, open(a.out, "a") as fh:
        for r in pool.imap_unordered(one, todo, chunksize=1):
            fh.write(r + "\n"); n += 1; nerr += '"error"' in r
            if n % 25 == 0 or n <= 3:
                fh.flush(); el = time.time() - t0
                print(time.strftime("%F %T"), n, f"err {nerr}", f"{el / n:.2f} s/case wall, ETA {(len(todo) - n) * el / n / 60:.0f} min", flush=True)
            if os.path.exists(stop):
                print("STOP", flush=True); pool.terminate(); break
    print(time.strftime("%F %T"), "finished", n, "errors", nerr, flush=True)


if __name__ == "__main__":
    main()
