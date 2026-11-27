#!/usr/bin/env python3
"""食道裂孔疝氣 5 mm — I_mil：MIL bag 切片（純 5 mm 血統，讀檔／lineage assert 沿用 C_cnn/src/c_crop.py）。

輸入（只有這兩樣）：
  - all5mm vol5/<id>.npz|.nii.gz（a5_prep.load_vol5，模擬 5 mm slab）
  - 5 mm TS total --fast mask（CT-rate all5mm/features/masks；Spark B_quant/masks5 複本）
assert（任一失敗 → 該例 ok=False）：vol5 sim T_mm==5、vol/mask z 間距 5 mm、shape 相同、affine 差<1e-3、RAS、id ∈ train/dev。

設計（細節見 I_mil/bag_design.txt）：
  錨點 = 食道（TS 15）最低 slab eb；in-plane 中心 = 食道最低兩片質心（無食道 → 胃最高 slab，flag fb_sto；皆無 → 體積中心，fb_none）。
  canvas = 以錨點為中心 160×160 @ 2 mm（320 mm 見方），z = 原生 5 mm slab（不內插）。
  z 範圍：上 = max(eb+18, 胃最高 slab+1)（≤ eb+24）；下 = max(eb−20, min(eb−4, 胃最低 slab))。
  z 視窗 4 slab（20 mm）、步距 2 slab（50% 重疊），對齊 eb−1；腹部區（視窗起點 < eb−4）步距 4 slab、in-plane 步距 32 px（不重疊）；
  完全在影像外的視窗丟棄。
  每視窗 ROI = 食道∪胃（canvas 上）bbox 外擴 8 mm；最小框：eb−4…eb+10 為 96 mm，其他 64 mm（以該視窗食道質心為中心）。
  in-plane 小塊 32×32 px（64 mm）、步距 24 px（48 mm，25% 重疊），在框內置中鋪排；ROI 框鋪出、且不含（外擴）ROI 的塊丟掉。
  候選 > K 時：先保留胸腔／裂孔區（視窗起點 ≥ eb−4）的塊、再腹部區，各自依與錨點（GE 交界）3D 距離由近到遠，取前 K 塊。
輸出 <out>/：
  bags_<tag>.npy uint8 (N,K,3,4,32,32)：ch0 縱膈窗 [-160,240]→0..255、ch1 肺窗 [-1000,200]→0..255、
      ch2 label 碼（0 背景 1 食道 2 胃 3 心 4 肺 5 肝 6 主動脈）；影像外與補位塊一律 0。
  coords_<tag>.npy float32 (N,K,NF)（欄位見 COORD_COLS）；bags_meta_<tag>.csv。
usage: OMP_NUM_THREADS=1 nice -n 10 python i_a_bags.py --ids ids.txt --vol5 DIR.. --masks DIR --a5src DIR --split CSV --out DIR --tag T --workers N [--png DIR]
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

K = 64            # max patches per bag
PZ, PS = 4, 32    # patch: 4 slabs x 32 x 32 px
ZST, XST = 2, 24  # strides (hiatus + upper zones: z 50%, in-plane 25% overlap)
LOW_ZST, LOW_XST = 4, 32   # abdomen zone (window start < eb-4): no overlap
PX = 2.0
CAN = 160
UP, UP_MAX, DOWN_MAX, DOWN_MIN = 18, 24, 20, 4
NEAR_LO, NEAR_HI = -4, 10           # slab window (rel. eb) with 96 mm minimum box
DIL = 4                              # 8 mm bbox expansion
LMAP = np.zeros(256, np.uint8)
LMAP[15] = 1; LMAP[6] = 2; LMAP[51] = 3; LMAP[[10, 11, 12, 13, 14]] = 4; LMAP[5] = 5; LMAP[52] = 6
COORD_COLS = ["valid", "z_rel_eso_mm", "x_rel_anchor_mm", "y_rel_anchor_mm", "x_rel_sto_mm", "y_rel_sto_mm", "z_rel_sto_mm",
              "dist_anchor_mm", "cov", "eso_frac", "sto_frac", "slab0", "py0", "px0", "win_k", "minbox"]
NF = len(COORD_COLS)
G = {}


def init(a5src, vol_dirs, mask_dir, png_dir, strata):
    sys.path.insert(0, a5src)
    import a5_prep  # noqa
    G["a5"] = a5_prep; G["vol"] = vol_dirs; G["mask"] = mask_dir; G["png"] = png_dir; G["strata"] = strata


def find_vol(cid):
    for d in G["vol"]:
        for ext in (".npz", ".nii.gz"):
            p = os.path.join(d, cid + ext)
            if os.path.exists(p):
                return p
    return None


def tiles_1d(lo, hi, st):
    """lo..hi (px, inclusive bbox) -> tile start positions (stride st), centred on the box."""
    w = hi - lo + 1
    n = max(1, int(np.ceil((w - PS) / st)) + 1)
    span = (n - 1) * st + PS
    s0 = int(round((lo + hi + 1) / 2 - span / 2))
    return [s0 + k * st for k in range(n)]


def bag(cid):
    import nibabel as nib
    from scipy.ndimage import map_coordinates
    meta = {"volume": cid, "stratum": G["strata"].get(cid, "")}
    try:
        t0 = time.time()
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
            meta["sim_T"] = np.nan; meta["native_dz"] = np.nan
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
        meta["t_load"] = time.time() - t0
        nz = A.shape[2]
        eso_z = np.where((M == 15).any((0, 1)))[0]; sto_z = np.where((M == 6).any((0, 1)))[0]
        if len(eso_z):
            eb = int(eso_z.min()); flag = "eso"; sel = M[:, :, eb:eb + 2] == 15
        elif len(sto_z):
            eb = int(sto_z.max()); flag = "fb_sto"; sel = M[:, :, eb:eb + 1] == 6
        else:
            eb = nz // 2; flag = "fb_none"; sel = None
        if sel is not None:
            xx, yy, _ = np.where(sel); cx, cy = xx.mean(), yy.mean()
        else:
            cx, cy = (A.shape[0] - 1) / 2, (A.shape[1] - 1) / 2
        J = aff[:2, :2]; B = np.linalg.inv(J)
        if len(sto_z):
            sx, sy, sz = np.where(M == 6)
            d = J @ np.array([sx.mean() - cx, sy.mean() - cy])
            sto_c = (d[0], d[1], (sz.mean() - eb) * 5.0)        # stomach centroid rel. anchor (x mm, y mm, z mm)
            sto_top, sto_bot = int(sto_z.max()), int(sto_z.min())
        else:
            sto_c = (np.nan, np.nan, np.nan); sto_top = sto_bot = None
        # ---- z design range
        zt = eb + UP
        if sto_top is not None:
            zt = max(zt, min(sto_top + 1, eb + UP_MAX))
        zb = eb - DOWN_MIN
        if sto_bot is not None:
            zb = min(zb, sto_bot)
        zb = max(zb, eb - DOWN_MAX)
        # window starts aligned on eb-1 (GE junction window = slabs eb-1..eb+2)
        k0 = int(np.floor((zb - (eb - 1)) / ZST)); k1 = int(np.ceil((zt - PZ + 1 - (eb - 1)) / ZST))
        wins = [eb - 1 + k * ZST for k in range(k0, k1 + 1)]
        zlo, zhi = wins[0], wins[-1] + PZ - 1                    # designed slab span
        meta.update(flag=flag, anchor_slab=eb, nslab=nz, cx=cx, cy=cy, zb=zb, zt=zt, zlo=zlo, zhi=zhi,
                    sto_top_rel=(sto_top - eb) if sto_top is not None else np.nan,
                    sto_bot_rel=(sto_bot - eb) if sto_bot is not None else np.nan,
                    sto_cx=sto_c[0], sto_cy=sto_c[1], sto_cz=sto_c[2])
        inside_z = np.array([0 <= s < nz for s in range(zlo, zhi + 1)])
        meta["z_cov"] = float(inside_z.mean())
        # ---- canvas (z, y=A/P rows, x=R/L cols) at 2 mm, centred on the anchor
        off = (np.arange(CAN) - (CAN - 1) / 2) * PX
        oy, ox = np.meshgrid(off, off, indexing="ij")
        ix = cx + B[0, 0] * ox + B[0, 1] * oy
        iy = cy + B[1, 0] * ox + B[1, 1] * oy
        inplane = (ix >= -0.5) & (ix <= A.shape[0] - 0.5) & (iy >= -0.5) & (iy <= A.shape[1] - 0.5)
        nzc = zhi - zlo + 1
        CH = np.zeros((nzc, CAN, CAN), np.int16); CL = np.zeros((nzc, CAN, CAN), np.uint8)
        IN = np.zeros((nzc, CAN, CAN), bool)
        for k in range(nzc):
            zi = zlo + k
            if 0 <= zi < nz:
                CH[k] = np.rint(map_coordinates(A[:, :, zi].astype(np.float32), [ix, iy], order=1, cval=-1024)).astype(np.int16)
                CL[k] = LMAP[map_coordinates(M[:, :, zi], [ix, iy], order=0, cval=0)]
                IN[k] = inplane
        med = np.rint(np.clip((CH.astype(np.float32) + 160) / 400, 0, 1) * 255).astype(np.uint8)
        lun = np.rint(np.clip((CH.astype(np.float32) + 1000) / 1200, 0, 1) * 255).astype(np.uint8)
        med[~IN] = 0; lun[~IN] = 0; CL[~IN] = 0
        roi = (CL == 1) | (CL == 2)
        # ---- candidate patches
        cands = []; last_c = ((CAN - 1) / 2, (CAN - 1) / 2)
        for wk, w0 in enumerate(wins):
            a, b = w0 - zlo, w0 - zlo + PZ
            if not IN[a:b].any():
                continue                                          # window fully outside the image
            near = NEAR_LO <= (w0 - eb) <= NEAR_HI
            lower = (w0 - eb) < NEAR_LO
            if lower and (eb - 1 - w0) % LOW_ZST:
                continue                                          # abdomen zone: non-overlapping z windows
            st = LOW_XST if lower else XST
            r = roi[a:b].any(0); e = (CL[a:b] == 1).any(0)
            mb = 48 if near else 32
            if e.any():
                yy_, xx_ = np.where(e); last_c = (yy_.mean(), xx_.mean())
            if r.any():
                yy_, xx_ = np.where(r)
                y0, y1, x0, x1 = yy_.min() - DIL, yy_.max() + DIL, xx_.min() - DIL, xx_.max() + DIL
                ecy, ecx = last_c if e.any() else ((y0 + y1) / 2, (x0 + x1) / 2)
            else:
                ecy, ecx = last_c; y0 = y1 = int(round(ecy)); x0 = x1 = int(round(ecx))
            # minimum box around the oesophagus centre of this window
            y0 = min(y0, int(round(ecy - mb / 2))); y1 = max(y1, int(round(ecy + mb / 2)) - 1)
            x0 = min(x0, int(round(ecx - mb / 2))); x1 = max(x1, int(round(ecx + mb / 2)) - 1)
            rdil = None
            for py in tiles_1d(y0, y1, st):
                for px in tiles_1d(x0, x1, st):
                    # inside the minimum box -> always kept; otherwise must contain ROI (8 mm dilated)
                    in_min = (abs(py + PS / 2 - ecy) <= mb / 2 + st / 2) and (abs(px + PS / 2 - ecx) <= mb / 2 + st / 2)
                    if not in_min:
                        if rdil is None:
                            from scipy.ndimage import binary_dilation
                            rdil = binary_dilation(r, iterations=DIL)
                        sl = rdil[max(py, 0):max(py + PS, 0), max(px, 0):max(px + PS, 0)]
                        if not sl.any():
                            continue
                    zc = (w0 + (PZ - 1) / 2 - eb) * 5.0
                    xm = (px + (PS - 1) / 2 - (CAN - 1) / 2) * PX; ym = (py + (PS - 1) / 2 - (CAN - 1) / 2) * PX
                    cands.append((float(np.sqrt(zc ** 2 + xm ** 2 + ym ** 2)), wk, w0, py, px, zc, xm, ym, int(in_min), int(lower)))
        meta["n_cand"] = len(cands)
        cands.sort(key=lambda c: (c[9], c[0]))                # hiatus/chest zones first, then abdomen; each by distance to anchor
        keep = sorted(cands[:K], key=lambda c: (c[2], c[3], c[4]))
        X = np.zeros((K, 3, PZ, PS, PS), np.uint8); C = np.zeros((K, NF), np.float32)
        Cpad = np.zeros((3, nzc, CAN + 2 * PS, CAN + 2 * PS), np.uint8)
        Cpad[0, :, PS:-PS, PS:-PS] = med; Cpad[1, :, PS:-PS, PS:-PS] = lun; Cpad[2, :, PS:-PS, PS:-PS] = CL
        INp = np.zeros((nzc, CAN + 2 * PS, CAN + 2 * PS), bool); INp[:, PS:-PS, PS:-PS] = IN
        for i, (dist, wk, w0, py, px, zc, xm, ym, mn, lo) in enumerate(keep):
            a = w0 - zlo
            X[i] = Cpad[:, a:a + PZ, py + PS:py + 2 * PS, px + PS:px + 2 * PS]
            lab = X[i, 2]
            C[i] = [1, zc, xm, ym, xm - sto_c[0], ym - sto_c[1], zc - sto_c[2], dist,
                    INp[a:a + PZ, py + PS:py + 2 * PS, px + PS:px + 2 * PS].mean(), (lab == 1).mean(), (lab == 2).mean(),
                    w0, py, px, wk, mn]
        n = len(keep)
        meta.update(n_patches=n, trimmed=max(0, len(cands) - K), n_win=len(wins),
                    cov_mean=float(C[:n, 8].mean()) if n else 0.0, cov_min=float(C[:n, 8].min()) if n else 0.0,
                    eso_vox=int((X[:n, 2] == 1).sum()), sto_vox=int((X[:n, 2] == 2).sum()),
                    t_all=time.time() - t0)
        fl = [flag]
        if meta["z_cov"] < 1: fl.append("zcut")
        if meta["trimmed"] > 0: fl.append("trim")
        if not len(sto_z): fl.append("no_sto")
        if flag == "eso" and eb == 0: fl.append("eso_edge")       # oesophagus reaches the bottom slab: anchor = image edge
        meta["flags"] = "|".join(fl)
        if G.get("png"):
            draw(cid, G["png"], med, CL, keep, zlo, eb, meta)
        return cid, X, C, meta
    except Exception as ex:  # noqa: BLE001
        import traceback
        return cid, None, None, dict(meta, err=(repr(ex) + traceback.format_exc()[-300:])[:400])


def draw(cid, out, med, CL, keep, zlo, eb, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    nzc = med.shape[0]
    cy = cx = (CAN - 1) / 2
    fig, ax = plt.subplots(1, 3, figsize=(18, 7))
    # coronal (x vs z) through anchor row, sagittal (y vs z) through anchor col; z up; plus axial at eb
    cor = med[:, int(cy), :].astype(float); corl = CL[:, int(cy), :]
    sag = med[:, :, int(cx)].astype(float); sagl = CL[:, :, int(cx)]
    asp = 5.0 / PX
    for a_, im, lb, title in [(ax[0], cor, corl, "coronal (x=R..L) @anchor row"), (ax[1], sag, sagl, "sagittal (y=P..A) @anchor col")]:
        a_.imshow(im, cmap="gray", origin="lower", aspect=asp, vmin=0, vmax=255)
        ov = np.ma.masked_where(lb == 0, lb)
        a_.imshow(ov, cmap="tab10", vmin=0, vmax=9, alpha=.35, origin="lower", aspect=asp)
        a_.axhline(eb - zlo, color="y", ls="--", lw=.8)
        a_.set_title(title)
    cols = plt.cm.viridis(np.linspace(0, 1, max(len(keep), 1)))
    for i, (dist, wk, w0, py, px, zc, xm, ym, mn, lo) in enumerate(keep):
        a = w0 - zlo
        ax[0].add_patch(Rectangle((px - .5, a - .5), PS, PZ, fill=False, ec=cols[i], lw=.8))
        ax[1].add_patch(Rectangle((py - .5, a - .5), PS, PZ, fill=False, ec=cols[i], lw=.8))
    # axial at GE window (eb), with patch boxes of windows overlapping eb
    ka = int(np.clip(eb - zlo, 0, nzc - 1))
    ax[2].imshow(med[ka], cmap="gray", origin="lower", vmin=0, vmax=255)
    ax[2].imshow(np.ma.masked_where(CL[ka] == 0, CL[ka]), cmap="tab10", vmin=0, vmax=9, alpha=.35, origin="lower")
    for i, (dist, wk, w0, py, px, zc, xm, ym, mn, lo) in enumerate(keep):
        if w0 <= eb <= w0 + PZ - 1:
            ax[2].add_patch(Rectangle((px - .5, py - .5), PS, PS, fill=False, ec="c", lw=.8))
    ax[2].set_title(f"axial slab eb={eb}")
    fig.suptitle(f"{cid} {meta.get('stratum', '')} flags={meta['flags']} n={meta['n_patches']}/{meta['n_cand']} "
                 f"zcov={meta['z_cov']:.2f} sto_rel=[{meta['sto_bot_rel']},{meta['sto_top_rel']}]")
    fig.tight_layout(); fig.savefig(os.path.join(out, f"{meta.get('stratum', 'x')}_{cid}.png"), dpi=70); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True); ap.add_argument("--vol5", nargs="+", required=True)
    ap.add_argument("--masks", required=True); ap.add_argument("--a5src", required=True)
    ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--png", default=""); ap.add_argument("--strata", default="")
    a = ap.parse_args()
    rows = [l.strip().split(",") for l in open(a.ids) if l.strip()]
    ids = [r[0] for r in rows]; strata = {r[0]: r[1] for r in rows if len(r) > 1}
    sp = pd.read_csv(a.split)
    so = dict(zip(sp.volume, sp.split))
    bad = [i for i in ids if so.get(i) not in ("train", "dev")]
    assert not bad, f"non train/dev ids: {bad[:3]}"
    os.makedirs(a.out, exist_ok=True)
    if a.png:
        os.makedirs(a.png, exist_ok=True)
    N = len(ids)
    Xm = np.lib.format.open_memmap(f"{a.out}/bags_{a.tag}.npy", "w+", np.uint8, (N, K, 3, PZ, PS, PS))
    Cm = np.lib.format.open_memmap(f"{a.out}/coords_{a.tag}.npy", "w+", np.float32, (N, K, NF))
    pos = {c: i for i, c in enumerate(ids)}; metas = [None] * N
    t = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.a5src, a.vol5, a.masks, a.png, strata)) as p:
        for k, (cid, x, c, meta) in enumerate(p.imap_unordered(bag, ids, chunksize=2)):
            i = pos[cid]; meta["row"] = i; meta["ok"] = x is not None; metas[i] = meta
            if x is not None:
                Xm[i] = x; Cm[i] = c
            if (k + 1) % 250 == 0 or k + 1 == N:
                ne = sum(1 for m in metas if m is not None and not m["ok"])
                print(f"{k + 1}/{N} {time.time() - t:.0f}s err {ne}", flush=True)
    Xm.flush(); Cm.flush()
    md = pd.DataFrame(metas); md.to_csv(f"{a.out}/bags_meta_{a.tag}.csv", index=False)
    print("done", int(md.ok.sum()), "/", N, "flags", md["flags"].value_counts().head(8).to_dict() if "flags" in md else {},
          "errors", md[~md.ok].err.value_counts().head(5).to_dict() if (~md.ok).any() else {}, f"{time.time() - t:.0f}s", flush=True)
    open(f"{a.out}/DONE_bags_{a.tag}", "w").write(f"{int(md.ok.sum())}/{N}\n")


if __name__ == "__main__":
    main()
