"""Q4 hiatus quant features from the existing fine-tune cache (read-only): ft_cache/A (3 mm iso HU, body box) + ft_cache/M3
(TS 'total' fast mask on the same grid).  No HDD (CTDATA) reads, no GPU.  Train/dev ids only (cache holds only those).
Grid: canonical RAS -> (z, y, x); z up = superior, y up = anterior, x up = patient right; 3 mm voxels (27 ul).
usage: python hh_quant.py <n_cases|all> <workers>   -> work/quant_<tag>.pkl"""
import sys, time, os
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_analysis/src")
from hh_common import *

C = O + "/ft_cache/"
VOX = 0.027  # ml
STO, ESO, LIV, HEART, AORTA, SPL = 6, 15, 5, 51, 52, 1
LUNG = [10, 11, 12, 13, 14]
VERT = list(range(25, 51))


def load(cid):
    import blosc2
    A = blosc2.unpack_array2(open(C + "A/" + cid + ".b2", "rb").read())
    M = blosc2.unpack_array2(open(C + "M3/" + cid + ".b2", "rb").read())
    return A, M


def feats(cid):
    try:
        return _feats(cid)
    except Exception as e:
        return {"volume": cid, "err": "x:" + str(e)[:100]}


def _feats(cid):
    try:
        A, M = load(cid)
    except Exception as e:
        return {"volume": cid, "err": str(e)[:100]}
    r = {"volume": cid}
    nz = M.shape[0]
    sto = M == STO; eso = M == ESO; liv = M == LIV; hrt = M == HEART
    lung = np.isin(M, LUNG); vert = np.isin(M, VERT); aor = M == AORTA
    zs = lambda m: np.where(m.any((1, 2)))[0]
    zh, zl, ze, zst = zs(hrt), zs(liv), zs(eso), zs(sto)
    if len(zh) == 0 or len(ze) == 0:
        r["err"] = "no heart/eso"; return r
    hb = int(zh.min()); ht = int(zh.max())
    lt = int(zl.max()) if len(zl) else np.nan
    eb = int(ze.min())
    r["q_heartbot_z"] = hb; r["q_livertop_rel_heart_mm"] = (lt - hb) * 3 if len(zl) else np.nan
    r["q_eso_bot_rel_heart_mm"] = (eb - hb) * 3
    r["q_eso_bot_rel_liver_mm"] = (eb - lt) * 3 if len(zl) else np.nan
    r["q_sto_ml"] = sto.sum() * VOX
    r["q_sto_top_rel_heart_mm"] = (zst.max() - hb) * 3 if len(zst) else np.nan
    r["q_sto_top_rel_liver_mm"] = (zst.max() - lt) * 3 if len(zst) and len(zl) else np.nan
    # stomach above landmarks
    r["q_sto_above_heartbot_ml"] = sto[hb:].sum() * VOX
    r["q_sto_above_hb6_ml"] = sto[min(hb + 2, nz):].sum() * VOX
    r["q_sto_above_liver_ml"] = sto[int(lt) + 1:].sum() * VOX if len(zl) else np.nan
    # oesophagus axis at its distal end
    ezz, eyy, exx = np.where(eso[eb:eb + 5])
    ex, ey = exx.mean(), eyy.mean()
    xs = np.arange(M.shape[2]); ys = np.arange(M.shape[1])
    med = (np.abs(xs - ex) <= 12)[None, None, :]          # +-36 mm around the distal oesophagus axis
    if len(zl):
        r["q_sto_med_above_liver_ml"] = (sto[int(lt) + 1:] & med).sum() * VOX
    r["q_sto_med_above_heartbot_ml"] = (sto[hb:] & med).sum() * VOX
    # oesophagus calibre
    ea = eso.sum((1, 2)) * 9.0  # mm2 per slice
    dist = ea[eb:eb + 20]                                  # lowest 60 mm
    r["q_eso_distal_max_mm2"] = dist.max()
    r["q_eso_distal_mean_mm2"] = dist[dist > 0].mean()
    mid = ea[hb + 10:ht + 1]; mid = mid[mid > 0]
    r["q_eso_mid_med_mm2"] = np.median(mid) if len(mid) else np.nan
    r["q_eso_distal_ratio"] = r["q_eso_distal_max_mm2"] / r["q_eso_mid_med_mm2"] if len(mid) else np.nan
    r["q_eso_ml"] = eso.sum() * VOX
    r["q_eso_ml_below_hb10"] = eso[:hb + 4].sum() * VOX     # oesophagus volume in the lowest heart 12 mm and below
    # union oesophagus+stomach area in the hiatus window (0..45 mm above heart bottom)
    un = (sto | eso).sum((1, 2)) * 9.0
    w = un[max(hb - 3, 0):hb + 15]
    r["q_union_hiatus_max_mm2"] = w.max() if len(w) else np.nan
    r["q_union_hb_to_15_ml"] = (sto | eso)[hb:hb + 15].sum() * VOX
    # retrocardiac posterior-mediastinal box: slices hb..hb+13 (0-39 mm above heart bottom),
    # x within +-36 mm of distal oesophagus axis, y between vertebral body front and heart back (per slice)
    tissue = np.zeros(3); air = 0; box_vox = 0; fat = 0
    for z in range(hb, min(hb + 14, nz)):
        h = hrt[z]; v = vert[z] | aor[z]
        if not h.any():
            continue
        cols = np.where(np.abs(xs - ex) <= 12)[0]
        if not h[:, cols].any():
            continue
        yh = np.where(h[:, cols].any(1))[0].min()          # most posterior heart row in the band
        vy = np.where(v[:, cols].any(1))[0]
        yv = vy.max() if len(vy) else max(yh - 25, 0)          # most anterior spine/aorta row in the band
        if yv >= yh:
            continue
        sl = (slice(yv + 1, yh), slice(cols.min(), cols.max() + 1))
        a = A[z][sl]; m = M[z][sl]
        notlung = ~np.isin(m, LUNG) & (m != HEART) & (m != AORTA) & ~np.isin(m, VERT)
        box_vox += notlung.sum()
        tissue[0] += (notlung & (a > -100)).sum()            # soft tissue / fluid
        fat += (notlung & (a <= -30) & (a > -200)).sum()
        air += (notlung & (a <= -400)).sum()                # air outside lung = oesophagus / hernia lumen
    r["q_retro_box_ml"] = box_vox * VOX
    r["q_retro_soft_ml"] = tissue[0] * VOX
    r["q_retro_fat_ml"] = fat * VOX
    r["q_retro_air_ml"] = air * VOX
    # HU inside distal oesophagus mask
    de = eso[eb:eb + 20]; ha = A[eb:eb + 20][de]
    r["q_eso_distal_air_frac"] = (ha < -400).mean() if len(ha) else np.nan
    r["q_eso_distal_hu_med"] = np.median(ha) if len(ha) else np.nan
    # stomach above heart bottom: air fraction (gas-filled hernia sac)
    hs = A[hb:][sto[hb:]]
    r["q_sto_above_hb_air_ml"] = (hs < -400).sum() * VOX
    # body-size normaliser
    r["q_heart_ml"] = hrt.sum() * VOX
    rows_body = np.where((A[hb] > -300).any(1))[0]
    r["q_ap_mm"] = float(np.ptp(rows_body) * 3) if len(rows_body) else np.nan
    return r


if __name__ == "__main__":
    n = sys.argv[1]; workers = int(sys.argv[2])
    Mst = pd.read_pickle(FA + "/work/master.pkl")
    ids = list(Mst.index)
    tag = "all" if n == "all" else f"pilot{n}"
    if n != "all":
        rng = np.random.default_rng(0)
        P = Mst[(Mst.y == 1) & (Mst.split == "train")].index.values; N = Mst[(Mst.y == 0) & (Mst.split == "train")].index.values
        k = int(n) // 2
        ids = list(rng.choice(P, k, replace=False)) + list(rng.choice(N, k, replace=False))
    t = time.time()
    with Pool(workers) as p:
        out = []
        for i, r in enumerate(p.imap_unordered(feats, ids, chunksize=16)):
            out.append(r)
            if (i + 1) % 1000 == 0:
                print(i + 1, f"{time.time() - t:.0f}s", flush=True)
    Q = pd.DataFrame(out).set_index("volume")
    Q.to_pickle(FA + f"/work/quant_{tag}.pkl")
    print("done", len(Q), "err", Q["err"].notna().sum() if "err" in Q else 0, Q["err"].value_counts().head(3).to_dict() if "err" in Q else "", f"{time.time() - t:.0f}s", f"{(time.time() - t) / len(Q) * workers:.3f} s/case/worker")
    if n != "all":
        y = Mst.loc[Q.index, "y"].values; age = Mst.loc[Q.index, "age"].values
        for c in [c for c in Q.columns if c.startswith("q_")]:
            v = Q[c].values.astype(float); a = auroc(y, v)
            print(f"{c:32s} AUROC {max(a, 1 - a):.3f} {'+' if a >= .5 else '-'}  matched {matched_auc(y, (1 if a >= .5 else -1) * v, age):.3f}  nan {np.isnan(v).mean():.3f}")
