#!/usr/bin/env python3
"""食道裂孔疝氣 5 mm redo, agent B: quantitative features on SIMULATED 5 mm images + 5 mm TotalSegmentator masks ONLY.

Inputs (both 5 mm, nothing thin):
  image : all5mm vol5/<id>.(npz|nii.gz) (a5_prep boxcar 5 mm slabs; priority vol5_rerun > vol5_redo > vol5), loaded with
          all5mm a5_prep.load_vol5 (canonical RAS, axis 2 = S, slab spacing 5.0 mm, native/binned in-plane).
  mask  : all5mm features/masks/<id>.nii.gz = a5_gpu TotalSegmentator total fast run ON the vol5 image (same grid).
Lineage is CHECKED per case and stored in the output (chk_* columns); a case failing a check gets err and no features:
  image z spacing == 5.0, npz sim json T_mm == 5.0, mask z zoom == 5.0, mask shape == image shape, affines equal,
  mask md5 == md5 recorded when a5_gpu (nano5 / Spark redo / rerun) produced it.
Old hh_quant.py (ft_cache 3 mm, thin TS) is used only as a definition reference; no old cache / mask is read.
Grid: (X, Y, Z) canonical RAS: X up = patient right?, Y up = anterior, Z up = superior; heights in mm = slabs * 5.
usage: python hh5_quant.py --ids FILE --all5 ROOT --masks DIR --md5 FILE[,FILE..] --out OUT.pkl --workers N [--limit n]"""
import argparse, hashlib, json, os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool

STO, ESO, LIV, HEART, AORTA, SPL = 6, 15, 5, 51, 52, 1
LUNG = [10, 11, 12, 13, 14]
VERT = list(range(25, 51))
G = {}


def find_img(cid):
    for d in ("vol5_rerun", "vol5_redo", "vol5"):
        for ext in (".npz", ".nii.gz"):
            p = os.path.join(G["all5"], d, cid + ext)
            if os.path.exists(p):
                return p, d
    return None, None


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def feats(cid):
    try:
        return _feats(cid)
    except Exception as e:
        return {"volume": cid, "err": "x:" + repr(e)[:150]}


def _feats(cid):
    import nibabel as nib
    from a5_prep import load_vol5
    t0 = time.time()
    r = {"volume": cid}
    ip, src = find_img(cid)
    mp = os.path.join(G["masks"], cid + ".nii.gz")
    if ip is None or not os.path.exists(mp):
        r["err"] = "missing img" if ip is None else "missing mask"; return r
    r["img_src"] = src
    # ---------------- lineage checks ----------------
    if ip.endswith(".npz"):
        z = np.load(ip)
        sim = json.loads(str(z["sim"]))
        r["chk_sim_T_mm"] = float(sim["T_mm"])
    else:
        r["chk_sim_T_mm"] = np.nan   # legacy nii.gz vol5 (a5_prep same recipe); z spacing checked below
    img = load_vol5(ip)
    A = np.asarray(img.dataobj)
    aff = img.affine
    m = nib.load(mp)
    M = np.asarray(m.dataobj).astype(np.uint8)
    sp = np.sqrt((aff[:3, :3] ** 2).sum(0))
    r["chk_img_dz"] = float(sp[2]); r["chk_mask_dz"] = float(m.header.get_zooms()[2])
    r["chk_shape_eq"] = bool(M.shape == A.shape)
    r["chk_aff_eq"] = bool(np.allclose(m.affine, aff, atol=1e-2))
    h = md5(mp); r["mask_md5"] = h
    r["chk_md5_ok"] = bool(G["md5"].get(cid) == h)
    bad = []
    if abs(r["chk_img_dz"] - 5.0) > 1e-3: bad.append("img_dz")
    if abs(r["chk_mask_dz"] - 5.0) > 1e-3: bad.append("mask_dz")
    if not np.isnan(r["chk_sim_T_mm"]) and abs(r["chk_sim_T_mm"] - 5.0) > 1e-6: bad.append("sim_T")
    if not r["chk_shape_eq"]: bad.append("shape")
    if not r["chk_aff_eq"]: bad.append("affine")
    if not r["chk_md5_ok"]: bad.append("md5")
    if bad:
        r["err"] = "lineage:" + ",".join(bad); return r
    # ---------------- features ----------------
    dz = 5.0; px, py = float(sp[0]), float(sp[1]); pa = px * py; vml = pa * dz / 1000.0
    nz = A.shape[2]
    # z extents on the full grid (per-slab label histogram), then crop x/y to heart|eso|stomach|aorta|spine bbox (+15 mm)
    zl_any = lambda lab: np.where((M == lab).any((0, 1)))[0]
    zl, zlu = zl_any(LIV), np.where(np.isin(M[::2, ::2], LUNG).any((0, 1)))[0]
    lut = np.zeros(256, bool); lut[[HEART, ESO, STO, AORTA] + VERT] = True
    roi = lut[M]
    ix = np.where(roi.any((1, 2)))[0]; iy = np.where(roi.any((0, 2)))[0]
    if len(ix) == 0:
        r["err"] = "no organs"; return r
    bx, by = int(round(15 / px)), int(round(15 / py))
    sx = slice(max(ix.min() - bx, 0), ix.max() + bx + 1); sy = slice(max(iy.min() - by, 0), iy.max() + by + 1)
    A_full = A
    A = np.ascontiguousarray(A[sx, sy]); M = np.ascontiguousarray(M[sx, sy])
    sto = M == STO; eso = M == ESO; hrt = M == HEART; aor = M == AORTA
    lung = np.isin(M, LUNG); vert = np.isin(M, VERT)
    zs = lambda q: np.where(q.any((0, 1)))[0]
    zh, ze, zst = zs(hrt), zs(eso), zs(sto)
    r["sto_present"] = int(len(zst) > 0); r["liv_present"] = int(len(zl) > 0)
    r["nz"] = nz; r["px_mm"] = px
    if len(zh) == 0 or len(ze) == 0:
        r["err"] = "no heart/eso"; return r
    hb, ht = int(zh.min()), int(zh.max())
    lt = int(zl.max()) if len(zl) else None
    eb, et = int(ze.min()), int(ze.max())
    r["cov_below_hb_mm"] = hb * dz                       # scan coverage under the heart (a short scan hides the stomach)
    r["livertop_rel_heart_mm"] = (lt - hb) * dz if lt is not None else np.nan
    r["eso_bot_rel_heart_mm"] = (eb - hb) * dz
    r["eso_bot_rel_liver_mm"] = (eb - lt) * dz if lt is not None else np.nan
    r["eso_len_mm"] = (et - eb + 1) * dz
    r["lungbot_rel_heart_mm"] = (int(zlu.min()) - hb) * dz if len(zlu) else np.nan
    # partial-volume refined heart bottom: fraction of the slab above hb occupied (area ratio hb / hb+1)
    ah = hrt.sum((0, 1)).astype(float)
    r["heart_bot_frac"] = ah[hb] / ah[hb + 1] if hb + 1 < nz and ah[hb + 1] > 0 else np.nan
    r["sto_ml"] = sto.sum() * vml
    if len(zst):
        r["sto_top_rel_heart_mm"] = (int(zst.max()) - hb) * dz
        r["sto_top_rel_liver_mm"] = (int(zst.max()) - lt) * dz if lt is not None else np.nan
        zc = (sto.sum((0, 1)) * np.arange(nz)).sum() / sto.sum()
        r["sto_centroid_rel_heart_mm"] = (zc - hb) * dz
    # stomach above landmarks
    s_hb = sto[:, :, hb:]
    r["sto_above_hb_ml"] = s_hb.sum() * vml
    r["sto_above_hb10_ml"] = sto[:, :, min(hb + 2, nz):].sum() * vml
    r["sto_above_hb_frac"] = r["sto_above_hb_ml"] / r["sto_ml"] if r["sto_ml"] > 0 else np.nan
    if lt is not None:
        r["sto_above_liver_ml"] = sto[:, :, lt + 1:].sum() * vml
        r["sto_above_liver_frac"] = r["sto_above_liver_ml"] / r["sto_ml"] if r["sto_ml"] > 0 else np.nan
    # distal oesophagus axis (lowest 15 mm)
    ex_, ey_, _ = np.where(eso[:, :, eb:eb + 3])
    ex, ey = ex_.mean(), ey_.mean()
    r["eso_axis_x_mm"] = (ex + sx.start) * px; r["eso_axis_y_mm"] = (ey + sy.start) * py
    xs = np.arange(A.shape[0])
    medx = np.abs(xs - ex) * px <= 36.0                    # +-36 mm around the distal oesophagus axis
    if lt is not None:
        r["sto_med_above_liver_ml"] = sto[medx][:, :, lt + 1:].sum() * vml
    r["sto_med_above_hb_ml"] = sto[medx][:, :, hb:].sum() * vml
    # gastro-oesophageal junction: stomach voxels touching (3x3 in-plane, +-1 slab) the oesophagus
    from scipy.ndimage import binary_dilation
    lo, hi = max(eb - 3, 0), min(et + 2, nz)
    exs = np.where(eso.any((1, 2)))[0]; eys = np.where(eso.any((0, 2)))[0]
    cx = slice(max(exs.min() - 2, 0), exs.max() + 3); cy = slice(max(eys.min() - 2, 0), eys.max() + 3)
    ed = binary_dilation(eso[cx, cy, lo:hi], structure=np.ones((3, 3, 3), bool))
    cont = ed & sto[cx, cy, lo:hi]
    if cont.any():
        cz = np.where(cont)[2] + lo
        r["gej_z_rel_heart_mm"] = (cz.mean() - hb) * dz
        r["gej_top_rel_heart_mm"] = (cz.max() - hb) * dz
        r["gej_z_rel_liver_mm"] = (cz.mean() - lt) * dz if lt is not None else np.nan
        r["gej_contact_ml"] = cont.sum() * vml
        r["gej_present"] = 1
    else:
        r["gej_present"] = 0
    # oesophagus calibre (mm2 per slab)
    ea = eso.sum((0, 1)) * pa
    d = ea[eb:eb + 12]                                       # lowest 60 mm (12 slabs)
    r["eso_distal_max_mm2"] = d.max()
    r["eso_distal_maxdiam_mm"] = 2 * np.sqrt(d.max() / np.pi)
    r["eso_distal_mean_mm2"] = d[d > 0].mean()
    r["eso_distal_ml"] = eso[:, :, eb:eb + 12].sum() * vml
    mid = ea[min(hb + 10, nz):ht + 1]; mid = mid[mid > 0]
    r["eso_mid_med_mm2"] = np.median(mid) if len(mid) else np.nan
    r["eso_distal_ratio"] = r["eso_distal_max_mm2"] / r["eso_mid_med_mm2"] if len(mid) else np.nan
    r["eso_ml"] = eso.sum() * vml
    r["eso_ml_below_hb10"] = eso[:, :, :hb + 2].sum() * vml
    # v2 additions: calibre profile at fixed heights relative to the heart bottom, window max, shape, components
    for k, nm in ((-1, "m5"), (0, "0"), (1, "p5"), (2, "p10"), (4, "p20"), (6, "p30")):
        r[f"eso_csa_hb{nm}_mm2"] = float(ea[hb + k]) if 0 <= hb + k < nz else np.nan
    wz = ea[max(hb - 2, 0):min(hb + 9, nz)]
    r["eso_win_max_mm2"] = float(wz.max()) if len(wz) else np.nan     # -10 .. +40 mm around heart bottom
    r["eso_max_mm2"] = float(ea.max()); r["eso_max_z_rel_heart_mm"] = (int(ea.argmax()) - hb) * dz
    r["eso_distal_top2_mean_mm2"] = float(np.sort(d)[-2:].mean())
    xe = [np.ptp(np.where(eso[:, :, zz].any(1))[0]) * px for zz in range(eb, min(eb + 12, nz)) if eso[:, :, zz].any()]
    ye = [np.ptp(np.where(eso[:, :, zz].any(0))[0]) * py for zz in range(eb, min(eb + 12, nz)) if eso[:, :, zz].any()]
    r["eso_distal_xext_mm"] = float(max(xe)) if xe else np.nan
    r["eso_distal_yext_mm"] = float(max(ye)) if ye else np.nan
    from scipy.ndimage import label as cc_label
    r["eso_ncomp"] = int(cc_label(eso[cx, cy])[1])   # 6-connected 3D components of the oesophagus mask
    hm = hrt.sum() * vml
    r["eso_distal_max_per_heart23"] = d.max() / hm ** (2 / 3) if hm > 0 else np.nan
    # HU inside distal oesophagus (mask and 1-px in-plane dilation, catches lumen air TS leaves out)
    de = eso[:, :, eb:eb + 12]; Ad = A[:, :, eb:eb + 12]
    hu = Ad[de]
    r["eso_distal_air_ml"] = (hu < -400).sum() * vml
    r["eso_distal_air_frac"] = (hu < -400).mean() if len(hu) else np.nan
    r["eso_distal_fluid_ml"] = ((hu > -20) & (hu < 25)).sum() * vml
    r["eso_distal_fluid_frac"] = ((hu > -20) & (hu < 25)).mean() if len(hu) else np.nan
    r["eso_distal_hu_med"] = np.median(hu) if len(hu) else np.nan
    ded = binary_dilation(de[cx, cy], structure=np.ones((3, 3, 1), bool)) & ~lung[cx, cy, eb:eb + 12]
    hud = Ad[cx, cy][ded]
    r["eso_distal_dil_air_ml"] = (hud < -400).sum() * vml
    # union oesophagus + stomach in the hiatus window (-15 .. +75 mm around heart bottom)
    un = (sto | eso).sum((0, 1)) * pa
    w = un[max(hb - 3, 0):hb + 15]
    r["union_hiatus_max_mm2"] = w.max() if len(w) else np.nan
    r["union_hb_to_75_ml"] = (sto | eso)[:, :, hb:hb + 15].sum() * vml
    # retrocardiac posterior-mediastinal box: slabs hb..hb+7 (0-40 mm above heart bottom), x within +-36 mm of distal
    # oesophagus axis, y between the most anterior spine/aorta row and the most posterior heart row (per slab)
    cols = np.where(medx)[0]
    acc = dict(box=0, soft=0, fat=0, air=0, unl_soft=0, sto=0, eso=0)
    for zz in range(hb, min(hb + 8, nz)):
        hcol = hrt[cols, :, zz]
        if not hcol.any():
            continue
        yh = np.where(hcol.any(0))[0].min()                 # most posterior heart row (Y up = anterior)
        vy = np.where((vert[cols, :, zz] | aor[cols, :, zz]).any(0))[0]
        yv = vy.max() if len(vy) else max(yh - int(round(75 / py)), 0)
        if yv >= yh:
            continue
        a = A[cols, yv + 1:yh, zz]; mm = M[cols, yv + 1:yh, zz]
        nl = ~np.isin(mm, LUNG + VERT + [HEART, AORTA])
        acc["box"] += nl.sum(); acc["soft"] += (nl & (a > -100)).sum()
        acc["fat"] += (nl & (a <= -30) & (a > -200)).sum(); acc["air"] += (nl & (a <= -400)).sum()
        acc["unl_soft"] += ((mm == 0) & (a > -100)).sum()
        acc["sto"] += (mm == STO).sum(); acc["eso"] += (mm == ESO).sum()
    for k, v in acc.items():
        r[f"retro_{k}_ml"] = v * vml
    # stomach above heart bottom: gas / soft content
    hs = A[:, :, hb:][s_hb]
    r["sto_above_hb_air_ml"] = (hs < -400).sum() * vml
    r["sto_above_hb_soft_ml"] = (hs > -100).sum() * vml
    # body-size normalisers
    r["heart_ml"] = hrt.sum() * vml
    rows = np.where((A_full[:, :, hb] > -300).any(0))[0]
    r["ap_mm"] = float(np.ptp(rows) * py) if len(rows) else np.nan
    colsb = np.where((A_full[:, :, hb] > -300).any(1))[0]
    r["lr_mm"] = float(np.ptp(colsb) * px) if len(colsb) else np.nan
    r["sto_above_hb_per_heart"] = r["sto_above_hb_ml"] / r["heart_ml"] if r["heart_ml"] > 0 else np.nan
    r["t_s"] = time.time() - t0
    return r


def init(all5, masks, md5f):
    pass  # launcher already runs under nice -n 10 (a second os.nice(10) gave nice 19 = CPU-starved on the loaded box)
    os.environ["OMP_NUM_THREADS"] = "2"
    sys.path.insert(0, os.path.join(all5, "src"))
    G["all5"] = all5; G["masks"] = masks
    dd = {}
    for f in md5f.split(","):           # later files override (nano5 < redo < rerun)
        for ln in open(f):
            h, p = ln.split()
            if p.startswith("masks/"):
                dd[os.path.basename(p)[:-7]] = h
    G["md5"] = dd


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids"); ap.add_argument("--all5"); ap.add_argument("--masks"); ap.add_argument("--md5")
    ap.add_argument("--out"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    if a.limit:
        ids = ids[:a.limit]
    t = time.time(); out = []
    with Pool(a.workers, initializer=init, initargs=(a.all5, a.masks, a.md5)) as p:
        for i, r in enumerate(p.imap_unordered(feats, ids, chunksize=4)):
            out.append(r)
            if (i + 1) % 500 == 0:
                print(i + 1, f"{time.time() - t:.0f}s", flush=True)
                pd.DataFrame(out).set_index("volume").to_pickle(a.out + ".part")
    Q = pd.DataFrame(out).set_index("volume")
    Q.to_pickle(a.out)
    ne = Q["err"].notna().sum() if "err" in Q else 0
    print("done", len(Q), "err", ne, Q["err"].value_counts().head(5).to_dict() if "err" in Q else "",
          f"{time.time() - t:.0f}s wall", f"{Q['t_s'].mean():.2f} s/case/worker" if "t_s" in Q else "", flush=True)
