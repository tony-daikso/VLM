#!/usr/bin/env python3
"""H_trunk agent C: per-case features from TotalSegmentator `trunk_cavities` + 5 mm TS `total` masks (SIMULATED 5 mm only).

Inputs (5 mm lineage only)
  trunk : H_trunk/masks/<id>.nii.gz  (TS trunk_cavities, run on the all5mm vol5 image; multilabel, labels read from
          totalsegmentator.map_to_binary.class_map["trunk_cavities"]); a per-class directory <id>/<name>.nii.gz is accepted too.
  total : all5mm/features/masks/<id>.nii.gz (TS total fast on the vol5 image; labels from class_map["total"]).
  Never read: owl18/masks (thin TS), ctrate_radar.h5, ft_cache, raw thin NIfTI, hiatal_hernia_analysis.
Both masks are canonicalised (RAS, axis 2 = superior).  If the trunk grid differs from the total grid it is resampled
(nearest) onto the total grid and q_resampled=1.

Definitions
  thorU = thoracic_cavity | pericardium | mediastinum ("above the diaphragm");  abd = abdominal_cavity.
  Column junction J(x,y) (index units, continuous; slab k spans k-.5..k+.5): in columns holding both thorU and abd,
    J = (highest abd slab + lowest thorU slab)/2  (= the shared slab face when they touch). Columns without both are filled
    with the nearest direct column (EDT) -> J_fill.  J_s = J_fill median-filtered over ~45 mm (removes a local hiatal bulge).
  Local junction at the oesophagus: centroid of the lowest oesophagus slab; median of direct J within 15 mm (30 mm fallback).
  Heights in mm = index difference x dz (dz = slab spacing, recorded); positive = above the junction.
Optional --img DIR[,DIR]: 5 mm vol5 images -> HU features in the 0-50 mm band above the junction (hb_air / hb_soft).
usage: h_c_feat.py --ids FILE --trunk DIR --total DIR --out CSV [--img DIRS] [--workers 4]"""
import argparse, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd

G = {}


def labmaps():
    from totalsegmentator.map_to_binary import class_map
    tc = {v: k for k, v in class_map["trunk_cavities"].items()}
    tt = {v: k for k, v in class_map["total"].items()}
    return tc, tt


def load_trunk(d, cid, tc):
    import nibabel as nib
    p = os.path.join(d, cid + ".nii.gz")
    if os.path.exists(p):
        return nib.as_closest_canonical(nib.load(p))
    q = os.path.join(d, cid)
    if os.path.isdir(q):                       # per-class files
        ims = {n: nib.as_closest_canonical(nib.load(os.path.join(q, n + ".nii.gz"))) for n in tc}
        ref = next(iter(ims.values())); out = np.zeros(ref.shape, np.uint8)
        for n, im in ims.items():
            out[np.asarray(im.dataobj) > 0] = tc[n]
        return nib.Nifti1Image(out, ref.affine)
    return None


def to_grid(src, ref):
    """nearest resample of src (label image) onto ref grid."""
    from scipy.ndimage import map_coordinates
    A = np.linalg.inv(src.affine) @ ref.affine
    ii = np.indices(ref.shape, dtype=np.float32).reshape(3, -1)
    c = A[:3, :3] @ ii + A[:3, 3:4]
    return map_coordinates(np.asarray(src.dataobj), c, order=0, mode="constant", cval=0).reshape(ref.shape).astype(np.uint8)


def col_lowest(m):
    """lowest z index with m True per column, -1 if none."""
    any_ = m.any(2); lo = m.argmax(2)
    return np.where(any_, lo, -1)


def col_highest(m):
    nz = m.shape[2]; any_ = m.any(2); hi = nz - 1 - m[:, :, ::-1].argmax(2)
    return np.where(any_, hi, -1)


def junction(thorU, abd, px, f=4, win_mm=45.0):
    """column junction maps (index units). J: direct (nan elsewhere); Jf: EDT-filled; Js: Jf median-filtered over win_mm."""
    from scipy.ndimage import distance_transform_edt, median_filter
    tlo = col_lowest(thorU); ahi = col_highest(abd)
    both = (tlo >= 0) & (ahi >= 0)
    J = np.full(tlo.shape, np.nan, np.float32)
    J[both] = (ahi[both] + tlo[both]) / 2.0
    out = {"J": J, "both": both, "overlap": int((both & (ahi >= tlo)).sum()), "Jf": None, "Js": None}
    if both.sum() < 50:
        return out
    _, (ix, iy) = distance_transform_edt(~both, return_indices=True)
    Jf = J[ix, iy]
    k = max(3, int(round(win_mm / (px * f))) | 1)
    Js = median_filter(Jf[::f, ::f], size=k, mode="nearest")
    Js = np.kron(Js, np.ones((f, f), np.float32))[:Jf.shape[0], :Jf.shape[1]]
    if Js.shape != Jf.shape:
        Js = np.pad(Js, ((0, Jf.shape[0] - Js.shape[0]), (0, Jf.shape[1] - Js.shape[1])), mode="edge")
    out["Jf"], out["Js"] = Jf, Js
    return out


def load_pair(cid, trunk_dir, total_dir, tc):
    """-> (T uint8 on total grid, M uint8, total nib image, resampled flag) or None."""
    import nibabel as nib
    mp = os.path.join(total_dir, cid + ".nii.gz")
    if not os.path.exists(mp):
        return None
    T_img = load_trunk(trunk_dir, cid, tc)
    if T_img is None:
        return None
    M_img = nib.as_closest_canonical(nib.load(mp))
    M = np.asarray(M_img.dataobj).astype(np.uint8)
    same = T_img.shape == M_img.shape and np.allclose(T_img.affine, M_img.affine, atol=1e-2)
    T = np.asarray(T_img.dataobj).astype(np.uint8) if same else to_grid(T_img, M_img)
    return T, M, M_img, T_img, not same


def load_img(dirs, cid, M_img):
    """5 mm vol5 image (all5mm a5_prep.load_vol5) on the total-mask grid, float32 HU; None if absent."""
    import nibabel as nib
    sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/all5mm/src")
    from a5_prep import load_vol5
    ip = None
    for d in dirs.split(","):
        for ext in (".npz", ".nii.gz"):
            if os.path.exists(os.path.join(d, cid + ext)):
                ip = os.path.join(d, cid + ext); break
        if ip:
            break
    if ip is None:
        return None
    im = nib.as_closest_canonical(load_vol5(ip))
    I = np.asarray(im.dataobj).astype(np.float32)
    if I.shape != M_img.shape or not np.allclose(im.affine, M_img.affine, atol=1e-2):
        from scipy.ndimage import map_coordinates
        A = np.linalg.inv(im.affine) @ M_img.affine
        ii = np.indices(M_img.shape, dtype=np.float32).reshape(3, -1)
        I = map_coordinates(I, A[:3, :3] @ ii + A[:3, 3:4], order=1, cval=-1000).reshape(M_img.shape)
    return I


def feats(cid):
    try:
        return _feats(cid)
    except Exception as e:
        return {"case_id": cid, "err": "x:" + repr(e)[:200]}


def _feats(cid):
    t0 = time.time()
    tc, tt = G["tc"], G["tt"]
    r = {"case_id": cid}
    L = load_pair(cid, G["trunk"], G["total"], tc)
    if L is None:
        r["err"] = "missing mask"; return r
    T, M, M_img, T_img, rs = L
    r["q_resampled"] = int(rs)
    sp = np.sqrt((M_img.affine[:3, :3] ** 2).sum(0)); px, py, dz = map(float, sp)
    r["dz_mm"] = dz; r["px_mm"] = px; r["nz"] = M.shape[2]; r["trunk_dz_mm"] = float(T_img.header.get_zooms()[2])
    pa = px * py; vml = pa * dz / 1000.0
    abd = T == tc["abdominal_cavity"]; thor = T == tc["thoracic_cavity"]
    peri = T == tc["pericardium"]; med = T == tc["mediastinum"]
    thorU = thor | peri | med
    sto = M == tt["stomach"]; eso = M == tt["esophagus"]
    for nm, m in (("abd", abd), ("thor", thor), ("peri", peri), ("med", med)):
        r[f"{nm}_ml"] = m.sum() * vml
    r["sto_ml"] = sto.sum() * vml; r["eso_ml"] = eso.sum() * vml
    r["q_thor_empty"] = int(thorU.sum() * vml < 50); r["q_abd_empty"] = int(abd.sum() * vml < 50)
    r["q_sto"] = int(sto.any()); r["q_eso"] = int(eso.any())
    # ---- overlap volumes
    ns = max(sto.sum(), 1)
    r["sto_in_thor_ml"] = (sto & thor).sum() * vml
    r["sto_in_thorU_ml"] = (sto & thorU).sum() * vml
    r["sto_in_med_ml"] = (sto & med).sum() * vml
    r["sto_in_abd_ml"] = (sto & abd).sum() * vml
    r["sto_in_thor_frac"] = (sto & thor).sum() / ns if sto.any() else np.nan
    r["sto_in_thorU_frac"] = (sto & thorU).sum() / ns if sto.any() else np.nan
    r["sto_unlab_frac"] = (sto & (T == 0)).sum() / ns if sto.any() else np.nan
    r["eso_in_abd_ml"] = (eso & abd).sum() * vml
    r["eso_in_med_frac"] = (eso & med).sum() / max(eso.sum(), 1) if eso.any() else np.nan
    # trunk coverage of the stomach z-range
    zst = np.where(sto.any((0, 1)))[0]; ztr = np.where((T > 0).any((0, 1)))[0]
    if len(zst):
        r["q_sto_slab_cov"] = float(np.isin(zst, ztr).mean())
        r["q_sto_below_trunk"] = int(len(ztr) == 0 or zst.min() < ztr.min())
    else:
        r["q_sto_slab_cov"] = np.nan; r["q_sto_below_trunk"] = np.nan
    # ---- column junction
    JJ = junction(thorU, abd, px)
    J, both, Jf, Js = JJ["J"], JJ["both"], JJ["Jf"], JJ["Js"]
    body = (T > 0).any(2)
    r["q_direct_frac"] = both.sum() / max(body.sum(), 1)
    r["q_overlap_frac"] = JJ["overlap"] / max(both.sum(), 1)
    if Jf is None:
        r["q_junc_any"] = 0; r["err"] = "no junction"; r["sec"] = time.time() - t0; return r
    r["q_junc_any"] = 1
    # global junction summaries (direct columns)
    Jd_mm = J[both] * dz
    r["junc_iqr_mm"] = float(np.subtract(*np.percentile(Jd_mm, [75, 25])))
    # ---- local junction at the distal oesophagus
    ze = np.where(eso.any((0, 1)))[0]
    r["q_junc_local"] = 0
    if len(ze):
        eb = int(ze.min()); xs, ys = np.where(eso[:, :, eb]); cx, cy = xs.mean(), ys.mean()
        r["eso_bot_x"] = float(cx); r["eso_bot_y"] = float(cy); r["eso_bot_k"] = eb
        gx, gy = np.indices(J.shape)
        d2 = ((gx - cx) * px) ** 2 + ((gy - cy) * py) ** 2
        Jloc = np.nan
        for rad in (15.0, 30.0):
            sel = both & (d2 <= rad ** 2)
            if sel.sum() >= 5:
                Jloc = float(np.median(J[sel])); r["junc_local_rad_mm"] = rad
                r["junc_local_spread_mm"] = float(np.subtract(*np.percentile(J[sel], [90, 10]))) * dz
                break
        icx, icy = int(round(cx)), int(round(cy))
        r["junc_s_at_eso_k"] = float(Js[icx, icy])
        if not np.isnan(Jloc):
            r["q_junc_local"] = 1; r["junc_local_k"] = Jloc
            r["eso_bot_rel_junc_mm"] = (eb - Jloc) * dz
            r["eso_bot_rel_junc_s_mm"] = (eb - Js[icx, icy]) * dz
            r["junc_local_minus_s_mm"] = (Jloc - Js[icx, icy]) * dz      # local bulge of the junction at the hiatus
            if sto.any():
                r["sto_top_rel_junc_local_mm"] = (int(zst.max()) - Jloc) * dz
        # oesophagus length above the local junction (bottom part only) -- vertical extent
    # ---- stomach vs column-wise junction
    if sto.any():
        sx, sy, sz = np.where(sto)
        h = sz - Jf[sx, sy]; hs = sz - Js[sx, sy]
        r["sto_top_rel_J_mm"] = float(h.max()) * dz
        r["sto_top_rel_Js_mm"] = float(hs.max()) * dz
        ab = h > 0; abs_ = hs > 0
        r["sto_above_J_ml"] = ab.sum() * vml; r["sto_above_J_frac"] = ab.mean()
        r["sto_above_Js_ml"] = abs_.sum() * vml; r["sto_above_Js_frac"] = abs_.mean()
        r["sto_above_J5_ml"] = (h > 1).sum() * vml         # > one slab above
        a1 = np.bincount(sz[ab], minlength=M.shape[2]) * pa
        a2 = np.bincount(sz[abs_], minlength=M.shape[2]) * pa
        r["sto_above_J_maxcsa_mm2"] = float(a1.max()); r["sto_above_Js_maxcsa_mm2"] = float(a2.max())
        a3 = np.bincount(np.where(sto & thorU)[2], minlength=M.shape[2]) * pa
        r["sto_thorU_maxcsa_mm2"] = float(a3.max())
        r["q_sto_direct_frac"] = both[sx, sy].mean()
    # ---- band 0-50 mm above the smoothed junction, within 60 mm (xy) of the lowest oesophagus slab centroid:
    #      catches a herniated stomach that TS `total` does not call stomach (unlabelled tissue / gas above the diaphragm)
    if "eso_bot_x" in r:
        gx, gy = np.indices(Js.shape)
        near = ((gx - r["eso_bot_x"]) * px) ** 2 + ((gy - r["eso_bot_y"]) * py) ** 2 <= 60.0 ** 2
        x0, x1 = np.where(near.any(1))[0][[0, -1]]; y0, y1 = np.where(near.any(0))[0][[0, -1]]
        cs = (slice(x0, x1 + 1), slice(y0, y1 + 1))
        rel = np.arange(M.shape[2], dtype=np.float32)[None, None, :] - Js[cs][:, :, None]
        band = (rel > 0) & (rel <= 50.0 / dz) & near[cs][:, :, None]
        above = (rel > 0) & near[cs][:, :, None]
        Tc, Mc = T[cs], M[cs]
        thU = np.isin(Tc, [tc["thoracic_cavity"], tc["pericardium"], tc["mediastinum"]])
        unl = Mc == 0
        r["hb_med_ml"] = (band & (Tc == tc["mediastinum"])).sum() * vml
        r["hb_unl_ml"] = (band & thU & unl).sum() * vml
        r["hb_medunl_ml"] = (band & (Tc == tc["mediastinum"]) & unl).sum() * vml
        r["hb_abd_ml"] = (above & (Tc == tc["abdominal_cavity"])).sum() * vml   # abdominal cavity bulging above J_s
        if G.get("img"):
            I = load_img(G["img"], cid, M_img)
            if I is not None:
                Ic = I[cs]
                r["hb_air_ml"] = (band & thU & (unl | (Mc == tt["stomach"])) & (Ic < -500)).sum() * vml
                r["hb_soft_unl_ml"] = (band & thU & unl & (Ic > -100) & (Ic < 200)).sum() * vml
                r["hb_air_any_ml"] = (band & thU & ~np.isin(Mc, G["lung"]) & (Ic < -500)).sum() * vml
                r["q_img"] = 1
            else:
                r["q_img"] = 0
    r["sec"] = time.time() - t0
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids"); ap.add_argument("--trunk"); ap.add_argument("--total"); ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--img", default="")
    a = ap.parse_args()
    ids = [l.strip().split(",")[0] for l in open(a.ids) if l.strip() and not l.startswith("case_id")]
    tc, tt = labmaps()
    G.update(trunk=a.trunk, total=a.total, tc=tc, tt=tt, img=a.img,
             lung=[v for k, v in tt.items() if k.startswith("lung_")])
    os.nice(10)
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(a.workers) as p:
        rows = p.map(feats, ids, chunksize=1)
    D = pd.DataFrame(rows).set_index("case_id")
    D.to_csv(a.out)
    print(f"{len(D)} cases, err={D['err'].notna().sum() if 'err' in D else 0}, {time.time()-t0:.0f}s", flush=True)
    if "err" in D:
        print(D["err"].value_counts().to_string())


if __name__ == "__main__":
    main()
