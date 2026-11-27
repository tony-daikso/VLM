"""VERBATIM copies (no edits) for q5p_quant.py:
  airway_stats/_cdt_mm/_skel_stats/_outer_r  <- airway_emb_5mm/src/ae5_quant.py lines 20-166 (itself verbatim extract_nod.py)
  hist_stats/densitometry                     <- airway_emb_5mm/src/ae5_prep.py lines 46-121
  bin_inplane/load_vol5                       <- all5mm/src/a5_prep.py lines 96-137"""
import os
import numpy as np
RS = 1.5
VS = (0.703125, 0.703125, 1.0)
LOB = ["LUL", "LLL", "RUL", "RML", "RLL"]
REG = ["lung", "left", "right", "upper", "lower", "LUL", "LLL", "RUL", "RML", "RLL", "zlow", "zmid", "zup",
       "L_zlow", "L_zmid", "L_zup", "R_zlow", "R_zmid", "R_zup"]
ST = ["vol_ml", "mean", "sd", "laa950", "laa856", "haa", "dense250", "p15", "p50", "p85", "p95"]
_G = {}


# ------------------------------------------------------------------ VERBATIM from nodule_feats/src/extract_nod.py
def _cdt_mm(m, zv):
    """fast approximate EDT (mm): mean of chessboard and taxicab chamfer distances x geometric-mean voxel size
    (40x faster than scipy EDT; r=.89 with EDT at airway skeleton points)."""
    from scipy import ndimage as ndi
    c1 = ndi.distance_transform_cdt(m, metric="chessboard")
    c2 = ndi.distance_transform_cdt(m, metric="taxicab")
    return (c1 + c2) * (0.5 * float(np.prod(zv)) ** (1 / 3))


def _skel_stats(mask, zv):
    """skeleton of a boolean mask: coords (vox), neighbour count, EDT radius (mm) at skeleton."""
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize
    if mask.sum() < 20:
        return None
    nz = np.nonzero(mask)
    bb = tuple(slice(max(int(w.min()) - 1, 0), int(w.max()) + 2) for w in nz)
    m = mask[bb]
    sk = skeletonize(m).astype(bool)
    nb = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3, 3), np.uint8), mode="constant") - 1
    edt = _cdt_mm(m, zv)
    co = np.argwhere(sk)
    off = np.array([s.start for s in bb])
    return dict(co=co + off, nb=nb[sk], r=edt[sk], bb=bb, sk=sk, off=off)


def airway_stats(segv, lobev, xv, lobe15, zv):
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    vml = float(np.prod(zv)) / 1000
    lung = lobev > 0
    lum, wall, art, vein = segv == 1, segv == 2, segv == 3, segv == 4
    o = {}
    for m, nm in [(lum, "aw"), (wall, "awwall"), (art, "art"), (vein, "vein")]:
        o[f"{nm}_ml"] = float(m.sum()) * vml
        o[f"{nm}_inlung_ml"] = float((m & lung).sum()) * vml
    # distance to the lung surface on the 1.5 mm lobe grid, looked up for 0.7 mm voxels (same canonical crop, align_corners)
    d15 = ndi.distance_transform_edt(lobe15 > 0, sampling=(RS, RS, RS))
    scale = (np.array(lobe15.shape) - 1) / np.maximum(np.array(lobev.shape) - 1, 1)

    def dpl(co):
        j = np.clip(np.rint(co * scale).astype(int), 0, np.array(lobe15.shape) - 1)
        return d15[j[:, 0], j[:, 1], j[:, 2]]

    lv_co = np.argwhere(lung[::2, ::2, ::2]) * 2
    dl = dpl(lv_co)
    for mm in (10, 20, 30):
        o[f"shell{mm}_ml"] = float((dl <= mm).sum()) * vml * 8
    for m, nm in [(lum, "aw"), (wall, "awwall"), (art, "art")]:
        co = np.argwhere(m & lung)
        dd = dpl(co) if len(co) else np.zeros(0)
        for mm in (10, 20, 30):
            o[f"{nm}_shell{mm}_ml"] = float((dd <= mm).sum()) * vml
    for j, nm in enumerate(LOB, 1):
        m = lobev == j
        o[f"lobe_{nm}_ml"] = float(m.sum()) * vml
        o[f"aw_{nm}_ml"] = float((lum & m).sum()) * vml
        o[f"art_{nm}_ml"] = float((art & m).sum()) * vml
    # skeleton of intrapulmonary airway lumen and arteries
    sa = _skel_stats(lum & lung, zv)
    sr = _skel_stats(art & lung, zv)
    if sa is None:
        return o
    da = dpl(sa["co"])
    o["aw_skel_n"] = int(len(sa["co"]))
    br = sa["nb"] >= 3
    ep = sa["nb"] == 1
    # branch points: cluster adjacent branch voxels
    bm = np.zeros(sa["sk"].shape, bool)
    bm[tuple((sa["co"][br] - sa["off"]).T)] = True
    _, nbr = ndi.label(bm, structure=np.ones((3, 3, 3), bool))
    o["aw_branch_n"] = int(nbr)
    o["aw_end_n"] = int(ep.sum())
    for mm in (10, 20, 30):
        o[f"aw_skel_shell{mm}_n"] = int((da <= mm).sum())
        o[f"aw_end_shell{mm}_n"] = int((ep & (da <= mm)).sum())
        o[f"aw_branch_shell{mm}_n"] = int((br & (da <= mm)).sum())
    # lumen and outer (lumen + wall) radius along the airway skeleton
    ow = _outer_r(lum, wall, sa, zv)
    lr = sa["r"]
    dlum, dout = 2 * lr, 2 * ow
    wt = np.maximum(ow - lr, 0)
    for nm, sel in [("all", np.ones(len(lr), bool)), ("p30", da <= 30), ("p20", da <= 20)]:
        if sel.sum() >= 5:
            o[f"aw_dlum_med_{nm}"] = float(np.median(dlum[sel]))
            o[f"aw_dlum_p90_{nm}"] = float(np.percentile(dlum[sel], 90))
            o[f"aw_wt_med_{nm}"] = float(np.median(wt[sel]))
            o[f"aw_wt_p90_{nm}"] = float(np.percentile(wt[sel], 90))
            o[f"aw_wtr_med_{nm}"] = float(np.median(wt[sel] / np.maximum(dout[sel], 1e-3)))
    if sr is not None:
        o["art_skel_n"] = int(len(sr["co"]))
        tree = cKDTree(sr["co"] * np.array(zv))
        q = dlum >= 1.4
        if q.sum() >= 5:
            dist, ix = tree.query(sa["co"][q] * np.array(zv), distance_upper_bound=6.0)
            okk = np.isfinite(dist)
            if okk.sum() >= 5:
                dart = 2 * sr["r"][ix[okk]]
                bai = dlum[q][okk] / np.maximum(dart, 0.7)
                bao = dout[q][okk] / np.maximum(dart, 0.7)
                dq = da[q][okk]
                o["ba_n"] = int(okk.sum())
                for nm, sel in [("all", np.ones(len(bai), bool)), ("p30", dq <= 30)]:
                    if sel.sum() >= 5:
                        o[f"ba_in_med_{nm}"] = float(np.median(bai[sel]))
                        o[f"ba_in_p90_{nm}"] = float(np.percentile(bai[sel], 90))
                        o[f"ba_in_gt1_{nm}"] = float((bai[sel] > 1).mean())
                        o[f"ba_in_gt15_{nm}"] = float((bai[sel] > 1.5).mean())
                        o[f"ba_out_med_{nm}"] = float(np.median(bao[sel]))
                        o[f"ba_out_gt1_{nm}"] = float((bao[sel] > 1).mean())
                        o[f"ba_in_gt1_n_{nm}"] = int((bai[sel] > 1).sum())
    # peri-bronchial rings: 1st and 2nd voxel shell outside the lumen (in lung, excluding vessels)
    nz = np.nonzero(lum & lung)
    bb = tuple(slice(max(int(w.min()) - 3, 0), int(w.max()) + 4) for w in nz)
    L = (lum & lung)[bb]
    d1 = ndi.binary_dilation(L)
    d2 = ndi.binary_dilation(d1)
    excl = ~(art | vein)[bb] & lung[bb] & ~lum[bb]
    xb = xv[bb].astype(np.float32)
    r1, r2 = d1 & ~L & excl, d2 & ~d1 & excl
    if r1.sum() > 20 and r2.sum() > 20:
        o["ring1_hu"], o["ring2_hu"] = float(xb[r1].mean()), float(xb[r2].mean())
        o["ring1_p75"] = float(np.percentile(xb[r1], 75))
    wl = (wall & lung)[bb]
    if wl.sum() > 20:
        o["wall_hu"] = float(xb[wl].mean())
    return o


def _outer_r(lum, wall, sa, zv):
    from scipy import ndimage as ndi
    bb = sa["bb"]
    m = (lum | wall)[bb]
    edt = _cdt_mm(m, zv)
    c = sa["co"] - sa["off"]
    return edt[c[:, 0], c[:, 1], c[:, 2]]

HMIN, HMAX = -1100, 500   # = extract_nod
NB = HMAX - HMIN + 1
TRACHEA = 16
_G = {}


# ------------------------------------------------------------------ det5mm 5 mm simulation (VERBATIM copy of
# /media/daikso/Tony/CT-rate/owl18/det5mm/src/ne_stage2_copy.py thick_slab, md5 of that file be36439556a949cf5250d5c6e310409b)
def thick_slab(x, sp=1.5, T=5.0, fine=0.5):
    """x (z,y,x) at sp mm -> 5 mm boxcar slabs (spacing = thickness = T) -> back to sp (scipy zoom order 1) on x's grid."""
    import torch
    import torch.nn.functional as F
    from scipy import ndimage as ndi
    n = x.shape[0]
    k = int(round(T / fine))
    nf = int(round(n * sp / fine))
    t = torch.from_numpy(x.astype(np.float32))
    Y, X = t.shape[1:]
    f = F.interpolate(t.permute(1, 2, 0).reshape(1, Y * X, n), size=nf, mode="linear", align_corners=False)[0]
    f = f.reshape(Y, X, nf).permute(2, 0, 1)
    ns = int(np.ceil(nf / k))
    if ns * k > nf:      # edge-replicate the last partial slab
        f = torch.cat([f, f[-1:].expand(ns * k - nf, *f.shape[1:])], 0)
    slab = f.reshape(ns, k, *f.shape[1:]).mean(1).numpy()
    nb = int(round(ns * T / sp))
    back = ndi.zoom(slab, (nb / ns, 1, 1), order=1, mode="nearest", grid_mode=True)
    if back.shape[0] < n:
        back = np.concatenate([back, np.repeat(back[-1:], n - back.shape[0], 0)], 0)
    return np.rint(back[:n]).astype(np.int32), slab


# ------------------------------------------------------------------ densitometry (copied from nodule_feats/src/extract_nod.py)
def hist_stats(h, vox_ml):
    n = int(h.sum())
    if n < 50:
        return dict(vol_ml=n * vox_ml, n=n)
    hu = np.arange(HMIN, HMAX + 1, dtype=np.float64)
    mean = float((h * hu).sum() / n)
    sd = float(np.sqrt(max((h * (hu - mean) ** 2).sum() / n, 0)))
    c = np.cumsum(h) / n
    pc = lambda q: float(hu[min(np.searchsorted(c, q), NB - 1)])
    fr = lambda lo, hi: float(h[(hu >= lo) & (hu <= hi)].sum() / n)
    return dict(vol_ml=n * vox_ml, n=n, mean=mean, sd=sd, laa950=fr(-5000, -951), laa910=fr(-5000, -911), laa856=fr(-5000, -857),
                haa=fr(-600, -250), dense250=fr(-249, 5000), p5=pc(.05), p15=pc(.15), p50=pc(.5), p85=pc(.85), p95=pc(.95))


def densitometry(hu, lab, affine, zooms):
    vox_ml = float(np.prod(zooms)) / 1000.0
    dens = {"zooms": [float(z) for z in zooms], "shape": list(hu.shape)}
    lung = (lab >= 10) & (lab <= 14)
    nz = np.nonzero(lung | (lab == TRACHEA))
    bb = tuple(slice(int(w.min()), int(w.max()) + 1) for w in nz)
    lb, hb = lab[bb], hu[bb]
    sel = (lb >= 10) & (lb <= 14)
    hv = np.clip(hb[sel], HMIN, HMAX).astype(np.int64) - HMIN
    code = (lb[sel].astype(np.int64) - 10) * NB + hv
    H = np.bincount(code, minlength=5 * NB).reshape(5, NB)
    grp = {"lung": [0, 1, 2, 3, 4], "LUL": [0], "LLL": [1], "RUL": [2], "RML": [3], "RLL": [4],
           "left": [0, 1], "right": [2, 3, 4], "upper": [0, 2], "lower": [1, 4]}
    for g, rr in grp.items():
        dens[g] = hist_stats(H[rr].sum(0), vox_ml)
    ax = int(np.argmax(np.abs(affine[2, :3])))
    zi = np.nonzero(sel)[ax] + bb[ax].start
    z0, z1 = zi.min(), zi.max()
    zone = np.minimum(((zi - z0) * 3) // max(z1 - z0 + 1, 1), 2)
    if affine[2, ax] < 0:
        zone = 2 - zone
    side = np.where(lb[sel] <= 11, 0, 1)
    Hz = np.bincount(zone * NB + hv, minlength=3 * NB).reshape(3, NB)
    Hzs = np.bincount((side * 3 + zone) * NB + hv, minlength=6 * NB).reshape(6, NB)
    for j, nm in enumerate(["zlow", "zmid", "zup"]):
        dens[nm] = hist_stats(Hz[j], vox_ml)
        dens["L_" + nm] = hist_stats(Hzs[j], vox_ml)
        dens["R_" + nm] = hist_stats(Hzs[3 + j], vox_ml)
    return dens

BIN_BELOW_MM = 0.6      # in-plane pixels finer than this are 2x2 box-averaged (1024^2 / fine 768^2 -> ~0.7-0.9 mm)


def bin_inplane(h, aff):
    """2x2 in-plane box average when the pixel is < BIN_BELOW_MM (a 5 mm clinical reconstruction is 512^2 at ~0.6-0.9 mm;
    every model resamples to >= 1 mm in-plane anyway).  Odd last row/column dropped.  Applied ONCE per case: a5_prep bins before
    saving; load_vol5 bins only legacy (unbinned) files (11-20 fix: 133 cases with native pixels < 0.3 mm had been binned twice).
    Disabled with A5_INPLANE_BIN=0."""
    px = np.sqrt((np.asarray(aff)[:3, :2] ** 2).sum(0))
    if os.environ.get("A5_INPLANE_BIN", "1") == "0" or px.max() >= BIN_BELOW_MM:
        return h, aff
    X, Y = (h.shape[0] // 2) * 2, (h.shape[1] // 2) * 2
    v = h[:X, :Y].astype(np.float32).reshape(X // 2, 2, Y // 2, 2, h.shape[2]).mean((1, 3))
    a2 = np.array(aff, float).copy()
    a2[:3, 3] = (aff @ np.array([0.5, 0.5, 0.0, 1.0]))[:3]
    a2[:3, :2] = aff[:3, :2] * 2
    return np.clip(np.rint(v), -32768, 32767).astype(np.int16), a2


def load_vol5(path):
    """-> nib.Nifti1Image (int16, slab affine) from vol5/<id>.npz (or a legacy .nii.gz)."""
    import nibabel as nib
    path = str(path)
    if path.endswith(".nii.gz"):
        im = nib.load(path)
        h, aff = np.asarray(im.dataobj).astype(np.int16), im.affine
    else:
        import blosc2
        z = np.load(path)
        h, aff = blosc2.unpack_array2(z["hu"].tobytes()), z["affine"]
        px = np.sqrt((np.asarray(aff)[:3, :2] ** 2).sum(0)).max()
        if px > 1.5 * float(np.max(z["native_zooms"][:2])):      # already binned by a5_prep (fix 11-20: no second bin)
            img = nib.Nifti1Image(h, aff)
            img.set_qform(aff, code=1)
            img.set_sform(aff, code=1)
            return img
    h, aff = bin_inplane(h, aff)
    img = nib.Nifti1Image(h, aff)
    img.set_qform(aff, code=1)
    img.set_sform(aff, code=1)
    return img

