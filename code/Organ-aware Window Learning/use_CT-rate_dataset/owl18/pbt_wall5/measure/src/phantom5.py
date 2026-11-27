"""pbt_wall5 phantom: the pbt_wall/measure/src/phantom.py tube phantom (build() copied, only change: airway direction given as an
angle from the cranio-caudal axis instead of the 3 named orientations; 0 deg = 'z', 45 = 'obl', 90 = 'inplane'), then
  arm "thinvs": thin phantom (native sp_xy x sp_z) -> trilinear to VS 0.703125 x 0.703125 x 1.0
  arm "5mm"   : thin phantom -> det5mm thick_slab (VERBATIM, 5 mm boxcar along z, slab spacing = thickness = 5 mm, phase set by
                cropping k leading native slices) -> trilinear to VS   (= airway_emb_5mm/src/ae5_prep.py order: slab on native z, then VS)
Masks = ground-truth lumen / wall / artery rasterised on the VS grid, capped at |along| <= 13 mm (as in phantom.py otherwise; segmentation degradation at 5 mm is NOT
modelled here -> see the real-data QC decomposition img5 / seg5).  The full wallmeas.measure_case chain runs (air = -1000).
Tables: tables/phantom5_runs.csv (one row per config x arm x phase).
usage: python phantom5.py [--workers 5] [--quick]"""
import argparse, itertools, os, sys, time
import numpy as np, pandas as pd
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wallmeas as W

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables")
HU_AIR, HU_WALL, HU_PAR, HU_ART = -1000.0, 40.0, -850.0, 40.0
F = 0.125
VS = (0.703125, 0.703125, 1.0)
CAP = 13.0     # mm, half-length of the masked tube (sections used: |along| <= 6 mm)


# ------------------------------------------------------------------ det5mm 5 mm simulation (VERBATIM copy of
# /media/daikso/Tony/CT-rate/owl18/det5mm/src/ne_stage2_copy.py thick_slab, md5 of that file be36439556a949cf5250d5c6e310409b,
# identical to airway_emb_5mm/src/ae5_prep.py thick_slab)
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


def tube_dist(pts, d):
    return np.linalg.norm(pts - (pts @ d)[..., None] * d, axis=-1)


def build(Ri, WT, sp_xy, sp_z, sig, sharp, ang, seed=0, art=True, c0=(0.0, 0.0, 0.0)):
    """= phantom.build (copied); ang = angle (deg) between the airway and the z (cranio-caudal) axis, tilted in x-z.
    Noise is added AFTER the slab in this version (see run_cfg) so that 5 mm averaging does not also lower the noise."""
    Ro = Ri + WT
    Ra = max(1.0, 0.9 * Ri + 0.3)
    gap = 0.3
    half = Ro + 2 * Ra + gap + 6.0
    L = 24.0
    a = np.deg2rad(ang)
    d = np.array([np.sin(a), 0, np.cos(a)])
    d = d / np.linalg.norm(d)
    u, v = W.plane_basis(d)
    aoff = (Ro + gap + Ra) * u
    ext = np.array([half, half, half])
    ext = np.maximum(ext, np.abs(d) * L / 2 + 3)
    ext[2] += 6.0            # extra z room: 5 mm slabs + phase crop
    ax = [np.arange(-e, e + F / 2, F) for e in ext]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).astype(np.float32)
    c0 = np.asarray(c0, np.float32)
    r = tube_dist(P - c0, d)
    vol = np.full(r.shape, HU_PAR, np.float32)
    vol[r <= Ro] = HU_WALL
    vol[r <= Ri] = HU_AIR
    if art:
        ra = tube_dist(P - c0 - aoff, d)
        vol[ra <= Ra] = HU_ART
    del P
    sz = 0.4 / F
    if sharp:
        g1 = ndi.gaussian_filter(vol, (sig / F, sig / F, sz)); g2 = ndi.gaussian_filter(vol, (2 * sig / F, 2 * sig / F, sz))
        vol = 1.3 * g1 - 0.3 * g2
    else:
        vol = ndi.gaussian_filter(vol, (sig / F, sig / F, sz))
    vol = ndi.uniform_filter(vol, (max(1, int(round(sp_xy / F))),) * 2 + (max(1, int(round(sp_z / F))),))
    tax = [np.arange(-e + 1, e - 1, s) for e, s in zip(ext, (sp_xy, sp_xy, sp_z))]
    T = np.stack(np.meshgrid(*tax, indexing="ij"), -1)
    idx = (T + ext) / F
    hu = ndi.map_coordinates(vol, idx.reshape(-1, 3).T, order=1).reshape(T.shape[:3]).astype(np.float32)
    origin = np.array([t[0] for t in tax])
    return hu, origin, Ra, d, aoff, Ri, Ro


def to_vs(hu, origin, sp):
    """trilinear (align_corners=True semantics: corner voxels kept) to the VS grid, like ae_prep.resample_vs."""
    shp = tuple(int(round(s * a / b)) for s, a, b in zip(hu.shape, sp, VS))
    co = [np.linspace(0, n - 1, m) for n, m in zip(hu.shape, shp)]
    eff = np.array([(n - 1) * a / max(m - 1, 1) for n, a, m in zip(hu.shape, sp, shp)])
    G = np.stack(np.meshgrid(*co, indexing="ij"), 0).reshape(3, -1)
    out = ndi.map_coordinates(hu, G, order=1, mode="nearest").reshape(shp).astype(np.float32)
    A = np.diag(list(eff) + [1.0]); A[:3, 3] = origin
    return out, A


def masks_on(A, shp, d, aoff, Ri, Ro, art=True, c0=(0.0, 0.0, 0.0)):
    ax = [A[i, 3] + np.arange(n) * A[i, i] for i, n in enumerate(shp)]
    M = np.stack(np.meshgrid(*ax, indexing="ij"), -1) - np.asarray(c0)
    rm = tube_dist(M, d)
    cap = np.abs(M @ d) <= CAP          # tube mask ends inside the box (skimage Lee thinning can erase a prism that runs
    seg = np.zeros(shp, np.uint8)       # through both box faces -> 'no skeleton'; real airways never touch the volume edge)
    seg[(rm <= Ro) & cap] = W.LAB_WALL
    seg[(rm <= Ri) & cap] = W.LAB_LUMEN
    if art:
        seg[(tube_dist(M - aoff, d) <= max(1.0, 0.9 * Ri + 0.3)) & cap] = W.LAB_ART
    return W.Grid(seg, A)


def measure(huv, A, d, aoff, Ri, Ro, seed, c0=(0.0, 0.0, 0.0)):
    huv = huv + np.random.default_rng(seed).normal(0, 15, huv.shape).astype(np.float32)
    seg = masks_on(A, huv.shape, d, aoff, Ri, Ro, c0=c0)
    xs, br, meta, tm = W.measure_case(W.Grid(huv, A), seg, air=-1000.0)
    X = pd.DataFrame({k: v for k, v in xs.items() if np.ndim(v) == 1})
    cen = np.stack([X.cx, X.cy, X.cz], 1)
    along = np.abs((cen - np.asarray(c0)) @ d)
    X = X[(along <= 6.0) & (X.fval >= 0.5)]
    o = dict(n=len(X), fval=float(X.fval.mean()) if len(X) else np.nan)
    for k in ["WT", "WTint", "Di", "Do", "WAp", "Pi", "mWT", "Da_mask", "Da_fwhm", "Pp", "Pk"]:
        o["m_" + k] = float(X[k].median()) if len(X) and k in X else np.nan
    return o


C0S = [(0.17, 0.29, 0.05), (0.31, 0.07, 0.11), (0.05, 0.41, 0.23), (0.0, 0.0, 0.0)]


def run_cfg(cfg):
    """skimage Lee thinning deletes some perfectly straight axis-aligned digital prisms entirely ('no skeleton'); the tube axis is
    therefore offset by a sub-voxel c0 (first of C0S for which the thin-VS arm skeletonises; the same c0 is used for all arms)."""
    Ri, WT, sp_xy, sp_z, sig, sharp, ang = cfg
    base = dict(Ri=Ri, WT=WT, sp_xy=sp_xy, sp_z=sp_z, sig=sig, sharp=sharp, ang=ang,
                true_Di=2 * Ri, true_WAp=100 * ((Ri + WT) ** 2 - Ri ** 2) / (Ri + WT) ** 2, true_Pi=2 * np.pi * Ri,
                true_Da=2 * max(1.0, 0.9 * Ri + 0.3))
    sp = (sp_xy, sp_xy, sp_z)
    for ci, c0 in enumerate(C0S):
        try:
            hu, origin, Ra, d, aoff, Ri_, Ro = build(Ri, WT, sp_xy, sp_z, sig, sharp, ang, c0=c0)
            huv, A = to_vs(np.ascontiguousarray(hu), origin, sp)
            o = measure(huv, A, d, aoff, Ri_, Ro, seed=int(ang * 7), c0=c0)
            break
        except Exception as e:
            o = None; err = repr(e)[:200]
    if o is None:
        return [dict(base, arm="thinvs", err=err)]
    rows = [dict(base, arm="thinvs", phase_mm=0.0, c0=ci, **o)]
    nph = 3
    for ph in [i * 5.0 / nph for i in range(nph)]:
        t = time.time()
        try:
            k = int(round(ph / sp_z))
            org = origin + np.array([0, 0, k * sp_z])
            x5, _ = thick_slab(np.ascontiguousarray(hu[:, :, k:].transpose(2, 1, 0)), float(sp_z), 5.0, 0.5)
            huv, A = to_vs(np.ascontiguousarray(x5.astype(np.float32).transpose(2, 1, 0)), org, sp)
            o = measure(huv, A, d, aoff, Ri_, Ro, seed=int(ang * 7 + k), c0=c0)
            rows.append(dict(base, arm="5mm", phase_mm=k * sp_z, c0=ci, sec_s=time.time() - t, **o))
        except Exception as e:
            rows.append(dict(base, arm="5mm", phase_mm=k * sp_z, c0=ci, err=repr(e)[:200]))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=5); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    assert a.workers <= 6
    os.nice(10)
    if a.quick:
        cfgs = [(1.75, 1.0, 0.75, 1.0, 0.45, False, ang) for ang in (0, 45, 90)]
    else:
        cfgs = list(itertools.product([1.0, 1.75, 3.0], [0.4, 0.7, 1.0, 1.5, 2.0], [0.4, 0.75], [1.0, 1.5], [0.35, 0.6],
                                      [False, True], [0, 30, 45, 60, 90]))
        cfgs = [c for c in cfgs if not (c[5] and c[4] > 0.4)]
    import multiprocessing as mp
    t0 = time.time()
    R = []
    with mp.get_context("fork").Pool(a.workers, maxtasksperchild=10) as pool:
        for i, rr in enumerate(pool.imap_unordered(run_cfg, cfgs, chunksize=1), 1):
            R += rr
            if i % 50 == 0:
                print(f"{i}/{len(cfgs)} {time.time() - t0:.0f}s", flush=True)
    D = pd.DataFrame(R)
    D.to_csv(os.path.join(OUT, "phantom5_runs_quick.csv" if a.quick else "phantom5_runs.csv"), index=False)
    print(D.drop(columns=[c for c in D if c.startswith("true")]).to_string(max_rows=40)); print("total s", round(time.time() - t0, 1))
