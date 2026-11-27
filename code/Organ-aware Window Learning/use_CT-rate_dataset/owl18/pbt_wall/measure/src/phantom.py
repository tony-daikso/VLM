"""Synthetic airway phantom: straight tube (air lumen radius Ri, wall WT) + a parallel touching artery, in parenchyma.
Built on a 0.125 mm grid, blurred by an in-plane PSF (Gaussian sigma, or a 'sharp' edge-enhancing PSF
1.3 G(s) - 0.3 G(2s), unit area) and a z PSF (slice-thickness box * Gaussian 0.4 mm), averaged over the target voxel
footprint, sampled on the target grid (+ 15 HU white noise).  Masks (lumen / wall / artery) are rasterised from the
ground truth on a 0.703x0.703x1.0 grid (TS lung_vessels plan spacing).  The full measure_case chain runs on it
(skeleton -> sections -> FWHM rays on the target-grid HU).  Writes measure/tables/phantom_runs.csv + phantom_bias.csv.
usage: python phantom.py [--workers 3]"""
import argparse, itertools, os, sys, time
import numpy as np, pandas as pd
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__))
import wallmeas as W

OUT = os.path.join(os.path.dirname(__file__), "..", "tables")
HU_AIR, HU_WALL, HU_PAR, HU_ART = -1000.0, 40.0, -850.0, 40.0
F = 0.125


def tube_dist(pts, d):
    """distance of points (...,3) from the line through 0 with direction d."""
    return np.linalg.norm(pts - (pts @ d)[..., None] * d, axis=-1)


def build(Ri, WT, sp_xy, sp_z, sig, sharp, orient, seed=0, art=True):
    Ro = Ri + WT
    Ra = max(1.0, 0.9 * Ri + 0.3)            # companion artery radius
    gap = 0.3
    half = Ro + 2 * Ra + gap + 6.0
    L = 24.0
    d = {"z": np.array([0, 0, 1.0]), "obl": np.array([np.sin(np.pi / 4), 0, np.cos(np.pi / 4)]),
         "inplane": np.array([1.0, 0, 0])}[orient]
    # artery offset perpendicular to d
    u, v = W.plane_basis(d)
    aoff = (Ro + gap + Ra) * u
    ext = np.array([half, half, half])
    ext = np.maximum(ext, np.abs(d) * L / 2 + 3)
    ax = [np.arange(-e, e + F / 2, F) for e in ext]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).astype(np.float32)
    r = tube_dist(P, d)
    vol = np.full(r.shape, HU_PAR, np.float32)
    vol[r <= Ro] = HU_WALL
    vol[r <= Ri] = HU_AIR
    if art:
        ra = tube_dist(P - aoff, d)
        vol[ra <= Ra] = HU_ART
    del P
    sz = 0.4 / F
    if sharp:
        g1 = ndi.gaussian_filter(vol, (sig / F, sig / F, sz)); g2 = ndi.gaussian_filter(vol, (2 * sig / F, 2 * sig / F, sz))
        vol = 1.3 * g1 - 0.3 * g2
    else:
        vol = ndi.gaussian_filter(vol, (sig / F, sig / F, sz))
    vol = ndi.uniform_filter(vol, (max(1, int(round(sp_xy / F))),) * 2 + (max(1, int(round(sp_z / F))),))
    # target grid
    tax = [np.arange(-e + 1, e - 1, s) for e, s in zip(ext, (sp_xy, sp_xy, sp_z))]
    T = np.stack(np.meshgrid(*tax, indexing="ij"), -1)
    idx = (T + ext) / F
    hu = ndi.map_coordinates(vol, idx.reshape(-1, 3).T, order=1).reshape(T.shape[:3]).astype(np.float32)
    hu += np.random.default_rng(seed).normal(0, 15, hu.shape).astype(np.float32)
    A = np.diag([sp_xy, sp_xy, sp_z, 1.0]); A[:3, 3] = [t[0] for t in tax]
    # masks on the TS plan grid
    msp = (0.703125, 0.703125, 1.0)
    max_ = [np.arange(-e + 1, e - 1, s) for e, s in zip(ext, msp)]
    M = np.stack(np.meshgrid(*max_, indexing="ij"), -1)
    rm = tube_dist(M, d)
    seg = np.zeros(M.shape[:3], np.uint8)
    seg[rm <= Ro] = W.LAB_WALL
    seg[rm <= Ri] = W.LAB_LUMEN
    if art:
        seg[tube_dist(M - aoff, d) <= Ra] = W.LAB_ART
    Am = np.diag(list(msp) + [1.0]); Am[:3, 3] = [t[0] for t in max_]
    return W.Grid(hu, A), W.Grid(seg, Am), Ra, d


def one(cfg):
    Ri, WT, sp_xy, sp_z, sig, sharp, orient = cfg
    t = time.time()
    try:
        hu, seg, Ra, d = build(Ri, WT, sp_xy, sp_z, sig, sharp, orient)
        xs, br, meta, tm = W.measure_case(hu, seg, air=-1000.0)
        X = pd.DataFrame({k: v for k, v in xs.items() if np.ndim(v) == 1})
        # keep central sections (away from the box faces), valid
        cen = np.stack([X.cx, X.cy, X.cz], 1)
        along = np.abs(cen @ d)
        X = X[(along <= 6.0) & (X.fval >= 0.5)]
        o = dict(Ri=Ri, WT=WT, sp_xy=sp_xy, sp_z=sp_z, sig=sig, sharp=sharp, orient=orient, Ra=Ra, n=len(X),
                 fval=float(X.fval.mean()) if len(X) else np.nan, sec_s=time.time() - t)
        for k in ["WT", "WTint", "Di", "Do", "WAp", "Pi", "mWT", "Da_mask", "Da_fwhm", "Pp"]:
            o["m_" + k] = float(X[k].median()) if len(X) and k in X else np.nan
        o["true_Di"] = 2 * Ri; o["true_WAp"] = 100 * ((Ri + WT) ** 2 - Ri ** 2) / (Ri + WT) ** 2
        o["true_Pi"] = 2 * np.pi * Ri; o["true_Da"] = 2 * Ra
        return o
    except Exception as e:
        return dict(Ri=Ri, WT=WT, sp_xy=sp_xy, sp_z=sp_z, sig=sig, sharp=sharp, orient=orient, err=repr(e)[:200])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=3); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.nice(10)
    if a.quick:
        cfgs = [(1.75, 1.0, 0.6, 1.5, 0.45, False, "z"), (1.75, 1.0, 0.6, 1.5, 0.45, False, "obl"), (3.0, 0.7, 0.4, 1.0, 0.35, True, "inplane")]
    else:
        cfgs = list(itertools.product([1.0, 1.75, 3.0], [0.4, 0.7, 1.0, 1.5, 2.0], [0.4, 0.75], [1.0, 1.5], [0.35, 0.6],
                                      [False, True], ["z", "obl", "inplane"]))
        # trim: sharp kernel only with sigma 0.35 (sharp lung kernels are high-resolution)
        cfgs = [c for c in cfgs if not (c[5] and c[4] > 0.4)]
    import multiprocessing as mp
    t0 = time.time()
    with mp.Pool(a.workers) as pool:
        R = pool.map(one, cfgs, chunksize=1)
    D = pd.DataFrame(R)
    D.to_csv(os.path.join(OUT, "phantom_runs_quick.csv" if a.quick else "phantom_runs.csv"), index=False)
    print(D.to_string(max_rows=20)); print("total s", round(time.time() - t0, 1))
