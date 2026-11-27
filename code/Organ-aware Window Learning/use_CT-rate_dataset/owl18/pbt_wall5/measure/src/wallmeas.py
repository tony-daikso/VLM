"""pbt_wall: airway wall measurement at native CT resolution (CPU only).

Inputs per case
  hu      : raw CT (int16 HU, native grid, never resampled to a coarse grid) + affine
  seg     : TS Dataset117 lung_airways_arteries_veins labels (1 airway lumen, 2 airway wall, 3 artery, 4 vein)
            on any grid with its own affine (mapped through world mm, so the mask grid may differ from the CT grid)
  lobe    : optional TS-total lobe mask (10..14) for lobe assignment

Pipeline
  1. lumen mask -> (iso 0.7 mm if the mask grid is coarse/anisotropic) -> skeletonize (Lee) -> branch graph
     (junction clusters = nodes, skeleton runs between them = branches), short terminal spurs pruned,
     generation = number of true bifurcations from the trachea (root = branch holding the most cranial skeleton voxel).
  2. along each branch, cross-sections every STEP mm (ends near junctions skipped); local tangent = PCA of the
     centreline within +-2 mm; plane basis (u, v).
  3. NR rays per plane sampled every DR mm in the RAW HU volume (trilinear in native voxels).
     FWHM per ray: L0 = lumen minimum, P = wall peak, B = parenchyma minimum outside the peak;
     inner edge = (L0+P)/2 crossing, outer edge = (P+B)/2 crossing.  Rays that touch an artery/vein label,
     lack contrast or have no outer descent are dropped.  One recentring pass on the inner contour.
     Also an integral ("blur-robust") thickness: WTint = [int_0^R (p-B) dr - (a-B) r_in] / (w-B)
     (a = air HU, w = nominal wall HU) -- conserved under any unit-area PSF in the 1-D approximation.
  4. per cross-section: WT (median of valid rays), WTint, Ai/Ao (polar area with interpolated invalid rays),
     Di, Do, WA = Ao-Ai, WA%, Pi (inner perimeter), wall peak HU; companion artery = the most circular artery-label
     component in the same plane whose edge is <= 3 mm from the airway outer edge (parallel vessel => near-circular
     section), diameter from its in-plane area and from FWHM rays in the raw HU.
Outputs: cross-section table, branch table (medians per branch), case feature dict.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

NR = 32            # rays per cross-section
DR = 0.1           # mm, ray sampling step
STEP = 1.5         # mm between cross-sections along a branch
AIR = -1000.0
WALL_HU = 40.0
LAB_LUMEN, LAB_WALL, LAB_ART, LAB_VEIN = 1, 2, 3, 4


# ------------------------------------------------------------------ geometry helpers
class Grid:
    """array + affine; world (mm) -> voxel sampling."""

    def __init__(self, data, affine):
        self.d = data
        self.A = np.asarray(affine, float)
        self.Ai = np.linalg.inv(self.A)

    def w2v(self, pts):
        return pts @ self.Ai[:3, :3].T + self.Ai[:3, 3]

    def v2w(self, ijk):
        return ijk @ self.A[:3, :3].T + self.A[:3, 3]

    def sample(self, pts, order=1, cval=0.0, out=np.float32):
        ijk = self.w2v(pts.reshape(-1, 3))
        v = ndi.map_coordinates(self.d, ijk.T, order=order, mode="constant", cval=cval, output=out, prefilter=False)
        return v.reshape(pts.shape[:-1])

    @property
    def sp(self):
        return np.sqrt((self.A[:3, :3] ** 2).sum(0))


def crop_grid(g: Grid, lo_w, hi_w, margin_mm=0.0):
    """crop to a world bbox (+margin); returns new Grid (view copy)."""
    cs = np.array([[lo_w[0], lo_w[1], lo_w[2]], [hi_w[0], lo_w[1], lo_w[2]], [lo_w[0], hi_w[1], lo_w[2]],
                   [lo_w[0], lo_w[1], hi_w[2]], [hi_w[0], hi_w[1], lo_w[2]], [hi_w[0], lo_w[1], hi_w[2]],
                   [lo_w[0], hi_w[1], hi_w[2]], [hi_w[0], hi_w[1], hi_w[2]]], float)
    v = g.w2v(cs)
    m = margin_mm / g.sp
    lo = np.maximum(np.floor(v.min(0) - m).astype(int), 0)
    hi = np.minimum(np.ceil(v.max(0) + m).astype(int) + 1, np.array(g.d.shape))
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    A = g.A.copy()
    A[:3, 3] = g.v2w(lo.astype(float)[None])[0]
    return Grid(np.ascontiguousarray(g.d[sl]), A), lo


def to_iso(mask_g: Grid, iso=0.7):
    """binary mask -> axis-aligned grid with spacing ~iso (ndi.zoom order 1 of the indicator, >0.5)."""
    sp = mask_g.sp
    shp = np.array(mask_g.d.shape)
    out = ndi.zoom(mask_g.d.astype(np.float32), sp / iso, order=1, prefilter=False) > 0.5
    nsh = np.array(out.shape)
    step = (shp - 1) / np.maximum(nsh - 1, 1)          # input voxels per output voxel (zoom, grid_mode=False)
    A = mask_g.A.copy()
    A[:3, :3] = mask_g.A[:3, :3] * step[None, :]
    return Grid(out, A)


# ------------------------------------------------------------------ skeleton graph
OFFS = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)])


def skeleton_graph(lum_g: Grid, spur_mm=3.0):
    """returns dict with per-branch voxel coords (world mm), lumen EDT radius, generation, adjacency."""
    from skimage.morphology import skeletonize
    m = lum_g.d.astype(bool)
    lab, nl = ndi.label(m, structure=np.ones((3, 3, 3), bool))
    if nl == 0:
        return None
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    keep = sizes >= max(50, 0.01 * sizes.max())     # drop tiny fragments
    m = keep[lab]
    sp = lum_g.sp
    edt = ndi.distance_transform_edt(m, sampling=sp).astype(np.float32)
    sk = skeletonize(m).astype(bool)
    nb = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3, 3), np.uint8), mode="constant") - 1
    nb = np.where(sk, nb, 0)
    junc = sk & (nb >= 3)
    jl, nj = ndi.label(junc, structure=np.ones((3, 3, 3), bool))
    seg = sk & ~junc
    sl, ns = ndi.label(seg, structure=np.ones((3, 3, 3), bool))
    # edges: junction cluster <-> segment
    jco = np.argwhere(junc)
    pairs = set()
    shp = np.array(sk.shape)
    for o in OFFS:
        q = jco + o
        ok = np.all((q >= 0) & (q < shp), 1)
        s = sl[tuple(q[ok].T)]
        j = jl[tuple(jco[ok].T)]
        for a, b in zip(j[s > 0], s[s > 0]):
            pairs.add((int(a), int(b)))
    seg_j = {s: [] for s in range(1, ns + 1)}
    for j, s in pairs:
        seg_j[s].append(j)
    sco = np.argwhere(seg)
    sid = sl[seg]
    order = np.argsort(sid, kind="stable")
    sco, sid = sco[order], sid[order]
    bounds = np.searchsorted(sid, np.arange(1, ns + 2))
    br = {}
    for s in range(1, ns + 1):
        c = sco[bounds[s - 1]:bounds[s]]
        if len(c) == 0:
            continue
        w = lum_g.v2w(c.astype(float))
        r = edt[tuple(c.T)]
        # order along the principal axis (branches between junctions are near-straight)
        cen = w.mean(0)
        if len(w) >= 2:
            _, _, vt = np.linalg.svd(w - cen, full_matrices=False)
            o = np.argsort((w - cen) @ vt[0])
            w, r = w[o], r[o]
        L = float(np.linalg.norm(np.diff(w, axis=0), axis=1).sum()) if len(w) > 1 else 0.0
        br[s] = dict(w=w, r=r, len=L + float(np.mean(sp)), js=sorted(set(seg_j[s])), comp=int(lab[tuple(c[0])]))
    # junction clusters touching each other through 1-voxel gaps are already merged by labelling.
    # spur pruning: terminal branch (<=1 junction) shorter than max(spur_mm, 1.5*radius) and whose junction has >=3 branches
    jdeg = {}
    for s, b in br.items():
        for j in b["js"]:
            jdeg[j] = jdeg.get(j, 0) + 1
    # a terminal branch is a spur if it is shorter than the radius of the widest other branch at its junction + spur_mm
    # (surface noise of wide airways makes side twigs as long as the parent radius)
    j2all = {}
    for s, b in br.items():
        for j in b["js"]:
            j2all.setdefault(j, []).append(s)
    spur = set()
    for _ in range(2):
        for s, b in br.items():
            if s in spur or len(b["js"]) != 1:
                continue
            j = b["js"][0]
            oth = [o for o in j2all[j] if o != s and o not in spur]
            if len(oth) < 2:
                continue
            rpar = max(float(np.median(br[o]["r"])) for o in oth)
            if b["len"] < max(spur_mm, 1.5 * float(np.median(b["r"])), rpar + spur_mm):
                spur.add(s)
    # root: branch with the most cranial voxel in the largest component (world z = superior in RAS and LPS)
    big = int(np.argmax(sizes))
    cand = [s for s, b in br.items() if b["comp"] == big and s not in spur]
    if not cand:
        return None
    root = max(cand, key=lambda s: br[s]["w"][:, 2].max())
    # BFS over the junction graph; a junction with >=2 non-spur children counts as a bifurcation
    j2s = {}
    for s, b in br.items():
        if s in spur:
            continue
        for j in b["js"]:
            j2s.setdefault(j, []).append(s)
    gen = {root: 0}
    parent = {root: None}
    queue = [root]
    seenj = set()
    while queue:
        s = queue.pop(0)
        for j in br[s]["js"]:
            if j in seenj:
                continue
            seenj.add(j)
            ch = [c for c in j2s.get(j, []) if c not in gen]
            inc = 1 if len(ch) >= 2 else 0
            for c in ch:
                gen[c] = gen[s] + inc
                parent[c] = s
                queue.append(c)
    for s, b in br.items():
        b["gen"] = gen.get(s, -1)     # -1 = disconnected fragment / spur
        b["spur"] = s in spur
        b["parent"] = parent.get(s)
    return dict(br=br, root=root, edt=edt, lum=m, n_junc=nj, n_seg=ns)


# ------------------------------------------------------------------ cross-section sampling
def plane_basis(t):
    t = t / np.linalg.norm(t)
    a = np.array([1.0, 0, 0]) if abs(t[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(t, a); u /= np.linalg.norm(u)
    v = np.cross(t, u)
    return u, v


def branch_samples(b, step=STEP, half=2.0):
    """sample centres + tangents along an ordered branch; skips ends touching junctions by max(1, r) mm."""
    w, r = b["w"], b["r"]
    if len(w) < 3:
        return []
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))])
    Ltot = s[-1]
    rm = float(np.median(r))
    ex = max(1.0, rm)
    lo, hi = ex, Ltot - ex
    if hi - lo < 0.5:
        if Ltot >= 1.5:
            pos = [Ltot / 2]
        else:
            return []
    else:
        n = max(1, int(np.floor((hi - lo) / step)) + 1)
        pos = list(np.linspace(lo, hi, n)) if n > 1 else [(lo + hi) / 2]
    out = []
    hw = max(half, 0.75 * rm)
    for p in pos:
        sel = np.abs(s - p) <= hw
        if sel.sum() < 3:
            sel = np.argsort(np.abs(s - p))[:min(5, len(s))]
            pts = w[sel]
        else:
            pts = w[sel]
        c = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        t = vt[0]
        k = int(np.argmin(np.abs(s - p)))
        out.append((c, t, float(r[k])))
    return out


def ray_profiles(hu_g: Grid, seg_g: Grid | None, C, T, Rmax, nr=NR, dr=DR):
    """C (n,3) centres, T (n,3) tangents -> profiles (n, nr, ns), vessel-hit (n, nr, ns), basis (n,2,3), radii grid."""
    n = len(C)
    ns = int(np.ceil(Rmax / dr)) + 1
    rr = np.arange(ns) * dr
    th = np.arange(nr) * 2 * np.pi / nr
    U = np.empty((n, 3)); V = np.empty((n, 3))
    for i in range(n):
        U[i], V[i] = plane_basis(T[i])
    dirs = np.cos(th)[None, :, None] * U[:, None, :] + np.sin(th)[None, :, None] * V[:, None, :]   # n,nr,3
    pts = C[:, None, None, :] + dirs[:, :, None, :] * rr[None, None, :, None]                         # n,nr,ns,3
    p = hu_g.sample(pts, order=1, cval=-1024.0)
    ves = None
    if seg_g is not None:
        sv = seg_g.sample(pts, order=0, cval=0, out=np.uint8)
        ves = (sv == LAB_ART) | (sv == LAB_VEIN)
    return p, ves, rr, U, V, dirs


def fwhm_rays(p, rr, r_hint, ves=None, peak_win=None):
    """vectorised FWHM on profiles p (n, nr, ns). r_hint (n,) = mask lumen radius (mm).
    returns dict of (n, nr) arrays: r_in, r_out, P, L0, B, valid, I (integral to r_out+2)."""
    n, nr, ns = p.shape
    dr = rr[1] - rr[0]
    rh = np.asarray(r_hint, float)[:, None, None]
    if peak_win is None:
        hi = rh + np.maximum(2.5, 0.8 * rh)
    else:
        hi = rh * 0 + peak_win
    lo = 0.3 * rh
    R = rr[None, None, :]
    win = (R >= lo) & (R <= hi)
    pw = np.where(win, p, -np.inf)
    kp = pw.argmax(-1)                                   # peak index
    P = np.take_along_axis(p, kp[..., None], -1)[..., 0]
    idx = np.arange(ns)[None, None, :]
    before = idx <= kp[..., None]
    L0 = np.where(before, p, np.inf).min(-1)
    # parenchyma baseline: min of a 5-sample moving average within 3 mm beyond the peak
    ker = np.ones(5) / 5
    ps = ndi.convolve1d(p, ker, axis=-1, mode="nearest")
    after = (idx >= kp[..., None]) & (idx <= kp[..., None] + int(round(3.0 / dr)))
    B = np.where(after, ps, np.inf).min(-1)
    h_in = 0.5 * (L0 + P)
    h_out = 0.5 * (P + B)
    # inner: last index j < kp with p[j] < h_in
    below_in = (p < h_in[..., None]) & (idx < kp[..., None])
    j_in = np.where(below_in, idx, -1).max(-1)
    ok_in = j_in >= 0
    j0 = np.clip(j_in, 0, ns - 2)
    pa = np.take_along_axis(p, j0[..., None], -1)[..., 0]
    pb = np.take_along_axis(p, (j0 + 1)[..., None], -1)[..., 0]
    f = np.clip((h_in - pa) / np.where(pb - pa == 0, 1e-6, pb - pa), 0, 1)
    r_in = (j0 + f) * dr
    # outer: first index j > kp with p[j] < h_out
    below_out = (p < h_out[..., None]) & (idx > kp[..., None])
    j_out = np.where(below_out, idx, ns + 10).min(-1)
    ok_out = j_out < ns
    j1 = np.clip(j_out - 1, 0, ns - 2)
    pa = np.take_along_axis(p, j1[..., None], -1)[..., 0]
    pb = np.take_along_axis(p, (j1 + 1)[..., None], -1)[..., 0]
    f = np.clip((pa - h_out) / np.where(pa - pb == 0, 1e-6, pa - pb), 0, 1)
    r_out = (j1 + f) * dr
    valid = ok_in & ok_out & (P - L0 >= 100) & (P - B >= 80) & (r_in >= 0.2) & ((r_out - r_in) <= 6.0) \
        & (r_out > r_in)
    if ves is not None:
        lim = r_out + 0.5
        hit = ves & (R <= lim[..., None])
        valid &= ~hit.any(-1)
    # integral thickness pieces: int_0^{r_out+2} (p - B) dr
    lim2 = (r_out + 2.0)[..., None]
    I = (np.where(R <= lim2, p - B[..., None], 0.0)).sum(-1) * dr
    return dict(r_in=r_in, r_out=r_out, P=P, L0=L0, B=B, valid=valid, I=I)


def circ_fill(r, valid):
    """fill invalid rays by circular linear interpolation; r (n, nr)."""
    n, nr = r.shape
    out = r.copy()
    x = np.arange(nr)
    for i in range(n):
        v = valid[i]
        if v.all() or v.sum() < 2:
            continue
        xv = x[v]; yv = r[i, v]
        out[i, ~v] = np.interp(x[~v], np.concatenate([xv - nr, xv, xv + nr]), np.concatenate([yv, yv, yv]))
    return out


def polar_area_perim(r):
    nr = r.shape[1]
    dth = 2 * np.pi / nr
    A = 0.5 * (r ** 2).sum(1) * dth
    r2 = np.roll(r, -1, axis=1)
    per = np.sqrt(r ** 2 + r2 ** 2 - 2 * r * r2 * np.cos(dth)).sum(1)
    return A, per


def measure_sections(hu_g, seg_g, C, T, rh, air=AIR, wall_hu=WALL_HU, recentre=True):
    """FWHM measurement of n cross-sections; returns dict of per-section arrays and refined centres."""
    C = np.asarray(C, float); T = np.asarray(T, float); rh = np.asarray(rh, float)
    out = {}
    # chunk by Rmax to bound memory
    Rmax_all = np.minimum(rh * 1.6 + 5.0, 22.0)
    res = [None] * len(C)
    for it in range(2 if recentre else 1):
        order = np.argsort(Rmax_all)
        for a in range(0, len(C), 256):
            ids = order[a:a + 256]
            Rmax = float(Rmax_all[ids].max())
            p, ves, rr, U, V, dirs = ray_profiles(hu_g, seg_g, C[ids], T[ids], Rmax)
            f = fwhm_rays(p, rr, rh[ids], ves)
            for k, i in enumerate(ids):
                res[i] = {kk: vv[k] for kk, vv in f.items()} | dict(U=U[k], V=V[k])
        if it == 0 and recentre:
            for i in range(len(C)):
                f = res[i]
                v = f["valid"]
                if v.sum() >= NR // 2:
                    rin = circ_fill(f["r_in"][None], v[None])[0]
                    th = np.arange(NR) * 2 * np.pi / NR
                    # centroid of the polar polygon (approx: mean of boundary points)
                    dx = (rin * np.cos(th)).mean(); dy = (rin * np.sin(th)).mean()
                    sh = dx * f["U"] + dy * f["V"]
                    if np.linalg.norm(sh) < 0.5 * max(rh[i], 1.0):
                        C[i] = C[i] + sh
    n = len(C)
    keys = ["WT", "WTint", "Ai", "Ao", "Di", "Do", "WA", "WAp", "Pi", "Pp", "Pk", "B", "L0", "fval"]
    for k in keys:
        out[k] = np.full(n, np.nan)
    for i in range(n):
        f = res[i]
        v = f["valid"]
        out["fval"][i] = v.mean()
        if v.sum() < max(4, int(0.4 * NR)):
            continue
        rin = circ_fill(f["r_in"][None], v[None])
        rout = circ_fill(f["r_out"][None], v[None])
        Ai, Pi = polar_area_perim(rin)
        Ao, Po = polar_area_perim(rout)
        wt = f["r_out"][v] - f["r_in"][v]
        Bm = float(np.median(f["B"][v]))
        wti = (f["I"][v] - (air - f["B"][v]) * f["r_in"][v]) / np.maximum(wall_hu - f["B"][v], 50.0)
        out["WT"][i] = np.median(wt)
        out["WTint"][i] = np.median(wti)
        out["Ai"][i], out["Ao"][i], out["Pi"][i] = Ai[0], Ao[0], Pi[0]
        out["Di"][i] = 2 * np.sqrt(Ai[0] / np.pi)
        out["Do"][i] = 2 * np.sqrt(Ao[0] / np.pi)
        out["WA"][i] = Ao[0] - Ai[0]
        out["WAp"][i] = 100 * (Ao[0] - Ai[0]) / Ao[0]
        out["Pk"][i] = np.median(f["P"][v])
        out["Pp"][i] = np.median(f["P"][v] - f["B"][v])
        out["B"][i] = Bm
        out["L0"][i] = np.median(f["L0"][v])
    out["C"] = C
    out["U"] = np.array([r["U"] for r in res]); out["V"] = np.array([r["V"] for r in res])
    return out


def companion_artery(hu_g, seg_g, C, U, V, Do, half=10.0, px=0.3, gap=3.0, todo=None):
    """artery-label components in each airway plane; pick the nearest near-circular (minor/major >= 0.5) one whose edge
    is within `gap` mm of the airway outer edge (a parallel vessel has a near-circular section).
    returns Da_mask (equivalent diameter of the in-plane component), Da_fwhm (FWHM rays on raw HU), circularity, distance.
    todo: indices to process (default: sections with a finite Do)."""
    n = len(C)
    g = np.arange(-half, half + px / 2, px)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    dc = np.sqrt(gx ** 2 + gy ** 2)
    res = dict(Da_mask=np.full(n, np.nan), Da_fwhm=np.full(n, np.nan), Acirc=np.full(n, np.nan), Adist=np.full(n, np.nan))
    if todo is None:
        todo = np.where(np.isfinite(Do))[0]
    todo = np.asarray(todo, int)
    th = np.arange(NR) * 2 * np.pi / NR
    st4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
    for a in range(0, len(todo), 64):
        ids = todo[a:a + 64]
        pts = C[ids, None, None, :] + gx[None, :, :, None] * U[ids, None, None, :] + gy[None, :, :, None] * V[ids, None, None, :]
        lab = seg_g.sample(pts, order=0, cval=0, out=np.uint8)
        for k, i in enumerate(ids):
            am = lab[k] == LAB_ART
            if am.sum() < 4:
                continue
            L, nl = ndi.label(am, structure=st4)
            idx = np.arange(1, nl + 1)
            area = ndi.sum_labels(np.ones_like(dc), L, idx) * px * px
            dmin = ndi.minimum(dc, L, idx)
            mx = ndi.mean(gx, L, idx); my = ndi.mean(gy, L, idx)
            sxx = ndi.mean(gx * gx, L, idx) - mx ** 2; syy = ndi.mean(gy * gy, L, idx) - my ** 2
            sxy = ndi.mean(gx * gy, L, idx) - mx * my
            tr = sxx + syy; det = sxx * syy - sxy ** 2
            disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
            l1 = tr / 2 + disc; l2 = np.maximum(tr / 2 - disc, 0)
            circ = np.sqrt(l2 / np.maximum(l1, 1e-9))
            edge = dmin - Do[i] / 2
            ok = (area >= np.pi * 0.4 ** 2) & (edge <= gap) & (edge >= -0.5) & (circ >= 0.5)
            if not ok.any():
                continue
            j = np.where(ok)[0][np.argmin(edge[ok])]
            res["Da_mask"][i] = 2 * np.sqrt(area[j] / np.pi)
            res["Acirc"][i] = circ[j]
            res["Adist"][i] = np.hypot(mx[j], my[j])
            ca = C[i] + mx[j] * U[i] + my[j] * V[i]
            ra = res["Da_mask"][i] / 2
            rr = np.arange(0, ra * 2 + 3 + DR, DR)
            dirs = np.cos(th)[:, None] * U[i][None] + np.sin(th)[:, None] * V[i][None]
            pp = hu_g.sample(ca[None, None, :] + dirs[:, None, :] * rr[None, :, None], order=1, cval=-1024.0)
            P = pp[:, :max(2, int(0.5 * ra / DR))].max(1)
            Bv = ndi.uniform_filter1d(pp, 5, axis=1).min(1)
            h = 0.5 * (P + Bv)
            below = pp < h[:, None]
            below[:, 0] = False
            jj = np.where(below.any(1), below.argmax(1), 0)
            okr = (jj > 0) & (P - Bv >= 150)
            if okr.sum() >= NR // 3:
                q = np.where(okr)[0]; jq = jj[q]
                pa = pp[q, jq - 1]; pb = pp[q, jq]
                f = (pa - h[q]) / np.maximum(pa - pb, 1e-6)
                res["Da_fwhm"][i] = 2 * np.median((jq - 1 + np.clip(f, 0, 1)) * DR)
    return res


# ------------------------------------------------------------------ case driver
def measure_case(hu_g: Grid, seg_g: Grid, lobe_g: Grid | None = None, iso=0.7, air=None, max_sections=6000,
                 do_artery=True, timer=None, max_artery=0):
    import time
    t0 = time.time()
    tm = {}
    lum_full = seg_g.d == LAB_LUMEN
    nz = np.argwhere(lum_full)
    if len(nz) < 100:
        raise ValueError("lumen mask empty")
    lo_v, hi_v = nz.min(0), nz.max(0)
    lo_w = np.minimum(seg_g.v2w(lo_v[None].astype(float))[0], seg_g.v2w(hi_v[None].astype(float))[0])
    hi_w = np.maximum(seg_g.v2w(lo_v[None].astype(float))[0], seg_g.v2w(hi_v[None].astype(float))[0])
    lum_g, _ = crop_grid(Grid(lum_full, seg_g.A), lo_w, hi_w, margin_mm=2.0)
    if lum_g.sp.max() > 1.05 or lum_g.sp.min() < 0.5:
        lum_g = to_iso(lum_g, iso)
    seg_c, _ = crop_grid(seg_g, lo_w, hi_w, margin_mm=25.0)
    hu_c, _ = crop_grid(hu_g, lo_w, hi_w, margin_mm=25.0)
    hu_c = Grid(hu_c.d.astype(np.float32), hu_c.A)
    tm["crop_s"] = time.time() - t0; t = time.time()
    G = skeleton_graph(lum_g)
    if G is None:
        raise ValueError("no skeleton")
    tm["skel_s"] = time.time() - t; t = time.time()
    # air reference: trachea / root-branch lumen centre (median HU of the root branch skeleton)
    if air is None:
        rb = G["br"][G["root"]]
        air = float(np.median(hu_c.sample(rb["w"], order=1, cval=-1024.0))) if len(rb["w"]) else AIR
        air = min(air, -900.0)
    rows = []
    for s, b in G["br"].items():
        if b["spur"]:
            continue
        for c, tv, r in branch_samples(b):
            rows.append((s, c, tv, r))
    if len(rows) > max_sections:
        rng = np.random.default_rng(0)
        rows = [rows[i] for i in sorted(rng.choice(len(rows), max_sections, replace=False))]
    if not rows:
        raise ValueError("no sections")
    S = np.array([r[0] for r in rows]); C = np.array([r[1] for r in rows]); T = np.array([r[2] for r in rows])
    RH = np.array([r[3] for r in rows])
    m = measure_sections(hu_c, seg_c, C, T, RH, air=air)
    tm["fwhm_s"] = time.time() - t; t = time.time()
    xs = dict(branch=S, gen=np.array([G["br"][s]["gen"] for s in S]), r_mask=RH,
              cx=m["C"][:, 0], cy=m["C"][:, 1], cz=m["C"][:, 2], tx=T[:, 0], ty=T[:, 1], tz=T[:, 2])
    for k in ["WT", "WTint", "Ai", "Ao", "Di", "Do", "WA", "WAp", "Pi", "Pp", "Pk", "B", "L0", "fval"]:
        xs[k] = m[k]
    # mask-based wall thickness (exact EDT on the TS wall label, for comparison with the old chamfer feature)
    lw = (seg_c.d == LAB_LUMEN) | (seg_c.d == LAB_WALL)
    eo = ndi.distance_transform_edt(lw, sampling=seg_c.sp)
    el = ndi.distance_transform_edt(seg_c.d == LAB_LUMEN, sampling=seg_c.sp)
    ijk = np.rint(seg_c.w2v(m["C"])).astype(int)
    ijk = np.clip(ijk, 0, np.array(seg_c.d.shape) - 1)
    xs["mWT"] = eo[tuple(ijk.T)] - el[tuple(ijk.T)]
    del eo, el, lw
    if lobe_g is not None:
        xs["lobe"] = lobe_g.sample(m["C"], order=0, cval=0, out=np.uint8).astype(int)
    else:
        xs["lobe"] = np.zeros(len(S), int)
    if do_artery:
        todo = np.where(np.isfinite(m["Do"]) & (m["fval"] >= 0.4) & ((xs["lobe"] > 0) | (lobe_g is None)))[0]
        if max_artery and len(todo) > max_artery:      # speed cap (features are per-branch medians)
            todo = np.sort(np.random.default_rng(0).choice(todo, max_artery, replace=False))
        a = companion_artery(hu_c, seg_c, m["C"], m["U"], m["V"], m["Do"], todo=todo)
        xs.update(a)
        tm["artery_s"] = time.time() - t; t = time.time()
    br = {s: dict(gen=b["gen"], len=b["len"], r_med=float(np.median(b["r"])), comp=b["comp"]) for s, b in G["br"].items()}
    tm["total_s"] = time.time() - t0
    meta = dict(air=air, n_branch=len(G["br"]), n_spur=sum(b["spur"] for b in G["br"].values()), n_junc=G["n_junc"],
                max_gen=max(b["gen"] for b in G["br"].values()), n_sections=len(S),
                mask_sp=[float(x) for x in seg_g.sp], hu_sp=[float(x) for x in hu_g.sp], skel_sp=[float(x) for x in lum_g.sp])
    return xs, br, meta, tm


# ------------------------------------------------------------------ case features
def pi10(sqrtwa, pi, lo=4.0, hi=30.0, nmin=8):
    ok = np.isfinite(sqrtwa) & np.isfinite(pi) & (pi >= lo) & (pi <= hi)
    if ok.sum() < nmin:
        return np.nan, np.nan
    b, a = np.polyfit(pi[ok], sqrtwa[ok], 1)
    return a + 10 * b, b


def case_features(xs: dict, meta: dict | None = None):
    """case-level features from intrapulmonary sections (lobe label > 0 when available; hilar/mediastinal airways
    have soft tissue outside the wall and are excluded).  Generation from the skeleton graph is noisy (spurs), so
    strata are by measured lumen diameter Di."""
    import pandas as pd
    X = pd.DataFrame({k: v for k, v in xs.items() if np.ndim(v) == 1})
    f = {"n_xs_all": int(len(X))}
    if "lobe" in X and (X.lobe > 0).any():
        X = X[X.lobe > 0]
    f["n_xs_lung"] = int(len(X))
    f["fval_lung"] = float(X.fval.mean()) if len(X) else np.nan
    X = X[X.fval >= 0.4]
    f["n_xs"] = int(len(X))
    if len(X) < 10:
        return f
    Bt = X.groupby("branch").median(numeric_only=True)
    Bt["n"] = X.groupby("branch").size()
    Bt["sqrtWA"] = np.sqrt(Bt.WA)
    f["n_branch"] = int(len(Bt))
    f["Pi10"], f["Pi10_slope"] = pi10(Bt.sqrtWA.values, Bt.Pi.values)
    f["Pi10_xs"], _ = pi10(np.sqrt(X.WA.values), X.Pi.values)
    f["Pi10int"], _ = pi10(np.sqrt(np.pi * ((Bt.Di / 2 + Bt.WTint) ** 2 - (Bt.Di / 2) ** 2)).values, Bt.Pi.values)
    for nm, sel in [("all", Bt.Di > 0), ("d1_3", (Bt.Di >= 1.0) & (Bt.Di < 3)), ("d3_5", (Bt.Di >= 3) & (Bt.Di < 5)),
                    ("d5p", Bt.Di >= 5)]:
        b = Bt[sel]
        if len(b) < 3:
            continue
        f[f"WT_{nm}"] = float(b.WT.median())
        f[f"WTint_{nm}"] = float(b.WTint.median())
        f[f"WAp_{nm}"] = float(b.WAp.median())
        f[f"Di_{nm}"] = float(b.Di.median())
        f[f"WTr_{nm}"] = float((b.WT / b.Do).median())
        f[f"mWT_{nm}"] = float(b.mWT.median())
        f[f"Pp_{nm}"] = float(b.Pp.median())
        f[f"n_{nm}"] = int(len(b))
    f["WT_p90"] = float(Bt.WT.quantile(.9)) if len(Bt) >= 5 else np.nan
    f["WTint_p90"] = float(Bt.WTint.quantile(.9)) if len(Bt) >= 5 else np.nan
    ok = (Bt.Di > 1) & (Bt.Di < 10)
    if ok.sum() >= 8:
        k, c = np.polyfit(Bt.Di[ok], Bt.WT[ok], 1); f["WT_at_Di3"] = c + 3 * k
        k, c = np.polyfit(Bt.Di[ok], Bt.WTint[ok], 1); f["WTint_at_Di3"] = c + 3 * k
    if "Da_mask" in Bt:
        a = Bt[Bt.Da_mask.notna()]
        f["n_art_pairs"] = int(len(a))
        if len(a) >= 5:
            da = a.Da_fwhm.fillna(a.Da_mask)
            f["WT_Da"] = float((a.WT / da).median())
            f["WTint_Da"] = float((a.WTint / da).median())
            f["Do_Da"] = float((a.Do / da).median())
            f["Di_Da"] = float((a.Di / da).median())
            f["Do_Da_gt1"] = float(((a.Do / da) > 1.0).mean())
            f["Di_Da_gt1"] = float(((a.Di / da) > 1.0).mean())
    f["B_med"] = float(X.B.median()); f["Pk_med"] = float(X.Pk.median())
    if meta:
        f["air"] = meta.get("air")
    return f
