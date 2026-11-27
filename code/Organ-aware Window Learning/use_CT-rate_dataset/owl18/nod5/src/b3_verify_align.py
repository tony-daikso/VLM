"""nod5 / det5mm_ft step B3: verify the thin-answer -> C5 transfer on a few cases (QC only; nothing here feeds training).
Per case:
  1. nodules: every kept component of the cleaned thin answer (old C grid, core centroid) -> world -> C5 index;
     report C5 HU at the mapped centre (trilinear) / max in +-1 voxel, local lung median HU (HU < -400 in a 31^3 box),
     transferred label at the centre, and the distance (mm) from the mapped centre to the centroid of the transferred
     label-2 component that contains / is nearest to it.
  2. image alignment: the old thin C image resampled onto the C5 grid with the same transform vs C5 itself; normalised
     cross-correlation for shifts of -3..3 C5 voxels along each axis (peak expected at 0) + parabolic sub-voxel peak.
     (old thin C is read here only as an alignment QC reference.)
  3. figure qc/align_<id>.png: C5 axial slice through up to 3 nodules with the transferred label (green 2, yellow 3) and
     the mapped centre (red +), next to the thin C at the same world z with its P > .5 contour.
--mock N : build a mock C5 (old C -> 5 mm thick_slab, regridded with an arbitrary sub-voxel shift / different box) for
     testing the code path before A's ft_cache5 exists; written to <FT>/mock_c5 (delete afterwards).
usage: python b3_verify_align.py --ids train_a,train_b [--mock]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s2_build_c5 as B  # noqa: E402


def make_mock(cid, out):
    sys.path.insert(0, str(B.O / "det5mm/src"))
    import ne_stage2_copy as NE
    C = B.unpack(B.OLDC / "C" / f"{cid}.b2")
    x5 = np.clip(NE.thick_slab(C, 1.5, 5.0)[0], -1024, 3071)
    Mc = B.oldC_M(cid)
    # mock C5 grid: 1.5 mm, origin shifted by (-4.37, 2.61, 6.23) old voxels, extent cut by a few voxels
    sh = np.array([-4.37, 2.61, 6.23])
    S = np.eye(4); S[:3, 3] = sh
    M5 = Mc @ S
    shape = (np.array(C.shape) - np.array([3, 9, 12])).astype(int)
    xm = B.resample_to(x5, S, shape)
    ins = B.inside_mask(C.shape, S, shape)
    xm[~ins] = -1024
    (out / "C").mkdir(parents=True, exist_ok=True); (out / "meta").mkdir(exist_ok=True)
    import blosc2
    (out / "C" / f"{cid}.b2").write_bytes(blosc2.pack_array2(np.rint(xm).astype(np.int16)))
    json.dump(dict(id=cid, C5_affine_zyx=M5.tolist(), mock=True), open(out / "meta" / f"{cid}.json", "w"))


def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def verify(cid):
    from scipy import ndimage as ndi
    x, M5, sp, meta = B.load_c5(cid)
    lab, rows, info, T = B.label_on_c5(cid, x.shape, M5)
    z = np.load(B.LAB / f"{cid}.npz")
    Mc = B.oldC_M(cid)
    Tinv = np.linalg.inv(T)                                   # old C index -> C5 index
    cc, n = ndi.label(lab == 2, structure=np.ones((3, 3, 3), bool))
    cents = ndi.center_of_mass(lab == 2, cc, range(1, n + 1)) if n else []
    keep = sorted([r for r in rows if r["cat"] == "keep"], key=lambda r: -r["n_core"])
    nod = []
    for r in keep[:8]:
        io = np.array(r["com_idx_oldC"] + [1.0])
        w = Mc @ io
        i5 = Tinv @ io
        c = i5[:3]
        hu = float(ndi.map_coordinates(x.astype(np.float32), c[:, None], order=1)[0])
        ci = np.round(c).astype(int)
        inb = all(0 <= ci[d] < x.shape[d] for d in range(3))
        if not inb:
            nod.append(dict(eqd=r["eqd"], c5_idx=c.round(2).tolist(), inside_c5=False)); continue
        sl = tuple(slice(max(ci[d] - 1, 0), ci[d] + 2) for d in range(3))
        bl = tuple(slice(max(ci[d] - 15, 0), ci[d] + 16) for d in range(3))
        bx = x[bl].astype(np.float32)
        bg = float(np.median(bx[bx < -400])) if (bx < -400).any() else float("nan")
        best, dmin = None, 1e9
        for k, ce in enumerate(cents):
            dd = float(np.linalg.norm((np.array(ce) - c) * sp))
            if dd < dmin:
                best, dmin = k + 1, dd
        nod.append(dict(eqd_mm=r["eqd"], pmax=r["pmax"], world_mm=w[:3].round(1).tolist(), c5_idx=c.round(2).tolist(), inside_c5=True,
                        hu_c5_centre=round(hu, 0), hu_c5_max_nbr=float(x[sl].max()), lung_bg_median=bg,
                        lab_at_centre=int(lab[tuple(ci)]), dist_to_lab2_centroid_mm=round(dmin, 2) if best else None))
    # image alignment
    C = B.unpack(B.OLDC / "C" / f"{cid}.b2")
    cr = B.resample_to(C, T, x.shape)
    ins = B.inside_mask(C.shape, T, x.shape)
    m = [slice(5, s - 5) for s in x.shape]
    prof = {}
    for d in range(3):
        v = []
        for s_ in range(-3, 4):
            a = np.roll(cr, s_, axis=d)
            mm = ins & np.roll(ins, s_, axis=d)
            sub = tuple(m)
            v.append(ncc(x[sub][mm[sub]].astype(np.float32), a[sub][mm[sub]]))
        v = np.array(v)
        k = int(np.argmax(v))
        frac = 0.0
        if 0 < k < 6:
            den = v[k - 1] - 2 * v[k] + v[k + 1]
            frac = 0.5 * (v[k - 1] - v[k + 1]) / den if den != 0 else 0.0
        prof["zyx"[d]] = dict(ncc=[round(float(t), 4) for t in v], peak_shift_vox=round(k - 3 + frac, 3))
    res = dict(id=cid, mock=bool(meta.get("mock")), c5_shape=list(x.shape), c5_spacing=sp.round(4).tolist(), info=info,
               n_keep_comps=len(keep), n_lab2_comps_c5=int(n), nodules=nod, ncc_shift_profile=prof)
    fig(cid, x, lab, nod, C, z["pnod"], T)
    return res


def fig(cid, x, lab, nod, C, pnod, T):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nn = [r for r in nod if r.get("inside_c5")][:3]
    if not nn:
        return
    f, ax = plt.subplots(len(nn), 2, figsize=(10, 5 * len(nn)), squeeze=False)
    Tinv = np.linalg.inv(T)
    for i, r in enumerate(nn):
        c = np.array(r["c5_idx"])
        k = int(round(c[0]))
        y0, y1 = max(int(c[1]) - 40, 0), int(c[1]) + 40
        x0, x1 = max(int(c[2]) - 40, 0), int(c[2]) + 40
        ax[i, 0].imshow(x[k, y0:y1, x0:x1], cmap="gray", vmin=-1350, vmax=150)
        ax[i, 0].contour(lab[k, y0:y1, x0:x1] == 2, [0.5], colors="lime", linewidths=1)
        ax[i, 0].contour(lab[k, y0:y1, x0:x1] == 3, [0.5], colors="yellow", linewidths=0.8)
        ax[i, 0].plot(c[2] - x0, c[1] - y0, "r+", ms=14)
        ax[i, 0].set_title(f"C5 z={k}  label on C5 (green=2, yellow=3)  eqd {r['eqd_mm']} mm  HU {r['hu_c5_centre']:.0f}")
        o = T @ np.array(list(c) + [1.0])
        ko = int(round(o[0]))
        yo0, xo0 = max(int(o[1]) - 40, 0), max(int(o[2]) - 40, 0)
        ax[i, 1].imshow(C[ko, yo0:int(o[1]) + 40, xo0:int(o[2]) + 40], cmap="gray", vmin=-1350, vmax=150)
        ax[i, 1].contour(pnod[ko, yo0:int(o[1]) + 40, xo0:int(o[2]) + 40] > 0.5, [0.5], colors="red", linewidths=1)
        ax[i, 1].plot(o[2] - xo0, o[1] - yo0, "c+", ms=14)
        ax[i, 1].set_title(f"thin C (QC reference) z={ko}  P>.5 (red)")
    for a_ in ax.ravel():
        a_.axis("off")
    plt.tight_layout()
    (B.FT / "qc").mkdir(exist_ok=True)
    plt.savefig(B.FT / "qc" / f"align_{cid}.png", dpi=70)
    plt.close(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    ids = a.ids.split(",")
    assert all(i.startswith("train_") for i in ids)
    if a.mock:
        B.C5DIR = B.FT / "mock_c5"
        B.C5DIRS = [B.C5DIR]
        for cid in ids:
            make_mock(cid, B.C5DIR)
    out = []
    for cid in ids:
        r = verify(cid)
        out.append(r)
        print(json.dumps(r), flush=True)
    json.dump(out, open(B.FT / "qc" / f"align_{'mock' if a.mock else 'c5'}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
