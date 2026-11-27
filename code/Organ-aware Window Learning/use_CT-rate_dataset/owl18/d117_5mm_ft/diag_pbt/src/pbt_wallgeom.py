"""d117_5mm_ft/diag_pbt H2b (CT-rate CPU, sample only): how is airway wall thickness measured on the 5 mm segmentations, and
does a size-stratified / anisotropy-correct wall thickness separate 支氣管周圍增厚 better with the fine-tuned segmentation?
Input: ONLY seg5_orig/<id>.b2 and seg5_ft/<id>.b2 (argmax of Dataset117 orig / 5 mm-ft on the 5.0 mm slab input, canonical
(X,Y,Z) on VS 0.703x0.703x1.0).  Pilot TRAIN ids only (random 100 PBT+ / 100 PBT-, seed 0); dev / test never read.
No lung mask (stage deleted) -> all lumen skeleton points with lumen diameter <= 12 mm (drops trachea / main bronchi).
Per skeleton point of the lumen:
  wt_cdt  = quant definition (ae5_quant: chamfer (chessboard+taxicab)/2 x geometric-mean voxel 0.791 mm), outer - lumen radius
  wt_edt3 = exact anisotropic EDT (sampling 0.703, 0.703, 1.0)
  wt_2d   = in-plane only EDT (z sampling 1e3)
Per case: median of each, by lumen-diameter bin, + fraction of points with no wall (wt=0) + wall-voxel distance to lumen.
usage: OMP_NUM_THREADS=1 nice -n 10 python -B pbt_wallgeom.py [--n 100] [--workers 3]"""
import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
D = O + "/d117_5mm_ft"
RES = D + "/diag_pbt/results/"
VS = (0.703125, 0.703125, 1.0)
BINS = [(0, 2), (2, 4), (4, 8), (8, 12.01)]


def guard(p):
    rp = os.path.realpath(p)
    assert rp.startswith((D + "/seg5_orig/", D + "/seg5_ft/")), rp
    return rp


def one(args):
    cid, m = args
    import blosc2
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize
    t = time.time()
    seg = blosc2.unpack_array2(open(guard(f"{D}/seg5_{m}/{cid}.b2"), "rb").read())
    lum, wall = seg == 1, seg == 2
    aw = lum | wall
    nz = np.nonzero(aw)
    bb = tuple(slice(max(int(w.min()) - 2, 0), int(w.max()) + 3) for w in nz)
    lum, wall, aw = lum[bb], wall[bb], aw[bb]
    g = 0.5 * float(np.prod(VS)) ** (1 / 3)

    def cdt(x):
        return (ndi.distance_transform_cdt(x, metric="chessboard") + ndi.distance_transform_cdt(x, metric="taxicab")) * g
    sk = skeletonize(lum).astype(bool)
    co = tuple(np.argwhere(sk).T)
    rl = {"cdt": cdt(lum)[co], "edt3": ndi.distance_transform_edt(lum, sampling=VS)[co],
          "2d": ndi.distance_transform_edt(lum, sampling=(VS[0], VS[1], 1e3))[co]}
    ro = {"cdt": cdt(aw)[co], "edt3": ndi.distance_transform_edt(aw, sampling=VS)[co],
          "2d": ndi.distance_transform_edt(aw, sampling=(VS[0], VS[1], 1e3))[co]}
    dlum = 2 * rl["edt3"]
    keep = dlum <= 12
    o = {"id": cid, "model": m, "n_skel": int(keep.sum()), "wall_ml": float(wall.sum()) * np.prod(VS) / 1000,
         "lum_ml": float(lum.sum()) * np.prod(VS) / 1000}
    for k in rl:
        wt = np.maximum(ro[k] - rl[k], 0)[keep]
        o[f"wt_{k}_med"] = float(np.median(wt)) if wt.size else np.nan
        o[f"wt_{k}_p75"] = float(np.percentile(wt, 75)) if wt.size else np.nan
        o[f"wt_{k}_zero_frac"] = float((wt <= 1e-6).mean()) if wt.size else np.nan
        o[f"wtr_{k}_med"] = float(np.median(wt / np.maximum(ro[k][keep], 1e-3))) if wt.size else np.nan
        o[f"wt_{k}_nuniq"] = int(np.unique(np.round(wt, 3)).size)
        for lo, hi in BINS:
            s = keep & (dlum >= lo) & (dlum < hi)
            w2 = np.maximum(ro[k] - rl[k], 0)[s]
            o[f"wt_{k}_med_d{lo}-{int(hi)}"] = float(np.median(w2)) if w2.size >= 5 else np.nan
    for lo, hi in BINS:
        o[f"npts_d{lo}-{int(hi)}"] = int((keep & (dlum >= lo) & (dlum < hi)).sum())
    # wall shell thickness independent of skeleton: distance of each wall voxel to the nearest lumen voxel
    dw = ndi.distance_transform_edt(~lum, sampling=VS)[wall]
    dw2 = ndi.distance_transform_edt(~lum, sampling=(VS[0], VS[1], 1e3))[wall]
    o["wallvox_dist3_med"] = float(np.median(dw)) if dw.size else np.nan
    o["wallvox_dist3_p90"] = float(np.percentile(dw, 90)) if dw.size else np.nan
    o["wallvox_inplane_frac_gt2mm"] = float((dw2 > 2).mean()) if dw2.size else np.nan   # wall voxels with no lumen within 2 mm in-plane (z-capped wall)
    o["sec"] = time.time() - t
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    M = pd.read_pickle(O + "/bronchiectasis_analysis/work/master.pkl")
    M = M[[c for c in M.columns if not c.startswith("s_")]]
    P = pd.read_csv(O + "/airway_emb_5mm/lists/pilot_meta.csv", index_col=0)
    ptr = list(P[P.split == "train"].index)
    T = M.loc[ptr]
    assert (T.split == "train").all()
    rng = np.random.default_rng(0)
    pos = sorted(rng.choice(T.index[T.y_peribronchial_thickening == 1], a.n, replace=False))
    neg = sorted(rng.choice(T.index[T.y_peribronchial_thickening == 0], a.n, replace=False))
    ids = pos + neg
    jobs = [(i, m) for i in ids for m in ("orig", "ft")]
    rows = []
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=os.nice, initargs=(10,), maxtasksperchild=20) as pool:
        for k, r in enumerate(pool.imap_unordered(one, jobs), 1):
            rows.append(r)
            if k % 20 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {k}/{len(jobs)} {(time.time() - t0) / k:.1f} s/job", flush=True)
    R = pd.DataFrame(rows)
    R["y_pbt"] = T.loc[R.id, "y_peribronchial_thickening"].values
    R["y_be"] = T.loc[R.id, "y_bronchiectasis"].values
    R.to_csv(RES + "h2b_wallgeom_cases.csv", index=False)
    import sys
    sys.path.insert(0, O + "/bronchiectasis_analysis/src")
    from ba_common import auroc
    out = []
    for c in [c for c in R.columns if c.startswith(("wt", "wall", "n_skel", "lum_ml", "npts"))]:
        r = {"特徵": c}
        for m in ("orig", "ft"):
            S = R[R.model == m]
            r[f"中位數 {m}"] = S[c].median()
            r[f"AUROC PBT {m}"] = auroc(S.y_pbt.values, S[c].values.astype(float))
            r[f"AUROC BE {m}"] = auroc(S.y_be.values, S[c].values.astype(float))
        out.append(r)
    S = pd.DataFrame(out)
    S.to_csv(RES + "h2b_wallgeom_summary.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print(S.round(3).to_string())
    print(json.dumps({"n_pos": len(pos), "n_neg": len(neg), "n_be_in_sample": int(R[R.model == "ft"].y_be.sum()),
                      "sec_per_job": float(R.sec.mean())}))


if __name__ == "__main__":
    main()
