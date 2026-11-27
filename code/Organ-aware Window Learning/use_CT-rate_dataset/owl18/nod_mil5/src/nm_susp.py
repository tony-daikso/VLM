#!/usr/bin/env python3
"""nod_mil5 V2: 'suspicious patch' selection by a FIXED HU rule on the 5 mm crop (image HU + 5 mm TS lung mask only;
no detector output is read in `select`).

Rule (per case, on the 0.7 mm in-plane / 5 mm slab crop):
  1. lung   = 5 mm TS lobes (10-14) resampled to the crop, holes filled per slab (2D) so lesions enclosed by lung count
  2. dense  = lung & HU > -400
  3. open   = per-slab 2D binary opening with a 3x3 cross (removes 1-2 px = <~1.4 mm threads: small vessels / septa)
  4. comps  = 3D connected components (26-conn) of `open` across the 5 mm slabs
  5. keep a component if  VMIN <= volume <= VMAX mm3, z extent <= ZMAX slabs, in-plane bbox extent <= XYMAX mm
     (large / long components = vessel trees, hilum, atelectasis bands, chest-wall contact; tiny = noise)
     and its max in-plane thickness (2 x EDT max) >= TMIN mm; ZRULE: z extent <= max(2, ceil(thickness/5 mm)+1) slabs
     (a thin structure crossing many 5 mm slabs = through-plane vessel); ELONG: largest cross-section major/minor axis
     <= ELONG (in-plane vessel; only for components thinner than ETH mm); ZSLACK = extra slabs in ZRULE; CAP: keep only the CAP thickest components (ties: larger volume)
  6. seed points = per-slab centroid of every kept component on every slab it occupies
  7. keep grid patch (centre slab s) if a seed of slab s lies in its inner 48 px box (>= 8 px from the border)
  8. bag floor: if fewer than MINBAG patches, add random lung grid patches (fixed seed) up to MINBAG
Output: work/susp_<tag>/<id>.npz (keep = indices into meta grid, comps stats).
`evaluate` (analysis only) scores how often det5v2 candidates (pmax>=.5, top candidate of 確定 cases) are in the kept set.
usage: nm_susp.py select <tag> <workers> [KEY=value ...] | evaluate <tag>"""
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nm_common as C  # noqa: E402

P = dict(VMIN=10.0, VMAX=20000.0, ZMAX=6, XYMAX=35.0, TMIN=0.0, HU=-400.0, MINBAG=32, ELONG=0.0, ZRULE=0, CAP=0, ZSLACK=1, ETH=1e9)


def init(params):
    os.nice(10)
    os.environ["OMP_NUM_THREADS"] = "1"
    P.update(params)


def select_one(a):
    vol, out = a
    from scipy import ndimage as ndi
    t0 = time.time()
    fo = f"{out}/{vol}.npz"
    if os.path.exists(fo):
        return vol, "skip", {}
    m = np.load(f"{C.ROOT}/work/meta/{vol}.npz")
    R = np.load(f"{C.ROOT}/work/crops/{vol}.npy")
    S, X, Y = R.shape
    lung = np.unpackbits(m["lung_pack"])[:S * X * Y].reshape(S, X, Y).astype(bool)
    G = m["grid"].astype(int)
    for s in range(S):
        if lung[s].any():
            lung[s] = ndi.binary_fill_holes(lung[s])
    D = lung & (R > P["HU"])
    cross = ndi.generate_binary_structure(2, 1)
    for s in range(S):
        if D[s].any():
            D[s] = ndi.binary_opening(D[s], cross)
    lab, n = ndi.label(D, np.ones((3, 3, 3), bool))
    vv = C.SP * C.SP * 5.0
    seeds = []
    st = dict(n_comp=int(n), n_keep=0)
    if n:
        objs = ndi.find_objects(lab)
        cnt = np.bincount(lab.ravel(), minlength=n + 1)
        cand = []
        for j, sl in enumerate(objs, 1):
            vol_mm = cnt[j] * vv
            if not (P["VMIN"] <= vol_mm <= P["VMAX"]):
                continue
            zext = sl[0].stop - sl[0].start
            xyext = max(sl[1].stop - sl[1].start, sl[2].stop - sl[2].start) * C.SP
            if zext > P["ZMAX"] or xyext > P["XYMAX"]:
                continue
            mk = lab[sl] == j
            th = max(ndi.distance_transform_edt(np.pad(mk[k], 1)).max() for k in range(mk.shape[0])) * 2 * C.SP
            if th < P["TMIN"]:
                continue
            if P["ZRULE"] and zext > max(2, int(np.ceil(th / 5.0)) + int(P["ZSLACK"])):     # thin through-plane tube = vessel
                continue
            if P["ELONG"] > 0 and th < P["ETH"]:                                               # in-plane elongation of the largest cross-section
                k = int(np.argmax(mk.sum((1, 2))))
                xx, yy = np.nonzero(mk[k])
                if len(xx) >= 3:
                    ev = np.linalg.eigvalsh(np.cov(np.stack([xx, yy]).astype(float)) + 0.25 * np.eye(2))
                    if np.sqrt(ev[1] / ev[0]) > P["ELONG"]:
                        continue
            cand.append((th, cnt[j], sl, mk))
        if P["CAP"] > 0:
            cand.sort(key=lambda t: (-t[0], -t[1]))
            cand = cand[:int(P["CAP"])]
        for th, _, sl, mk in cand:
            st["n_keep"] += 1
            for k in range(mk.shape[0]):
                if mk[k].any():
                    cx, cy = ndi.center_of_mass(mk[k])
                    seeds.append((sl[0].start + k, sl[1].start + cx, sl[2].start + cy))
    seeds = np.array(seeds, np.float32).reshape(-1, 3)
    keep = np.zeros(len(G), bool)
    b = 8
    for s in np.unique(seeds[:, 0]).astype(int):
        q = seeds[seeds[:, 0] == s]
        gi = np.where(G[:, 0] == s)[0]
        if not len(gi):
            continue
        g = G[gi]
        inside = ((g[:, None, 1] + b <= q[None, :, 1]) & (q[None, :, 1] < g[:, None, 1] + C.PS - b) &
                  (g[:, None, 2] + b <= q[None, :, 2]) & (q[None, :, 2] < g[:, None, 2] + C.PS - b)).any(1)
        keep[gi[inside]] = True
    n_rule = int(keep.sum())
    if n_rule < P["MINBAG"]:
        r = np.random.default_rng(zlib.crc32(vol.encode()))
        rest = np.where(~keep)[0]
        keep[r.choice(rest, min(P["MINBAG"] - n_rule, len(rest)), replace=False)] = True
    idx = np.where(keep)[0].astype(np.int32)
    st.update(N_grid=len(G), N_rule=n_rule, N=len(idx), n_seed=len(seeds), sec=time.time() - t0)
    np.savez(fo, keep=idx, n_rule=n_rule, params=json.dumps(P), stats=json.dumps(st))
    return vol, "ok", st


def select(tag, nw, params):
    import pandas as pd
    out = f"{C.ROOT}/work/susp_{tag}"
    os.makedirs(out, exist_ok=True)
    ids = list(pd.read_csv(f"{C.ROOT}/work/cohort_pilot.csv").volume)
    t = time.time()
    with Pool(nw, initializer=init, initargs=(params,)) as p:
        rows = [dict(volume=v, **s) for v, k, s in p.imap_unordered(select_one, [(v, out) for v in ids], chunksize=4) if k == "ok"]
    json.dump(dict(P, **params, wall_sec=time.time() - t, n=len(rows)), open(f"{out}/_params.json", "w"), indent=1)
    if rows:
        pd.DataFrame(rows).to_csv(f"{out}/_stats.csv", index=False)
    print(f"select {tag}: {len(rows)} cases in {time.time() - t:.0f} s", flush=True)


def evaluate(tag):
    """analysis only: det5v2 top candidate (pmax>=.5) of 確定 cases inside the kept set?"""
    import pandas as pd
    import nm_cover as V
    out = f"{C.ROOT}/work/susp_{tag}"
    D = pd.read_csv(f"{C.ROOT}/work/cohort_pilot.csv")
    rows = []
    for _, r in D.iterrows():
        z = np.load(f"{out}/{r.volume}.npz"); keep = z["keep"]
        m = np.load(f"{C.ROOT}/work/meta/{r.volume}.npz"); G = m["grid"].astype(int)[keep]
        row = dict(volume=r.volume, y=int(r.y), part=r.part, deny=bool(r.deny), N=len(keep), N_rule=int(z["n_rule"]))
        if r.y == 2:
            d = C.load_det(r.volume); sel = d["pmax"] >= 0.5
            if sel.any():
                j = int(np.argmax(np.where(sel, d["pmax"], -1)))
                cs, cx, cy = C.det_to_crop({k: v[[j]] for k, v in d.items()}, m)
                a = V.contain(G, cs[0], cx[0], cy[0], "any"); c = V.contain(G, cs[0], cx[0], cy[0], "centre")
                e = float(d["eqd_mm"][j])
                row.update(eqd=e, stratum=V.stratum(e), k_any=int(a.sum()), k_centre=int(c.sum()),
                           **{f"p{n}_any": V.p_hit(len(G), int(a.sum()), n) for n in (256, 512)},
                           **{f"p{n}_centre": V.p_hit(len(G), int(c.sum()), n) for n in (256, 512)})
        rows.append(row)
    R = pd.DataFrame(rows); R.to_csv(f"{C.ROOT}/tables/susp_{tag}_eval.csv", index=False)
    print(f"## susp {tag}: N (kept patches) by class\n", R.groupby("y").N.describe(percentiles=[.1, .5, .9]).round(0).to_string())
    print("N_rule == 0 fraction by class:", R.assign(z=R.N_rule == 0).groupby("y").z.mean().round(3).to_dict())
    Q = R[R.y == 2].dropna(subset=["k_any"])
    order = ["<5 mm", "5-10 mm", ">10 mm", "all"]
    T = pd.concat([Q, Q.assign(stratum="all")]).groupby("stratum").agg(
        cases=("volume", "count"), N_med=("N", "median"), any_in_set=("k_any", lambda x: float((x > 0).mean())),
        centre_in_set=("k_centre", lambda x: float((x > 0).mean())), P256_any=("p256_any", "mean"),
        P256_centre=("p256_centre", "mean"), P512_any=("p512_any", "mean"), P512_centre=("p512_centre", "mean")).reindex(order)
    print("## 確定 top det5v2 candidate (analysis only)\n", T.round(3).to_string())
    for part in ("tr", "val"):
        q = Q[Q.part == part]
        print(f"  part {part}: cases {len(q)} any_in_set {(q.k_any > 0).mean():.3f} centre_in_set {(q.k_centre > 0).mean():.3f} "
              f"P256_any {q.p256_any.mean():.3f} N_med {q.N.median():.0f}")
    T.round(3).to_csv(f"{C.ROOT}/tables/susp_{tag}_hit.csv")


if __name__ == "__main__":
    if sys.argv[1] == "select":
        params = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in sys.argv[4:]}
        assert set(params) <= set(P), params
        select(sys.argv[2], int(sys.argv[3]), params)
    else:
        evaluate(sys.argv[2])
