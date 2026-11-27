"""Step A: lobe-level quantitative features for severe atelectasis (CPU only, reads owl18/ft_cache, no CTDATA / no hdd.lock).

Inputs per case (built by finetune_plan/build_cache.py from TS 'total' fast masks, train/dev only):
  C  lung crop 1.5 mm iso int16 HU, MC lobe labels on C grid (1 LUL, 2 LLL, 3 RUL, 4 RML, 5 RLL)
  A  full chest 3 mm iso int16 HU, M3 TS 117-class mask on A grid
  arrays are canonical RAS -> (z, y, x): z up (superior), y anterior, x toward patient's right.
Per lobe: volume, HU distribution (mean / median / percentiles / sd), fraction > -500, > -100, < -950,
  'solid' tissue = HU > -300 after a binary opening (removes vessels < ~6 mm) -> solid ml and largest solid component ml,
  posterior-third > -500 fraction, centroid / extent (normalised to the lung bbox).
From A/M3: trachea / heart / mediastinum LR offset vs spine, diaphragm (lung base) height per side, per-slice convex hull of each
  hemithorax lung -> hull volume, lung/hull ratio, and non-aerated (> -300 HU) tissue inside the hull that is not lung lobe and not a
  TS-labelled organ ('hull defect', catches collapsed lung that TS excluded + effusion).
No labels are read.  Output: work/lobe_feats.jsonl (one json per case, resumable).  Stop: touch work/STOP_FEATS.
usage: python lobe_feats.py [--workers 5] [--limit N]
"""
import argparse, json, os, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np

FT = Path("/media/daikso/Tony/CT-rate/owl18/ft_cache")
OUT = Path("/media/daikso/Tony/CT-rate/owl18/atelectasis_severe_img/work")
SPLIT = "/media/daikso/Tony/CT-rate/owl18/split.csv"
LOBES = ["LUL", "LLL", "RUL", "RML", "RLL"]
SIDE = {"LUL": "L", "LLL": "L", "RUL": "R", "RML": "R", "RLL": "R"}
V15 = 1.5 ** 3 / 1000.0   # ml per C voxel
V3 = 27 / 1000.0          # ml per A voxel
# TS total ids (M3): lung lobes 10-14, trachea 16, heart 51, vertebrae T1..T12 = 43..32, liver 5, spleen 1, stomach 6
ORG_EXCL = None


def rd(k, cid):
    import blosc2
    return blosc2.unpack_array2((FT / k / f"{cid}.b2").read_bytes())


def lobe_stats(C, MC):
    from scipy import ndimage
    f = {}
    solid = ndimage.binary_opening(C > -300, structure=ndimage.generate_binary_structure(3, 1), iterations=2)
    zz = np.where(np.isin(MC, [1, 2, 3, 4, 5]).any((1, 2)))[0]
    lz0, lz1 = (zz.min(), zz.max() + 1) if len(zz) else (0, MC.shape[0])
    for i, nm in enumerate(LOBES, 1):
        m = MC == i
        n = int(m.sum())
        f[f"{nm}_vol"] = n * V15
        if n < 50:
            for k in ["mean", "med", "p05", "p25", "p75", "p95", "sd", "f500", "f100", "f950", "d500", "d100", "solid", "solidcc",
                      "fsolid", "postf500", "cz", "cy", "cx", "ez"]:
                f[f"{nm}_{k}"] = np.nan
            continue
        v = C[m].astype(np.float32)
        q = np.percentile(v, [5, 25, 50, 75, 95])
        f[f"{nm}_mean"] = float(v.mean()); f[f"{nm}_sd"] = float(v.std())
        f[f"{nm}_p05"], f[f"{nm}_p25"], f[f"{nm}_med"], f[f"{nm}_p75"], f[f"{nm}_p95"] = map(float, q)
        f[f"{nm}_f500"] = float((v > -500).mean()); f[f"{nm}_f100"] = float((v > -100).mean()); f[f"{nm}_f950"] = float((v < -950).mean())
        f[f"{nm}_d500"] = float((v > -500).sum() * V15); f[f"{nm}_d100"] = float((v > -100).sum() * V15)
        sm = solid & m
        ns = int(sm.sum())
        f[f"{nm}_solid"] = ns * V15; f[f"{nm}_fsolid"] = ns / n
        if ns:
            lab, k = ndimage.label(sm)
            f[f"{nm}_solidcc"] = float(np.bincount(lab.ravel())[1:].max() * V15)
        else:
            f[f"{nm}_solidcc"] = 0.0
        idx = np.nonzero(m)
        z, y, x = idx
        f[f"{nm}_cz"] = float((z.mean() - lz0) / max(lz1 - lz0, 1))
        f[f"{nm}_cy"] = float(y.mean() / MC.shape[1]); f[f"{nm}_cx"] = float(x.mean() / MC.shape[2])
        f[f"{nm}_ez"] = float((np.percentile(z, 98) - np.percentile(z, 2)) * 1.5)
        # posterior third of the lobe (low y = posterior in RAS)
        y0, y1 = np.percentile(y, 2), np.percentile(y, 98)
        post = y <= y0 + (y1 - y0) / 3
        f[f"{nm}_postf500"] = float((C[z[post], y[post], x[post]] > -500).mean()) if post.any() else np.nan
    return f


def chest_stats(A, M3):
    from scipy import ndimage
    from skimage.morphology import convex_hull_image
    f = {}
    left = np.isin(M3, [10, 11]); right = np.isin(M3, [12, 13, 14])
    lung = left | right
    if not lung.any():
        return f
    lx = np.nonzero(lung)
    width = (np.percentile(lx[2], 99) - np.percentile(lx[2], 1)) * 3.0
    f["thorax_width_mm"] = float(width)
    vert = np.isin(M3, list(range(32, 44)))   # T12..T1
    spx = np.nonzero(vert)[2].mean() if vert.any() else np.nan
    f["spine_found"] = float(vert.any())
    for nm, ids in (("trachea", [16]), ("heart", [51]), ("esoph", [15]), ("aorta", [52])):
        m = np.isin(M3, ids)
        if m.any() and np.isfinite(spx):
            f[f"{nm}_xoff"] = float((np.nonzero(m)[2].mean() - spx) * 3.0 / width)
            f[f"{nm}_ml"] = float(m.sum() * V3)
        else:
            f[f"{nm}_xoff"] = np.nan; f[f"{nm}_ml"] = float(m.sum() * V3)
    # lung centre of mass vs spine (whole mediastinum shift proxy): midpoint between the lungs' medial edges per slice
    meds = []
    for z in np.unique(lx[0]):
        lxs = np.nonzero(left[z])[1]; rxs = np.nonzero(right[z])[1]
        if len(lxs) > 20 and len(rxs) > 20:
            # x increases toward patient's right: right lung has larger x; medial edges = left lung max-x? -> left lung lies at small x
            meds.append((np.percentile(lxs, 97) + np.percentile(rxs, 3)) / 2.0)
    f["mediast_mid_xoff"] = float((np.mean(meds) - spx) * 3.0 / width) if meds and np.isfinite(spx) else np.nan
    # diaphragm / lung base height per side (z low percentile), and apex
    for s, m in (("L", left), ("R", right)):
        zs = np.nonzero(m)[0]
        f[f"base_{s}_z"] = float(np.percentile(zs, 1) * 3.0) if len(zs) else np.nan
        f[f"apex_{s}_z"] = float(np.percentile(zs, 99) * 3.0) if len(zs) else np.nan
        f[f"vol3_{s}"] = float(m.sum() * V3)
    f["base_R_minus_L_mm"] = f["base_R_z"] - f["base_L_z"]
    f["height_R_minus_L_mm"] = (f["apex_R_z"] - f["base_R_z"]) - (f["apex_L_z"] - f["base_L_z"])
    liver = M3 == 5
    f["liver_top_minus_Rbase_mm"] = float(np.percentile(np.nonzero(liver)[0], 99) * 3.0 - f["base_R_z"]) if liver.any() else np.nan
    # per-slice convex hull of each lung side -> hull volume, defect, non-aerated tissue inside hull not lung & not TS organ
    organ = (M3 > 0) & ~lung
    for s, m in (("L", left), ("R", right)):
        hv = dv = dd = 0
        for z in np.unique(np.nonzero(m)[0]):
            sl = m[z]
            if sl.sum() < 10:
                continue
            h = convex_hull_image(sl)
            hv += h.sum()
            dfc = h & ~sl & ~organ[z]
            dv += dfc.sum(); dd += (dfc & (A[z] > -300)).sum()
        f[f"hull_{s}_ml"] = hv * V3; f[f"hulldef_{s}_ml"] = dv * V3; f[f"hulldense_{s}_ml"] = dd * V3
        f[f"lung_hull_ratio_{s}"] = (m.sum() / hv) if hv else np.nan
    return f


def one(cid):
    try:
        if (OUT / "STOP_FEATS").exists():
            return None
        t = time.time()
        C = rd("C", cid); MC = rd("MC", cid)
        f = {"volume": cid}
        f.update(lobe_stats(C, MC)); del C, MC
        A = rd("A", cid); M3 = rd("M3", cid)
        f.update(chest_stats(A, M3))
        f["sec"] = round(time.time() - t, 2)
        return json.dumps({k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in f.items()})
    except Exception as e:  # noqa: BLE001
        return json.dumps({"volume": cid, "error": repr(e)[:300]})


def init():
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        os.nice(10)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=5); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(OUT / "lobe_feats.jsonl"))
    a = ap.parse_args()
    import csv
    split = {r["volume"]: r["split"] for r in csv.DictReader(open(SPLIT))}
    ids = sorted(p.stem for p in (FT / "meta").glob("*.json"))
    ids = [i for i in ids if split.get(i) in ("train", "dev")]   # never test_locked / official valid
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try:
                done.add(json.loads(l)["volume"])
            except Exception:
                pass
    todo = [i for i in ids if i not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(time.strftime("%F %T"), f"{len(ids)} ids, {len(done)} done, {len(todo)} todo, workers {a.workers}", flush=True)
    t0 = time.time(); n = 0
    with mp.get_context("fork").Pool(a.workers, initializer=init, maxtasksperchild=500) as pool, open(a.out, "a") as fh:
        for r in pool.imap_unordered(one, todo, chunksize=4):
            if r is None:
                continue
            fh.write(r + "\n"); n += 1
            if n % 500 == 0:
                fh.flush()
                el = time.time() - t0
                print(time.strftime("%F %T"), f"{n}/{len(todo)}  {el / n:.2f} s/case  ETA {(len(todo) - n) * el / n / 60:.0f} min", flush=True)
    print(time.strftime("%F %T"), "finished", n, flush=True)


if __name__ == "__main__":
    main()
