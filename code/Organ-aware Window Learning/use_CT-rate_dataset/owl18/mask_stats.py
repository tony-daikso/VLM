#!/usr/bin/env python3
"""Step 2 (read-only): statistics of candidate chest units on a sample of the existing TotalSegmentator masks.

Masks: /media/daikso/Tony/A6000/ctrate_radar/masks/{volume}.nii.gz  (TS 2.18 `total` --fast, 117 classes, stored on
the ORIGINAL CT grid, LPS). Nothing is written next to them.
Per sampled scan and per candidate unit (a set of TS classes): volume (ml), number of voxels on a 3 mm grid
(= volume / 27 mm3), bounding-box extent in mm along (LR, AP, SI), whether the unit touches the first / last slice
(truncated by the scan range), and the number of 112x112x128 @ 3 mm tiles Merlin's patches.tiles_for would make
(patch = 336 mm SI x 336 mm AP x 384 mm LR, overlap 0.25).
Also: orientation codes, voxel spacing, and (for --time-ct N scans) the time to read the CT and resample it to 3 mm.

Sample: --n scans drawn with seed 0 from split == train (never dev / test_locked).
Outputs: <out>/mask_stats_per_case.csv, <out>/mask_stats.md
"""
import argparse
import math
import os
import time
from multiprocessing import Pool

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from scipy import ndimage

MASK_DIR = "/media/daikso/Tony/A6000/ctrate_radar/masks"
CT_ROOT = "/media/daikso/CTDATA/CT-RATE/dataset"
PATCH_MM = {"LR": 128 * 3.0, "AP": 112 * 3.0, "SI": 112 * 3.0}
OVERLAP = 0.25
UNITS = None
NAME2ID = None


def n_tiles(ext_mm):
    n = 1
    for ax, e in zip(("LR", "AP", "SI"), ext_mm):
        if e > PATCH_MM[ax]:
            n *= math.ceil((e - PATCH_MM[ax]) / (PATCH_MM[ax] * (1 - OVERLAP))) + 1
    return n


def one(vol):
    try:
        img = nib.load(os.path.join(MASK_DIR, vol + ".nii.gz"))
        lab = np.asanyarray(img.dataobj)
        zoom = np.array(img.header.get_zooms()[:3], float)
        codes = "".join(nib.aff2axcodes(img.affine))
        # array axes -> anatomical axes
        ax_of = {c: i for i, c in enumerate(codes)}
        ia = [ax_of.get("L", ax_of.get("R")), ax_of.get("P", ax_of.get("A")), ax_of.get("S", ax_of.get("I"))]
        cnt = np.bincount(lab.ravel(), minlength=118)
        objs = ndimage.find_objects(lab, max_label=117)
        vox_ml = float(np.prod(zoom)) / 1000.0
        rows = []
        for u, names in UNITS.items():
            ids = [NAME2ID[n] for n in names]
            nv = int(sum(cnt[i] for i in ids))
            r = {"volume": vol, "unit": u, "ml": nv * vox_ml, "vox3mm": nv * vox_ml * 1000 / 27.0}
            bb = [objs[i - 1] for i in ids if objs[i - 1] is not None]
            if bb:
                lo = [min(b[a].start for b in bb) for a in range(3)]
                hi = [max(b[a].stop for b in bb) for a in range(3)]
                ext = [(hi[a] - lo[a]) * zoom[a] for a in ia]
                r.update(ext_LR=ext[0], ext_AP=ext[1], ext_SI=ext[2], tiles=n_tiles(ext),
                         cut_z=bool(lo[ia[2]] == 0 or hi[ia[2]] == lab.shape[ia[2]]))
            rows.append(r)
        meta = {"volume": vol, "codes": codes, "sx": zoom[ia[0]], "sy": zoom[ia[1]], "sz": zoom[ia[2]],
                "fov_LR": lab.shape[ia[0]] * zoom[ia[0]], "fov_AP": lab.shape[ia[1]] * zoom[ia[1]],
                "fov_SI": lab.shape[ia[2]] * zoom[ia[2]]}
        return rows, meta
    except Exception as e:  # noqa: BLE001
        return [], {"volume": vol, "error": repr(e)}


def time_ct(vol):
    sp, p, sc = vol.split("_")[0], "_".join(vol.split("_")[:2]), "_".join(vol.split("_")[:3])
    path = os.path.join(CT_ROOT, f"{sp}_fixed", p, sc, vol + ".nii.gz")
    t = time.time()
    img = nib.load(path)
    arr = np.asanyarray(img.dataobj)
    t_read = time.time() - t
    t = time.time()
    zoom = np.array(img.header.get_zooms()[:3], float)
    small = ndimage.zoom(arr.astype(np.float32), zoom / 3.0, order=1)
    t_rs = time.time() - t
    return {"volume": vol, "size_mb": os.path.getsize(path) / 2**20, "shape": "x".join(map(str, arr.shape)),
            "read_s": t_read, "resample3mm_s": t_rs, "shape3mm": "x".join(map(str, small.shape)),
            "hu_min": float(arr.min()), "hu_p50": float(np.median(arr[::4, ::4, ::4])), "hu_max": float(arr.max()),
            "slope_inter": str(img.header.get_slope_inter())}


def main():
    global UNITS, NAME2ID
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="/media/daikso/Tony/CT-rate/owl18/split.csv")
    ap.add_argument("--units", required=True, help="yaml: unit -> list of TS class names (organ_map_chest.yaml + candidates)")
    ap.add_argument("--out", default="/media/daikso/Tony/CT-rate/owl18/mask_stats")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--time-ct", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import json
    NAME2ID = {v: int(k) for k, v in json.load(open(os.path.join(MASK_DIR, "class_map.json")))["class_map"].items()}
    UNITS = yaml.safe_load(open(a.units))
    spl = pd.read_csv(a.split)
    vols = spl.loc[spl["split"] == "train", "volume"].sample(a.n, random_state=0).tolist()
    t0 = time.time()
    with Pool(a.procs) as pool:
        res = pool.map(one, vols, chunksize=2)
    rows = [r for rr, _ in res for r in rr]
    meta = pd.DataFrame([m for _, m in res])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "mask_stats_per_case.csv"), index=False)
    meta.to_csv(os.path.join(a.out, "mask_stats_meta.csv"), index=False)
    n = meta["codes"].notna().sum() if "codes" in meta else 0
    L = [f"# mask stats: {n} train scans (seed 0), {time.time() - t0:.0f}s with {a.procs} procs\n",
         f"patch = {PATCH_MM['SI']:.0f} mm SI x {PATCH_MM['AP']:.0f} mm AP x {PATCH_MM['LR']:.0f} mm LR (112x112x128 @ 3 mm); "
         "present = >= 100 voxels on the 3 mm grid (Merlin min_organ_voxels)\n",
         "orientation codes: " + str(meta["codes"].value_counts().to_dict()),
         "spacing mm (median [min, max]): " + ", ".join(
             f"{c} {meta[c].median():.2f} [{meta[c].min():.2f}, {meta[c].max():.2f}]" for c in ("sx", "sy", "sz")),
         "FOV mm (median [p5, p95]): " + ", ".join(
             f"{c[4:]} {meta[c].median():.0f} [{meta[c].quantile(.05):.0f}, {meta[c].quantile(.95):.0f}]" for c in ("fov_LR", "fov_AP", "fov_SI")),
         "errors: " + str(meta["error"].dropna().tolist() if "error" in meta else []), "",
         "| unit | present rate | ml median [p5, p95] | 3mm voxels p5 | ext LR mm med / p95 / max | ext AP | ext SI | fits one patch | max tiles | cut by scan range (z) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for u in UNITS:
        d = df[df["unit"] == u]
        pr = d[d["vox3mm"] >= 100]
        q = lambda c, s=pr: f"{s[c].median():.0f} / {s[c].quantile(.95):.0f} / {s[c].max():.0f}" if len(s) else "-"
        L.append(f"| {u} | {len(pr) / max(n, 1):.3f} | {pr['ml'].median():.1f} [{pr['ml'].quantile(.05):.1f}, {pr['ml'].quantile(.95):.1f}] | "
                 f"{pr['vox3mm'].quantile(.05):.0f} | {q('ext_LR')} | {q('ext_AP')} | {q('ext_SI')} | "
                 f"{(pr['tiles'] == 1).mean():.3f} | {pr['tiles'].max():.0f} | {pr['cut_z'].astype(float).mean():.3f} |" if len(pr)
                 else f"| {u} | 0 | - | - | - | - | - | - | - | - |")
    if a.time_ct:
        T = pd.DataFrame([time_ct(v) for v in vols[:a.time_ct]])
        L += ["", "## CT read / resample timing (single process, HDD)", "", "```", T.round(2).to_string(index=False), "```"]
    open(os.path.join(a.out, "mask_stats.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("DONE")


if __name__ == "__main__":
    main()
