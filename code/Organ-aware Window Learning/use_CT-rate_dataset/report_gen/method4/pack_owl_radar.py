#!/usr/bin/env python3
"""CT-RATE method 4: RADAR organ tokens + OWL unit tokens -> one npz per volume (multi-source token_meta).

in : ctrate_radar.h5 (as pack_radar.py: whole_emb + organ_emb [36, 256], organ_present)
     OWL cache emb_matrix.npz (owl_probe.py cache: E [N, 16 units, 4 windows, 448] fp16, P [N, 16] bool, vol, units)
     owl18 split.csv (only train + dev volumes are packed; test_locked / exclude are never touched)
out: <out>/main/<volume>.npz  tok [27 + 16, 1792] fp16 = RADAR tokens (whole + 26 organs, 256 dims, zero-padded to
                                1792) then OWL tokens (one per unit, 4 windows concatenated = 1792 dims);
                              mask [43] bool (RADAR: organ_present & non-zero; OWL: unit present)
     <out>/token_meta.csv     tok, group, unit, region, window, pool, src, dim   (src radar | owl; dim 256 | 1792)
                              -> m4_model.ImageAdapter switches to one LayerNorm + Linear per source
     <out>/manifest.csv       study_id, path, n_valid, split
     <out>/owl_zstats.npz     per-unit z-score mean / std [16, 1792] (TRAIN rows, present units only)
     <out>/pack_meta.json
RADAR part = pack_radar.py unchanged (raw fp16 values, organs with train presence >= --min-present).
OWL part   = per-unit z-score of the 4-window concat, statistics from TRAIN volumes only (absent unit -> 0, mask False).
usage: python pack_owl_radar.py --h5 ctrate_radar.h5 --owl emb_matrix.npz --split split.csv --out <dir> [--limit N]
"""
import argparse
import csv
import json
import os

import h5py
import numpy as np

WINDOWS = "baseline,lung,mediastinal,bone"     # owl_probe.py config/windows_chest.yaml order (E axis 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--owl", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-present", type=float, default=0.05)
    ap.add_argument("--std-floor", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sp = {r["volume"]: r["split"] for r in csv.DictReader(open(a.split))}

    # ---- RADAR (same selection as pack_radar.py)
    f = h5py.File(a.h5, "r")
    organs = [o.decode() if isinstance(o, bytes) else str(o) for o in f.attrs["organs"]]
    rnames = [v.decode() if isinstance(v, bytes) else str(v) for v in f["volume_name"][:]]
    rpos = {v: i for i, v in enumerate(rnames)}
    present = f["organ_present"][:]
    organ_emb, whole_emb = f["organ_emb"][:], f["whole_emb"][:]          # ~0.5 GB fp16, read once
    tr_r = [i for i, v in enumerate(rnames) if sp.get(v) == "train"]
    rate = present[tr_r].mean(0)
    keep = [j for j, r in enumerate(rate) if r >= a.min_present]
    print(f"[radar] {len(rnames)} volumes in h5, keep {len(keep)} organs", flush=True)

    # ---- OWL
    z = np.load(a.owl)
    vols = [str(v) for v in z["vol"]]
    units = [str(u) for u in z["units"]]
    P = z["P"]
    E = z["E"]                                                     # [N, U, W, 448] fp16
    N, U, W, D = E.shape
    DO = W * D
    for v in vols:
        if sp.get(v) not in ("train", "dev"):
            raise SystemExit(f"{v}: OWL cache row outside train/dev ({sp.get(v)!r})")
    tr_o = np.array([sp[v] == "train" for v in vols])
    mu = np.zeros((U, DO), np.float32)
    sd = np.ones((U, DO), np.float32)
    for u in range(U):
        rows = np.where(tr_o & P[:, u])[0]
        x = E[rows, u].reshape(len(rows), DO).astype(np.float64)
        mu[u] = x.mean(0)
        sd[u] = np.maximum(x.std(0), a.std_floor)
    print(f"[owl] {N} volumes, {U} units x {W} windows x {D}; z-stats from {int(tr_o.sum())} train rows", flush=True)
    os.makedirs(os.path.join(a.out, "main"), exist_ok=True)
    np.savez(os.path.join(a.out, "owl_zstats.npz"), mean=mu, std=sd, units=np.array(units))

    DMAX = max(256, DO)
    with open(os.path.join(a.out, "token_meta.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tok", "group", "unit", "region", "window", "pool", "src", "dim"])
        w.writerow([0, "radar_whole", "whole", "-", "-", "-", "radar", 256])
        for t, j in enumerate(keep, 1):
            w.writerow([t, "radar_organ", organs[j], "-", "-", "-", "radar", 256])
        T_r = len(keep) + 1
        for k, u in enumerate(units):
            w.writerow([T_r + k, "owl_unit", u, "-", "concat:" + WINDOWS, "-", "owl", DO])

    idx = [i for i, v in enumerate(vols) if v in rpos]
    miss = len(vols) - len(idx)
    if a.limit:
        idx = idx[: a.limit]
    man = open(os.path.join(a.out, "manifest.csv"), "w", newline="")
    mw = csv.writer(man)
    mw.writerow(["study_id", "path", "n_valid", "split"])
    nv, nv_r, nv_o = [], [], []
    for n, i in enumerate(idx):
        v = vols[i]
        ri = rpos[v]
        tr = np.concatenate([whole_emb[ri][None], organ_emb[ri][keep]], 0).astype(np.float32)
        mr = np.concatenate([[True], present[ri][keep]]).astype(bool) & (np.abs(tr).sum(1) > 0)
        xo = (E[i].reshape(U, DO).astype(np.float32) - mu) / sd
        mo = P[i].astype(bool)
        xo[~mo] = 0
        tok = np.zeros((T_r + U, DMAX), np.float16)
        tok[:T_r, :256] = tr
        tok[T_r:, :DO] = xo
        mask = np.concatenate([mr, mo])
        np.savez(os.path.join(a.out, "main", f"{v}.npz"), tok=tok, mask=mask)
        mw.writerow([v, f"main/{v}.npz", int(mask.sum()), sp[v]])
        nv.append(int(mask.sum()))
        nv_r.append(int(mr.sum()))
        nv_o.append(int(mo.sum()))
        if n % 2000 == 0:
            print(f"{n}/{len(idx)}", flush=True)
    man.close()
    zo = np.abs(np.concatenate([E[i].reshape(U, DO)[None] for i in idx[:200]]).astype(np.float32))
    meta = {"radar_kept": {organs[j]: round(float(rate[j]), 4) for j in keep}, "owl_units": units, "windows": WINDOWS,
            "n_tokens": T_r + U, "n_radar": T_r, "n_owl": U, "tok_width": DMAX, "n_packed": len(nv),
            "owl_rows_without_radar": miss,
            "n_valid_median": float(np.median(nv)) if nv else None, "radar_valid_median": float(np.median(nv_r)),
            "owl_valid_min": int(min(nv_o)), "owl_raw_abs_mean_first200": float(zo.mean()),
            "split_counts": {s: sum(1 for i in idx if sp[vols[i]] == s) for s in ("train", "dev")},
            "args": vars(a)}
    json.dump(meta, open(os.path.join(a.out, "pack_meta.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
