#!/usr/bin/env python3
"""CT-RATE method 4: RADAR features -> per-volume npz in the Merlin method-4 feature format (NOT run yet).

in : ctrate_radar.h5 (organ_emb [N, 36, 256] fp16, organ_present [N, 36] bool, whole_emb [N, 256], volume_name, attrs organs)
     owl18 split.csv (only train + dev volumes are packed; test_locked and exclude are skipped, like Merlin's test)
out: <out>/main/<volume>.npz  tok [T, 256] fp16 (token 0 = whole, then the kept organs in h5 order), mask [T] bool
     <out>/token_meta.csv     tok, group (radar_whole | radar_organ), unit (organ name / whole), region, window, pool
     <out>/manifest.csv       study_id (= volume), path (main/<volume>.npz), n_valid, split
     <out>/pack_meta.json     kept / dropped organs with train presence rates, counts, h5 md5 (first 64 MB)
Organs present in < --min-present of TRAIN volumes are dropped (all CT-RATE volumes: pulmonary_artery, face,
urinary_bladder 0 %; brain, femur, gluteus, hip, iliac_artery, iliac_vena, sacrum < 1.2 %) -> 26 organs + whole = 27.
Needs h5py + numpy (A6000 / CT-rate radar env). Single process, a few minutes; run with nice / ionice.
usage: python pack_radar.py --h5 ctrate_radar.h5 --split split.csv --out <features dir> [--limit N]
"""
import argparse
import csv
import hashlib
import json
import os

import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-present", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sp = {r["volume"]: r["split"] for r in csv.DictReader(open(a.split))}
    f = h5py.File(a.h5, "r")
    organs = [o.decode() if isinstance(o, bytes) else str(o) for o in f.attrs["organs"]]
    names = [v.decode() if isinstance(v, bytes) else str(v) for v in f["volume_name"][:]]
    present = f["organ_present"][:]
    idx = [i for i, v in enumerate(names) if sp.get(v) in ("train", "dev")]
    tr = [i for i in idx if sp[names[i]] == "train"]
    rate = present[tr].mean(0)
    keep = [j for j, r in enumerate(rate) if r >= a.min_present]
    os.makedirs(os.path.join(a.out, "main"), exist_ok=True)
    with open(os.path.join(a.out, "token_meta.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tok", "group", "unit", "region", "window", "pool"])
        w.writerow([0, "radar_whole", "whole", "-", "-", "-"])
        for t, j in enumerate(keep, 1):
            w.writerow([t, "radar_organ", organs[j], "-", "-", "-"])
    if a.limit:
        idx = idx[: a.limit]
    man = open(os.path.join(a.out, "manifest.csv"), "w", newline="")
    mw = csv.writer(man)
    mw.writerow(["study_id", "path", "n_valid", "split"])
    nv = []
    for k in range(0, len(idx), 512):                       # contiguous h5 reads in blocks
        blk = idx[k:k + 512]
        lo, hi = blk[0], blk[-1] + 1
        org = f["organ_emb"][lo:hi]
        who = f["whole_emb"][lo:hi]
        pre = present[lo:hi]
        for i in blk:
            r = i - lo
            tok = np.concatenate([who[r][None], org[r][keep]], 0).astype(np.float16)
            mask = np.concatenate([[True], pre[r][keep]]).astype(bool)
            mask &= np.abs(tok.astype(np.float32)).sum(1) > 0
            np.savez(os.path.join(a.out, "main", f"{names[i]}.npz"), tok=tok, mask=mask)
            mw.writerow([names[i], f"main/{names[i]}.npz", int(mask.sum()), sp[names[i]]])
            nv.append(int(mask.sum()))
    man.close()
    h = hashlib.md5()
    with open(a.h5, "rb") as fh:
        h.update(fh.read(64 << 20))
    meta = {"kept": {organs[j]: round(float(rate[j]), 4) for j in keep},
            "dropped": {organs[j]: round(float(rate[j]), 4) for j in range(len(organs)) if j not in keep},
            "n_tokens": len(keep) + 1, "n_packed": len(nv), "n_valid_median": float(np.median(nv)) if nv else None,
            "n_valid_min": min(nv) if nv else None, "h5_md5_first64MB": h.hexdigest(), "args": vars(a)}
    json.dump(meta, open(os.path.join(a.out, "pack_meta.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
