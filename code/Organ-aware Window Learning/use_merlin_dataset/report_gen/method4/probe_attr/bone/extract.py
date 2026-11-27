#!/usr/bin/env python3
"""Bone attribute probe, step 2 (CT-rate CPU): read each fracture-positive train/val npz ONCE, sequentially
(sorted by file name), keep only the bone tokens -> one fp16 cache.

Groups kept (token_meta.csv): bone3 (17 units x 3 windows x mean/max), rib3, vert15, rib15, ru_pelvis_fx,
organ3 lumbar_spine.  Output: <out>/bone_tok.npz  tok [N, T, 448] fp16, mask [N, T] bool, case_id [N], tok_index [T].
usage: nice -n 10 ionice -c2 -n7 python extract.py --labels labels_bone.csv --out <dir>
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

FEAT = Path("/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL/report_gen/m4/features")
GROUPS = ("bone3", "rib3", "vert15", "rib15", "ru_pelvis_fx")

ap = argparse.ArgumentParser()
ap.add_argument("--labels", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

meta = list(csv.DictReader(open(FEAT / "token_meta.csv")))
keep = [r for r in meta if r["group"] in GROUPS or (r["group"] == "organ3" and r["unit"] == "lumbar_spine")]
idx = np.array([int(r["tok"]) for r in keep])
with open(Path(a.out) / "tok_meta_bone.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(keep[0]))
    w.writeheader()
    w.writerows(keep)

man = {r["study_id"]: r["path"] for r in csv.DictReader(open(FEAT / "manifest.csv"))}
ids = [r["case_id"] for r in csv.DictReader(open(a.labels))]
ids = sorted((man[c], c) for c in ids if c in man)
N, T = len(ids), len(idx)
tok = np.zeros((N, T, 448), np.float16)
msk = np.zeros((N, T), bool)
t0 = time.time()
for i, (p, c) in enumerate(ids):
    z = np.load(FEAT / p)
    tok[i] = z["tok"][idx]
    msk[i] = z["mask"][idx]
    if (i + 1) % 200 == 0 or i + 1 == N:
        el = time.time() - t0
        print(f"{i + 1}/{N} {el:.0f}s {(i + 1) / el:.1f} case/s eta {(N - i - 1) / ((i + 1) / el):.0f}s", flush=True)
np.savez(Path(a.out) / "bone_tok.npz", tok=tok, mask=msk, case_id=np.array([c for _, c in ids]), tok_index=idx)
print("done", N, T, f"{time.time() - t0:.0f}s")
