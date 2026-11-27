#!/usr/bin/env python3
"""H_trunk: speed check of the in-process predictor (all5mm/src/ts_lean.py: nnU-Net predictor built once, no per-case worker
spawn) vs stock TotalSegmentator python_api, on N pilot cases already done by h_infer.py (stock).  Same vol5 input, same task.
Writes lean_bench/times.csv (+ per-label Dice / voxel agreement vs stock masks/); lean masks are NOT used downstream.
usage: TOTALSEG_HOME_DIR=... python h_lean_bench.py --n 20"""
import argparse, csv, os, sys, time
from pathlib import Path
import numpy as np

H = Path.home() / "Desktop/Tony/hiatal_hernia_5mm/H_trunk"
VOL5 = Path.home() / "Desktop/Tony/all5mm/vol5"
sys.path.insert(0, str(Path.home() / "Desktop/Tony/all5mm/src"))
from a5_prep import load_vol5  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=20); a = ap.parse_args()
import nibabel as nib
# ts_lean imports nnunetv2.paths before TS sets these env vars -> set them first (same values TS setup_nnunet uses)
for k in ["nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"]:
    os.environ[k] = str(Path(os.environ["TOTALSEG_HOME_DIR"]) / "nnunet/results")
import ts_lean  # noqa: E402
ts_lean.install()
from totalsegmentator.python_api import totalsegmentator
ids = [r["case_id"] for r in csv.DictReader(open(H / "pilot_cases.csv")) if (H / "masks" / f"{r['case_id']}.nii.gz").exists()][:a.n]
od = H / "lean_bench"; od.mkdir(exist_ok=True)
w = csv.writer(open(od / "times.csv", "w", newline=""))
w.writerow(["case_id", "t_load_s", "t_ts_s", "t_total_s", "voxel_agree", "dice_1", "dice_2", "dice_3", "dice_4"])
for cid in ids:
    src = VOL5 / f"{cid}.npz"
    if not src.exists():
        src = VOL5 / f"{cid}.nii.gz"
    tmp = od / f"{cid}_0000.nii.gz"
    t0 = time.time(); img = load_vol5(src); nib.save(img, tmp); t1 = time.time()
    seg = totalsegmentator(str(tmp), None, ml=True, task="trunk_cavities", device="gpu", quiet=True)
    t2 = time.time(); tmp.unlink()
    s = np.asarray(seg.dataobj).astype(np.uint8)
    r = np.asarray(nib.load(H / "masks" / f"{cid}.nii.gz").dataobj)
    d = [2 * ((s == k) & (r == k)).sum() / max(1, (s == k).sum() + (r == k).sum()) for k in range(1, 5)]
    w.writerow([cid, f"{t1-t0:.2f}", f"{t2-t1:.2f}", f"{t2-t0:.2f}", f"{(s == r).mean():.6f}", *[f"{x:.4f}" for x in d]])
    print(cid, f"ts {t2-t1:.1f}s agree {(s == r).mean():.5f} dice {[round(x, 4) for x in d]}", flush=True)
