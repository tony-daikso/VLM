"""airway_5mm_restack lineage check (CPU): is the train/dev row set reproducible from 5 mm information alone?
The original exclusion (head_only / non_chest_series, 272 scans) came from ctrate_region.csv (organ counts of an older,
probably thin-image TotalSegmentator run).  Here: for every train/dev scan, region presence from the 5 mm TS total mask
(all5mm/features/masks, TS run on the 5 mm slab volume): lung = labels 10..14, heart 51, brain 90, liver 5 (ml).
A train/dev scan that would be excluded by a 5 mm rule (no lung, or brain without lung) is listed.  Output results/rows_check5.csv"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

M5 = "/media/daikso/Tony/CT-rate/owl18/all5mm/features/masks"
R = "/media/daikso/Tony/CT-rate/owl18/airway_5mm_restack"


def one(cid):
    import nibabel as nib
    try:
        m = nib.load(f"{M5}/{cid}.nii.gz")
        a = np.asanyarray(m.dataobj)
        vml = float(np.prod(m.header.get_zooms()[:3])) / 1000
        c = np.bincount(a.ravel().astype(np.int64), minlength=118)
        return cid, float(c[10:15].sum() * vml), float(c[51] * vml), float(c[90] * vml), float(c[5] * vml), ""
    except Exception as e:  # noqa: BLE001
        return cid, np.nan, np.nan, np.nan, np.nan, repr(e)[:200]


if __name__ == "__main__":
    sp = pd.read_csv("/media/daikso/Tony/CT-rate/owl18/all5mm/heads/U5_opt6/data5mm/split_used.csv")
    os.nice(15)
    with mp.Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        rows = p.map(one, sp.volume.tolist(), chunksize=50)
    D = pd.DataFrame(rows, columns=["volume", "lung_ml", "heart_ml", "brain_ml", "liver_ml", "err"]).merge(sp[["volume", "split"]])
    D.to_csv(f"{R}/results/rows_check5.csv", index=False)
    print(D.describe().T.to_string())
    print("errors", (D.err != "").sum())
    for thr in (50, 200, 500):
        print(f"lung < {thr} ml:", int((D.lung_ml < thr).sum()))
    print("brain>0 & lung<200:", int(((D.brain_ml > 0) & (D.lung_ml < 200)).sum()))
