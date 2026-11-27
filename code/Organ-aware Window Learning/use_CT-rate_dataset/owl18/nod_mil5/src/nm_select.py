#!/usr/bin/env python3
"""nod_mil5 pilot cohort: 2,000 rows from train rest_clean (det5mm lists), nodule v3 labels (uncertain excluded),
only cases whose 5 mm volume is on this machine (all5mm/vol5) and that have det5v2 candidates (analysis only).
Validation = fold 0 of the patient-grouped 5-fold (400 rows), training = folds 1-4 (1,600 rows); stratified by class.
No dev, no test_locked, no official validation rows are read (label file holds train/dev only; we keep split == train)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nm_common as C  # noqa: E402

L = pd.read_csv(C.LAB3, usecols=["volume", "patient_id", "split", "fold", "status", "cls_v3", "absent_deny_nodule", "size_mm"])
tr = set(l.strip() for l in open(C.RESTCLEAN) if l.strip()) - C.EXCLUDE
L = L[(L.split == "train") & L.volume.isin(tr)]
assert set(L.split) == {"train"}
L = L[L.cls_v3.notna() & (L.status != "uncertain")].copy()
v5 = {f.split(".")[0] for f in os.listdir(C.VOL5) if "test_locked" not in f}
dt = {f[:-4] for f in os.listdir(C.DET) if "test_locked" not in f and f.endswith(".npz")}
L = L[L.volume.isin(v5) & L.volume.isin(dt) & L.volume.map(lambda v: os.path.exists(f"{C.MASK}/{v}.nii.gz"))]
L["y"] = L.cls_v3.astype(int)
print("eligible:\n", pd.crosstab(L.fold == 0, L.y))
N = {("val", 0): 180, ("val", 1): 130, ("val", 2): 90, ("tr", 0): 720, ("tr", 1): 520, ("tr", 2): 360}
rng = np.random.default_rng(20261125)
pick = []
for (part, y), n in N.items():
    pool = L[(L.y == y) & ((L.fold == 0) if part == "val" else (L.fold != 0))]
    assert len(pool) >= n, (part, y, len(pool))
    pick.append(pool.sample(n=n, random_state=int(rng.integers(1 << 31))).assign(part=part))
P = pd.concat(pick).sort_values("volume").reset_index(drop=True)
assert not (set(P[P.part == "val"].patient_id) & set(P[P.part == "tr"].patient_id)), "patient overlap"
P["deny"] = P.absent_deny_nodule.astype(bool)
P[["volume", "patient_id", "fold", "part", "y", "status", "deny", "size_mm"]].to_csv(f"{C.ROOT}/work/cohort_pilot.csv", index=False)
open(f"{C.ROOT}/work/ids_pilot.txt", "w").write("\n".join(P.volume) + "\n")
print(pd.crosstab(P.part, P.y), "\ndeny (明確否認) in class 0:", int(P.deny.sum()))
print("patients:", P.patient_id.nunique())
