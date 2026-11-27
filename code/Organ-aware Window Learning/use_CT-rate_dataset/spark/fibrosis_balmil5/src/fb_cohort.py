#!/usr/bin/env python3
"""fibrosis_balmil5 step 0 (Spark CPU): cohort.
cohort.csv = F_MIL cohort rows (volume, patient_id, split, fold, age, sex, lung_ml_5mm, mask_qc_bad, host) with patch present and
  lineage asserted (F_MIL lineage_rows: img z 5.0, mask z 5.0, roots ok, shape ok)  x  fib5 cohort_full / cohort_dev labels:
  label = y_v6 (v6 pulmonary_fibrotic_sequela binary; uncertain = NaN -> not trained, still predicted), status_v6, fib3
  (0 陰性 / 1 輕微疤痕或條帶 / 2 明顯纖維化 / NaN 灰區).  fold / split / patient asserted identical to fib5."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fb_common as C  # noqa: E402

C.guard()
F = pd.read_csv(C.FMIL + "/work/cohort.csv").set_index("volume")
LIN = pd.read_csv(C.FMIL + "/logs/lineage_rows.csv.gz").set_index("volume")
fb = pd.concat([pd.read_csv(C.IN + "/fib5/work/cohort_full.csv"), pd.read_csv(C.IN + "/fib5/work/cohort_dev.csv")])
fb = fb[fb.split.isin(["train", "dev"])].drop_duplicates("volume").set_index("volume")
L3 = pd.read_csv(C.IN + "/fibrosis_3class/labels_fib3_v1.csv").set_index("volume")
d = F[["patient_id", "split", "fold", "age", "sex", "lung_ml_5mm", "mask_qc_bad", "host"]].join(
    fb[["split", "fold", "patient_id", "y_v6", "status_v6", "fib3"]], how="inner", rsuffix="_fb")
print("F_MIL rows", len(F), "fib5 rows", len(fb), "joined", len(d))
assert (d.split == d.split_fb).all() and (d.patient_id == d.patient_id_fb).all()
assert (d.fold.astype(int) == d.fold_fb.astype(int)).all(), "fold mismatch F_MIL vs fib5"
l3 = L3.reindex(d.index)
ok3 = l3.fib3.notna() | d.fib3.notna()
assert np.allclose(l3.fib3[ok3].fillna(-1), d.fib3[ok3].fillna(-1)), "fib3 mismatch with labels_fib3_v1"
d = d.drop(columns=["split_fb", "fold_fb", "patient_id_fb"])
L = LIN.reindex(d.index)
pres = L.present.fillna(False).astype(bool)
P = L[pres]
assert (P.img_z.sub(5).abs() < 1e-3).all() and (P.mask_z.sub(5).abs() < 1e-3).all()
assert P.img_ok.astype(bool).all() and P.mask_ok.astype(bool).all() and P.shape_ok.astype(bool).all()
d["lineage_ok"] = pres.values
d["has_patch"] = [os.path.exists(f"{C.PATCHES}/{v}.npy") for v in d.index]
d = d[d.lineage_ok & d.has_patch].copy()
d["label"] = d.y_v6
d = d.reset_index()
assert d.volume.str.startswith("train_").all() and set(d.split) <= {"train", "dev"}
os.makedirs(C.ROOT + "/work", exist_ok=True)
d.to_csv(C.ROOT + "/work/cohort.csv", index=False)
print(d.groupby("split").agg(n=("volume", "size"), v6_pos=("label", "sum"), v6_nan=("label", lambda s: s.isna().sum()),
                             fib3_2=("fib3", lambda s: (s == 2).sum()), fib3_1=("fib3", lambda s: (s == 1).sum()),
                             fib3_0=("fib3", lambda s: (s == 0).sum())).to_string())
for sp in ("train", "dev"):
    n_fb = (fb.split == sp).sum(); n = (d.split == sp).sum()
    print(sp, "fib5 cohort", n_fb, "-> with F patch", n, f"({n / n_fb:.3f})")
