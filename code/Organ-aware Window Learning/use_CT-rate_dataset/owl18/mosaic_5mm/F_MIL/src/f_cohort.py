#!/usr/bin/env python3
"""F_MIL step 0 (CT-rate CPU): cohort + host lists.
rows    : mosaic_5mm/shared/lung5mm_table.csv (A group; train+dev 23,868; label = v6 mosaic_attenuation_pattern, NaN = uncertain;
          lung_ml_5mm / age / sex / s5 / mask_qc_bad all pure-5 mm lineage, verified by A group).
folds   : owl18/split.csv fold (asserted identical to the table's fold).
host    : all5mm/lists/ids_ct.txt (vol5 on CT-rate sda) / ids_spark.txt (vol5 on Spark NVMe).
test_locked / official valid never listed (split in {train, dev} asserted)."""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/F_MIL/src")
import f_common as C  # noqa: E402

C.guard()
O = "/media/daikso/Tony/CT-rate/owl18"
T = pd.read_csv(O + "/mosaic_5mm/shared/lung5mm_table.csv").rename(columns={"volume_name": "volume"})
S = pd.read_csv(O + "/split.csv").set_index("volume")
assert set(T.split) == {"train", "dev"}
assert (S.loc[T.volume, "fold"].values == T.fold.values).all()
assert (S.loc[T.volume, "split"].values == T.split.values).all()
ct = set(open(O + "/all5mm/lists/ids_ct.txt").read().split()); sp = set(open(O + "/all5mm/lists/ids_spark.txt").read().split())
assert not (ct & sp)
T["host"] = np.where(T.volume.isin(ct), "ct", np.where(T.volume.isin(sp), "spark", "none"))
assert (T.host != "none").all()
cols = ["volume", "patient_id", "split", "fold", "label", "status", "age", "sex", "lung_ml_5mm", "mask_qc_bad", "s5", "host"]
T[cols].to_csv(C.ROOT + "/work/cohort.csv", index=False)
for h in ("ct", "spark"):
    d = T[T.host == h]
    # extraction order: dev + train, positives first is NOT used (plain id order)
    open(f"{C.ROOT}/work/ids_{h}.txt", "w").write("\n".join(d.volume) + "\n")
print(T.groupby(["host", "split"]).agg(n=("volume", "size"), pos=("label", "sum"), qc_bad=("mask_qc_bad", "sum")))
