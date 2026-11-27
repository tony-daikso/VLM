#!/usr/bin/env python3
"""holoct_eval: dev_labels.csv for the zero-shot HoloCT-8B evaluation (CT-RATE dev split only, 2,384 cases).

Reads only train/dev label files; test_locked / official valid are never opened (dev ids come from
all5mm/lists/split_traindev.csv, cross-checked against owl18/split.csv split == dev).

Column sources (see also dev_labels_SOURCES.md written next to the csv):
  case_id, patient_id, age, sex   <- owl18/split.csv (columns volume, patient_id, age, sex)
  nod_*                           <- owl18/det5mm/labels/labels_nodule_v3_train_dev.csv (lung-nodule labels v3, report-based;
                                     md5 identical to nodule_enc/labels/ copy; same file det5mm/src/s7_cls.py trains on)
  v6 18 binary columns            <- owl18/all5mm/heads/U5_opt6/data/labels_traindev.csv (what the opt6 heads read;
                                     checked equal to owl18/labels_disease18.csv v6 on these rows)
  status_<finding>                <- owl18/labels_disease18_status.csv (v6 five-level status: present/probable/absent/
                                     unmentioned/uncertain)
"""
import os
import sys

import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
OUT = os.path.join(O, "holoct_eval", "data_dev5mm")

split = pd.read_csv(os.path.join(O, "split.csv"))
dev = pd.read_csv(os.path.join(O, "all5mm", "lists", "split_traindev.csv"))
ids = dev.loc[dev.split == "dev", "volume"].tolist()
assert len(ids) == 2384, len(ids)
s = split.set_index("volume").loc[ids]
assert (s.split == "dev").all() and (s.official_split == "train").all()

D = pd.DataFrame({"case_id": ids, "patient_id": s.patient_id.values, "age": s.age.values, "sex": s.sex.values})

# ---- nodule v3
N = pd.read_csv(os.path.join(O, "det5mm", "labels", "labels_nodule_v3_train_dev.csv")).set_index("volume")
assert set(ids) <= set(N.index)
N = N.loc[ids]
assert (N.split == "dev").all()
# age / sex consistency between files
a1, a2 = D.age.values.astype(float), N.age.values.astype(float)
assert np.allclose(a1[~np.isnan(a1)], a2[~np.isnan(a1)]) and np.isnan(a1).sum() == np.isnan(a2).sum()
ZH = {2.0: "確定", 1.0: "可能", 0.0: "陰性"}
cls = N.cls_v3.values.astype(float)
D["nod_status_v6"] = N.status.values
D["nod_cls_v3"] = cls
D["nod_cls_v3_zh"] = [ZH.get(c, "uncertain") if not np.isnan(c) else "uncertain" for c in cls]
neg = np.where(cls == 0, N.status.values, "")
D["nod_neg_type"] = neg                                     # absent (explicit denial) / unmentioned, only for 陰性
D["nod_absent_deny_nodule"] = N.absent_deny_nodule.values.astype(bool)   # D7b: absent AND quote explicitly denies "nodul"
D["nod_y_dva_v3"] = N.y_dva_v3.values                       # 1 = 確定, 0 = status absent, NaN otherwise (main task)
D["nod_y_def_v3"] = N.y_def_v3.values                       # head-B target (1 確定; 0 陰性 or 可能<5mm; NaN masked)
D["nod_y_any"] = N.y_any.values                             # any nodule mention (present/probable)
D["nod_subtype_v3"] = N.subtype_v3.values
D["nod_largest_mm"] = N.largest_mm.values

# ---- v6 18 binary (opt6 heads)
L = pd.read_csv(os.path.join(O, "all5mm", "heads", "U5_opt6", "data", "labels_traindev.csv")).set_index("volume")
F = list(L.columns)
assert len(F) == 18
L = L.loc[ids]
R = pd.read_csv(os.path.join(O, "labels_disease18.csv")).set_index("volume").loc[ids, F]
assert np.array_equal(np.nan_to_num(L.values.astype(float), nan=-1), np.nan_to_num(R.values.astype(float), nan=-1)), \
    "opt6 labels_traindev != labels_disease18.csv (v6) on dev"
for f in F:
    D[f] = L[f].values
St = pd.read_csv(os.path.join(O, "labels_disease18_status.csv")).set_index("volume").loc[ids, F]
for f in F:
    D["status_" + f] = St[f].values
assert (D["status_lung_nodule"].values == D["nod_status_v6"].values).all()

os.makedirs(OUT, exist_ok=True)
D.to_csv(os.path.join(OUT, "dev_labels.csv"), index=False)

# ---- summary
print("N", len(D))
print(D.nod_cls_v3_zh.value_counts(dropna=False).to_string())
print(pd.crosstab(D.nod_cls_v3_zh, D.nod_status_v6).to_string())
print("陰性 by type:", D.loc[D.nod_cls_v3 == 0, "nod_neg_type"].value_counts().to_dict())
print("absent & deny 'nodul' (D7b):", int((D.nod_cls_v3.eq(0) & D.nod_absent_deny_nodule).sum()))
print("y_dva_v3:", D.nod_y_dva_v3.value_counts(dropna=False).to_dict())
print("age missing", int(D.age.isna().sum()), "sex:", D.sex.value_counts(dropna=False).to_dict())
print("v6 positives:", {f: int(np.nansum(D[f])) for f in F})
print("v6 NaN (uncertain):", {f: int(D[f].isna().sum()) for f in F if D[f].isna().sum()})
