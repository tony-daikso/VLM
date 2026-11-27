#!/usr/bin/env python3
"""bronchiectasis_mil5 step 0 (CT-rate CPU): cohorts + host lists.

Labels  : all5mm/heads/U5_opt6/data5mm/labels_traindev.csv (v6 binary, NaN = masked) -- the SAME label file the 5 mm baseline
          (airway_5mm_restack/s0_5mm) was trained / evaluated on.
Split   : all5mm/heads/U5_opt6/data5mm/split_used.csv (fold, patient_id, age; train / dev only).
Pilot   : train rows with a bronchiectasis label and a baseline OOF score:
          ALL bronchiectasis positives (p_sample = 1) + 1,800 random negatives (seed 20261123, p_sample = 1800 / N_neg).
          -> work/cohort_pilot.csv ; IPW weight w_ipw = 1 / p_sample.
Full    : every labelled train row (p_sample = 1) -> work/cohort_full.csv
Dev     : every dev row with a bronchiectasis label -> work/cohort_dev.csv
Host lists: which machine holds the 5 mm-sim volume (all5mm/lists/ids_ct.txt = CT-rate, ids_spark.txt = Spark).
test_locked / official valid are never listed or opened."""
import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
B = O + "/bronchiectasis_mil5"
D = O + "/all5mm/heads/U5_opt6/data5mm"
N_NEG = 1800

L = pd.read_csv(D + "/labels_traindev.csv").set_index("volume")
S = pd.read_csv(D + "/split_used.csv").set_index("volume")
base = pd.read_csv(B + "/baseline/oof_scores.csv").set_index("volume")
based = pd.read_csv(B + "/baseline/dev_scores.csv").set_index("volume")
tl = set(open(O + "/ids_test_locked.txt").read().split())
X = S.join(L[["bronchiectasis", "peribronchial_thickening"]].rename(columns={"bronchiectasis": "y_bx", "peribronchial_thickening": "y_pbt"}))
assert set(X.split) == {"train", "dev"} and not (set(X.index) & tl)
ct = set(open(O + "/all5mm/lists/ids_ct.txt").read().split())
sp = set(open(O + "/all5mm/lists/ids_spark.txt").read().split())
assert not (ct & sp)
X["host"] = np.where(X.index.isin(ct), "ct", np.where(X.index.isin(sp), "spark", "none"))
assert (X.host != "none").all()

tr = X[(X.split == "train") & X.y_bx.notna() & X.index.isin(base.index)].copy()
dv = X[(X.split == "dev") & X.y_bx.notna() & X.index.isin(based.index)].copy()
rng = np.random.default_rng(20261123)
neg = tr.index[tr.y_bx == 0]
pick_neg = rng.choice(np.array(neg), N_NEG, replace=False)
pil = tr[(tr.y_bx == 1) | tr.index.isin(pick_neg)].copy()
pil["p_sample"] = np.where(pil.y_bx == 1, 1.0, N_NEG / len(neg))
pil["w_ipw"] = 1.0 / pil.p_sample
full = tr.copy(); full["p_sample"] = 1.0; full["w_ipw"] = 1.0; full["in_pilot"] = full.index.isin(pil.index)
dv["p_sample"] = 1.0; dv["w_ipw"] = 1.0
for nm, d in (("pilot", pil), ("full", full), ("dev", dv)):
    d.reset_index().to_csv(f"{B}/work/cohort_{nm}.csv", index=False)
    print(nm, len(d), "bx+", int(d.y_bx.sum()), "pbt+", int(d.y_pbt.sum()), "pbt NaN", int(d.y_pbt.isna().sum()),
          d.host.value_counts().to_dict())
print(pd.crosstab(pil.fold, pil.y_bx))
for nm, d in (("pilot", pil), ("dev", dv), ("full", full)):
    for h in ("ct", "spark"):
        open(f"{B}/work/ids_{nm}_{h}.txt", "w").write("\n".join(d.index[d.host == h]) + "\n")
