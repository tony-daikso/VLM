#!/usr/bin/env python3
"""Write shared files for groups B / C (mosaic_5mm/shared/): 5 mm lung table + lung-volume(+age+sex) matched 1:1 pairs +
baseline matched-AUROC table.  Text / metadata / pure-5 mm products only."""
import shutil, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/A_labels_age/src")
from ma5_common import *
guard()
M = pd.read_pickle(A + "/work/master_scored.pkl")
cols = ["patient_id", "split", "fold", "y", "status", "neg_type", "age", "sex", "lung_raw_ml", "lung_ml", "whole_mean", "whole_p15",
        "whole_p50", "whole_laa950", "mask_qc_bad", "s5", "template", "sev", "loc_both", "n_lung_other", "rep_kw_strong"]
L = M[cols].rename(columns={"y": "label", "lung_raw_ml": "lung_ml_5mm", "lung_ml": "lung_ml_5mm_eroded"})
L["rep_kw_any"] = M.rep_kw != ""
L.index.name = "volume_name"
L.to_csv(SH + "/lung5mm_table.csv", float_format="%.6g")
# 1:1 pairs: same split (train: same fold), same sex, |age|<=2, |lung vol|<=150 mL, nearest by (dage/2)^2+(dlv/150)^2, no replacement
rng = np.random.default_rng(0); rows = []; unmatched = 0
d = M[M.y.notna()]
for (sp, fo), g in d.groupby(["split", "fold"]):
    pos = g[g.y == 1].sample(frac=1, random_state=int(rng.integers(1e9))); neg = g[g.y == 0]
    used = np.zeros(len(neg), bool); na, nl, ns = neg.age.values, neg.lung_raw_ml.values, neg.sex.values
    for i, (v, p) in enumerate(pos.iterrows()):
        dist = ((na - p.age) / 2) ** 2 + ((nl - p.lung_raw_ml) / 150) ** 2
        ok = ~used & (np.abs(na - p.age) <= 2) & (np.abs(nl - p.lung_raw_ml) <= 150) & (ns == p.sex)
        if not ok.any():
            unmatched += 1; continue
        j = int(np.argmin(np.where(ok, dist, np.inf))); used[j] = True; q = neg.iloc[j]
        pid = f"{sp}_{fo}_{i}"
        for vv, r, role in ((v, p, "case"), (q.name, q, "control")):
            rows.append(dict(volume_name=vv, patient_id=r.patient_id, split=sp, fold=int(fo), label=int(r.y), role=role, pair_id=pid,
                             age=r.age, sex=r.sex, lung_ml_5mm=r.lung_raw_ml, s5=r.s5))
P = pd.DataFrame(rows); P.to_csv(SH + "/lungvol_age_sex_matched_pairs.csv", index=False, float_format="%.6g")
print("pairs", (P.role == "case").sum(), "unmatched positives", unmatched)
for sp in ("train", "dev"):
    q = P[P.split == sp]; print(sp, "pairs", (q.role == "case").sum(), "s5 AUROC on pairs", round(auroc(q.label, q.s5), 4))
shutil.copy(A + "/tables/q3_matched_s5.csv", SH + "/baseline_s5_matched_auc.csv")
shutil.copy(A + "/src/ma5_common.py", SH + "/ma5_common.py")
