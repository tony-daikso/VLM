#!/usr/bin/env python3
"""Leakage null check for compare.py's stacking path on the 3,567 pilot set (train OOF, L1 確定 vs 陰性).
30 fresh draws of 50 Gaussian-noise features: noise-only OOF AUROC must centre on .50; H·B+noise (C=1, no inner CV)
must never beat H·B; H·B+noise with the production inner CV (incl. 'H·B only' candidate) must be ≈ 0.
writes tables/null_check.csv"""
import sys

sys.argv = ["x"]
_p = "/media/daikso/Tony/CT-rate/owl18/pbt_wall/compare/src/compare.py"
exec(open(_p).read().split("# ================================================================ main")[0])
D, cfg = load_base(False)
ids, _ = load_cases("/media/daikso/Tony/CT-rate/owl18/airway_emb_pilot/lists/ids_pilot.txt", D)
Dc = D.loc[ids]
Dc = Dc[Dc.split == "train"]
m = Dc.y.notna().values
y = Dc.y.values[m]
hb = auroc(y, Dc.HB.values[m])
rng = np.random.default_rng(7)
rows = []
for t in range(30):
    Z = rng.standard_normal((len(Dc), 50))
    s, _ = stack(Dc, Z, "y", False)
    s2, _ = stack(Dc, np.c_[logit(Dc.HB.values), Z], "y", False)
    r = {"rep": t, "noise_only_AUROC": auroc(y, s.values[m]), "dAUROC_HB+noise_C1": auroc(y, s2.values[m]) - hb}
    if t < 5:
        s3, ch = stack(Dc, np.c_[logit(Dc.HB.values), Z], "y", True)
        r["dAUROC_HB+noise_innerCV"] = auroc(y, s3.values[m]) - hb
        r["inner_choice"] = str(ch)
    rows.append(r)
    print(r, flush=True)
R = pd.DataFrame(rows)
R.to_csv(CMP + "/tables/null_check.csv", index=False)
print(R.describe().round(4).to_string())
