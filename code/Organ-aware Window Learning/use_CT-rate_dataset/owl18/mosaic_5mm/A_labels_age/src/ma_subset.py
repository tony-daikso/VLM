#!/usr/bin/env python3
"""馬賽克衰減 5 mm — shared case-control subset for group B (text/metadata only, no image, no score).
Positives: ALL train + dev cases with v6 label mosaic_attenuation_pattern == 1 (present / probable).
Negatives: v6 label == 0 (absent + unmentioned); uncertain (-1, air trapping only) excluded.
1:1 matching per positive, without replacement, inside the same split (train: same fold): same sex (missing sex -> any),
nearest age (ties random); |age diff| recorded.  tier: 'core' = all dev pairs + random train pairs so that core ~= 1,600 cases
(fold-balanced), 'ext' = remaining train pairs.  Seed 0.  test_locked / official valid / exclude never read beyond split filter."""
import numpy as np, pandas as pd
O = "/media/daikso/Tony/CT-rate/owl18"
OUT = O + "/mosaic_5mm/shared/subset_cases.csv"
F = "mosaic_attenuation_pattern"
s = pd.read_csv(O + "/split.csv")
s = s[s.split.isin(["train", "dev"])].copy()
assert len(s) == 23868
lb = pd.read_csv(O + "/labels_disease18.csv", usecols=["volume", F]).rename(columns={F: "label"})
st = pd.read_csv(O + "/labels_disease18_status.csv", usecols=["volume", F]).rename(columns={F: "status"})
d = s.merge(lb, on="volume").merge(st, on="volume")
d["label"] = d.label.fillna(-1)
d = d[d.label != -1]
rng = np.random.default_rng(0)
rows = []
for (sp, fo), g in d.groupby(["split", "fold"]):
    pos = g[g.label == 1].sample(frac=1, random_state=int(rng.integers(1e9)))
    neg = g[g.label == 0].copy()
    used = np.zeros(len(neg), bool)
    na = neg.age.values.astype(float); ns = neg.sex.values
    for pid_, (_, p) in enumerate(pos.iterrows()):
        cand = ~used
        if isinstance(p.sex, str):
            cand &= (ns == p.sex)
        if np.isnan(p.age):
            dist = np.where(cand, rng.random(len(neg)), np.inf)
        else:
            dist = np.abs(na - p.age) + rng.random(len(neg)) * 1e-3
            dist = np.where(cand & ~np.isnan(na), dist, np.inf)
        j = int(np.argmin(dist)); used[j] = True
        pair = f"{sp}_{fo}_{pid_}"
        q = neg.iloc[j]
        ad = abs(q.age - p.age) if not (np.isnan(p.age) or np.isnan(q.age)) else np.nan
        for r, role in ((p, "case"), (q, "control")):
            rows.append(dict(volume_name=r.volume, patient_id=r.patient_id, split=sp, fold=int(fo), label=int(r.label),
                             status=r.status, role=role, pair_id=pair, age=r.age, sex=r.sex, pair_age_diff=ad))
o = pd.DataFrame(rows)
# tier: core ~1,600 = all dev pairs + random train pairs (fold-stratified)
pairs = o[o.role == "case"][["pair_id", "split", "fold"]]
ndev = (pairs.split == "dev").sum()
need = 800 - ndev
tr = pairs[pairs.split == "train"]
frac = need / len(tr)
core_tr = tr.groupby("fold", group_keys=False).apply(lambda g: g.sample(n=int(round(len(g) * frac)), random_state=0)).pair_id
core = set(pairs[pairs.split == "dev"].pair_id) | set(core_tr)
o["tier"] = np.where(o.pair_id.isin(core), "core", "ext")
o.to_csv(OUT, index=False)
print(o.groupby(["split", "tier", "label"]).size())
print("pairs", len(pairs), "core cases", (o.tier == "core").sum(), "total", len(o))
print("age diff: mean %.2f, >2y %d, >5y %d" % (o.pair_age_diff.mean() / 1, (o[o.role == 'case'].pair_age_diff > 2).sum(), (o[o.role == 'case'].pair_age_diff > 5).sum()))
print("sex mismatch", (o[o.role == 'case'].sex.values != o[o.role == 'control'].sex.values).sum())
assert o.volume_name.is_unique
