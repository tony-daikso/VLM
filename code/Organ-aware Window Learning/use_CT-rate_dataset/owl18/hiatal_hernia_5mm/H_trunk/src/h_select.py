#!/usr/bin/env python3
"""H_trunk pilot: choose 150 pos + 150 neg + 20 suspect train cases for the TS trunk_cavities pilot (seed 0).
Inputs (5 mm lineage only): A_baseline/baseline_scores.csv (split,label,age,sex), A_baseline/work/strata_cols.csv
(sizeg,typeg,neg_type), E_select/suspected_missed_pool.csv, id lists of Spark all5mm/vol5 and CT-rate all5mm/features/masks.
Only split==train.  One scan per patient across the whole pilot.
usage: h_select.py HH_DIR SPARK_VOL5_IDS CTR_MASK_IDS OUT_CSV"""
import sys
import numpy as np
import pandas as pd

hh, f_vol, f_msk, out = sys.argv[1:5]
rng = np.random.default_rng(0)
b = pd.read_csv(f"{hh}/A_baseline/baseline_scores.csv")
s = pd.read_csv(f"{hh}/A_baseline/work/strata_cols.csv").rename(columns={"volume": "case_id"})
pool = pd.read_csv(f"{hh}/E_select/suspected_missed_pool.csv")
vol = set(open(f_vol).read().split()); msk = set(open(f_msk).read().split())
d = b.merge(s, on="case_id", how="left")
d = d[(d.split == "train") & d.case_id.isin(vol) & d.case_id.isin(msk)].copy()
d["patient_id"] = d.case_id.str.rsplit("_", n=2).str[0]
print("eligible train:", len(d), "pos", int(d.label.sum()))
used_pat, rows = set(), []


def take(df, n, sub, order=None):
    df = df[~df.patient_id.isin(used_pat)]
    df = df.loc[order] if order is not None else df.iloc[rng.permutation(len(df))]
    got = []
    for _, r in df.iterrows():
        if len(got) >= n:
            break
        if r.patient_id in used_pat:
            continue
        used_pat.add(r.patient_id); got.append(r)
    for r in got:
        rows.append(dict(case_id=r.case_id, group=("pos" if r.label == 1 else ("suspect" if sub == "suspect" else "neg")),
                         subgroup=sub, label=int(r.label), age=r.age, sex=r.sex, size=r.sizeg if r.label == 1 else "",
                         type=r.typeg if r.label == 1 else "", neg_type=r.neg_type if r.label == 0 else ""))
    print(f"{sub:22s} wanted {n:3d} got {len(got):3d} (candidates {len(df)})")
    return got

# suspect first (ranked pool), so they never land in the negative control draw
pool = pool.sort_values(["rank_sum", "cnn_oof"], ascending=False)
pool_ok = [c for c in pool.case_id if c in set(d.case_id)]
take(d.set_index("case_id", drop=False).loc[pool_ok].reset_index(drop=True), 20, "suspect",
     order=None if False else list(range(len(pool_ok))))

P = d[d.label == 1]
take(P[(P.sizeg == "small") & (P.typeg == "sliding")], 50, "small_sliding")
n_small = sum(r["subgroup"].startswith("small") for r in rows)
if n_small < 50:
    take(P[(P.sizeg == "small") & (P.typeg != "sliding")], 50 - n_small, "small_other")
take(P[(P.sizeg == "nosize") & (P.typeg == "sliding")], 30, "sliding_nosize")
take(P[P.sizeg == "large"], 20, "large")
take(P[P.typeg == "parae"], 15, "paraesophageal")
npos = sum(r["group"] == "pos" for r in rows)
take(P[(P.sizeg == "nosize") & (P.typeg == "notype")], 150 - npos, "nosize_notype")

N = d[d.label == 0]
pool_all = set(pool.case_id)
absent = N[N.neg_type.astype(str).str.startswith("absent")]
take(absent, len(absent), "neg_absent")
nneg = sum(r["group"] == "neg" for r in rows)
U = N[(N.neg_type == "unmentioned") & ~N.case_id.isin(pool_all) & N.age.notna()]
pos_ages = [r["age"] for r in rows if r["group"] == "pos"]
pos_ages = [pos_ages[i] for i in rng.permutation(len(pos_ages))][:150 - nneg]
miss = 0
for a in pos_ages:
    c = U[(~U.patient_id.isin(used_pat)) & ((U.age - a).abs() <= 2)]
    if len(c) == 0:
        miss += 1; continue
    r = c.iloc[int(rng.integers(len(c)))]
    used_pat.add(r.patient_id)
    rows.append(dict(case_id=r.case_id, group="neg", subgroup="neg_unmentioned_agematch", label=0, age=r.age, sex=r.sex,
                     size="", type="", neg_type=r.neg_type))
print("age-matched negatives:", len(pos_ages) - miss, "unmatched:", miss)
o = pd.DataFrame(rows)[["case_id", "group", "label", "age", "size", "type", "subgroup", "sex", "neg_type"]]
o = o.sort_values(["group", "subgroup", "case_id"], key=lambda x: x.map({"pos": 0, "neg": 1, "suspect": 2}) if x.name == "group" else x)
o.to_csv(out, index=False)
print(o.groupby(["group", "subgroup"]).size())
print(o.groupby("group").age.describe())
assert o.case_id.is_unique
