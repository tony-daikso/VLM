"""Draw the pbt3 audit sample (train only, seed 0): 確定 20, 陰性 20, 可能 40 stratified by reason (+ 5 L3-only).
Writes audit/audit_sample.csv with report text + evidence for manual reading."""
import numpy as np, pandas as pd
P = "/media/daikso/Tony/CT-rate/owl18/pbt3"; FA = "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis"
o = pd.read_csv(P + "/labels/pbt3_labels.csv", index_col="volume"); e = pd.read_csv(P + "/labels/pbt3_evidence.csv.gz", index_col=0)
M = pd.read_pickle(FA + "/work/master.pkl")[["quotes", "findings", "impression"]]
t = o[o.split == "train"]
rs = np.random.RandomState(0); S = []
def take(df, n, stratum):
    d = df.sample(min(n, len(df)), random_state=rs); S.append(d.assign(stratum=stratum))
take(t[t.y3_L1 == 2], 20, "確定")
neg = t[t.y3_L1 == 0]
take(neg[neg.neg_type.str.startswith("absent")], 6, "陰性_absent"); take(neg[neg.neg_type == "unmentioned"], 14, "陰性_unmentioned")
p = t[t.y3_L1 == 1]
for k, n in [("pos_loc_only", 3), ("pos_caliber", 2), ("pos_other", 2), ("v6_uncertain", 1)]:
    take(p[p.possible_reasons == k], n, "可能_" + k)
L1R = ["bronchiectasis", "tib_centrilobular", "bronchitis", "mosaic_or_sad", "peri_infilt", "mucus", "implicit_wording", "edema_pattern"]
used = set(pd.concat(S).index)
for k in L1R:
    rr = p.possible_reasons.fillna("").str.split(";").map(lambda L: [x for x in L if x != "L2_emphysema"])
    single = p[(rr.map(lambda L: L == [k]))]
    pool = single if len(single) >= 4 else p[rr.map(lambda L: k in L)]
    take(pool[~pool.index.isin(used)], 4, "可能_" + k)
take(t[(t.y3_L3 == 1) & (t.y3_L1 == 0)], 5, "L3only")
A = pd.concat(S)
A = A.join(M).join(e.drop(columns=["neg_type", "y3_L1"]), rsuffix="_ev")
A.to_csv(P + "/audit/audit_sample.csv")
print(A.stratum.value_counts())
