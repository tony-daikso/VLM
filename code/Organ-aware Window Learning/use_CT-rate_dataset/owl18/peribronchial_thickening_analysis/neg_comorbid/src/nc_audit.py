"""Draw audit sentences (train target group: unmentioned negatives with other lung disease) and print the rule output per finding.
usage: nc_audit.py <round> <seed>.  15 sentences that contain a negation/hedge/ddx cue + 15 plain sentences, each with ≥1 taxonomy hit.
Writes work/audit_r<round>.csv (manual verdicts are recorded in tables/audit_manual.csv by hand)."""
import sys, re
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/src")
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/neg_comorbid/src")
from pt_common import *
from nc_common import *
rnd, seed = sys.argv[1], int(sys.argv[2])
M = pd.read_pickle(FA + "/work/master.pkl")
OTH = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]
M["n_oth"] = M[["y_" + f for f in OTH]].fillna(0).sum(1)
tr = M[M.split == "train"]
tg = tr[(tr.y == 0) & (tr.neg_type == "unmentioned") & (tr.n_oth > 0)]
H = pd.read_pickle(NC + "/work/nc_hits.pkl")
H = H[H.volume.isin(tg.index) & (H.status != "org")]
S = H.groupby(["volume", "sentence"]).apply(lambda g: "; ".join(f"{k}={s}" for k, s in zip(g.key, g.status))).reset_index(name="rule")
S = S.drop_duplicates("sentence")
cue = S.sentence.str.contains(r"\b(?:no|not|without|nor|normal|natural|absent|rather than|excluded|ruled out|regress)\b|\?|suspic|differential|such as")
rng = np.random.default_rng(seed)
a = S[cue].sample(15, random_state=seed); b = S[~cue].sample(15, random_state=seed + 1)
A = pd.concat([a.assign(stratum="含否定／存疑線索"), b.assign(stratum="一般句")]).reset_index(drop=True)
A.to_csv(NC + f"/work/audit_r{rnd}.csv", index=False)
for i, r in A.iterrows():
    print(f"[{i}] ({r.stratum}) {r.sentence}\n     -> {r.rule}")
