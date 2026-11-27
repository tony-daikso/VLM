"""pilot add-on: does the raw-res wall block add to the current best image score (H·B OOF)? repeated 5-fold CV logistic,
kernel-stratified + kernel/age AUROC of OOF predictions. Features z-scored within kernel (kernel shifts removed). Pilot only."""
import numpy as np, pandas as pd, sys
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/pbt_wall/measure/src")
T = "/media/daikso/Tony/CT-rate/owl18/pbt_wall/measure/tables/"
D = pd.read_csv(T + "pilot_features.csv", index_col=0)
WALL = ["WTint_Da", "WTint_p90", "Pi10int", "Pp_all", "WAp_d1_3"]
D["lhb"] = np.log(D.ref_HB_oof / (1 - D.ref_HB_oof))
for c in WALL + ["lhb", "age"]:
    D[c + "_z"] = D.groupby("kernel")[c].transform(lambda s: (s - s.median()) / (s.std() + 1e-9))
def kauc(y, s, k, a, age_tol=None):
    y, s, k, a = map(np.asarray, (y, s, k, a)); P = y == 1; N = y == 0
    d = s[P][:, None] - s[N][None]; W = (k[P][:, None] == k[N][None]).astype(float)
    if age_tol: W *= np.abs(a[P][:, None] - a[N][None]) <= age_tol
    return (W * ((d > 0) + .5 * (d == 0))).sum() / W.sum()
rows = []
for cname, neg in [("C1 確定 vs 無肺病陰性", "neg_clean"), ("C2 確定 vs 共病unmentioned", "unment_comorbid")]:
    d = D[D.group.isin(["pos_definite_clear", neg])].copy(); d["y"] = (d.group == "pos_definite_clear").astype(int)
    d[[c + "_z" for c in WALL]] = d[[c + "_z" for c in WALL]].fillna(0)
    sets = {"wall5 only": [c + "_z" for c in WALL], "H·B only": ["lhb_z"], "H·B + wall5": ["lhb_z"] + [c + "_z" for c in WALL],
            "H·B + WTint_Da": ["lhb_z", "WTint_Da_z"]}
    for nm, cols in sets.items():
        ka, kaa = [], []
        for rep in range(20):
            oof = np.zeros(len(d))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(d, d.y):
                m = LogisticRegression(C=1.0, max_iter=1000).fit(d.iloc[tr][cols], d.y.iloc[tr])
                oof[te] = m.decision_function(d.iloc[te][cols])
            ka.append(kauc(d.y, oof, d.kernel, d.age)); kaa.append(kauc(d.y, oof, d.kernel, d.age, 5))
        rows.append(dict(contrast=cname, model=nm, AUC_kernel=np.mean(ka), AUC_kernel_age=np.mean(kaa), sd_rep=np.std(kaa)))
R = pd.DataFrame(rows); R.to_csv(T + "incremental_vs_HB.csv", index=False); print(R.round(3).to_string(index=False))
# correlation of wall features with H·B score within groups
print(D.groupby("group")[["WTint_Da", "WTint_p90", "Pi10int"]].corrwith(D.lhb, method="spearman").round(2))
