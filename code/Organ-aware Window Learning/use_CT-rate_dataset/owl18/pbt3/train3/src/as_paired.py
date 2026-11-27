#!/usr/bin/env python3
"""paired patient-bootstrap deltas (vs 只改標籤 ref) of the anti-shortcut metrics for selected variants, train OOF, L1.
Metric helpers (strata_auc, age_noth_matched) are exec'd verbatim from eval_existing/src/pbt3_eval.py; proxy deciles are
rebuilt exactly as in its t5 block (P3 = LR on the other 17 model scores + age, 5-fold by split.csv fold)."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/src")
from pt_common import *  # noqa
from sklearn.linear_model import LogisticRegression

src = open("/media/daikso/Tony/CT-rate/owl18/pbt3/eval_existing/src/pbt3_eval.py").read()
exec(src[src.index("# ---------- metric helpers"):src.index("BOOT = {}")])
T3 = "/media/daikso/Tony/CT-rate/owl18/pbt3/train3"
M = pd.read_pickle(FA + "/work/master.pkl")
Lb = pd.read_csv("/media/daikso/Tony/CT-rate/owl18/pbt3/labels/pbt3_labels.csv", index_col="volume").reindex(M.index)
S = pd.read_csv(T3 + "/oof/scores_train_oof_and_dev.csv", index_col=0).reindex(M.index)
OTH = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]
M["n_oth"] = M[["y_" + f for f in OTH]].fillna(0).sum(1); M["noth_b"] = M.n_oth.clip(upper=5)
tr = M.split == "train"; c = Lb.y3_L1
m = (tr & ((c == 2) | (c == 0))).values
d = M[m]; y = (c[m] == 2).astype(float).values; fo = d.fold.values
oth17 = [f for f in FINDINGS if f != F]
X = np.c_[logit(d[["s_" + f for f in oth17]].values), d.age.fillna(50).values[:, None] / 50]
P3 = np.full(len(y), np.nan)
for k in np.unique(fo):
    mm = fo == k
    P3[mm] = LogisticRegression(max_iter=3000).fit(X[~mm], y[~mm].astype(int)).predict_proba(X[mm])[:, 1]
dec = pd.qcut(pd.Series(P3).rank(method="first"), 10, labels=False).values
nb = d.noth_b.values; age = d.age.values; iso = (d.n_oth == 0).values
W = boot_counts(d.patient_id.values, 300, 0)
ids = sys.argv[1:] or ["H_B_p", "X_B_p", "H_L0_p", "S_A_p2", "H_A_p2", "H_A_p2h", "H_C_p2h", "S_D_p2h"]


def mets(s, w=None):
    return {"AUROC": auroc(y, s, w), "肺病數配對": strata_auc(y, s, nb, w, 5, 5)[0], "proxy十分位層內": strata_auc(y, s, dec, w, 10, 10)[0]}


ref = S["ref"].values[m]
r0 = mets(ref)
Bref = [mets(ref, w) for w in W]
rows = []
for i in ["ref"] + ids:
    s = S[i].values[m]
    r = {"score_id": i, **mets(s), "年齡+肺病數配對": age_noth_matched(y, s, age, nb), "單純確定 n": int((y[iso] == 1).sum())}
    if i != "ref":
        B = [mets(s, w) for w in W]
        for k in ("AUROC", "肺病數配對", "proxy十分位層內"):
            dd = np.array([b[k] - a[k] for a, b in zip(Bref, B)])
            r["Δ" + k] = r[k] - r0[k]; r["Δ" + k + " CI"] = tuple(np.round(np.nanpercentile(dd, [2.5, 97.5]), 4))
    rows.append(r); print(r, flush=True)
pd.DataFrame(rows).to_csv(T3 + "/tables/anti_shortcut_paired_oof.csv", index=False)
