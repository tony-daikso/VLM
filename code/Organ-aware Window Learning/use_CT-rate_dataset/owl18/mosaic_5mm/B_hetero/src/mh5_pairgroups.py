#!/usr/bin/env python3
"""B 組: within-pair (conditional, A 組 1:1 age/sex pairs) gain of each feature group over s5, with pair-bootstrap 1000 CI.
Pairs never cross folds; LR without intercept on case-control differences (random sign flip), train 5-fold OOF, dev from all-train fit.
Output: tables/within_pair_groups.csv"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mh5_analyze as M          # noqa: E402
from mh5_confound import load    # noqa: E402
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


def pairs(x):
    cnt = x.groupby("pair_id").label.transform("size"); x = x[cnt == 2]
    ca = x[x.label == 1].set_index("pair_id"); co = x[x.label == 0].set_index("pair_id").loc[ca.index]
    return ca, co


def run(tr, dv, c):
    ca, co = pairs(tr); cad, cod = pairs(dv)
    imp = SimpleImputer(strategy="median").fit(tr[c])
    Xd = imp.transform(ca[c]) - imp.transform(co[c]); fold = ca.fold.values
    sg = np.random.default_rng(0).choice([-1, 1], len(Xd)); oof = np.full(len(Xd), np.nan)
    for k in np.unique(fold):
        a = fold != k; sc = StandardScaler(with_mean=False).fit(Xd[a])
        m = LogisticRegression(C=0.05, fit_intercept=False, max_iter=3000).fit(sc.transform(Xd[a] * sg[a, None]), (sg[a] > 0).astype(int))
        oof[~a] = sc.transform(Xd[~a]) @ m.coef_.ravel()
    sc = StandardScaler(with_mean=False).fit(Xd)
    m = LogisticRegression(C=0.05, fit_intercept=False, max_iter=3000).fit(sc.transform(Xd * sg[:, None]), (sg > 0).astype(int))
    dd = sc.transform(imp.transform(cad[c]) - imp.transform(cod[c])) @ m.coef_.ravel()
    return (oof > 0).astype(float) + .5 * (oof == 0), (dd > 0).astype(float) + .5 * (dd == 0)


def ci(a, b, n=1000):
    r = np.random.default_rng(1); d = a - b
    bs = [d[r.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    df, cols = load()
    tr = df[df.split == "train"].reset_index(drop=True); dv = df[df.split == "dev"].reset_index(drop=True)
    grp = {g: [c for c in cols if M.group_of(c) == g] for g in M.GROUPS}
    g4R = [c for c in grp["G4_殘差_分葉分區"] if c.startswith(("R_", "L_"))]
    g4S = [c for c in grp["G4_殘差_分葉分區"] if c.startswith("S8_")]
    sets = {"s5+全部特徵": cols, "s5+G2-G6(無G1)": [c for c in cols if c not in grp["G1_全肺密度與容積"]],
            "s5+G4a 分葉/分區殘差 R 與小葉對比": g4R, "s5+G4b 分葉平均密度 S8": g4S}
    sets.update({f"s5+{g}": cs for g, cs in grp.items()})
    bo, bd = run(tr, dv, ["s5_logit"])
    rows = [{"model": "s5", "train_OOF_pair_conc": bo.mean(), "dev_pair_conc": bd.mean()}]
    for k, cs in sets.items():
        o, d = run(tr, dv, ["s5_logit"] + cs)
        go = ci(o, bo); gd = ci(d, bd)
        rows.append({"model": k, "n_feat": len(cs), "train_OOF_pair_conc": o.mean(), "OOF_gain": go[0], "OOF_CI": f"{go[1]:+.3f}~{go[2]:+.3f}",
                     "dev_pair_conc": d.mean(), "dev_gain": gd[0], "dev_CI": f"{gd[1]:+.3f}~{gd[2]:+.3f}"})
    t = pd.DataFrame(rows); t.round(4).to_csv(M.B + "/tables/within_pair_groups.csv", index=False); print(t.round(4).to_string())


if __name__ == "__main__":
    main()
