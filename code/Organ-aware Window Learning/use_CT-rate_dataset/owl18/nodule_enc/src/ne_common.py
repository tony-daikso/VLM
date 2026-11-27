"""shared helpers for nodule_enc (方法一: TS lung_nodules Dataset913 as a nodule-aware encoder).

Rows = train + dev of split.csv (n3_common.load_rows); labels = nodule3 labels (cls3 0 陰性 / 1 可能 / 2 確定 / NaN uncertain).
Folds = split.csv fold (train only). test_locked and the official valid labels / reports / score files are never read.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/nodule3/src")
import n3_common as C3  # noqa: E402
from n3_common import auroc, logit, fm  # noqa: E402,F401

NE = os.environ.get("NE_ROOT", "/media/daikso/Tony/CT-rate/owl18/nodule_enc")
NB = 1000

# evaluation tasks: (name, row-selector(cls, status), positive rule, score head)
TASKS = [("頭A 任何vs陰性", lambda c, s: ~np.isnan(c), lambda c: c >= 1, "A"),
         ("頭B 確定vs其他", lambda c, s: ~np.isnan(c), lambda c: c == 2, "B"),
         ("確定vs陰性", lambda c, s: (c == 2) | (c == 0), lambda c: c == 2, "B"),
         ("確定vs absent", lambda c, s: (c == 2) | ((c == 0) & (s == "absent")), lambda c: c == 2, "B"),
         ("可能vs陰性", lambda c, s: (c == 1) | (c == 0), lambda c: c == 1, "A")]


def rows():
    D = C3.load_rows()
    st = pd.read_csv(C3.LAB, usecols=["volume", "status"]).set_index("volume").loc[D.vol, "status"].values
    D.status = st
    return D


def lr_oof(X, y, fold, Xd, Cs=(0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    mk = lambda c: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=c, max_iter=5000))
    best = None
    for c in Cs:
        oof = np.zeros(len(y))
        for f in np.unique(fold):
            tr, te = fold != f, fold == f
            oof[te] = mk(c).fit(X[tr], y[tr]).decision_function(X[te])
        a = auroc(y, oof)
        if best is None or a > best[0]:
            best = (a, c, oof)
    m = mk(best[1]).fit(X, y)
    return best[2], m.decision_function(Xd), {"C": best[1], "oof_auc": best[0]}, m


GBM_GRID = [dict(max_depth=3, learning_rate=0.05, max_iter=300), dict(max_depth=4, learning_rate=0.03, max_iter=500),
            dict(max_depth=2, learning_rate=0.05, max_iter=400)]


def gbm_oof(X, y, fold, Xd, grid=GBM_GRID):
    from sklearn.ensemble import HistGradientBoostingClassifier
    mk = lambda g: HistGradientBoostingClassifier(min_samples_leaf=40, l2_regularization=1.0, random_state=0, **g)
    best = None
    for g in grid:
        oof = np.zeros(len(y))
        for f in np.unique(fold):
            tr, te = fold != f, fold == f
            oof[te] = mk(g).fit(X[tr], y[tr]).decision_function(X[te])
        a = auroc(y, oof)
        if best is None or a > best[0]:
            best = (a, g, oof)
    m = mk(best[1]).fit(X, y)
    return best[2], m.decision_function(Xd), {"grid": best[1], "oof_auc": best[0]}, m


def evaluate(models, cls, status, pid, ref=None, seed=0):
    """models: {name: {"A": scores, "B": scores}} over the same rows. returns long DataFrame with AUROC, CI and paired
    delta vs `ref` (patient bootstrap, NB draws, identical weights for every model)."""
    import torch
    Wb = C3.RM.boot_weights(pid, NB, seed, torch.device("cpu"))
    out = []
    for tn, sel, pos, key in TASKS:
        r = np.where(sel(cls, status) & ~np.isnan(cls))[0]
        y = pos(cls[r]).astype(float)
        W = Wb[:, torch.from_numpy(r)]
        boots = {}
        for mn, sc in models.items():
            p = np.asarray(sc[key], float)[r]
            boots[mn] = C3.RM.wauc_boot(y, p, W)
            lo, hi = np.nanpercentile(boots[mn], [2.5, 97.5])
            out.append(dict(model=mn, task=tn, auroc=auroc(y, p), lo=lo, hi=hi, n_pos=int(y.sum()), n_neg=int(len(y) - y.sum())))
        if ref is not None and ref in boots:
            for o in out:
                if o["task"] == tn and o["model"] != ref:
                    d = boots[o["model"]] - boots[ref]
                    o["d_ref"] = o["auroc"] - [x for x in out if x["task"] == tn and x["model"] == ref][0]["auroc"]
                    o["d_lo"], o["d_hi"] = np.nanpercentile(d, [2.5, 97.5])
    return pd.DataFrame(out)


def md_table(R, title, ref=None):
    tasks = [t[0] for t in TASKS]
    L = [f"\n### {title}\n", "| 模型 | " + " | ".join(tasks) + " |", "|---" * (len(tasks) + 1) + "|"]
    for mn in dict.fromkeys(R.model):
        d = R[R.model == mn].set_index("task")
        cells = []
        for t in tasks:
            x = d.loc[t]
            s = f"{fm(x.auroc)} [{fm(x.lo)},{fm(x.hi)}]"
            if ref is not None and "d_ref" in d.columns and not pd.isna(x.get("d_ref", np.nan)):
                s += f"<br>Δ{x.d_ref:+.3f} [{x.d_lo:+.3f},{x.d_hi:+.3f}]"
            cells.append(s)
        L.append(f"| {mn} | " + " | ".join(cells) + " |")
    n = R.drop_duplicates("task").set_index("task")
    L.append("\n例數（陽性／陰性）：" + "；".join(f"{t} {n.loc[t, 'n_pos']}／{n.loc[t, 'n_neg']}" for t in tasks))
    return "\n".join(L)
