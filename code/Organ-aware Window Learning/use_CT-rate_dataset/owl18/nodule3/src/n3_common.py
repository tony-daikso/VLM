"""shared data / metric helpers for the 肺結節三類 (nodule3) experiments.

Rows = train + dev rows of split.csv in the owl_probe order (= emb_matrix.npz `vol`); test_locked is never loaded.
Labels = nodule3/labels/labels_nodule3_train_dev.csv (n3_labels.py): cls3 0 陰性 / 1 可能 / 2 確定 / NaN uncertain,
y_any = cls3 >= 1 (head A, == the current binary v6 label), y_def = cls3 == 2 (head B).
Base-model scores and features come from the A6000 backup copy on CT-rate (B below); A6000 itself is not used.
"""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

B = os.environ.get("N3_BASE", "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18")
O3 = os.environ.get("N3_OUT", "/media/daikso/Tony/CT-rate/owl18/nodule3")
LAB = os.path.join(O3, "labels", "labels_nodule3_train_dev.csv")
NODFEAT_DIR = "/media/daikso/Tony/CT-rate/owl18/nodule_feats"     # full extraction (ETA 11-19): hook only, not used yet
sys.path.insert(0, os.path.join(B, "src"))
from radar_probe import auroc, matched_auc  # noqa: E402
import radar_models as RM  # noqa: E402

CLS_ZH = {0: "陰性", 1: "可能有結節", 2: "確定有結節"}
FIN = "lung_nodule"


def load_rows():
    spl = pd.read_csv(os.path.join(B, "data", "split.csv"))
    td = spl[spl["split"].isin(["train", "dev"])].reset_index(drop=True)
    z = np.load(os.path.join(B, "owl_probe", "full", "cache", "emb_matrix.npz"), mmap_mode="r")
    vol = np.asarray(z["vol"]).astype(str)
    assert (vol == td["volume"].values.astype(str)).all(), "emb_matrix row order differs from split.csv train+dev"
    L = pd.read_csv(LAB).set_index("volume").loc[td["volume"]]
    assert (L["split"].values == td["split"].values).all()
    D = SimpleNamespace(vol=td["volume"].values, S=td["split"].values, fold=td["fold"].values.astype(int),
                        age=td["age"].values.astype(float), pid=td["patient_id"].values,
                        cls=L["cls3"].values.astype(float), y_any=L["y_any"].values.astype(float),
                        y_def=L["y_def"].values.astype(float), subtype=L["subtype"].fillna("").values)
    D.tr = np.where(D.S == "train")[0]
    D.dv = np.where(D.S == "dev")[0]
    D.folds = sorted(set(D.fold[D.tr]))
    return D


def read_scores(od, vols, col=FIN):
    """a run's scores at the given volumes: OOF rows from oof_scores.csv, dev rows from dev_scores.csv (never
    test_locked_scores.csv)."""
    o = pd.read_csv(os.path.join(od, "oof_scores.csv"))
    d = pd.read_csv(os.path.join(od, "dev_scores.csv"))
    x = pd.concat([o.drop(columns=["fold"], errors="ignore"), d]).drop_duplicates("volume").set_index("volume")
    if col is None:
        return x.loc[vols]
    return x.loc[vols, col].values.astype(np.float64)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def extra_features(path, vols):
    """hook for the nodule-detector features (nodule_feats/, full extraction ETA 11-19): a CSV indexed by volume with
    numeric columns. Missing rows -> NaN -> filled with the train median by the caller. Not used in the 11-16 run."""
    X = pd.read_csv(path, index_col=0)
    X = X.select_dtypes("number").reindex(vols)
    return X


# ------------------------------------------------------------------------------------------------- 3-class helpers
def cum_to3(pa, pb):
    """cumulative heads -> 3 class probs [neg, poss, def]: P(def)=pB, P(poss)=max(pA-pB,0), P(neg)=1-pA, renormalised."""
    P = np.stack([1 - pa, np.maximum(pa - pb, 0), pb], 1)
    return P / P.sum(1, keepdims=True).clip(1e-9)


def predict3(pa, pb, ta, tb):
    return np.where(pb >= tb, 2, np.where(pa >= ta, 1, 0))


def youden(y, p):
    ok = ~np.isnan(y)
    y, p = y[ok], p[ok]
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    i = int(np.argmax(tpr - fpr))
    return float(thr[i])


def thr_at_spec(y, p, spec=0.90):
    ok = ~np.isnan(y)
    neg = np.sort(p[ok & (y == 0)])
    return float(neg[min(int(np.ceil(spec * len(neg))), len(neg) - 1)])


def qwk(y, yh, k=3):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(y, yh, weights="quadratic", labels=list(range(k))))


def confusion(y, yh, k=3):
    C = np.zeros((k, k), int)
    for a, b in zip(y.astype(int), yh.astype(int)):
        C[a, b] += 1
    return C


def boot_auc(y, p, pid, n=1000, seed=0):
    """patient-cluster bootstrap AUROCs (RADAR boot_weights / wauc_boot): returns [n]."""
    import torch
    ok = ~np.isnan(y)
    Wb = RM.boot_weights(pid[ok], n, seed, torch.device("cpu"))
    return RM.wauc_boot(y[ok], p[ok], Wb)


def boot_rows(pid, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    _, inv = np.unique(pid, return_inverse=True)
    ng = inv.max() + 1
    rows = np.arange(len(inv))
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(ng))
    ends = np.append(starts[1:], len(inv))
    for _ in range(n):
        g = rng.integers(0, ng, ng)
        yield np.concatenate([order[starts[i]:ends[i]] for i in g]) if len(g) else rows


def fm(x, d=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x:.{d}f}"
    return s[1:] if s.startswith("0.") else ("-" + s[2:] if s.startswith("-0.") else s)


def json_dump(o, p):
    json.dump(o, open(p, "w"), indent=1, ensure_ascii=False, default=float)
