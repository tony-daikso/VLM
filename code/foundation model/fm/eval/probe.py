"""線性探針：標準化 + L2 logistic regression（C 用訓練子集內 3 折 CV 選，不看 val）；AUC 與 bootstrap CI。"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def sample_subset(patients: np.ndarray, n: int, seed: int) -> np.ndarray:
    """以 patient 為單位隨機抽，直到樣本數 >= n 再截斷到 n；回傳索引（升冪）。n>=len 時全取。"""
    N = len(patients)
    if n >= N:
        return np.arange(N)
    rng = np.random.default_rng(seed)
    up = np.unique(patients)
    rng.shuffle(up)
    chosen, cnt = [], 0
    by = {p: np.nonzero(patients == p)[0] for p in up}
    for p in up:
        chosen.append(by[p])
        cnt += len(by[p])
        if cnt >= n:
            break
    idx = np.concatenate(chosen)
    return np.sort(idx[:n])


def _fit(X, y, C, seed):
    clf = LogisticRegression(C=C, max_iter=500, class_weight="balanced", random_state=seed)
    clf.fit(X, y)
    return clf


def fit_probe(Xtr: np.ndarray, ytr: np.ndarray, seed: int = 0, c_grid=C_GRID, folds: int = 3):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Z = (Xtr - mu) / sd
    npos = int(ytr.sum())
    best_c = c_grid[len(c_grid) // 2]
    if min(npos, len(ytr) - npos) >= folds:
        skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
        best = -1
        for C in c_grid:
            aucs = []
            for a, b in skf.split(Z, ytr):
                aucs.append(roc_auc_score(ytr[b], _fit(Z[a], ytr[a], C, seed).decision_function(Z[b])))
            m = float(np.mean(aucs))
            if m > best:
                best, best_c = m, C
    clf = _fit(Z, ytr, best_c, seed)
    return {"mu": mu, "sd": sd, "clf": clf, "C": best_c}


def predict(model, X: np.ndarray) -> np.ndarray:
    return model["clf"].decision_function((X - model["mu"]) / model["sd"])


def auc_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 500, seed: int = 0):
    auc = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        bs.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return auc, float(lo), float(hi)
