"""多標籤線性探針（每疾病一個 L2 logistic regression；標籤 NaN 者遮罩）。
C 在訓練子集內 3 折 CV 選（每疾病最多取 cv_max 個樣本做 CV，以控制成本；不看 val），最後用全部有效訓練樣本重新擬合。
特徵標準化統計量用「全部訓練列」一次算出（與標籤無關）。"""
from __future__ import annotations

import numpy as np

from fm.eval.ctrate_data import masked_auc
from fm.eval.probe import _fit, fit_probe


def _one(Z, y, seed, cv_max):
    m = ~np.isnan(y)
    idx = np.nonzero(m)[0]
    yy = y[idx].astype(int)
    if yy.min() == yy.max():
        return None, float("nan")
    rng = np.random.default_rng(seed)
    sub = idx if len(idx) <= cv_max else np.sort(rng.choice(idx, cv_max, replace=False))
    ysub = y[sub].astype(int)
    if ysub.min() == ysub.max():
        sub, ysub = idx, yy
    C = fit_probe(Z[sub], ysub, seed=seed)["C"]
    return _fit(Z[idx], yy, C, seed), C


def fit_multilabel(Xtr: np.ndarray, Ytr: np.ndarray, seed: int = 0, cv_max: int = 4000, n_jobs: int = 1):
    """Xtr [N,D]，Ytr [N,K]（0/1/NaN）-> {"mu","sd","clfs"[K],"Cs"[K]}；某疾病只有單一類別者 clf=None。"""
    from joblib import Parallel, delayed
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Z = ((Xtr - mu) / sd).astype(np.float32)
    res = Parallel(n_jobs=n_jobs)(delayed(_one)(Z, Ytr[:, k], seed, cv_max) for k in range(Ytr.shape[1]))
    return {"mu": mu, "sd": sd, "clfs": [r[0] for r in res], "Cs": [r[1] for r in res]}


def predict_multilabel(model, X: np.ndarray) -> np.ndarray:
    Z = (X - model["mu"]) / model["sd"]
    out = np.full((len(X), len(model["clfs"])), np.nan, np.float32)
    for k, c in enumerate(model["clfs"]):
        if c is not None:
            out[:, k] = c.decision_function(Z)
    return out


def per_disease_auc(Y: np.ndarray, S: np.ndarray) -> np.ndarray:
    return np.array([masked_auc(Y[:, k], S[:, k]) if not np.isnan(S[:, k]).all() else np.nan for k in range(Y.shape[1])])
