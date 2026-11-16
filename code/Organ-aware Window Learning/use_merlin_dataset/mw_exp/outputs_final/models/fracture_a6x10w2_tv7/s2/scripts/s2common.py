"""S2 full-train refit helpers (shared by the *_full.py copies of the original member scripts).
Standardisation = bone_probe.std_unit split into fit (train-row stats) / apply (saved stats), numerically identical:
mu/sd over present fit rows (float32), sd += 1e-6, absent units -> 0."""
from pathlib import Path
import numpy as np
import pandas as pd

S2 = Path.home() / "Tony/s2"
DATA = S2 / "data"
HOLD_SEED = 2026          # fixed NEW seed of the inner 10 % stratified early-stop holdout of every full-train refit
LABELS = DATA / "merlin/labels_trval.csv"


def trval_ids():
    lab = pd.read_csv(LABELS, index_col=0, usecols=["study_id", "split"])
    assert set(lab.split) <= {"train", "val"}
    return lab["split"]


def assert_trval(ids, S=None):
    """every Merlin row must be a train/val id of the train/val-only label table (test never present)."""
    tv = trval_ids()
    ids = [str(i) for i in ids]
    bad = [i for i in ids if i not in tv.index]
    assert not bad, f"{len(bad)} ids outside train/val, e.g. {bad[:3]}"
    if S is not None:
        assert (tv.reindex(ids).values == np.asarray(S).astype(str)).all(), "split mismatch vs labels_trval.csv"


def fit_stats(E, P, fit):
    """E [N,U,W,D] (fp16 ok), P [N,U] bool, fit [N] bool -> mu, sd [U,W,D] float32 (std_unit recipe)."""
    N, U, W, D = E.shape
    mu = np.zeros((U, W, D), np.float32); sd = np.ones((U, W, D), np.float32)
    for u in range(U):
        m = fit & P[:, u]
        for w in range(W):
            r = E[:, u, w][m].astype(np.float32)
            mu[u, w], sd[u, w] = r.mean(0), r.std(0) + 1e-6
    return mu, sd


def apply_stats(E, P, mu, sd):
    X = np.zeros(E.shape, np.float32)
    for u in range(E.shape[1]):
        for w in range(E.shape[2]):
            X[:, u, w] = ((E[:, u, w].astype(np.float32) - mu[u, w]) / sd[u, w]) * P[:, u][:, None]
    return X


def save_scores(path, parts):
    """parts: list of dicts with ids, split, logit, (site_logit, inst) -> one npz (rows concatenated)."""
    keys = set.intersection(*[set(p) for p in parts])
    out = {k: np.concatenate([np.asarray(p[k]) for p in parts]) for k in keys}
    np.savez(path, **out)
