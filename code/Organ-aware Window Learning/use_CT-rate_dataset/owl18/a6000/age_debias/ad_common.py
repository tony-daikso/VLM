#!/usr/bin/env python3
"""age_debias: shared data loading, age/sex encoders and metrics.
Reuses (imports, read-only) owl_probe.py (rows / OWL cache / Feat / Probe), radar_models.py (boot_weights, boot_all,
balanced_w, logit, STACK_GRID, fm) and radar_probe.py (auroc, matched_auc). test_locked is never loaded."""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = os.path.expanduser("~/Desktop/Tony/VLM/ctrate_owl18")
V61 = os.path.expanduser("~/Desktop/Tony/VLM/ctrate_owl18_v61")
AD = os.path.join(ROOT, "age_debias")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "owl_probe"))
import owl_probe as OPm  # noqa: E402
import radar_models as RM  # noqa: E402
from radar_probe import auroc, matched_auc  # noqa: E402
from make_labels_split import FINDINGS, ZH  # noqa: E402

assert os.path.realpath(OPm.ROOT) == os.path.realpath(ROOT)
NF = len(FINDINGS)
FOCUS = ["arterial_wall_calcification", "coronary_artery_wall_calcification", "pulmonary_fibrotic_sequela", "emphysema",
         "atelectasis", "bronchiectasis", "peribronchial_thickening"]
RUNS = os.path.join(OPm.OP, "full", "runs")
STACK_BASES = ["radar:lin_gate", "radar:mlp_gate", "radar:shared_mlp", "radar:organ_attn", "radar:xgb",
               "owl:E2__sel__stdunit", "owl:E3_late__sel__stdunit", "owl:E0__sel__stdunit"]
SEL_MAP = json.load(open(os.path.join(RUNS, "E2__sel__stdunit", "meta.json")))["chosen"]   # finding -> mean | max (baseline)
DROP_TOL = 0.010


def base_dir(b):
    src, nm = b.split(":", 1)
    return os.path.join(ROOT, "radar_models", nm) if src == "radar" else os.path.join(RUNS, nm)


def load_rows():
    """train + dev rows (owl_probe order), v6 labels, sex, v6.1 labels (train/dev rows only)."""
    cfg = OPm.load_cfg()
    D = OPm.load_rows(os.path.join(OPm.OP, "emb"), cfg.wkeys)
    spl = pd.read_csv(os.path.join(ROOT, "data", "split.csv")).set_index("volume")
    sx = spl.loc[D.vol, "sex"].values
    D.sexM = (sx == "M").astype(np.float32); D.sexF = (sx == "F").astype(np.float32)
    lp = os.path.join(V61, "data", "labels_disease18.csv")
    keepv = set(D.vol)
    vcol = pd.read_csv(lp, usecols=["volume"])["volume"]
    lab = pd.read_csv(lp, skiprows=[i + 1 for i, v in enumerate(vcol) if v not in keepv])
    assert len(lab) == len(D.vol)
    D.Y61 = lab.set_index("volume").loc[D.vol][FINDINGS].values.astype(np.float32)
    D.cfg = cfg
    return D


def load_owl(D):
    a = SimpleNamespace(emb_dir=os.path.join(OPm.OP, "emb"), tag="full", debug=False)
    E, P, units = OPm.load_matrix(a.emb_dir, D.cfg.wkeys, D.vol, os.path.join(OPm.OP, "full", "cache", "emb_matrix.npz"))
    assert list(D.cfg.organ_map) == units
    return E, P, units


# ----------------------------------------------------------------------------------------------------------- age enc
class AgeEnc:
    """fitted on the fitting rows only: median imputation, z-score, cubic B-spline (5 knots, quantiles)."""

    def __init__(self, age, sexM, sexF):
        self.age, self.M, self.F = age, sexM, sexF

    def fit(self, idx):
        from sklearn.preprocessing import SplineTransformer
        a = self.age[idx]
        self.med = float(np.nanmedian(a))
        ai = np.where(np.isnan(a), self.med, a)
        self.mu, self.sd = float(ai.mean()), float(ai.std())
        self.spl = SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="linear").fit(ai[:, None])
        return self

    def imputed(self, idx=None):
        a = self.age if idx is None else self.age[idx]
        return np.where(np.isnan(a), self.med, a)

    def z(self, idx=None):
        return ((self.imputed(idx) - self.mu) / self.sd).astype(np.float32)

    def basis(self, idx=None):
        return self.spl.transform(self.imputed(idx)[:, None]).astype(np.float32)

    def g_input(self, kind, idx=None):
        M = self.M if idx is None else self.M[idx]
        F = self.F if idx is None else self.F[idx]
        a = self.z(idx)[:, None] if kind == "mlp" else self.basis(idx)
        return np.concatenate([a, M[:, None], F[:, None]], 1).astype(np.float32)


# ----------------------------------------------------------------------------------------------------------- metrics
def _matched_prep(y, p, age):
    ok = ~np.isnan(y) & ~np.isnan(age)
    idx = np.where(ok)[0]
    y, p, age = y[ok], p[ok].astype(np.float64), age[ok]
    assert np.all(age == np.round(age)), "fast matched AUROC needs integer ages"
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    kn = age[neg] * 10.0 + p[neg]                  # composite key: age block, then score (p in [0, 1])
    o = np.argsort(kn, kind="mergesort")
    kn_s = kn[o]
    L, R, S0, S1 = [], [], [], []
    for d in range(-2, 3):
        a2 = age[pos] + d
        q = a2 * 10.0 + p[pos]
        L.append(np.searchsorted(kn_s, q, "left")); R.append(np.searchsorted(kn_s, q, "right"))
        S0.append(np.searchsorted(kn_s, a2 * 10.0 - 0.5, "left")); S1.append(np.searchsorted(kn_s, a2 * 10.0 + 1.5, "left"))
    return dict(idx=idx, pos=pos, neg_sorted=neg[o], L=np.stack(L), R=np.stack(R), S0=np.stack(S0), S1=np.stack(S1))


def matched_fast(y, p, age, Wb=None):
    """= radar_probe.matched_auc (verified); Wb [B, N] row weights (bootstrap counts) -> [B]."""
    pr = _matched_prep(y, p, age)
    if len(pr["pos"]) == 0:
        return np.nan if Wb is None else np.full(len(Wb), np.nan)
    W = np.ones((1, len(y))) if Wb is None else np.asarray(Wb, dtype=np.float64)
    W = W[:, pr["idx"]]
    wn = W[:, pr["neg_sorted"]]
    cw = np.concatenate([np.zeros((len(W), 1)), np.cumsum(wn, 1)], 1)
    wp = W[:, pr["pos"]]
    num = den = 0.0
    for d in range(5):
        less = cw[:, pr["L"][d]] - cw[:, pr["S0"][d]]
        eq = cw[:, pr["R"][d]] - cw[:, pr["L"][d]]
        tot = cw[:, pr["S1"][d]] - cw[:, pr["S0"][d]]
        num = num + (wp * (less + 0.5 * eq)).sum(1)
        den = den + (wp * tot).sum(1)
    r = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    return float(r[0]) if Wb is None else r


def age_bins5(age):
    return np.where(np.isnan(age), -1, np.floor(np.clip(age, 18, 92) / 5)).astype(int)


def strat5(y, p, age, minn=10):
    b = age_bins5(age)
    num = den = 0.0
    for g in np.unique(b[b >= 0]):
        m = (b == g) & ~np.isnan(y)
        npos = int(np.nansum(y[m])); nneg = int(m.sum() - npos)
        if npos >= minn and nneg >= minn:
            num += npos * auroc(y[m], p[m]); den += npos
    return num / den if den else np.nan


def young_sens(y, p, age, spec=0.90, cut=40, minn=10):
    ok = ~np.isnan(y)
    thr = np.quantile(p[ok & (y == 0)], spec)
    yp = ok & (y == 1) & (age < cut)
    yn = ok & (y == 0) & (age < cut)
    if yp.sum() < minn:
        return np.nan, np.nan
    return float((p[yp] > thr).mean()), float((p[yn] <= thr).mean())


def eval_all(Y, Pr, age, slow_matched=False):
    """per-finding metrics DataFrame."""
    rows = []
    for f, name in enumerate(FINDINGS):
        y, p = Y[:, f], Pr[:, f]
        neg = (y == 0) & ~np.isnan(age)
        ys, yspec = young_sens(y, p, age)
        rows.append({"finding": name, "zh": ZH[name], "auroc": auroc(y, p),
                     "age_matched": matched_auc(y, p, age) if slow_matched else matched_fast(y, p, age),
                     "strat5": strat5(y, p, age), "young_sens90": ys, "young_spec": yspec,
                     "spearman_neg": spearmanr(p[neg], age[neg])[0]})
    return pd.DataFrame(rows)


def summ(R):
    return {k: float(np.nanmean(R[k])) for k in ("auroc", "age_matched", "strat5", "young_sens90", "young_spec", "spearman_neg")}


def macro(Y, Pr):
    return float(np.nanmean([auroc(Y[:, f], Pr[:, f]) for f in range(NF)]))


def macro_matched(Y, Pr, age):
    return float(np.nanmean([matched_fast(Y[:, f], Pr[:, f], age) for f in range(NF)]))


def select(cands, base_auroc, key_obj="age_matched", key_con="auroc", tol=DROP_TOL):
    """cands: list of dicts with 'name', key_obj, key_con (OOF). Pre-registered rule."""
    ok = [c for c in cands if c[key_con] >= base_auroc - tol - 1e-12]
    if ok:
        return max(ok, key=lambda c: c[key_obj]), True
    return max(cands, key=lambda c: c[key_con]), False


def read_scores(od, vols, kind=None):
    return OPm.read_any(od, vols) if kind is None else RM.read_scores(od, kind, vols)
