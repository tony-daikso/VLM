"""bx_pbt_grade common code (CT-rate CPU only).

5 mm-lineage inputs only.  The heads / fuser of d117_5mm_full/src/f_eval.py (ae_eval.gbm, ae_eval.emb_model(64, .1), ae_eval.lrf,
ae5_eval.derive) and the ladder metrics of notion_bx_pbt/src/ladder_eval.py (AUROC, +-2 y matched, 5-y-bin matched weighted by
min(n_pos, n_neg), patient bootstrap) are COPIED here, so nothing under bronchiectasis_analysis / airway_emb_pilot / airway_emb_5mm
is imported or read (master.pkl is never read: labels = U5_opt6 v6 labels_traindev.csv, fold / age / patient = owl18/split.csv).
Every file read goes through rd(), which refuses forbidden paths and logs what was read."""
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

O = "/media/daikso/Tony/CT-rate/owl18"
G = O + "/bx_pbt_grade"
RES, WK = G + "/results/", G + "/work/"
D117 = O + "/d117_5mm_full"
PATHS = dict(
    split=O + "/split.csv",
    v6=O + "/all5mm/heads/U5_opt6/data5mm/labels_traindev.csv",
    s0_oof=O + "/airway_5mm_restack/s0_5mm/oof_scores.csv",
    s0_dev=O + "/airway_5mm_restack/s0_5mm/dev_scores.csv",
    mil_oof=O + "/bronchiectasis_mil5/runs/full_c2/oof.csv",
    mil_dev=O + "/bronchiectasis_mil5/runs/full_c2/dev.csv",
    quant=D117 + "/work/quant5_raw.pkl",
    emb=D117 + "/work/emb5_matrix.pkl",
    frozen=D117 + "/results/frozen_full.json",
    ref_oof_pred=D117 + "/results/oof_pred_{f}.csv",
    ref_dev_pred=D117 + "/results/dev_pred_{f}.csv",          # dev stage only (a0 reference on dev)
    ref_ladder=O + "/notion_bx_pbt/results/ladder_metrics.csv",
    grade=G + "/labels/grade_labels.csv",
)
FORBID = ("test_locked", "valid_", "CTDATA", "master.pkl", "bronchiectasis_analysis", "airway_emb_pilot", "airway_emb_5mm",
          "ft_cache", "thin", "emb5_ft", "quant5_ft", "fibrosis_analysis")
TARGETS = {"bronchiectasis": "支氣管擴張", "peribronchial_thickening": "支氣管周圍增厚"}
GRADE_COL = {"bronchiectasis": "bx_grade", "peribronchial_thickening": "pbt_grade"}
READ_LOG = []
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def rd(path, allow_dev=False):
    for b in FORBID:
        assert b not in path, f"forbidden path ({b}): {path}"
    if not allow_dev:
        assert "dev_scores" not in path and "/dev.csv" not in path and "dev_pred" not in path, f"dev file outside dev stage: {path}"
    READ_LOG.append(path)
    return path


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


# ------------------------------------------------------------------ heads (= ae_eval / f_eval, copied)
def gbm():
    return HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=.05, min_samples_leaf=40,
                                          l2_regularization=2.0, random_state=0)


def lrf():
    return LogisticRegression(C=1.0, max_iter=2000)


def emb_tf():
    """transformer part of ae_eval.emb_model(64, .1)"""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PCA(64, whiten=True, random_state=0, svd_solver="randomized"))


def emb_lr():
    return LogisticRegression(C=0.1, max_iter=5000)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def L(p):  # = ae_eval.L
    return logit(np.clip(p, 1e-4, 1 - 1e-4))


def lr3(P):
    """3-class probabilities -> (ov = log P2/P0, mild = log P1/P0, any = log (1-P0)/P0) with the ae_eval.L clip (1e-4)."""
    lp = np.log(np.clip(P, 1e-4, 1.0))
    return lp[:, 2] - lp[:, 0], lp[:, 1] - lp[:, 0], np.log(np.clip(1 - P[:, 0], 1e-4, 1.0)) - lp[:, 0]


def derive(Q):  # = airway_emb_5mm/src/ae5_eval.derive (copied verbatim)
    X = Q.copy(); eps = 1e-6
    X["r_aw_art_inlung"] = Q.a_aw_inlung_ml / (Q.a_art_inlung_ml + eps)
    X["r_aw_lung"] = Q.a_aw_inlung_ml / (Q.d_lung_vol_ml + eps)
    X["r_awwall_aw_inlung"] = Q.a_awwall_inlung_ml / (Q.a_aw_inlung_ml + eps)
    X["r_awwall_lung"] = Q.a_awwall_inlung_ml / (Q.d_lung_vol_ml + eps)
    for s in ("10", "20", "30"):
        X[f"r_aw_art_shell{s}"] = Q[f"a_aw_shell{s}_ml"] / (Q[f"a_art_shell{s}_ml"] + eps)
        X[f"r_aw_shell{s}_frac"] = Q[f"a_aw_shell{s}_ml"] / (Q[f"a_shell{s}_ml"] + eps)
        X[f"r_awwall_shell{s}_frac"] = Q[f"a_awwall_shell{s}_ml"] / (Q[f"a_shell{s}_ml"] + eps)
        X[f"r_end_shell{s}_per_L"] = Q[f"a_aw_end_shell{s}_n"] / (Q[f"a_shell{s}_ml"] / 1000 + eps)
    X["r_end_per_L"] = Q.a_aw_end_n / (Q.d_lung_vol_ml / 1000 + eps)
    X["r_skel_per_L"] = Q.a_aw_skel_n / (Q.d_lung_vol_ml / 1000 + eps)
    X["r_aw_art_skel"] = Q.a_aw_skel_n / (Q.a_art_skel_n + eps)
    for l in ["LUL", "LLL", "RUL", "RML", "RLL"]:
        X[f"r_aw_art_{l}"] = Q[f"a_aw_{l}_ml"] / (Q[f"a_art_{l}_ml"] + eps)
    X["r_aw_art_lobe_max"] = X[[f"r_aw_art_{l}" for l in ["LUL", "LLL", "RUL", "RML", "RLL"]]].max(1)
    X["r_aw_art_lower"] = (Q.a_aw_LLL_ml + Q.a_aw_RLL_ml) / (Q.a_art_LLL_ml + Q.a_art_RLL_ml + eps)
    X = X.replace([np.inf, -np.inf], np.nan)
    feats = [c for c in X.columns if c.startswith(("a_", "r_", "d_lung_", "d_lower_", "d_upper_"))]
    return X, feats


def features(ids):
    """quant (141 frozen feats, derive()) and emb (frozen emb_cols) for the given ids, same as f_eval.features."""
    fz = json.load(open(rd(PATHS["frozen"])))
    feats, ecols = fz["feats"], fz["emb_cols"]
    Q = pd.read_pickle(rd(PATHS["quant"])).reindex(ids)
    Xk, _ = derive(Q[[c for c in Q.columns if not c.startswith("g_")]])
    for c in feats:
        if c not in Xk.columns:
            Xk[c] = np.nan
    E = pd.read_pickle(rd(PATHS["emb"]))
    assert list(E.columns) == ecols, "emb columns differ from frozen_full.json"
    E = E.reindex(ids)
    return Xk[feats], E


# ------------------------------------------------------------------ ordinal fuser (proportional odds, L2 like sklearn C)
class POLR:
    """P(y <= k | x) = sigmoid(theta_k - x.w), k = 0, 1 (3 ordered classes); loss = sum_i s_i * nll_i + ||w||^2 / (2C).
    decision_function = x.w (larger = higher grade; P(y>=1) and P(y>=2) are both monotone in it)."""

    def __init__(self, C=1.0):
        self.C = C

    @staticmethod
    def _sig(t):
        return 0.5 * (1 + np.tanh(0.5 * t))

    def _fg(self, p, X, y, s):
        d = X.shape[1]
        w, t0, dl = p[:d], p[d], p[d + 1]
        t1 = t0 + np.exp(dl)
        eta = X @ w
        a, b = t0 - eta, t1 - eta
        Fa, Fb = self._sig(a), self._sig(b)
        fa, fb = Fa * (1 - Fa), Fb * (1 - Fb)
        ga, gb = np.zeros_like(a), np.zeros_like(b)
        nll = np.zeros_like(a)
        m0, m1, m2 = y == 0, y == 1, y == 2
        nll[m0] = -np.log(np.clip(Fa[m0], 1e-300, None)); ga[m0] = -(1 - Fa[m0])
        nll[m2] = -np.log(np.clip(1 - Fb[m2], 1e-300, None)); gb[m2] = Fb[m2]
        den = np.clip(Fb[m1] - Fa[m1], 1e-300, None)
        nll[m1] = -np.log(den); gb[m1] = -fb[m1] / den; ga[m1] = fa[m1] / den
        ga, gb = ga * s, gb * s
        f = float((nll * s).sum() + 0.5 * (w @ w) / self.C)
        g_eta = -(ga + gb)
        g = np.r_[X.T @ g_eta + w / self.C, (ga + gb).sum(), (gb.sum()) * np.exp(dl)]
        return f, g

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, float); y = np.asarray(y).astype(int)
        s = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        c = np.bincount(y, minlength=3) / len(y)
        t0 = np.log(c[0] / (1 - c[0])); t1 = np.log((c[0] + c[1]) / (1 - c[0] - c[1]))
        p0 = np.r_[np.zeros(X.shape[1]), t0, np.log(max(t1 - t0, 1e-3))]
        r = minimize(self._fg, p0, args=(X, y, s), jac=True, method="L-BFGS-B", options=dict(maxiter=5000, gtol=1e-8))
        self.res_ = r
        d = X.shape[1]
        self.coef_, self.theta_ = r.x[:d], np.r_[r.x[d], r.x[d] + np.exp(r.x[d + 1])]
        return self

    def decision_function(self, X):
        return np.asarray(X, float) @ self.coef_

    def predict_proba(self, X):
        eta = self.decision_function(X)
        F0, F1 = self._sig(self.theta_[0] - eta), self._sig(self.theta_[1] - eta)
        return np.c_[F0, F1 - F0, 1 - F1]


# ------------------------------------------------------------------ metrics (= notion_bx_pbt ladder_eval, copied)
AGE_TOL, NB = 2.0, 1000


def boot_counts(pid, n_boot=NB, seed=0):  # = bx_eval.boot_counts
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(pid), return_inverse=True)
    ng = inv.max() + 1
    return np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv] for _ in range(n_boot)]).astype(np.float32)


def bin_auc_boot(Gm, binP, binN, WP, WN):  # = a5_fib_final.bin_auc_boot
    num = np.zeros(WP.shape[0]); den = np.zeros(WP.shape[0])
    for b in np.intersect1d(np.unique(binP), np.unique(binN)):
        ip, iN = binP == b, binN == b
        wp, wn = WP[:, ip], WN[:, iN]
        sp, sn = wp.sum(1), wn.sum(1)
        ok = (sp > 0) & (sn > 0)
        a = np.zeros(WP.shape[0])
        a[ok] = ((wp @ Gm[np.ix_(ip, iN)]) * wn).sum(1)[ok] / (sp[ok] * sn[ok])
        w = np.where(ok, np.minimum(sp, sn), 0.0)
        num += a * w; den += w
    return num / np.where(den > 0, den, np.nan)


def evaluate(sp, sn, ap, an, WP, WN):
    """= ladder_eval.evaluate: AUROC, +-2 y matched AUROC, 5-y-bin matched AUROC (min(n_pos,n_neg)-weighted); point + bootstrap."""
    d = sp[:, None] - sn[None]
    Gm = ((d > 0) + 0.5 * (d == 0)).astype(np.float32)
    del d
    near = (np.abs(ap[:, None] - an[None]) <= AGE_TOL).astype(np.float32)
    p_auc = float(Gm.mean())
    p_m = float((Gm * near).sum() / near.sum())
    t = WP @ Gm; tm = WP @ (Gm * near)
    b_auc = (t * WN).sum(1) / (WP.sum(1) * WN.sum(1))
    b_m = (tm * WN).sum(1) / ((WP @ near) * WN).sum(1)
    bP, bN = np.floor(ap / 5), np.floor(an / 5)
    p_bin = bin_auc_boot(Gm, bP, bN, np.ones((1, len(sp)), np.float32), np.ones((1, len(sn)), np.float32))[0]
    b_bin = bin_auc_boot(Gm, bP, bN, WP, WN)
    return dict(auc=p_auc, b_auc=b_auc, m2=p_m, b_m2=b_m, bin5=p_bin, b_bin5=b_bin)


def metric_row(r):
    pc = lambda v, q: float(np.nanpercentile(v, q))
    return {"AUROC": r["auc"], "AUROC CI 低": pc(r["b_auc"], 2.5), "AUROC CI 高": pc(r["b_auc"], 97.5),
            "5歲層配對": r["bin5"], "5歲層 CI 低": pc(r["b_bin5"], 2.5), "5歲層 CI 高": pc(r["b_bin5"], 97.5),
            "±2歲配對": r["m2"], "±2歲 CI 低": pc(r["b_m2"], 2.5), "±2歲 CI 高": pc(r["b_m2"], 97.5)}


def delta_row(ra, rb):
    out = {}
    for k, kb, lab in (("auc", "b_auc", "AUROC"), ("bin5", "b_bin5", "5歲層配對"), ("m2", "b_m2", "±2歲配對")):
        dif = ra[kb] - rb[kb]
        out[f"Δ {lab}"] = ra[k] - rb[k]
        out[f"Δ {lab} CI 低"] = float(np.nanpercentile(dif, 2.5))
        out[f"Δ {lab} CI 高"] = float(np.nanpercentile(dif, 97.5))
        out[f"P(Δ {lab}>0)"] = float(np.nanmean(dif > 0))
    return out


def md_table(df, d=3):
    def fmt(x):
        if isinstance(x, (float, np.floating)):
            if not np.isfinite(x):
                return "–"
            s = f"{x:.{d}f}"
            return s.replace("0.", ".", 1) if abs(x) < 1 else s
        return str(x)
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt(v) for v in r.values) + " |")
    return "\n".join(out)
