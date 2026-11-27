"""Shared helpers for emphysema 5 mm Part C (OWL lobe + label-handling probes).
5 mm-only rule (2026-11-23): every image-derived input here comes from all5mm (vol5 5 mm boxcar -> TS total fast on 5 mm ->
frozen OWL TS297 / RADAR on 5 mm) and from opt6 final 5 mm (redo5mm/atelectasis/opt6_5mm/final).  Labels are report-derived text.
train 5-fold OOF (split.csv folds) is the main evidence; dev only for direction.  test_locked / official valid never opened."""
import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
C5 = O + "/emphysema_5mm/C_owl"
A5 = O + "/all5mm"
OWL5_MATRIX = A5 + "/heads/U4_owl_probe/out5mm/cache/emb_matrix.npz"      # 5 mm OWL emb matrix (built 11-20 01:39 from all5mm/features/owl5/emb)
OPT6_5MM = O + "/redo5mm/atelectasis/opt6_5mm/final"                     # opt6 final 5 mm 18-class calibrated scores
SEV = O + "/emphysema_severity/emphysema_severity_labels.csv"            # rule A severity (text only)
F = "emphysema"
FINDINGS = ["medical_material", "arterial_wall_calcification", "cardiomegaly", "pericardial_effusion",
            "coronary_artery_wall_calcification", "hiatal_hernia", "lymphadenopathy", "emphysema", "atelectasis",
            "lung_nodule", "lung_opacity", "pulmonary_fibrotic_sequela", "pleural_effusion", "mosaic_attenuation_pattern",
            "peribronchial_thickening", "consolidation", "bronchiectasis", "interlobular_septal_thickening"]
AGE_TOL = 2.0


def auroc(y, s, w=None):
    y = np.asarray(y, float); s = np.asarray(s, float)
    ok = ~np.isnan(y) & ~np.isnan(s)
    y, s = y[ok], s[ok]
    w = np.ones_like(y) if w is None else np.asarray(w, float)[ok]
    if len(y) == 0 or y.min() == y.max():
        return np.nan
    o = np.argsort(s, kind="mergesort"); s, y, w = s[o], y[o], w[o]
    _, inv = np.unique(s, return_inverse=True)
    negw = np.bincount(inv, w * (1 - y)); posw = np.bincount(inv, w * y)
    below = np.cumsum(negw) - negw + .5 * negw
    return float((posw * below).sum() / (posw.sum() * negw.sum()))


class FastAUC:
    """pre-sorted AUROC for repeated bootstrap weights on the same (y, s)."""
    def __init__(self, y, s):
        y = np.asarray(y, float); s = np.asarray(s, float)
        self.ok = ~np.isnan(y) & ~np.isnan(s)
        yy, ss = y[self.ok], s[self.ok]
        _, self.inv = np.unique(ss, return_inverse=True)
        self.y = yy; self.k = self.inv.max() + 1

    def __call__(self, w=None):
        w = np.ones_like(self.y) if w is None else np.asarray(w, float)[self.ok]
        negw = np.bincount(self.inv, w * (1 - self.y), self.k); posw = np.bincount(self.inv, w * self.y, self.k)
        below = np.cumsum(negw) - negw + .5 * negw
        d = posw.sum() * negw.sum()
        return float((posw * below).sum() / d) if d > 0 else np.nan


def matched_auc(y, p, age, tol=AGE_TOL):
    """= radar_probe.matched_auc: each positive vs negatives within +-tol years."""
    y = np.asarray(y, float); p = np.asarray(p, float); age = np.asarray(age, float)
    ok = ~np.isnan(y) & ~np.isnan(age) & ~np.isnan(p)
    y, p, age = y[ok], p[ok], age[ok]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    num = den = 0.0
    for i in range(0, len(pos), 256):
        c = pos[i:i + 256]
        near = np.abs(age[c][:, None] - age[neg][None]) <= tol
        d = p[c][:, None] - p[neg][None]
        num += ((d > 0) & near).sum() + 0.5 * ((d == 0) & near).sum()
        den += near.sum()
    return num / den if den else np.nan


def boot_counts(pid, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(pid), return_inverse=True)
    ng = inv.max() + 1
    return np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv] for _ in range(n_boot)]).astype(np.float32)


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    s = f"{x:+.{d}f}" if False else f"{x:.{d}f}"
    return s.replace("0.", ".", 1) if abs(x) < 1 else s


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def md_table(df, floatfmt=3):
    cols = list(df.columns)
    L = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        L.append("| " + " | ".join(fmt(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v) for v in r.values) + " |")
    return "\n".join(L)
