"""PART A 5 mm re-analysis: shared helpers = emphysema_analysis/src/em_common.py with FA -> emphysema_5mm/A_scores,
plus AgeM (weighted age-matched AUROC for bootstrap, = redo5mm atel5_pure.AgeM) and an age+sex matched variant.
Original: Shared helpers for the emphysema (肺氣腫) analysis (copied from fibrosis_analysis/fa_common.py).
train 5-fold OOF is the main evidence; dev only for direction. test_locked / official valid never opened."""
import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
FA = O + "/emphysema_5mm/A_scores"
R5F = O + "/redo5mm/atelectasis/opt6_5mm/final"   # ONLY score source (pure 5 mm lineage, 11-23)
BK = "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18"
F = "emphysema"
FINDINGS = ["medical_material", "arterial_wall_calcification", "cardiomegaly", "pericardial_effusion",
            "coronary_artery_wall_calcification", "hiatal_hernia", "lymphadenopathy", "emphysema", "atelectasis",
            "lung_nodule", "lung_opacity", "pulmonary_fibrotic_sequela", "pleural_effusion", "mosaic_attenuation_pattern",
            "peribronchial_thickening", "consolidation", "bronchiectasis", "interlobular_septal_thickening"]
ZH = {"medical_material": "醫療器材", "arterial_wall_calcification": "動脈壁鈣化", "cardiomegaly": "心臟肥大",
      "pericardial_effusion": "心包膜積液", "coronary_artery_wall_calcification": "冠狀動脈鈣化", "hiatal_hernia": "食道裂孔疝氣",
      "lymphadenopathy": "淋巴結腫大", "emphysema": "肺氣腫", "atelectasis": "肺塌陷", "lung_nodule": "肺結節",
      "lung_opacity": "肺浸潤", "pulmonary_fibrotic_sequela": "纖維化後遺症", "pleural_effusion": "肋膜積液",
      "mosaic_attenuation_pattern": "馬賽克衰減", "peribronchial_thickening": "支氣管周圍增厚", "consolidation": "實質化",
      "bronchiectasis": "支氣管擴張", "interlobular_septal_thickening": "小葉間隔增厚"}
LUNG10 = ["emphysema", "atelectasis", "lung_nodule", "lung_opacity", "pleural_effusion", "mosaic_attenuation_pattern",
          "peribronchial_thickening", "consolidation", "bronchiectasis", "interlobular_septal_thickening"]
AGE_TOL = 2.0
AGE_BINS = [0, 40, 60, 75, 200]
AGE_LAB = ["<40", "40–59", "60–74", "≥75"]


def auroc(y, s, w=None):
    """weighted AUROC, ties 1/2. y in {0,1}."""
    y = np.asarray(y, float); s = np.asarray(s, float)
    ok = ~np.isnan(y) & ~np.isnan(s)
    y, s = y[ok], s[ok]
    w = np.ones_like(y) if w is None else np.asarray(w, float)[ok]
    if y.min() == y.max():
        return np.nan
    o = np.argsort(s, kind="mergesort"); s, y, w = s[o], y[o], w[o]
    _, inv = np.unique(s, return_inverse=True)
    negw = np.bincount(inv, w * (1 - y)); posw = np.bincount(inv, w * y)
    below = np.cumsum(negw) - negw + .5 * negw
    return float((posw * below).sum() / (posw.sum() * negw.sum()))


def matched_auc(y, p, age, tol=AGE_TOL):
    """radar_probe.matched_auc: each positive vs negatives within ±tol years."""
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


def strat_auc(y, s, age, width=5):
    """mean of within-5-year-bin AUROC weighted by #positives (error_analysis age_matched_auc)."""
    d = pd.DataFrame({"y": y, "s": s, "a": np.floor(np.asarray(age) / width)}).dropna()
    num = w = 0.0
    for _, g in d.groupby("a"):
        if g.y.nunique() < 2:
            continue
        n = g.y.sum(); num += auroc(g.y.values, g.s.values) * n; w += n
    return num / w if w else np.nan


def boot_counts(pid, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(pid), return_inverse=True)
    ng = inv.max() + 1
    return np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv] for _ in range(n_boot)]).astype(np.float32)


def boot_ci(y, s, W):
    """patient bootstrap CI via row weights W [B, n] (aligned to y,s)."""
    v = np.array([auroc(y, s, w) for w in W])
    return np.nanpercentile(v, [2.5, 97.5])


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    s = f"{x:.{d}f}"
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


class AgeM:
    """age-matched (±tol y) AUROC with bootstrap row weights (== atel5_pure.AgeM; unweighted call == matched_auc)."""
    def __init__(self, y, s, age, tol=2, strata=None):
        y = np.asarray(y, float); s = np.asarray(s, float); age = np.asarray(age, float)
        st = np.zeros(len(y)) if strata is None else np.asarray(strata, float)
        ok = ~np.isnan(y) & ~np.isnan(s) & ~np.isnan(age) & ~np.isnan(st)
        self.idx = np.where(ok)[0]
        y, s, age, st = y[ok], s[ok], age[ok], st[ok]
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        self.g = []
        for key in np.unique(np.c_[age[pos], st[pos]], axis=0):
            a, v = key
            p = pos[(age[pos] == a) & (st[pos] == v)]; n = neg[(np.abs(age[neg] - a) <= tol) & (st[neg] == v)]
            if len(n):
                n = n[np.argsort(s[n], kind="mergesort")]; sn_ = s[n]
                self.g.append((p, n, np.searchsorted(sn_, s[p], "left"), np.searchsorted(sn_, s[p], "right")))

    def __call__(self, w=None):
        w = np.ones(len(self.idx)) if w is None else np.asarray(w, float)[self.idx]
        num = den = 0.0
        for p, n, lo, hi in self.g:
            cw = np.r_[0.0, np.cumsum(w[n])]; wp = w[p]
            num += (wp * (cw[lo] + .5 * (cw[hi] - cw[lo]))).sum(); den += wp.sum() * cw[-1]
        return num / den if den else np.nan
