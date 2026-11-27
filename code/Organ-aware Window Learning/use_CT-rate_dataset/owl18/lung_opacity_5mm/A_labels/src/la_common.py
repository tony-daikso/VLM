"""Shared helpers for 肺浸潤 (lung_opacity) 5 mm deep-dive, agent A (labels / subgroups).  Text logic copied from
lung_opacity_analysis/src/lo_common.py (text-only parts); every score is 5 mm-lineage.  train 5-fold OOF main, dev direction only.
test_locked / official valid never opened."""
import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
FA = O + "/lung_opacity_5mm/A_labels"
R5 = O + "/redo5mm/atelectasis/opt6_5mm/final"   # 5 mm opt6 final (only score source)
A5 = O + "/all5mm"
F = "lung_opacity"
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


def boot_auc(y, s, W, chunk=200):
    """fast patient-bootstrap AUROC: y,s (n,), W (B,n) row weights -> (B,) AUROCs (ties 1/2)."""
    y = np.asarray(y, float); s = np.asarray(s, float)
    ok = ~np.isnan(y) & ~np.isnan(s)
    y, s, W = y[ok], s[ok], W[:, ok]
    o = np.argsort(s, kind="mergesort"); s, y, W = s[o], y[o], W[:, o]
    starts = np.r_[0, np.where(np.diff(s) != 0)[0] + 1]
    out = []
    for i in range(0, W.shape[0], chunk):
        w = W[i:i + chunk].astype(np.float64)
        negw = np.add.reduceat(w * (1 - y), starts, axis=1); posw = np.add.reduceat(w * y, starts, axis=1)
        below = np.cumsum(negw, 1) - .5 * negw
        out.append((posw * below).sum(1) / (posw.sum(1) * negw.sum(1)))
    return np.concatenate(out)


def ci_str(v):
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return f"[{fmt(lo)}, {fmt(hi)}]"
