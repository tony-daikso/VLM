"""馬賽克衰減 5 mm A 組 shared helpers (auroc / matched AUROC / bootstrap = emphysema_5mm A_scores a_common.py logic).
train 5-fold OOF is the main evidence; dev only for direction.  test_locked / official valid never opened."""
import fcntl, io
import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
A = O + "/mosaic_5mm/A_labels_age"
SH = O + "/mosaic_5mm/shared"
R5F = O + "/redo5mm/atelectasis/opt6_5mm/final"          # ONLY model-score source (pure 5 mm lineage)
EQ5 = O + "/emphysema_5mm/B_quant/work"                    # pure 5 mm lung features (vol5 + 5 mm TS mask), lineage per row
LOCK = O + "/hdd.lock"
F = "mosaic_attenuation_pattern"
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
AGE_BINS = [0, 40, 50, 60, 70, 200]
AGE_LAB = ["<40", "40–49", "50–59", "60–69", "≥70"]
FORBID = ("test_locked", "valid_fixed", "valid_reports", "validation_", "/owl18/masks/", "ft_cache", "masks_thin",
          "mosaic_attenuation_analysis/work", "opt6/final/v6", "owl_probe/full")


def guard():
    """audit hook: refuse opening thin products / old void analysis / test_locked / official valid."""
    import builtins, sys
    def hook(ev, args):
        if ev == "open" and args and isinstance(args[0], str) and any(f in args[0] for f in FORBID):
            raise PermissionError("FORBIDDEN read: " + args[0])
    sys.addaudithook(hook)


def read_locked(path):
    with open(LOCK, "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            return open(path, "rb").read()
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def auroc(y, s, w=None):
    y = np.asarray(y, float); s = np.asarray(s, float)
    ok = ~np.isnan(y) & ~np.isnan(s)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    y, s, w = y[ok], s[ok], w[ok]
    if len(y) == 0 or y.min() == y.max():
        return np.nan
    o = np.argsort(s, kind="mergesort"); s, y, w = s[o], y[o], w[o]
    _, inv = np.unique(s, return_inverse=True)
    negw = np.bincount(inv, w * (1 - y)); posw = np.bincount(inv, w * y)
    below = np.cumsum(negw) - negw + .5 * negw
    d = posw.sum() * negw.sum()
    return float((posw * below).sum() / d) if d > 0 else np.nan


def boot_counts(pid, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(pid), return_inverse=True)
    ng = inv.max() + 1
    return np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv] for _ in range(n_boot)]).astype(np.float32)


def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)


class MatchedAUC:
    """AUROC over (pos, neg) pairs that satisfy |cov_k(pos)-cov_k(neg)| <= tol_k for every k (and equal 'strata').
    Unweighted call == radar_probe.matched_auc when the only covariate is age with tol 2.  Bootstrap via row weights."""
    def __init__(self, y, s, covs, tols, strata=None):
        y = np.asarray(y, float); s = np.asarray(s, float)
        C = np.c_[[np.asarray(c, float) for c in covs]].T
        st = np.zeros(len(y)) if strata is None else np.asarray(strata, float)
        ok = ~np.isnan(y) & ~np.isnan(s) & ~np.isnan(C).any(1) & ~np.isnan(st)
        self.idx = np.where(ok)[0]
        y, s, C, st = y[ok], s[ok], C[ok], st[ok]
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        self.g = []
        keys, inv = np.unique(np.c_[C[pos], st[pos]], axis=0, return_inverse=True)
        inv = inv.ravel()
        for k, key in enumerate(keys):
            p = pos[inv == k]
            m = st[neg] == key[-1]
            for j, t in enumerate(tols):
                m &= np.abs(C[neg, j] - key[j]) <= t
            n = neg[m]
            if len(n):
                n = n[np.argsort(s[n], kind="mergesort")]; sn_ = s[n]
                self.g.append((p, n, np.searchsorted(sn_, s[p], "left"), np.searchsorted(sn_, s[p], "right")))
        self.npos_matched = int(sum(len(p) for p, *_ in self.g)); self.npos = len(pos)

    def __call__(self, w=None):
        w = np.ones(len(self.idx)) if w is None else np.asarray(w, float)[self.idx]
        num = den = 0.0
        for p, n, lo, hi in self.g:
            cw = np.r_[0.0, np.cumsum(w[n])]; wp = w[p]
            num += (wp * (cw[lo] + .5 * (cw[hi] - cw[lo]))).sum(); den += wp.sum() * cw[-1]
        return num / den if den else np.nan


def fmt(x, d=3):
    if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
        return "–"
    s = f"{x:.{d}f}"
    return s.replace("0.", ".", 1) if abs(x) < 1 else s


def fci(v, lo, hi, d=3, sign=False):
    f = (lambda x: ("+" if x >= 0 else "−") + fmt(abs(x), d)) if sign else (lambda x: fmt(x, d))
    return f"{f(v)} [{f(lo)}, {f(hi)}]"


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def md_table(df):
    cols = list(df.columns)
    L = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        L.append("| " + " | ".join(fmt(v) if isinstance(v, (float, np.floating)) else str(v) for v in r.values) + " |")
    return "\n".join(L)
