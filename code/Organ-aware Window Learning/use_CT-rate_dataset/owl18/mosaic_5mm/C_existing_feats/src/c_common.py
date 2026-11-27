"""C 組（mosaic_5mm/C_existing_feats）共用：列集合、標籤、fold、年齡、現行 5 mm 分數、評估函式。
純 5 mm 規則：本組只讀既有 5 mm 特徵檔與報告衍生標籤，不讀影像、不讀任何薄切產物、不讀 test_locked / 官方 valid。"""
import os, json
import numpy as np, pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
C = O + "/mosaic_5mm/C_existing_feats"
W = C + "/work"
T = C + "/tables"
FIND = "mosaic_attenuation_pattern"
S5_DIR = O + "/redo5mm/atelectasis/opt6_5mm/final"
LAB = O + "/all5mm/heads/U5_opt6/data5mm/labels_traindev.csv"

FORBID = ("/CTDATA", "/owl18/masks/", "ft_cache", "crop_int16", "valid_fixed", "test_locked", "/masks_thin", "nodule_feats",
          "mosaic_attenuation_analysis", "owl_probe/full", "/opt6/v6", "airway_emb_5mm", "pbt_wall5", "nodule_enc", "emb_thin",
          "seg_thin", "deprecated")


def install_guard():
    import sys

    def _audit(ev, args):
        if ev != "open" or not args:
            return
        p = args[0]
        if isinstance(p, (bytes, os.PathLike)):
            p = os.fsdecode(p)
        if isinstance(p, str):
            for f in FORBID:
                if f in p:
                    raise PermissionError(f"C guard: forbidden path opened: {p}")
    sys.addaudithook(_audit)


def load_base():
    """rows = train 21,484 + dev 2,384（split.csv）；y = v6 mosaic（NaN＝uncertain，不評估）。"""
    sp = pd.read_csv(O + "/split.csv", index_col="volume")
    sp = sp[sp.split.isin(["train", "dev"])]
    lab = pd.read_csv(LAB, index_col="volume")
    so = pd.read_csv(S5_DIR + "/scores_train_oof_prob.csv", index_col="volume")[FIND]
    sd = pd.read_csv(S5_DIR + "/scores_dev_prob.csv", index_col="volume")[FIND]
    s5 = pd.concat([so, sd])
    vols = sp.index.values
    assert set(so.index) == set(sp.index[sp.split == "train"]) and set(sd.index) == set(sp.index[sp.split == "dev"])
    M = pd.DataFrame({"split": sp.split, "fold": sp.fold.where(sp.split == "train", -1).astype(int), "patient": sp.patient_id,
                      "age": sp.age, "sex": sp.sex, "y": lab.reindex(vols)[FIND], "s5": s5.reindex(vols)}, index=vols)
    return M


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


# ------------------------------------------------------------------ weighted AUROC (bootstrap via weights)
def wauc(y, s, w=None):
    y = np.asarray(y); s = np.asarray(s, float)
    if w is None:
        w = np.ones(len(y))
    ok = ~np.isnan(y) & ~np.isnan(s) & (w > 0)
    y, s, w = y[ok], s[ok], w[ok]
    pos = y == 1; neg = y == 0
    sn, wn = s[neg], w[neg]
    o = np.argsort(sn, kind="mergesort"); sn, wn = sn[o], wn[o]
    cw = np.concatenate([[0.0], np.cumsum(wn)])
    sp_, wp = s[pos], w[pos]
    lo = cw[np.searchsorted(sn, sp_, "left")]; hi = cw[np.searchsorted(sn, sp_, "right")]
    den = wp.sum() * cw[-1]
    return float((wp * (lo + 0.5 * (hi - lo))).sum() / den) if den > 0 else np.nan


def matched_wauc(y, s, g, tol, w=None):
    """AUROC over pos/neg pairs with |g_pos − g_neg| ≤ tol; g integer-valued (age in years, or lung volume in 10 mL bins).
    For integer age and w=None this equals radar_probe.matched_auc exactly."""
    y = np.asarray(y); s = np.asarray(s, float); g = np.asarray(g, float)
    if w is None:
        w = np.ones(len(y))
    ok = ~np.isnan(y) & ~np.isnan(s) & ~np.isnan(g) & (w > 0)
    y, s, g, w = y[ok], s[ok], g[ok].astype(np.int64), w[ok]
    neg = y == 0
    grp = {}
    for gv in np.unique(g[neg]):
        m = neg & (g == gv)
        sn, wn = s[m], w[m]
        o = np.argsort(sn, kind="mergesort")
        grp[gv] = (sn[o], np.concatenate([[0.0], np.cumsum(wn[o])]))
    num = den = 0.0
    pos = np.where(y == 1)[0]
    gp = g[pos]
    for gv in np.unique(gp):
        idx = pos[gp == gv]
        sp_, wp = s[idx], w[idx]
        for d in range(-tol, tol + 1):
            t = grp.get(gv + d)
            if t is None:
                continue
            sn, cw = t
            lo = cw[np.searchsorted(sn, sp_, "left")]; hi = cw[np.searchsorted(sn, sp_, "right")]
            num += (wp * (lo + 0.5 * (hi - lo))).sum(); den += wp.sum() * cw[-1]
    return num / den if den > 0 else np.nan


def boot_weights(patients, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(patients), return_inverse=True)
    ng = inv.max() + 1
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, ng, ng), minlength=ng)
        yield cnt[inv].astype(float)


def fmt(v, lo=None, hi=None, sign=False):
    f = (lambda x: f"{x:+.3f}") if sign else (lambda x: f"{x:.3f}")
    if lo is None:
        return f(v)
    return f"{f(v)} [{f(lo)}, {f(hi)}]"
