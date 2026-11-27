"""septal_5mm/C_features 共用：列集合、標籤、fold、5 mm base 分數、評估函式、薄切路徑防護。
純 5 mm 規則（CT-RATE）：只讀既有純 5 mm 產物（特徵矩陣、5 mm base OOF/dev 分數）與報告衍生標籤。
不讀薄切影像、薄切 mask、ft_cache、薄切 OWL/RADAR/opt6 v6、test_locked、官方 valid。"""
import os, sys
import numpy as np, pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
C = O + "/septal_5mm/C_features"
W = C + "/work"
T = C + "/tables"
MOD = C + "/models"
FIND = "interlobular_septal_thickening"
OPAC = "lung_opacity"
LAB = O + "/labels_disease18.csv"          # v6 二元；uncertain = NaN（遮罩）
SPLIT = O + "/split.csv"
A5H = O + "/all5mm/heads"
OWL_RUNS = {f"owl_{e}": f"{A5H}/U4_owl_probe/out5mm/v6/runs/{e}__sel__stdunit" for e in ("E0", "E2", "E3_late")}
RADAR_RUNS = {f"radar_{m}": f"{A5H}/U3_radar_base/out5mm/{m}" for m in ("lin_gate", "mlp_gate", "shared_mlp", "organ_attn", "xgb")}
S5_DIR = O + "/redo5mm/atelectasis/opt6_5mm/final"     # 純 5 mm opt6 final（atel5_pure），只當參考
MC = O + "/mosaic_5mm/C_existing_feats/work"             # 已對齊、無標籤的 5 mm 特徵矩陣（唯讀）

FORBID = ("/CTDATA", "/owl18/masks/", "ft_cache", "crop_int16", "valid_fixed", "test_locked", "/masks_thin", "nodule_feats",
          "mosaic_attenuation_analysis", "/owl18/owl_probe", "/owl18/radar_probe", "/owl18/opt6/", "out_thin", "thinhw", "airway_emb_5mm",
          "pbt_wall5", "nodule_enc", "emb_thin", "seg_thin", "/deprecated/", "fibrosis_analysis/work", "septal_thickening_analysis/work",
          "repro_thin", "runs_thin", "/owl18/emb/", "/owl18/patches", "quant_raw.pkl")


def install_guard():
    def _audit(ev, args):
        if ev != "open" or not args:
            return
        p = args[0]
        if isinstance(p, (bytes, os.PathLike)):
            p = os.fsdecode(p)
        if isinstance(p, str):
            for f in FORBID:
                if f in p:
                    raise PermissionError(f"septal C guard: forbidden path opened: {p}")
    sys.addaudithook(_audit)


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def read_scores(d, col=FIND):
    o = pd.read_csv(d + "/oof_scores.csv", index_col="volume")
    v = pd.read_csv(d + "/dev_scores.csv", index_col="volume")
    return o, v


def load_master():
    sp = pd.read_csv(SPLIT, index_col="volume")
    sp = sp[sp.split.isin(["train", "dev"])]
    lab = pd.read_csv(LAB, index_col="volume").reindex(sp.index)
    M = pd.DataFrame({"split": sp.split, "fold": sp.fold.where(sp.split == "train", -1).astype(int), "patient": sp.patient_id,
                      "age": sp.age, "sex": sp.sex.map({"M": 1.0, "F": 0.0}), "y": lab[FIND], "op": lab[OPAC]}, index=sp.index)
    tr = M.split == "train"
    for name, d in {**OWL_RUNS, **RADAR_RUNS}.items():
        o, v = read_scores(d)
        assert set(o.index) == set(M.index[tr]) and set(v.index) == set(M.index[~tr]), name
        assert (o["fold"].reindex(M.index[tr]).values == M.fold[tr].values).all(), f"fold mismatch {name}"
        M[name] = logit(pd.concat([o[FIND], v[FIND]]).reindex(M.index))
    so = pd.read_csv(S5_DIR + "/scores_train_oof_prob.csv", index_col="volume")
    sd = pd.read_csv(S5_DIR + "/scores_dev_prob.csv", index_col="volume")
    assert set(so.index) == set(M.index[tr]) and set(sd.index) == set(M.index[~tr])
    M["s5"] = logit(pd.concat([so[FIND], sd[FIND]]).reindex(M.index))
    S17 = pd.concat([so, sd]).reindex(M.index).drop(columns=[FIND])
    S17 = pd.DataFrame(logit(S17.values), index=M.index, columns=S17.columns)
    return M, S17


# ------------------------------------------------------------------ weighted AUROC (bootstrap via weights)
def wauc(y, s, w=None):
    y = np.asarray(y, float); s = np.asarray(s, float)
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


def matched_wauc(y, s, g, tol=2, w=None):
    """年齡 ±tol 歲配對 AUROC（整數年齡、w=None 時等同 radar_probe.matched_auc）。"""
    y = np.asarray(y, float); s = np.asarray(s, float); g = np.asarray(g, float)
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
    out = np.empty((n_boot, len(inv)), np.float32)
    for b in range(n_boot):
        out[b] = np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv]
    return out
