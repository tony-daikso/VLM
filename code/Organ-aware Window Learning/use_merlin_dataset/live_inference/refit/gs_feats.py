"""Verbatim definitions from mw_exp/outputs_final/region_units/scripts/nu_gs_stack.py (GS_HU, AG, logc, feats, score) used
by the gallstones Exp N stack_N_U.joblib. G1 = the g1_* columns of gallstones_improve/gs1_feat3mm.csv (header order);
EXTRA_COLS['gbx'] as set by cg10k_best/cg_gs.py. Copied into models/lib/ for the live loader."""
import numpy as np, pandas as pd

GS_HU = ["gb_vox", "gb_p50", "gb_p90", "gb_p95", "gb_p99", "gb_max", "gb_std", "gb_n60", "gb_n100", "gb_n130", "gb_n200",
         "gb_n_med40", "gb_n_lowfat", "shell_n100", "shell_p99", "gb_maxblob100", "liver_hu_med", "aorta_hu_med"]
AG = ["gb_ncc", "gb_lcc_frac", "gb_frac_z", "gb_frac_y", "gb_frac_x", "gb_hu_med", "gb_f_fluid", "gb_f_fat", "gb_f_air", "gb_f_dense",
      "gb_liver_contact", "gb_bowel_contact", "f30_n300", "f30_n500", "f30_n800", "f30_n1200", "f30_max", "f30_blobs500", "f30_nonliver",
      "f30_f_fat", "f30_f_fluid", "f30_f_soft", "f30_gb_frac", "f50_n300", "f50_n500", "f50_n800", "f50_n1200", "f50_max",
      "body_metal1500", "peri_n800", "peri_n1200", "liver_vox"]
G1 = ["g1_vox", "g1_ncc", "g1_lcc_vox", "g1_med", "g1_std", "g1_iqr", "g1_skew", "g1_kurt", "g1_f_lo20", "g1_f_lo10", "g1_f_hi40", "g1_f_hi20",
      "g1_p1", "g1_max_minus_med", "g1_in_vox", "g1_in_med", "g1_in_std", "g1_in_iqr", "g1_in_skew", "g1_in_kurt", "g1_in_f_lo20",
      "g1_in_f_lo10", "g1_in_f_hi40", "g1_in_f_hi20", "g1_in_p1", "g1_in_max_minus_med", "g1_ax1", "g1_elong", "g1_flat",
      "g1_sphericity", "g1_extent", "g1_dep_diff", "g1_dep_p90diff", "g1_dog_max", "g1_dog_min", "g1_dog_n15", "g1_dog_nneg15",
      "g1_lc_max", "g1_lc_n20", "g1_lc_nneg20"]
EXTRA_COLS = {"gbx": ["gbx_r0", "gbx_r1", "gbx_cat"]}


def logc(X):
    for c in X.columns:
        if c.startswith(("gb_n", "gb_vox", "shell_n", "gb_max", "f30_n", "f50_n", "peri_n", "body_metal", "liver_vox", "g1_vox", "g1_lcc", "g1_in_vox", "g1_dog_n", "g1_lc_n", "f30_blobs")) or c.endswith("_vox"):
            X[c] = np.log1p(X[c].clip(lower=0))
    return X


def feats(d, sets):
    X = pd.DataFrame(index=d.index)
    if "hu" in sets:
        X = pd.concat([X, d[GS_HU].astype(float)], axis=1); X["gb_present"] = (d.gb_vox.fillna(0) >= 100).astype(float)
    if "ag" in sets:
        X = pd.concat([X, d[["ag_" + c for c in AG]].astype(float)], axis=1)
        X["gb_missing"] = (d.gb_vox.fillna(0) < 100).astype(float); X["gb_logvol"] = np.log1p(d.gb_vox.fillna(0))
        X["gb_missing_x_clip"] = X.gb_missing * np.log1p(d[["ag_peri_n800", "ag_f50_n800"]].fillna(0).sum(1))
    if "ch" in sets:
        X["chole_logit"] = d.chole_logit.astype(float); X["chole_x_missing"] = X["chole_logit"] * (d.gb_vox.fillna(0) < 100)
    if "g1" in sets:
        X = pd.concat([X, d[G1].astype(float)], axis=1)
    for s in sets:
        if s in EXTRA_COLS:
            X = pd.concat([X, d[EXTRA_COLS[s]].astype(float)], axis=1)
        elif ":" in s:
            X[s.split(":")[1]] = d[s.split(":")[1]].astype(float)
    X["E3_late"] = d.E3_late.astype(float)
    return logc(X)


def score(m, X): return m.decision_function(X) if hasattr(m, "decision_function") else m.predict_proba(X)[:, 1]
