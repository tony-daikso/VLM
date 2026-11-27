#!/usr/bin/env python3
"""AUDIT (read-only): leakage size of the global (all-train) young-normal kernel thresholds vs fold-nested thresholds.
Re-implements eq5_analyze.py sections exactly (same GBM params, folds) and (1) reproduces the stored gbm_q / fusion scores,
(2) refits with per-fold thresholds (fit on young normals of the 4 training folds only).  Dev unchanged by construction.
Prints JSON.  Runs on Spark (work/ copies md5-identical to CT-rate)."""
import os, json, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "6"
os.nice(10)
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
t0 = time.time()
W = os.path.expanduser("~/Desktop/Tony/emphysema_5mm/B_quant/work")
REG = ["whole", "upper", "middle", "lower", "shell", "core", "LUL", "LLL", "RUL", "RML", "RLL", "s_whole", "s_upper", "s_lower"]
M = pd.read_csv(f"{W}/meta.csv", index_col=0)
X = pd.read_csv(f"{W}/features_5mm.csv.gz", index_col=0)
G = pd.read_csv(f"{W}/gbm_fusion_scores.csv.gz", index_col=0)
ids = list(X.index); M = M.loc[ids]; G = G.loc[ids]; N = len(ids)
Hh = np.zeros((N, 3, 602), np.float64)
for i, v in enumerate(ids):
    z = np.load(f"{W}/hist/{v}.npz"); h = z["hist"]
    Hh[i] = h[[REG.index("whole"), REG.index("upper"), REG.index("s_whole")]]
hw, hu, hs = Hh[:, 0], Hh[:, 1], Hh[:, 2]
out = {"load_s": round(time.time() - t0, 1)}
H0 = -1100
tr = (M.split == "train").values; dv = (M.split == "dev").values
age = M.age.values.astype(float); yD0 = M.emph_binary.values.astype(float); sev = M.severity.values; kg = M.kgroup.values
fold = M.fold.values.astype(int)
yn_all = tr & (age < 40) & (M.neg_type.values == "absent_整體正常句")


def laa_fixed(h, Tv):
    C = np.cumsum(h, 1); tot = C[:, -1]
    j = np.clip(np.asarray(np.rint(Tv), int) + 1100, 0, 601); j = np.broadcast_to(j, (h.shape[0],))
    return C[np.arange(h.shape[0]), j] / np.maximum(tot, 1)


def kthr(h, ref, base=-950):
    hn = h / np.maximum(h.sum(1, keepdims=True), 1)
    p_ref = hn[ref].mean(0)[:base + 1100 + 1].sum(); Tk = {}
    for k in np.unique(kg):
        r = ref & (kg == k)
        if r.sum() < 20:
            Tk[k] = float(base); continue
        c = np.cumsum(hn[r].mean(0)); Tk[k] = float(H0 + int((c < p_ref).sum()))
    return Tk


def cfeats(ref):
    """the 5 threshold-dependent columns of eq5_analyze.py for reference rows `ref`."""
    Ta, Te = kthr(hw, ref), kthr(hs, ref)
    nyn = pd.Series(kg[ref]).value_counts()
    q15 = pd.Series(X.p15_a.values[ref]).groupby(kg[ref]).median(); q15a = np.median(X.p15_a.values[ref])
    q15e = pd.Series(X.p15_e.values[ref]).groupby(kg[ref]).median(); q15ea = np.median(X.p15_e.values[ref])
    d = {"laa950_c": laa_fixed(hw, np.array([Ta[k] for k in kg])), "laa950_ec": laa_fixed(hs, np.array([Te[k] for k in kg])),
         "upper_laa950_c": laa_fixed(hu, np.array([Ta[k] for k in kg])),
         "p15_c": X.p15_a.values - np.array([(q15[k] - q15a) if nyn.get(k, 0) >= 20 else 0.0 for k in kg]),
         "p15_ec": X.p15_e.values - np.array([(q15e[k] - q15ea) if nyn.get(k, 0) >= 20 else 0.0 for k in kg])}
    return d, Ta, Te


# 0. reproduce stored threshold features
d_all, Ta_all, Te_all = cfeats(yn_all)
out["repro_threshold_feats_maxabs"] = {c: float(np.nanmax(np.abs(d_all[c] - X[c].values))) for c in d_all}
out["Tk_raw_global"] = Ta_all; out["Tk_s_global"] = Te_all
QCOLS = [c for c in X.columns if not c.endswith(("_b", "_eb"))]
out["gbm_feature_columns"] = QCOLS + ["kgroup", "manu"]
P = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=0)


def Qmat(over=None):
    Q = X[QCOLS].copy()
    if over:
        for c, v in over.items():
            Q[c] = v
    Q["kgroup"] = pd.Categorical(M.kgroup.values).codes; Q["manu"] = pd.Categorical(M.manu.values).codes
    return Q


cat = np.array([c in ("kgroup", "manu") for c in Qmat().columns])
labD = ~np.isnan(yD0); trD, dvD = tr & labD, dv & labD
yS = np.where(sev == "嚴重", 1.0, np.where(sev == "陰性", 0.0, np.nan)); labS = ~np.isnan(yS); trS, dvS = tr & labS, dv & labS
yDf, ySf = np.nan_to_num(yD0), np.nan_to_num(yS)
fw = {}; Tks = {}
for k in range(5):
    d, Ta, Te = cfeats(yn_all & (fold != k)); fw[k] = d; Tks[k] = {"raw": Ta, "s": Te}
out["Tk_raw_per_fold"] = {k: Tks[k]["raw"] for k in Tks}
out["Tk_s_per_fold"] = {k: Tks[k]["s"] for k in Tks}


def gbm(y, rows_tr, nested):
    oof = np.full(N, np.nan)
    for k in range(5):
        Q = Qmat(fw[k] if nested else None).values
        fit = rows_tr & (fold != k); pr = rows_tr & (fold == k)
        m = HistGradientBoostingClassifier(categorical_features=cat, **P).fit(Q[fit], y[fit]); oof[pr] = m.predict_proba(Q[pr])[:, 1]
    return oof


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def fuse_oof(cols, y, rows_tr):
    Z = np.column_stack([logit(c) for c in cols]); oof = np.full(N, np.nan)
    for k in range(5):
        fit = rows_tr & (fold != k); pr = rows_tr & (fold == k)
        oof[pr] = LogisticRegression(C=1.0, max_iter=1000).fit(Z[fit], y[fit]).predict_proba(Z[pr])[:, 1]
    return oof


A = lambda y, s, m: float(roc_auc_score(y[m], s[m]))
s5 = M.s5.values.astype(float)
res = {}
for task, y, rt in (("D0", yDf, trD), ("sev", ySf, trS)):
    g0 = gbm(y, rt, False); g1 = gbm(y, rt, True)
    stored = G.gbm_q.values if task == "D0" else G.gbm_sev.values
    f0 = fuse_oof([s5, g0], y, rt); f1 = fuse_oof([s5, g1], y, rt)
    storedf = G.fusion_D0.values if task == "D0" else G.fusion_sev.values
    res[task] = {"repro_gbm_maxabs_vs_stored": float(np.nanmax(np.abs(g0[rt] - stored[rt]))),
                 "repro_fusion_maxabs_vs_stored": float(np.nanmax(np.abs(f0[rt] - storedf[rt]))),
                 "gbm_oof_global_thr": A(y, g0, rt), "gbm_oof_foldwise_thr": A(y, g1, rt),
                 "fusion_oof_global_thr": A(y, f0, rt), "fusion_oof_foldwise_thr": A(y, f1, rt), "s5_oof": A(y, s5, rt)}
    # single features: OOF rows get thresholds fitted without their fold
    for c in ["laa950_c", "laa950_ec", "p15_c", "upper_laa950_c"]:
        v_nested = np.full(N, np.nan)
        for k in range(5):
            m = fold == k; v_nested[m] = fw[k][c][m]
        sg = 1 if A(y, X[c].values, rt) >= .5 else -1
        res[task][f"single_{c}_global"] = A(y, sg * X[c].values, rt); res[task][f"single_{c}_foldwise"] = A(y, sg * v_nested, rt)
    out["t_" + task] = round(time.time() - t0, 1)
out["leak"] = res
# folds / patients
pf = M[tr].groupby("patient_id").fold.nunique()
out["patients_in_gt1_fold"] = int((pf > 1).sum())
ps = M.groupby("patient_id").split.nunique(); out["patients_in_train_and_dev"] = int((ps > 1).sum())
out["fold_counts_train"] = M[tr].fold.value_counts().sort_index().to_dict()
out["dev_fold_values"] = M[dv].fold.value_counts(dropna=False).to_dict()
SP = pd.read_csv(f"{W}/split.csv", index_col=0).reindex(ids)
out["meta_fold_eq_Bquant_splitcsv_fold_train"] = bool((SP.fold.values[tr].astype(int) == fold[tr]).all())
out["young_norm_n"] = int(yn_all.sum()); out["young_norm_any_dev"] = int((yn_all & dv).sum())
out["minutes"] = round((time.time() - t0) / 60, 1)
print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
