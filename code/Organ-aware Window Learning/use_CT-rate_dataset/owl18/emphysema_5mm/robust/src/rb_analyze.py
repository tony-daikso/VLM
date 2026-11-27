#!/usr/bin/env python3
"""肺氣腫 5 mm density quant + 5 mm 18-class score (s5): robustness on the FULL B_quant data (agent 3 of 3).
Inputs (5 mm lineage only): B_quant/work/features_5mm.csv.gz + work/hist/*.npz (5 mm vol5 + 5 mm TS masks, lineage asserted in
eq5_analyze.py), B_quant/work/meta.csv (labels / metadata / neg_type), s5 = redo5mm/atelectasis/opt6_5mm/final scores (re-read and
checked against meta), labels_disease18.csv (co-findings), official train_reports.csv (wording flags only, under owl18/hdd.lock).
NOT read: thin quant (quant_raw, nodule_feats, em_quant, emphysema_analysis/work, fibrosis_analysis/work), ft_cache, old opt6 v6,
test_locked, official valid.
Key difference to eq5_analyze.py: the kernel-harmonised features (young-normal per-kernel threshold; *_c, *_ec) are re-fitted INSIDE
every fold (reference = young 整體正常句 negatives of the fitting rows only).  Train 5-fold OOF (split.csv folds = s5 folds) is the
primary evidence; dev = full-train refit, direction only.  Patient-cluster bootstrap 1000.
Outputs: emphysema_5mm/robust/{tables,work}.  CPU only."""
import fcntl, io, json, os, re, sys, time, warnings
import numpy as np, pandas as pd

warnings.simplefilter("ignore")
O = "/media/daikso/Tony/CT-rate/owl18"
B = O + "/emphysema_5mm/B_quant"
R = O + "/emphysema_5mm/robust"
T, W = R + "/tables", R + "/work"
os.makedirs(T, exist_ok=True); os.makedirs(W, exist_ok=True)
LOCK = O + "/hdd.lock"
NB = 1000
H0 = -1100
REG4 = ["whole", "s_whole", "upper", "s_upper"]
t00 = time.time()
STAGE = sys.argv[1] if len(sys.argv) > 1 else "all"


def log(*a):
    print(f"[{time.time() - t00:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------ helpers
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
    d = posw.sum() * negw.sum()
    return float((posw * below).sum() / d) if d > 0 else np.nan


def matched_w(y, s, age, sex=None, w=None, tol=2):
    """age (± tol years, integer ages) or age+sex matched AUROC, optional case weights (bootstrap)."""
    y = np.asarray(y, float); s = np.asarray(s, float); a = np.rint(np.asarray(age, float))
    g = np.zeros(len(y)) if sex is None else np.asarray(sex, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    ok = ~np.isnan(y) & ~np.isnan(s) & ~np.isnan(a) & ~np.isnan(g) & (w > 0)
    y, s, a, g, w = y[ok], s[ok], a[ok], g[ok], w[ok]
    num = den = 0.0
    for gg in np.unique(g):
        mg = g == gg
        pos = mg & (y == 1); neg = mg & (y == 0)
        for aa in np.unique(a[pos]):
            P = pos & (a == aa); N_ = neg & (np.abs(a - aa) <= tol)
            if not N_.any():
                continue
            ns, nw = s[N_], w[N_]
            o = np.argsort(ns); ns, nw = ns[o], nw[o]
            cw = np.concatenate([[0], np.cumsum(nw)])
            ps, pw = s[P], w[P]
            lo = np.searchsorted(ns, ps, "left"); hi = np.searchsorted(ns, ps, "right")
            num += (pw * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum(); den += pw.sum() * cw[-1]
    return num / den if den else np.nan


def boot_counts(pid, n_boot=NB, seed=0):
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(pid), return_inverse=True)
    ng = inv.max() + 1
    return np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv] for _ in range(n_boot)]).astype(np.float32)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def cmp(y, s1, s0, pid, seed=0, nb=NB, extra=None):
    """AUROC of s1, s0, Δ and patient-bootstrap CI of Δ (+ CIs of each)."""
    y = np.asarray(y, float)
    ok = ~np.isnan(y) & ~np.isnan(s1) & ~np.isnan(s0)
    y, s1, s0, pid = y[ok], np.asarray(s1)[ok], np.asarray(s0)[ok], np.asarray(pid)[ok]
    npos, nneg = int((y == 1).sum()), int((y == 0).sum())
    r = {"n陽": npos, "n陰": nneg, "AUC_s5": np.nan, "AUC_new": np.nan, "Δ": np.nan, "Δlo": np.nan, "Δhi": np.nan, "P(Δ>0)": np.nan}
    if npos < 3 or nneg < 3:
        return r
    a1, a0 = auroc(y, s1), auroc(y, s0)
    Wb = boot_counts(pid, nb, seed)
    d = np.array([auroc(y, s1, w) - auroc(y, s0, w) for w in Wb])
    r.update({"AUC_s5": a0, "AUC_new": a1, "Δ": a1 - a0, "Δlo": np.nanpercentile(d, 2.5), "Δhi": np.nanpercentile(d, 97.5),
              "P(Δ>0)": float(np.nanmean(d > 0))})
    return r


# ------------------------------------------------------------------ load
M = pd.read_csv(B + "/work/meta.csv", index_col=0)
assert set(M.split) == {"train", "dev"}
ids = list(M.index); N = len(ids)
X = pd.read_csv(B + "/work/features_5mm.csv.gz", index_col=0).reindex(ids)
assert X.laa950_a.notna().all(), "feature coverage"
F5 = O + "/redo5mm/atelectasis/opt6_5mm/final"
so = pd.read_csv(F5 + "/scores_train_oof_prob.csv", index_col=0)["emphysema"]
sd = pd.read_csv(F5 + "/scores_dev_prob.csv", index_col=0)["emphysema"]
s5chk = pd.concat([so, sd]).reindex(ids).values
assert np.allclose(s5chk, M.s5.values, atol=1e-6), "s5 in meta != opt6_5mm/final"
s5 = s5chk.astype(float)
tr = (M.split == "train").values; dv = (M.split == "dev").values
age = M.age.values.astype(float)
sexM = np.where(M.sex.values == "M", 1.0, np.where(M.sex.values == "F", 0.0, np.nan))
yD0 = M.emph_binary.values.astype(float)
sev = M.severity.values
kg = M.kgroup.values
manu = M.manu.values
pid = M.patient_id.values
fold = M.fold.values.astype(int)
young_norm = (age < 40) & (M.neg_type.values == "absent_整體正常句")
labD = ~np.isnan(yD0); trD, dvD = tr & labD, dv & labD
yS = np.where(sev == "嚴重", 1.0, np.where(sev == "陰性", 0.0, np.nan))
labS = ~np.isnan(yS); trS, dvS = tr & labS, dv & labS
yDf, ySf = np.nan_to_num(yD0), np.nan_to_num(yS)
log("N", N, "train", tr.sum(), "dev", dv.sum(), "young normals train", (young_norm & tr).sum())

# ------------------------------------------------------------------ histogram cache (4 regions), read under hdd.lock in chunks
HC = W + "/hist4.npy"
if not os.path.exists(HC):
    Hh = np.zeros((N, 4, 602), np.float32)
    for c0 in range(0, N, 400):
        raws = []
        with open(LOCK, "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                for v in ids[c0:c0 + 400]:
                    raws.append(open(f"{B}/work/hist/{v}.npz", "rb").read())
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)
        for j, raw in enumerate(raws):
            z = np.load(io.BytesIO(raw)); rg = list(z["regions"])
            Hh[c0 + j] = z["hist"][[rg.index(r) for r in REG4]]
        time.sleep(0.2)
    np.save(HC, Hh)
Hh = np.load(HC)
HN = Hh / np.maximum(Hh.sum(2, keepdims=True), 1)
CH = np.cumsum(HN, 2)
log("hist4", Hh.shape)


def laa_fixed(ri, Tv):
    j = np.clip(np.rint(np.broadcast_to(np.asarray(Tv, float), (N,))).astype(int) + 1100, 0, 601)
    return CH[np.arange(N), ri, j]


def perc_h(ri, q):
    j = (CH[:, ri] < q).sum(1)
    return np.where(j == 0, H0 - 1, np.where(j >= 601, -500, H0 + j - 1)).astype(float)


# sanity: reproduce eq5 raw features from the cache
assert np.allclose(laa_fixed(0, -950), X.laa950_a.values, atol=1e-5)
assert np.allclose(laa_fixed(1, -950), X.laa950_e.values, atol=1e-5)
P15E = perc_h(1, 0.15)
assert np.allclose(P15E, X.p15_e.values)


def kernel_threshold(ri, ref, base=-950, kg_=None):
    kg_ = kg if kg_ is None else kg_
    pooled = HN[ref, ri].mean(0, dtype=np.float64); p_ref = pooled[:base + 1100 + 1].sum()
    Tk = {}
    for k in np.unique(kg_):
        r = ref & (kg_ == k)
        if r.sum() < 20:
            Tk[k] = float(base); continue
        c = np.cumsum(HN[r, ri].mean(0, dtype=np.float64))
        Tk[k] = float(H0 + int((c < p_ref).sum()))
    return Tk


def harm(ref):
    """kernel-harmonised features from young normals in `ref` only (fold-internal)."""
    Ta, Te = kernel_threshold(0, ref), kernel_threshold(1, ref)
    ta = np.array([Ta[k] for k in kg]); te = np.array([Te[k] for k in kg])
    out = {"laa950_c": laa_fixed(0, ta), "laa950_ec": laa_fixed(1, te), "upper_laa950_c": laa_fixed(2, ta),
           "upper_laa950_ec": laa_fixed(3, te)}
    nyn = pd.Series(kg[ref]).value_counts()
    for col, src in (("p15_c", X.p15_a.values), ("p15_ec", X.p15_e.values)):
        q = pd.Series(src[ref]).groupby(kg[ref]).median(); qa = np.median(src[ref])
        out[col] = src - np.array([(q[k] - qa) if nyn.get(k, 0) >= 20 else 0.0 for k in kg])
    return out


# check: harm(all train young normals) == eq5 global features
hg = harm(young_norm & tr)
for c in ["laa950_c", "laa950_ec", "p15_c", "p15_ec", "upper_laa950_c"]:
    assert np.allclose(hg[c], X[c].values, atol=1e-5), c
log("harm() reproduces eq5 global features")

QCOLS = [c for c in X.columns if not c.endswith(("_b", "_eb"))] + ["upper_laa950_ec"]
X["upper_laa950_ec"] = hg["upper_laa950_ec"]
HCOLS = ["laa950_c", "laa950_ec", "upper_laa950_c", "upper_laa950_ec", "p15_c", "p15_ec"]
kcode = pd.Categorical(kg).codes.astype(float); mcode = pd.Categorical(manu).codes.astype(float)

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

GP = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, early_stopping=False,
          random_state=0)


def design(hf, kern=True, kmask=None):
    Q = X[QCOLS].copy()
    for c in HCOLS:
        Q[c] = hf[c]
    if kern:
        kc = kcode.copy()
        if kmask is not None:
            kc[kmask] = np.nan                       # unseen kernel -> missing category
        Q["kgroup"] = kc; Q["manu"] = mcode
    return Q


def gbm_fit(Q, y, rows):
    cat = np.array([c in ("kgroup", "manu") for c in Q.columns])
    return HistGradientBoostingClassifier(categorical_features=cat if cat.any() else None, **GP).fit(Q.values[rows], y[rows])


SIMPLE = ["laa950_ec", "cl950_max_ml", "cl950_n10mm", "upper_laa950_ec", "lung_ml"]


def simple_design(hf):
    Z = np.column_stack([np.log(hf["laa950_ec"] + 1e-4), np.log1p(X.cl950_max_ml.values), np.log1p(X.cl950_n10mm.values),
                         np.log(hf["upper_laa950_ec"] + 1e-4), X.lung_ml.values / 1000.0, logit(s5)])
    return np.nan_to_num(Z)


def lr_fit(Z, y, rows):
    mu, sdv = Z[rows].mean(0), Z[rows].std(0) + 1e-9
    lr = LogisticRegression(C=1.0, max_iter=2000).fit((Z[rows] - mu) / sdv, y[rows])
    return lambda Zq: lr.predict_proba((Zq - mu) / sdv)[:, 1], lr, mu, sdv


def stack_oof(fit_rows, y, pred_rows, Qfun, kern=True, kmask_pred=None, folds=fold):
    """GBM: inner 5-fold OOF on fit_rows (fold-internal harmonisation) -> fusion LR [logit s5, logit gbm]; full refit on fit_rows
    (harmonisation from fit_rows) predicts pred_rows.  Returns (gbm_pred, fused_pred) for pred_rows, + OOF gbm on fit_rows."""
    goof = np.full(N, np.nan)
    for k in range(5):
        f = fit_rows & (folds != k); p = fit_rows & (folds == k)
        if p.sum() == 0:
            continue
        hf = harm(young_norm & tr & f)
        Q = design(hf, kern)
        goof[p] = gbm_fit(Q, y, f).predict_proba(Q.values[p])[:, 1]
    hf = harm(young_norm & tr & fit_rows)
    Q = design(hf, kern, kmask_pred)
    gp = np.full(N, np.nan); gp[pred_rows] = gbm_fit(Q, y, fit_rows).predict_proba(Q.values[pred_rows])[:, 1]
    Z = lambda g: np.column_stack([logit(s5), logit(g)])
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(Z(goof)[fit_rows], y[fit_rows])
    fp = np.full(N, np.nan); fp[pred_rows] = lr.predict_proba(Z(gp)[pred_rows])[:, 1]
    return gp, fp, goof, lr.coef_[0]


# ================================================================== A. main scores (fold-internal harmonisation)
SC = W + "/scores_robust.csv.gz"
if not os.path.exists(SC):
    S = pd.DataFrame(index=ids); S["split"] = M.split.values; S["s5"] = s5
    for nm, y, lab_tr, lab_dv, kern in (("D0", yDf, trD, dvD, True), ("D0nk", yDf, trD, dvD, False), ("sev", ySf, trS, dvS, True)):
        gcol = np.full(N, np.nan); fcol = np.full(N, np.nan)
        # OOF: for outer fold k, the whole stack (inner OOF + fusion LR + refit) is fitted on train fold != k
        for k in range(5):
            fit = lab_tr & (fold != k); pr = lab_tr & (fold == k)
            gp, fp, _, _ = stack_oof(fit, y, pr, None, kern)
            gcol[pr] = gp[pr]; fcol[pr] = fp[pr]
            log(nm, "outer fold", k, "done")
        gp, fp, goof, coef = stack_oof(lab_tr, y, lab_dv, None, kern)
        gcol[lab_dv] = gp[lab_dv]; fcol[lab_dv] = fp[lab_dv]
        S[f"gbm_{nm}"] = gcol; S[f"fused_{nm}"] = fcol
        log(nm, "fusion coef (full train)", coef)
    # simple logistic (fold-internal harmonisation + standardisation)
    col = np.full(N, np.nan)
    for k in range(5):
        fit = trD & (fold != k); pr = trD & (fold == k)
        pf, *_ = lr_fit(simple_design(harm(young_norm & tr & fit)), yDf, fit)
        col[pr] = pf(simple_design(harm(young_norm & tr & fit)))[pr]
    hf = harm(young_norm & tr)
    pf, lr, mu, sdv = lr_fit(simple_design(hf), yDf, trD)
    col[dvD] = pf(simple_design(hf))[dvD]
    S["simple_D0"] = col
    json.dump({"simple_features": SIMPLE + ["logit_s5"], "transforms": "log(laa+1e-4), log1p(max_ml), log1p(n10mm), log(upper+1e-4), lung_L, logit(s5)",
               "coef_std": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "mu": mu.tolist(), "sd": sdv.tolist()},
              open(T + "/simple_lr_coef.json", "w"), ensure_ascii=False, indent=1)
    # eq5 (global-threshold) fused score for reference
    G = pd.read_csv(B + "/work/gbm_fusion_scores.csv.gz", index_col=0).reindex(ids)
    S["fused_D0_eq5global"] = G.fusion_D0.values; S["fused_sev_eq5global"] = G.fusion_sev.values
    S.to_csv(SC)
S = pd.read_csv(SC, index_col=0).reindex(ids)
fD = S.fused_D0.values; fS = S.fused_sev.values; fNK = S.fused_D0nk.values; fSim = S.simple_D0.values
log("scores ready")


def both(rows_tr, rows_dv, y, s1, s0, tag, seed):
    out = []
    for spl, m in (("train OOF", rows_tr), ("dev", rows_dv)):
        r = cmp(y[m], s1[m], s0[m], pid[m], seed)
        r = {"split": spl, **r}; r.update(tag); out.append(r)
    return out


# ================================================================== 1. replication table
rows = []
for nm, sc in (("融合 D0 版（折內門檻）", fD), ("融合 D0 版（eq5 全域門檻）", S.fused_D0_eq5global.values),
               ("融合 嚴重版（折內門檻）", fS), ("GBM 定量（D0，折內）", S.gbm_D0.values), ("簡單 logistic", fSim),
               ("融合 無核/廠牌類別", fNK)):
    rows += both(trD, dvD, yD0, sc, s5, {"任務": "D0 有/無", "模型": nm}, 0)
    for g in ["嚴重", "未寫程度", "輕微"]:
        m = np.isin(sev, [g, "陰性"]); yy = np.where(m, (sev == g).astype(float), np.nan)
        rows += both(tr & m, dv & m, yy, sc, s5, {"任務": f"{g} vs 陰性", "模型": nm}, 1)
REP = pd.DataFrame(rows)
REP.to_csv(T + "/replication_full.csv", index=False)
log("replication\n", REP.round(4).to_string())

# ================================================================== 2. stratified
age_band = pd.cut(age, [0, 40, 50, 60, 75, 200], right=False, labels=["<40", "40–49", "50–59", "60–74", "≥75"]).astype(str)
sex_s = np.where(sexM == 1, "男", np.where(sexM == 0, "女", "NA"))
rows = []
for dim, vals, levels in (("kernel", kg, ["YA", "Br40f", "Bl56f", "EA", "A", "Bl57d", "B", "其他"]),
                          ("廠牌", manu, ["Philips", "Siemens Healthineers", "PNMS"]),
                          ("年齡", age_band, ["<40", "40–49", "50–59", "60–74", "≥75"]), ("性別", sex_s, ["男", "女"])):
    for lv in levels:
        m = vals == lv
        tag = {"維度": dim, "層": lv, "銳利核%": 100 * M.kern_sharp.values[m].mean(), "廠牌": "/".join(pd.Series(manu[m]).value_counts().index[:2]),
               "年齡中位": float(np.nanmedian(age[m]))}
        for task, y, mt, mdv in (("D0", yD0, trD, dvD), ("嚴重vs陰性", yS, trS, dvS)):
            for spl, mm in (("train OOF", mt & m), ("dev", mdv & m)):
                r = cmp(y[mm], fD[mm], s5[mm], pid[mm], 3)
                r2 = cmp(y[mm], fNK[mm], s5[mm], pid[mm], 3, nb=200) if dim == "kernel" else {}
                rr = {**tag, "任務": task, "split": spl, **r}
                if r2:
                    rr.update({"AUC_無核類別融合": r2["AUC_new"], "Δ_無核": r2["Δ"]})
                rows.append(rr)
ST = pd.DataFrame(rows)
ST.to_csv(T + "/stratified.csv", index=False)
log("stratified\n", ST[ST.split == "train OOF"].round(3).to_string())

# heterogeneity of Δ across kernels (bootstrap: SD of per-kernel Δ) is read off the CIs; also within-kernel pooled AUROC
# ================================================================== 2b. age-matched / age+sex matched
rows = []
for task, y, mt, mdv in (("D0", yD0, trD, dvD), ("嚴重vs陰性", yS, trS, dvS)):
    for spl, m in (("train OOF", mt), ("dev", mdv)):
        Wb = boot_counts(pid[m], NB, 5)
        for mt_nm, sx in (("年齡配對 ±2 歲", None), ("年齡+性別配對", sexM[m])):
            for nm, sc in (("融合 D0 版", fD), ("簡單 logistic", fSim)):
                a1 = matched_w(y[m], sc[m], age[m], sx); a0 = matched_w(y[m], s5[m], age[m], sx)
                d = np.array([matched_w(y[m], sc[m], age[m], sx, w) - matched_w(y[m], s5[m], age[m], sx, w) for w in Wb])
                rows.append({"任務": task, "split": spl, "配對": mt_nm, "模型": nm, "AUC_s5": a0, "AUC_new": a1, "Δ": a1 - a0,
                             "Δlo": np.nanpercentile(d, 2.5), "Δhi": np.nanpercentile(d, 97.5)})
        log("matched", task, spl)
MA = pd.DataFrame(rows)
MA.to_csv(T + "/matched_auroc.csv", index=False)
log("matched\n", MA.round(4).to_string())

# ================================================================== 3. leave-one-kernel-out
LK = W + "/loko_scores.csv.gz"
KL = ["YA", "Br40f", "Bl56f", "EA", "A", "Bl57d", "B"]
if not os.path.exists(LK):
    L = pd.DataFrame(index=ids)
    for k in KL:
        km = kg == k
        fit = trD & ~km; pred = (trD | dvD) & km
        # (i) unseen kernel, no calibration: kernel k young normals excluded -> base -950 threshold / no Perc15 shift; kgroup missing
        gp, fp, _, _ = stack_oof(fit, yDf, pred, None, True, kmask_pred=km)
        # stack_oof's final harm(young_norm & tr & fit) already excludes kernel k (fit excludes km)
        L.loc[km, "loko_fused"] = fp[km]; L.loc[km, "loko_gbm"] = gp[km]
        # (ii) unseen kernel + local calibration: kernel k's own young normals define its threshold (label-free-ish site calibration)
        goof = np.full(N, np.nan)
        for f_ in range(5):
            f = fit & (fold != f_); p = fit & (fold == f_)
            Q = design(harm(young_norm & tr & (f | km)), True)
            goof[p] = gbm_fit(Q, yDf, f).predict_proba(Q.values[p])[:, 1]
        Q = design(harm(young_norm & tr & (fit | km)), True, km)
        g2 = gbm_fit(Q, yDf, fit).predict_proba(Q.values[pred])[:, 1]
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(np.column_stack([logit(s5), logit(goof)])[fit], yDf[fit])
        L.loc[pred, "loko_fused_cal"] = lr.predict_proba(np.column_stack([logit(s5[pred]), logit(g2)]))[:, 1]
        # (iii) kernel-agnostic GBM (no kgroup/manu), uncalibrated
        gp, fp, _, _ = stack_oof(fit, yDf, pred, None, False)
        L.loc[km, "loko_fused_nk"] = fp[km]
        # (iv) simple logistic, uncalibrated
        hf = harm(young_norm & tr & fit)
        pf, *_ = lr_fit(simple_design(hf), yDf, fit)
        L.loc[pred, "loko_simple"] = pf(simple_design(hf))[pred]
        log("LOKO", k, "done")
    L.to_csv(LK)
L = pd.read_csv(LK, index_col=0).reindex(ids)
rows = []
for k in KL:
    km = kg == k
    for spl, mm in (("train", trD & km), ("dev", dvD & km)):
        base = {"留出 kernel": k, "split": spl, "n陽": int(yD0[mm].sum()), "n陰": int((yD0[mm] == 0).sum()),
                "s5": auroc(yD0[mm], s5[mm]), "融合 折內（見過此核）": auroc(yD0[mm], fD[mm])}
        for nm, c in (("LOKO 融合 未校正", "loko_fused"), ("LOKO 融合 本地年輕正常者校正", "loko_fused_cal"),
                      ("LOKO 融合 無核類別", "loko_fused_nk"), ("LOKO 簡單 logistic", "loko_simple")):
            base[nm] = auroc(yD0[mm], L[c].values[mm])
        if spl == "train":
            r = cmp(yD0[mm], L.loko_fused.values[mm], s5[mm], pid[mm], 7); base.update({"Δ LOKO未校正−s5": r["Δ"], "lo": r["Δlo"], "hi": r["Δhi"]})
            r = cmp(yD0[mm], L.loko_fused.values[mm], fD[mm], pid[mm], 7); base.update({"Δ LOKO未校正−見過": r["Δ"], "lo2": r["Δlo"], "hi2": r["Δhi"]})
            r = cmp(yD0[mm], L.loko_fused_cal.values[mm], s5[mm], pid[mm], 7); base.update({"Δ LOKO校正−s5": r["Δ"], "lo3": r["Δlo"], "hi3": r["Δhi"]})
            ms = trS & km
            base["嚴重 n"] = int(yS[ms].sum())
            if yS[ms].sum() >= 5:
                base["嚴重 s5"] = auroc(yS[ms], s5[ms]); base["嚴重 見過"] = auroc(yS[ms], fD[ms])
                base["嚴重 LOKO未校正"] = auroc(yS[ms], L.loko_fused.values[ms]); base["嚴重 LOKO校正"] = auroc(yS[ms], L.loko_fused_cal.values[ms])
        rows.append(base)
LO = pd.DataFrame(rows)
LO.to_csv(T + "/loko.csv", index=False)
log("LOKO\n", LO.round(3).to_string())
# pooled LOKO (all 7 held-out kernels together; each case scored by the model that never saw its kernel)
m7 = trD & np.isin(kg, KL)
rows = []
for nm, c in (("LOKO 融合 未校正", L.loko_fused.values), ("LOKO 融合 校正", L.loko_fused_cal.values),
              ("LOKO 融合 無核類別", L.loko_fused_nk.values), ("LOKO 簡單", L.loko_simple.values), ("融合 折內（見過）", fD)):
    r = cmp(yD0[m7], c[m7], s5[m7], pid[m7], 8); r["模型"] = nm; r["合併核內AUROC_新"] = np.nan
    rows.append(r)
pd.DataFrame(rows).to_csv(T + "/loko_pooled.csv", index=False)
log(pd.DataFrame(rows).round(4).to_string())

# ================================================================== 4. simple vs GBM
rows = []
for task, y, mt, mdv in (("D0", yD0, trD, dvD), ("嚴重vs陰性", yS, trS, dvS)):
    for spl, m in (("train OOF", mt), ("dev", mdv)):
        r = cmp(y[m], fSim[m], fD[m], pid[m], 9)
        rows.append({"任務": task, "split": spl, "s5": auroc(y[m], s5[m]), "GBM 融合": r["AUC_s5"], "簡單 logistic": r["AUC_new"],
                     "Δ 簡單−GBM": r["Δ"], "lo": r["Δlo"], "hi": r["Δhi"],
                     "Δ 簡單−s5": auroc(y[m], fSim[m]) - auroc(y[m], s5[m])})
for g in ["未寫程度", "輕微"]:
    mm = np.isin(sev, [g, "陰性"]); yy = np.where(mm, (sev == g).astype(float), np.nan)
    m = tr & mm
    r = cmp(yy[m], fSim[m], fD[m], pid[m], 9)
    rows.append({"任務": f"{g}vs陰性", "split": "train OOF", "s5": auroc(yy[m], s5[m]), "GBM 融合": r["AUC_s5"], "簡單 logistic": r["AUC_new"],
                 "Δ 簡單−GBM": r["Δ"], "lo": r["Δlo"], "hi": r["Δhi"], "Δ 簡單−s5": auroc(yy[m], fSim[m]) - auroc(yy[m], s5[m])})
SG = pd.DataFrame(rows)
SG.to_csv(T + "/simple_vs_gbm.csv", index=False)
log("simple vs GBM\n", SG.round(4).to_string())

# ================================================================== 5. top-20 % composition + FP profile
RF = W + "/report_flags.csv"
if not os.path.exists(RF):
    with open(LOCK, "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            raw = open("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv", "rb").read()
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    rp = pd.read_csv(io.BytesIO(raw), usecols=["VolumeName", "Findings_EN", "Impressions_EN"])
    rp["volume"] = rp.VolumeName.str.replace(".nii.gz", "", regex=False)
    rp = rp.drop_duplicates("volume").set_index("volume").reindex(ids)
    txt = (rp.Findings_EN.fillna("") + " " + rp.Impressions_EN.fillna("")).str.lower()
    pats = {"bulla_bleb": r"bull(a|ae|ous)|bleb", "cyst": r"cyst", "hyperinfl": r"hyperinfl|hyperaer|over-?infl|hyperexpan|hyperlucen",
            "air_trapping": r"air[ -]?trap", "low_atten": r"(low|decreased|reduced) (attenuation|density)|hypodens\w* area",
            "emph_word": r"emphysem", "bronchitis_copd": r"\bcopd\b|chronic bronch|bronchitis", "pneumothorax": r"pneumothora"}
    Fl = pd.DataFrame({k: txt.str.contains(v, regex=True) for k, v in pats.items()}, index=ids)
    Fl["has_report"] = rp.Findings_EN.notna().values
    Fl.to_csv(RF)
Fl = pd.read_csv(RF, index_col=0).reindex(ids)
Lb = pd.read_csv(O + "/labels_disease18.csv", index_col=0).reindex(ids)
yn = young_norm & tr
p95 = pd.Series(X.laa950_ec.values[yn]).groupby(kg[yn]).quantile(0.95)
hi95 = X.laa950_ec.values > np.array([p95.get(k, np.quantile(X.laa950_ec.values[yn], .95)) for k in kg])

rows = []
for spl, m in (("train OOF", trD), ("dev", dvD)):
    for nm, sc in (("s5", s5), ("融合 D0 版", fD), ("簡單 logistic", fSim)):
        th = np.quantile(sc[m], 0.8); top = m & (sc >= th)
        r = {"split": spl, "分數": nm, "門檻(第80百分位)": th, "n top": int(top.sum()), "PPV(D0)": float(np.mean(yD0[top]))}
        for g in ["嚴重", "未寫程度", "輕微", "陰性"]:
            r[f"{g} 占 top%"] = 100 * np.mean(sev[top] == g)
            r[f"{g} 被抓到%"] = 100 * (top & (sev == g)).sum() / max((m & (sev == g)).sum(), 1)
        rows.append(r)
TC = pd.DataFrame(rows)
TC.to_csv(T + "/top20_composition.csv", index=False)
log("top20\n", TC.round(3).to_string())

m = trD
th_s5 = np.quantile(s5[m], 0.8); th_f = np.quantile(fD[m], 0.8)
neg = m & (yD0 == 0)
ts5 = neg & (s5 >= th_s5); tf = neg & (fD >= th_f)
grp = {"全部陰性": neg, "s5 top20% 陰性": ts5, "融合 top20% 陰性": tf, "被推上（融合top、s5非top）": tf & ~ts5,
       "被拉下（s5top、融合非top）": ts5 & ~tf}
um65 = (M.neg_type.values == "unmentioned") & (age >= 65)
sharp = M.kern_sharp.values.astype(bool)
rows = []
for nm, g in grp.items():
    def pc(v):
        return 100 * np.nanmean(np.asarray(v, float)[g])
    r = {"群": nm, "n": int(g.sum()), "年齡中位": float(np.nanmedian(age[g])), "≥65歲%": pc(age >= 65), "未提及且≥65%": pc(um65),
         "整體正常句%": pc(M.neg_type.values == "absent_整體正常句"), "男%": pc(sexM == 1), "銳利核%": pc(sharp),
         "YA%": pc(kg == "YA"), "Br40f%": pc(kg == "Br40f"), "Bl56f+Bl57d%": pc(np.isin(kg, ["Bl56f", "Bl57d"])), "PNMS%": pc(manu == "PNMS"),
         "支氣管周圍增厚%": pc(Lb.peribronchial_thickening.values == 1), "支氣管擴張%": pc(Lb.bronchiectasis.values == 1),
         "馬賽克%": pc(Lb.mosaic_attenuation_pattern.values == 1), "肺纖維化後遺%": pc(Lb.pulmonary_fibrotic_sequela.values == 1),
         "肺結節%": pc(Lb.lung_nodule.values == 1), "肺不張%": pc(Lb.atelectasis.values == 1),
         "報告字 bulla/bleb%": pc(Fl.bulla_bleb.values), "報告字 cyst%": pc(Fl.cyst.values), "報告字 過度充氣%": pc(Fl.hyperinfl.values),
         "報告字 air trapping%": pc(Fl.air_trapping.values), "報告字 低密度%": pc(Fl.low_atten.values), "報告字 COPD/支氣管炎%": pc(Fl.bronchitis_copd.values),
         "報告含 emphysem 字%": pc(Fl.emph_word.values),
         "LAA(e+c)>年輕正常同核p95%": pc(hi95), "≥1cm簇≥5%": pc(X.cl950_n10mm.values >= 5), "s5 中位": float(np.median(s5[g])),
         "融合 中位": float(np.median(fD[g]))}
    rows.append(r)
FP = pd.DataFrame(rows)
FP.to_csv(T + "/fp_profile.csv", index=False)
log("FP profile\n", FP.round(2).T.to_string())
# odds of being pushed up vs pulled down among negatives near the threshold: logistic on profile flags (descriptive)
pu = (tf & ~ts5) | (ts5 & ~tf)
if pu.sum() > 50:
    D = pd.DataFrame({"age65": (age >= 65), "sharp": sharp, "peribronch": Lb.peribronchial_thickening.values == 1,
                      "bulla_bleb": Fl.bulla_bleb.values.astype(bool), "cyst": Fl.cyst.values.astype(bool), "hi95": hi95,
                      "unmentioned": M.neg_type.values == "unmentioned"})[pu].astype(float)
    yy = tf[pu].astype(float)
    lr = LogisticRegression(C=1e6, max_iter=2000).fit(D.values, yy)
    pd.DataFrame({"flag": D.columns, "OR_pushed_up_vs_pulled_down": np.exp(lr.coef_[0]),
                  "rate_up": [D[c][yy == 1].mean() for c in D], "rate_down": [D[c][yy == 0].mean() for c in D]}).to_csv(T + "/fp_pushup_or.csv", index=False)
    log(pd.read_csv(T + "/fp_pushup_or.csv").round(3).to_string())

json.dump({"N": N, "minutes": (time.time() - t00) / 60, "harm": "fold-internal young-normal kernel thresholds",
           "s5_source": F5, "never_read": ["thin quant", "ft_cache", "old opt6 v6", "test_locked", "official valid"]},
          open(T + "/run_summary.json", "w"), ensure_ascii=False, indent=1)
log("done")
