#!/usr/bin/env python3
"""肺氣腫 OFFICIAL 5 mm model, stage 1: base learners (CPU only, nice 10, OMP 4).

Base learners (all fold-safe; train 5-fold = split.csv folds = the s5 OOF folds):
  gbm_D0      HistGBM on 5 mm lung-density quant (+ kgroup, manu), target D0 有/無肺氣腫 (uncertain masked)
  gbm_D0_age  same + age, sex
  gbm_sev     same features, target 嚴重 vs 陰性 (輕微 / 未寫程度 / uncertain excluded from training)
  T5b         Part C severe-specific head re-fitted here (5 mm OWL mean-lobe PCA128 + logit 18 s5, 2 cumulative logistic heads,
              C = 0.003 from C_owl c2_probe_meta) - optional fusion input
Kernel-dependent density features are recomputed per fit: thresholds from young (<40 y) 整體正常句 negatives of the FITTING rows
only (B_quant fitted them once on all train -> fold-leaky; here refit inside every outer and inner fold and for the final model).
For every learner:  outer[k] = fit on train folds != k, predict fold k (-> OOF);  inner[k][j] = fit on train folds not in {k, j},
predict fold j (-> nested OOF used to train the stacker for outer fold k);  final = fit on all train, predict dev once.
test_locked / official valid never opened (asserted: every row is official train, split in {train, dev}).
Inputs (5 mm lineage only; re-asserted):  B_quant/work/features_5mm.csv.gz (label-free columns only), B_quant/work/hist/*.npz,
B_quant/work/feat_*.jsonl (lineage), B_quant/work/meta.csv (text labels / metadata / s5), opt6_5mm/final s5 18-class,
C_owl/work/owl5_Z.npy + master5.pkl index (5 mm OWL).  No thin-slice product is read.
Writes final/work/{hist3.npz, base_scores.npz, components.joblib}, final/tables/kernel_thresholds_by_fold.csv,
final/tables/repro_check.json"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import glob, json, sys, time
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e5_lib import *

O = "/media/daikso/Tony/CT-rate/owl18"
E5 = O + "/emphysema_5mm"; B = E5 + "/B_quant"; C5 = E5 + "/C_owl"; FN = E5 + "/final"
OPT6 = O + "/redo5mm/atelectasis/opt6_5mm/final"
for d in ["models", "scores", "src", "tables", "work", "logs"]:
    os.makedirs(f"{FN}/{d}", exist_ok=True)
FINDINGS = ["medical_material", "arterial_wall_calcification", "cardiomegaly", "pericardial_effusion",
            "coronary_artery_wall_calcification", "hiatal_hernia", "lymphadenopathy", "emphysema", "atelectasis",
            "lung_nodule", "lung_opacity", "pulmonary_fibrotic_sequela", "pleural_effusion", "mosaic_attenuation_pattern",
            "peribronchial_thickening", "consolidation", "bronchiectasis", "interlobular_septal_thickening"]
REGIONS = ["whole", "upper", "middle", "lower", "shell", "core", "LUL", "LLL", "RUL", "RML", "RLL", "s_whole", "s_upper", "s_lower"]
t00 = time.time()


def log(*a):
    print(f"[{time.time() - t00:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------ labels / meta / guards
M = pd.read_csv(B + "/work/meta.csv", index_col=0)
ids = M.index.values; N = len(ids)
SP = pd.read_csv(O + "/split.csv", index_col="volume").reindex(ids)
L18 = pd.read_csv(O + "/labels_disease18.csv", index_col="volume").reindex(ids)
SV = pd.read_csv(O + "/emphysema_severity/emphysema_severity_labels.csv", index_col="volume").reindex(ids)
assert set(M.split) == {"train", "dev"} and (SP.split == M.split).all() and (L18.official_split == "train").all()
assert (SP.official_split == "train").all(), "only official-train rows (train/dev) allowed"
tr = (M.split == "train").values; dv = (M.split == "dev").values
assert (SP.fold.values[tr] == M.fold.values[tr]).all()
fold = np.where(tr, M.fold.values, -1).astype(int)
assert (SV.severity.values == M.severity.values).all()
assert (L18.emphysema.fillna(-1).values == M.emph_binary.fillna(-1).values).all(), "labels_disease18 emphysema != emph_binary"
so = pd.read_csv(OPT6 + "/scores_train_oof_prob.csv", index_col=0); sd = pd.read_csv(OPT6 + "/scores_dev_prob.csv", index_col=0)
S18 = pd.concat([so[FINDINGS], sd[FINDINGS]]).reindex(ids)
assert S18.notna().all().all() and np.allclose(S18.emphysema.values, M.s5.values, atol=1e-6)
log("rows", N, "train", tr.sum(), "dev", dv.sum())

# ------------------------------------------------------------------ 5 mm lineage re-check (feature extraction provenance)
lin = []
for f in sorted(glob.glob(B + "/work/feat_*.jsonl")):
    for l in open(f):
        try:
            d = json.loads(l)
        except Exception:
            continue
        if "error" in d:
            continue
        lin.append({"volume": d["volume"], **d["lineage"]})
lin = pd.DataFrame(lin).drop_duplicates("volume", keep="last").set_index("volume").reindex(ids)
assert lin.img.notna().all(), "feature row without lineage"
assert (np.abs(lin.img_zooms.map(lambda z: z[2]) - 5.0) < 1e-3).all() and (np.abs(lin["mask_zooms"].map(lambda z: z[2]) - 5.0) < 1e-3).all()
assert lin.img.str.contains("/all5mm/vol5").all()
assert (lin["mask"].str.contains("/all5mm/features/masks/") | lin["mask"].str.contains("/nod5/masks5/")).all()
assert not lin.img.str.contains("CTDATA|ft_cache|masks_thin|/owl18/masks/|quant_raw|nodule_feats|em_quant").any()
assert not lin["mask"].str.contains("CTDATA|ft_cache|masks_thin|/owl18/masks/|quant_raw|nodule_feats|em_quant").any()
lin_info = {"n": int(len(lin)), "img_z_5mm": int((np.abs(lin.img_zooms.map(lambda z: z[2]) - 5) < 1e-3).sum()),
            "mask_z_5mm": int((np.abs(lin["mask_zooms"].map(lambda z: z[2]) - 5) < 1e-3).sum()),
            "img_dirs": lin.img.map(os.path.dirname).value_counts().to_dict(),
            "mask_dirs": lin["mask"].map(os.path.dirname).value_counts().to_dict()}
del lin
log("lineage ok", lin_info)

# ------------------------------------------------------------------ features (label-free columns) + histograms
Xb = pd.read_csv(B + "/work/features_5mm.csv.gz", index_col=0).reindex(ids)
assert Xb[BASE_COLS].notna().any(axis=1).all()
hc = FN + "/work/hist4.npz"
if not os.path.exists(hc):
    hw = np.zeros((N, 602)); hs = np.zeros((N, 602)); hu = np.zeros((N, 602)); hsu = np.zeros((N, 602))
    iw, is_, iu, isu = REGIONS.index("whole"), REGIONS.index("s_whole"), REGIONS.index("upper"), REGIONS.index("s_upper")
    for i, v in enumerate(ids):
        z = np.load(f"{B}/work/hist/{v}.npz")
        assert list(z["regions"]) == REGIONS
        h = z["hist"]; hw[i], hs[i], hu[i], hsu[i] = h[iw], h[is_], h[iu], h[isu]
    np.savez_compressed(hc, ids=ids, hw=hw, hs=hs, hu=hu, hsu=hsu)
z = np.load(hc, allow_pickle=True); assert (z["ids"] == ids).all()
H = Hist(z["hw"], z["hs"], z["hu"], z["hsu"])
log("hist ready")

kernel_levels = sorted(k for k, c in M.kernel[tr].value_counts().items() if c >= 100)   # frozen from train counts
kg = kgroup_of(M.kernel.values, set(kernel_levels))
assert (kg == M.kgroup.values).all(), "train-only kgroup differs from B kgroup"
kg_levels = sorted(set(kg[tr])); manu_levels = sorted(M.manu[tr].unique())
age = M.age.values.astype(float); sex = M.sex.values
p15a, p15e = Xb.p15_a.values.astype(float), Xb.p15_e.values.astype(float)
yD = M.emph_binary.values.astype(float)
sev = M.severity.values
yS = np.where(sev == "嚴重", 1.0, np.where(sev == "陰性", 0.0, np.nan))
NT = pd.read_csv(FN + "/work/neg_type.csv", index_col="volume").reindex(ids)          # rebuilt by e5_negtype.py (no master.pkl)
assert (NT.status.values == M.status.values).all()
neg_type = NT.neg_type.fillna("").to_numpy(object)
YN = (age < 40) & (neg_type == "absent_整體正常句") & (yD == 0)     # young 整體正常句 negatives (any split; always & fit rows)
assert ((neg_type == "absent_整體正常句") <= (yD == 0)).all()
QC = qc_flag(Xb)
log("mask-QC flagged", int(QC.sum()), "train", int((QC & tr).sum()), "dev", int((QC & dv).sum()))

# reproducibility: all-train refit must reproduce B's (fold-leaky) columns exactly
th_alltrain = fit_kernel_thresholds(H, p15a, p15e, kg, tr & YN, kg_levels)
kf = kernel_features(th_alltrain, H, p15a, p15e, kg)
oth = kg == "其他"                       # 其他 now fixed at base by rule (B fitted it with n=21) -> compare the other rows
rep = {c: float(np.nanmax(np.abs(kf[c].values[~oth] - Xb[c].values[~oth]))) for c in KDEP if c in Xb.columns}
log("repro max|diff| vs B all-train columns (excl. 其他)", rep)
assert max(rep.values()) < 1e-6

HEADS = {}
for sfx, kc in (("", True), ("_nk", False)):            # _nk = without kgroup / manufacturer columns
    HEADS["gbm_D0" + sfx] = (yD, False, kc); HEADS["gbm_D0_age" + sfx] = (yD, True, kc); HEADS["gbm_sev" + sfx] = (yS, False, kc)
thr_rows = []


def fit_head(h, fitrows, tag):
    y, ua, kc = HEADS[h]
    rows = fitrows & ~np.isnan(y)
    th = fit_kernel_thresholds(H, p15a, p15e, kg, fitrows & YN, kg_levels)
    if h == "gbm_D0":
        for k in kg_levels:
            thr_rows.append({"fit": tag, "kgroup": k, "young_normal_n": th["n_ref"][k], "T_k_raw": th["T_raw"][k],
                             "T_k_smoothed": th["T_sm"][k], "p15_shift_raw": th["p15_shift"][k], "p15_shift_sm": th["p15e_shift"][k]})
    X = design(Xb, kernel_features(th, H, p15a, p15e, kg), kg, M.manu.values, kg_levels, manu_levels,
               age if ua else None, sex if ua else None, kc)
    m = new_gbm(X.columns).fit(X.values[rows], y[rows])
    return th, m, X


# ------------------------------------------------------------------ T5b (Part C) features: 5 mm OWL mean-lobe PCA + logit 18 s5
M5 = pd.read_pickle(C5 + "/work/master5.pkl")
Zc = np.load(C5 + "/work/owl5_Z.npy"); vol = np.load(C5 + "/work/owl5_vol.npy", allow_pickle=True); P = np.load(C5 + "/work/owl5_P.npy")
pos_of = {v: i for i, v in enumerate(vol)}
Pr = P[np.array([pos_of[v] for v in M5.index])][:, :5]
mean_l = (Zc * Pr[..., None]).sum(1) / Pr.sum(1, keepdims=True).clip(1)
mean_l = pd.DataFrame(mean_l, index=M5.index).reindex(ids).values
assert not np.isnan(mean_l).any()
XT = np.c_[mean_l, logit(S18.values)].astype(np.float64)
XT_mu, XT_sd = XT[tr].mean(0), XT[tr].std(0) + 1e-9                          # label-free, train rows
XT = (XT - XT_mu) / XT_sd
C_T5B = float(pd.read_csv(C5 + "/tables/c2_probe_meta.csv").C.iloc[0])
labD = ~np.isnan(yD)
c3 = np.where(sev == "陰性", 0, np.where(sev == "嚴重", 2, 1))


def fit_t5b(fitrows):
    a = fitrows & labD
    h1 = LogisticRegression(C=C_T5B, max_iter=3000).fit(XT[a], (c3[a] >= 1).astype(int))
    h2 = LogisticRegression(C=C_T5B, max_iter=3000).fit(XT[a], (c3[a] == 2).astype(int))
    return h1, h2


def pred_t5b(hh, rows):
    return hh[0].decision_function(XT[rows]) + hh[1].decision_function(XT[rows])


# ------------------------------------------------------------------ outer / inner / final fits
def fit_simple(fitrows):
    """robust agent's simple logistic fallback: s5 + 5 harmonised density features, standardised on the fitting rows."""
    th = fit_kernel_thresholds(H, p15a, p15e, kg, fitrows & YN, kg_levels)
    Zs = simple_design(Xb, kernel_features(th, H, p15a, p15e, kg), s5)
    rows = fitrows & labD
    mu, sdv = Zs[rows].mean(0), Zs[rows].std(0) + 1e-9
    lr = LogisticRegression(C=1.0, max_iter=2000).fit((Zs[rows] - mu) / sdv, yD[rows])
    return {"kernel_thresholds": th, "lr": lr, "mu": mu, "sd": sdv, "features": SIMPLE_FEATS + ["logit_s5"],
            "transforms": "log(laa950_ec+1e-4), log1p(cl950_max_ml), log1p(cl950_n10mm), log(upper_laa950_ec+1e-4), lung_ml/1000, logit(s5)"}


def pred_simple(spec, rows):
    return simple_predict(spec, Xb[rows], kernel_features(spec["kernel_thresholds"], H, p15a, p15e, kg)[rows].reset_index(drop=True), s5[rows])


s5 = M.s5.values.astype(float)
NAMES = list(HEADS) + ["T5b", "simple_D0"]
outer = {h: np.full(N, np.nan) for h in NAMES}
inner = {h: np.full((5, N), np.nan) for h in NAMES}
final = {h: np.full(N, np.nan) for h in NAMES}
comp = {}
for k in range(5):
    fitk, prk = tr & (fold != k), tr & (fold == k)
    for h in HEADS:
        th, m, X = fit_head(h, fitk, f"outer{k}")
        outer[h][prk] = m.predict_proba(X.values[prk])[:, 1]
    outer["T5b"][prk] = pred_t5b(fit_t5b(fitk), prk)
    outer["simple_D0"][prk] = pred_simple(fit_simple(fitk), prk)
    log("outer", k, "done")
    for j in range(5):
        if j == k:
            continue
        fkj, prj = tr & (fold != k) & (fold != j), tr & (fold == j)
        for h in HEADS:
            th, m, X = fit_head(h, fkj, f"inner{k}_{j}")
            inner[h][k, prj] = m.predict_proba(X.values[prj])[:, 1]
        inner["T5b"][k, prj] = pred_t5b(fit_t5b(fkj), prj)
    log("inner", k, "done")
for h in HEADS:
    th, m, X = fit_head(h, tr, "final_all_train")
    final[h][dv] = m.predict_proba(X.values[dv])[:, 1]
    comp[h] = {"kernel_thresholds": th, "model": m, "columns": list(X.columns), "use_age": HEADS[h][1], "kernel_cats": HEADS[h][2],
               "train_rows": int((tr & ~np.isnan(HEADS[h][0])).sum())}
hh = fit_t5b(tr)
final["T5b"][dv] = pred_t5b(hh, dv)
sp_ = fit_simple(tr); final["simple_D0"][dv] = pred_simple(sp_, dv); comp["simple_D0"] = sp_
comp["T5b"] = {"h1": hh[0], "h2": hh[1], "XT_mu": XT_mu, "XT_sd": XT_sd, "C": C_T5B,
               "note": "inputs = C_owl owl5_Z mean-lobe PCA128 (PCA fitted on train rows in c5_owl.py, not saved there) + logit 18 s5"}
log("final fits done")

# sanity: refitted T5b OOF vs Part C's
try:
    PS = pd.read_pickle(C5 + "/work/probe_scores.pkl").reindex(ids)
    col = [c for c in PS.columns if c.startswith("T5b")][0]
    t5_corr = float(np.corrcoef(PS[col].values[tr], outer["T5b"][tr])[0, 1])
except Exception as e:
    t5_corr = str(e)
log("T5b corr with Part C OOF", t5_corr)

np.savez_compressed(FN + "/work/base_scores.npz", ids=ids, qc=QC, names=np.array(NAMES), outer=np.stack([outer[h] for h in NAMES]),
                    inner=np.stack([inner[h] for h in NAMES]), final=np.stack([final[h] for h in NAMES]), fold=fold)
joblib.dump({"components": comp, "kernel_levels": kernel_levels, "kgroup_levels": kg_levels, "manu_levels": manu_levels,
             "th_alltrain_B_repro": th_alltrain}, FN + "/work/components.joblib", compress=3)
pd.DataFrame(thr_rows).to_csv(FN + "/tables/kernel_thresholds_by_fold.csv", index=False)
json.dump({"lineage": lin_info, "mask_qc_flagged": {"all": int(QC.sum()), "train": int((QC & tr).sum()), "dev": int((QC & dv).sum())},
           "neg_type_source": "final/work/neg_type.csv (e5_negtype.py; master.pkl not read)", "repro_vs_B_alltrain_maxabs": rep, "t5b_corr_vs_partC": t5_corr,
           "young_normals_alltrain_by_kgroup": th_alltrain["n_ref"], "minutes": (time.time() - t00) / 60},
          open(FN + "/tables/repro_check.json", "w"), ensure_ascii=False, indent=1, default=str)
log("done")
