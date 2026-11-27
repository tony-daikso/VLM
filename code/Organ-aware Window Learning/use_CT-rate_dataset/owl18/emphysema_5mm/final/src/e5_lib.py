#!/usr/bin/env python3
"""肺氣腫 OFFICIAL 5 mm model — shared feature / inference code (CPU, sklearn).

Inputs per scan (all 5 mm lineage, produced by B_quant/src/eq5_extract.py on all5mm vol5 + 5 mm lung masks):
  * label-free per-scan density features (B_quant/work/features_5mm.csv.gz columns listed in BASE_COLS),
  * the lung HU histograms (work/hist/<id>.npz, regions 'whole', 's_whole' (σ1 mm in-plane smoothed), 'upper'),
  * scanner metadata: kernel (-> kgroup), manufacturer, (age, sex for the age variant only),
  * s5 = opt6 final 5 mm 18-class calibrated emphysema probability.
Kernel-dependent features (laa950_c, laa950_ec, p15_c, p15_ec, upper_laa950_c) are NOT read from features_5mm.csv.gz (there they
were fitted on all train); they are recomputed from the histograms with thresholds fitted on the young (<40 y) 整體正常句
negatives of the rows the model is trained on (fold-safe).
"""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

H0 = -1100
KDEP = ["laa950_c", "laa950_ec", "p15_c", "p15_ec", "upper_laa950_c", "upper_laa950_ec"]   # upper_laa950_ec added (robust agent)
# label-free per-scan columns of features_5mm.csv.gz (the _b/_eb within-kernel ECDF ranks are excluded, the kernel-dependent
# KDEP columns are recomputed fold-safe)
BASE_COLS = ['laa950_a', 'laa930_a', 'laa910_a', 'p15_a', 'laa950_d', 'p15_d', 'laa950_e', 'p15_e',
             'upper_laa950', 'upper_laa910', 'upper_p15', 'middle_laa950', 'middle_laa910', 'middle_p15', 'lower_laa950',
             'lower_laa910', 'lower_p15', 'shell_laa950', 'shell_laa910', 'shell_p15', 'core_laa950', 'core_laa910', 'core_p15',
             'LUL_laa950', 'LUL_laa910', 'LUL_p15', 'LLL_laa950', 'LLL_laa910', 'LLL_p15', 'RUL_laa950', 'RUL_laa910', 'RUL_p15',
             'RML_laa950', 'RML_laa910', 'RML_p15', 'RLL_laa950', 'RLL_laa910', 'RLL_p15', 'upper_minus_lower_laa950',
             'shell_minus_core_laa950', 'lobe_max_laa950', 'whole_mean', 'whole_p50', 'whole_sd', 'whole_p05', 'whole_p10',
             'whole_p90', 'lung_ml', 'lung_raw_ml', 'cl950_n', 'cl950_n_per_l', 'cl950_n5mm', 'cl950_n10mm', 'cl950_frac10mm',
             'cl950_max_ml', 'cl950_mean_ml', 'cl950_D', 'cl910_n5mm', 'cl910_n10mm', 'cl910_D', 'cl910_frac10mm', 'cl950s_n10mm',
             'cl950s_D', 'cl950c_n10mm', 'cl950c_D', 'trach_med', 'trach_core_med', 'aorta_med', 'air_offset', 'cl950_n10mm_per_l']
GBM_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
                  early_stopping=False, random_state=0)          # = B_quant eq5_analyze.py, fixed (not tuned)
MIN_REF = 20                                                     # kernel groups with < 20 young normals keep the base value
FIXED_BASE_GROUPS = ("其他",)   # pooled minority kernels (<100 train scans each, heterogeneous): ALWAYS base -950 / no Perc15 shift,
                               # in every fold and in the final fit (its young-normal n is 21 on all train, <20 in every fold)


def qc_flag(base):
    """mask / segmentation QC (audit fix 3): whole-lung median HU > -500, or lung volume < 1 L or > 9.5 L."""
    p50 = base["whole_p50"].values.astype(float); ml = base["lung_ml"].values.astype(float)
    return (p50 > -500) | (ml < 1000) | (ml > 9500)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Hist:
    """cumulative normalised histograms of the 3 regions used by the kernel-dependent features."""

    def __init__(self, hw, hs, hu, hsu):
        """hw / hs / hu / hsu = histograms of regions 'whole', 's_whole', 'upper', 's_upper' (eq5_extract.py npz)."""
        self.Csu = np.cumsum(hsu, 1) / np.maximum(hsu.sum(1, keepdims=True), 1)
        self.Cw = np.cumsum(hw, 1) / np.maximum(hw.sum(1, keepdims=True), 1)
        self.Cs = np.cumsum(hs, 1) / np.maximum(hs.sum(1, keepdims=True), 1)
        self.Cu = np.cumsum(hu, 1) / np.maximum(hu.sum(1, keepdims=True), 1)
        self.hnw = hw / np.maximum(hw.sum(1, keepdims=True), 1)
        self.hns = hs / np.maximum(hs.sum(1, keepdims=True), 1)

    @staticmethod
    def laa(C, Tv):
        j = np.clip(np.asarray(np.rint(Tv), int) + 1100, 0, 601)
        j = np.broadcast_to(j, (C.shape[0],))
        return C[np.arange(C.shape[0]), j]


def fit_kernel_thresholds(H, p15_a, p15_e, kg, ref, levels, base=-950):
    """B_quant 'c' / 'e+c' harmonisation, fitted on the reference rows `ref` only (young <40 y 整體正常句 negatives of the
    training rows).  T_k = HU where the kernel-k young-normal mean histogram reaches the pooled young-normal fraction below
    `base`; Perc15 shift = kernel median - pooled median.  Same arithmetic as eq5_analyze.kernel_threshold."""
    th = {"n_ref": {}, "T_raw": {}, "T_sm": {}, "p15_shift": {}, "p15e_shift": {}}
    for nm, hn in (("raw", H.hnw), ("sm", H.hns)):
        pooled = hn[ref].mean(0); p_ref = float(pooled[:base + 1100 + 1].sum())
        th["p_ref_" + nm] = p_ref
        for k in levels:
            r = ref & (kg == k)
            if r.sum() < MIN_REF or k in FIXED_BASE_GROUPS:
                th["T_" + nm][k] = float(base); continue
            c = np.cumsum(hn[r].mean(0))
            th["T_" + nm][k] = float(H0 + int((c < p_ref).sum()))
    q_all, qe_all = float(np.median(p15_a[ref])), float(np.median(p15_e[ref]))
    th["p15_pooled_median"], th["p15e_pooled_median"] = q_all, qe_all
    for k in levels:
        r = ref & (kg == k)
        th["n_ref"][k] = int(r.sum())
        ok = r.sum() >= MIN_REF and k not in FIXED_BASE_GROUPS
        th["p15_shift"][k] = float(np.median(p15_a[r]) - q_all) if ok else 0.0
        th["p15e_shift"][k] = float(np.median(p15_e[r]) - qe_all) if ok else 0.0
    return th


def kernel_features(th, H, p15_a, p15_e, kg):
    Ta = np.array([th["T_raw"].get(k, -950.0) for k in kg]); Te = np.array([th["T_sm"].get(k, -950.0) for k in kg])
    return pd.DataFrame({"laa950_c": Hist.laa(H.Cw, Ta), "laa950_ec": Hist.laa(H.Cs, Te),
                         "p15_c": p15_a - np.array([th["p15_shift"].get(k, 0.0) for k in kg]),
                         "p15_ec": p15_e - np.array([th["p15e_shift"].get(k, 0.0) for k in kg]),
                         "upper_laa950_c": Hist.laa(H.Cu, Ta), "upper_laa950_ec": Hist.laa(H.Csu, Te)})


def calibrate_new_kernel(model, kernel_name, H_young, p15a_young, p15e_young, base=-950):
    """DEPLOYMENT REQUIREMENT for a scanner/kernel not in model['kernel_levels']: give >= 20 young (<40 y) scans whose report is
    a whole-normal sentence (整體正常句) from that kernel.  Computes T_k (raw + smoothed) against the saved pooled young-normal
    reference fraction p_ref and the Perc15 shifts against the saved pooled medians, adds the kernel as its own group to every
    head of the model in place.  Without calibration an unseen kernel falls into 其他 = base -950 HU (leave-one-kernel-out: Bl56f
    uncalibrated -.010 vs s5, calibrated +.013)."""
    n = len(p15a_young)
    if n < MIN_REF:
        raise ValueError(f"need >= {MIN_REF} young normal scans, got {n}")
    specs = list(model["gbm"].values()) + ([model["simple"]] if "simple" in model else [])
    for spec in specs:
        th = spec["kernel_thresholds"]
        for nm, hn in (("raw", H_young.hnw), ("sm", H_young.hns)):
            c = np.cumsum(hn.mean(0)); th["T_" + nm][kernel_name] = float(H0 + int((c < th["p_ref_" + nm]).sum()))
        th["p15_shift"][kernel_name] = float(np.median(p15a_young) - th["p15_pooled_median"])
        th["p15e_shift"][kernel_name] = float(np.median(p15e_young) - th["p15e_pooled_median"])
        th["n_ref"][kernel_name] = int(n)
    if kernel_name not in model["kernel_levels"]:
        model["kernel_levels"] = list(model["kernel_levels"]) + [kernel_name]
    return model


SIMPLE_FEATS = ["laa950_ec", "cl950_max_ml", "cl950_n10mm", "upper_laa950_ec", "lung_ml"]   # + logit s5 (robust agent's fallback)


def simple_design(base, kfeat, s5):
    Z = np.column_stack([np.log(kfeat["laa950_ec"].values + 1e-4), np.log1p(base["cl950_max_ml"].values.astype(float)),
                         np.log1p(base["cl950_n10mm"].values.astype(float)), np.log(kfeat["upper_laa950_ec"].values + 1e-4),
                         base["lung_ml"].values.astype(float) / 1000.0, logit(s5)])
    return np.nan_to_num(Z)


def simple_predict(spec, base, kfeat, s5):
    Z = (simple_design(base, kfeat, s5) - spec["mu"]) / spec["sd"]
    return spec["lr"].predict_proba(Z)[:, 1]


def design(base, kfeat, kg, manu, kg_levels, manu_levels, age=None, sex=None, kernel_cats=True):
    """GBM design matrix; categorical codes from the frozen train level lists (unseen -> NaN = missing).
    kernel_cats=False drops the kgroup / manufacturer columns (audit fix 5: possible institutional shortcut); the kernel is then
    only used physically, through the per-kernel young-normal thresholds."""
    X = pd.concat([base[BASE_COLS].reset_index(drop=True), kfeat.reset_index(drop=True)], axis=1)
    if kernel_cats:
        X["kgroup"] = pd.Categorical(kg, categories=kg_levels).codes.astype(float)
        X["manu"] = pd.Categorical(manu, categories=manu_levels).codes.astype(float)
        X.loc[X.kgroup < 0, "kgroup"] = np.nan; X.loc[X.manu < 0, "manu"] = np.nan
    if age is not None:
        X["age"] = np.asarray(age, float)
        s = pd.Series(sex).map({"M": 1.0, "F": 0.0}).values
        X["sexM"] = s
    return X


def cat_mask(cols):
    return np.array([c in ("kgroup", "manu") for c in cols])


def new_gbm(cols):
    return HistGradientBoostingClassifier(categorical_features=cat_mask(cols), **GBM_PARAMS)


def kgroup_of(kernel, kernel_levels):
    return np.array([k if k in kernel_levels else "其他" for k in kernel], dtype=object)


def predict(model, base, H, kernel, manu, s5, age=None, sex=None, extra=None):
    """apply the saved OFFICIAL model (joblib dict from e5_final.py) to new 5 mm scans.
    base: DataFrame of BASE_COLS (eq5_extract.py features, label-free); H: Hist of the same rows; s5: opt6 final 5 mm
    emphysema probability; extra: optional dict of further fusion inputs (e.g. 'T5b').
    age / sex are NOT needed for the official model (user decision 2026-11-24: D0 = F_D_nk, 嚴重 = F_S2_nk, no age/sex input);
    they are only read by the superseded age variant (models/emph5_official_with_agesex.joblib).
    returns DataFrame with gbm scores + official D0 and 嚴重 fused probabilities."""
    kg = kgroup_of(np.asarray(kernel, object), set(model["kernel_levels"]))
    p15_a, p15_e = base["p15_a"].values.astype(float), base["p15_e"].values.astype(float)
    out = {}
    for h, spec in model["gbm"].items():
        if spec["use_age"] and (age is None or sex is None):
            raise ValueError(f"head {h} of this (superseded, age/sex) model needs age and sex; the official model does not")
        kf = kernel_features(spec["kernel_thresholds"], H, p15_a, p15_e, kg)
        X = design(base, kf, kg, manu, model["kgroup_levels"], model["manu_levels"],
                   age if spec["use_age"] else None, sex if spec["use_age"] else None, spec.get("kernel_cats", True))
        assert list(X.columns) == spec["columns"]
        out[h] = spec["model"].predict_proba(X.values)[:, 1]
    out["s5"] = np.asarray(s5, float)
    for k, v in (extra or {}).items():
        out[k] = np.asarray(v, float)
    res = pd.DataFrame(out, index=base.index)
    for nm, fz in model["fusion"].items():
        Z = np.column_stack([logit(res[c].values) if c != "T5b" else res[c].values for c in fz["inputs"]])
        res[nm] = 1 / (1 + np.exp(-(Z @ np.asarray(fz["coef"]) + fz["intercept"])))
    res["official_D0"] = res[model["official"]["D0"]]
    res["official_severe"] = res[model["official"]["severe"]]
    if "simple" in model:                    # secondary artifact: simple logistic fallback (s5 + 5 harmonised density features)
        kf = kernel_features(model["simple"]["kernel_thresholds"], H, p15_a, p15_e, kg)
        res["fallback_simple_D0"] = simple_predict(model["simple"], base, kf, s5)
    res["mask_qc_flag"] = qc_flag(base)     # scores still produced; flagged scans should be reviewed (lung mask likely wrong)
    return res
