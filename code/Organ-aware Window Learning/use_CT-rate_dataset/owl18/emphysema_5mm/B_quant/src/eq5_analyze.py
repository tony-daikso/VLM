#!/usr/bin/env python3
"""肺氣腫 5 mm lung-density analysis (B_quant).  CPU only, sklearn only.
Inputs: work/feat_*.jsonl + work/hist/<id>.npz (eq5_extract.py, pure 5 mm lineage, re-checked here), work/meta.csv (eq5_meta.py:
report-text labels, neg_type, official train metadata, 5 mm opt6 final score s5).
Kernel harmonisation variants of whole-lung LAA-950 / Perc15:
  a raw | b per-kernel percentile (within-kernel ECDF of TRAIN rows, label-free) | c per-kernel threshold from young (<40 y)
  整體正常句 negatives of TRAIN (quantile matching to the pooled young-normal fraction below -950) | d tracheal-air offset
  (threshold -950 + offset, Perc15 - offset) | e in-plane Gaussian sigma 1 mm (extract) | e+c.
Evaluation: train (5-fold OOF where a model is fitted; split.csv folds) is the main evidence, dev for direction.  Direction of
single features fixed on train.  Patient-cluster bootstrap 1000.  test_locked / official valid never opened.
Subset mode (CT-rate HDD too slow for the full run): EQ5_TAG=subset_pop EQ5_FEATS=feat_spark.jsonl = natural-composition sample
(Spark-local vol5, all labels) for every table; EQ5_TAG=subset_sev EQ5_FEATS=feat_*.jsonl adds all CT-side 嚴重 cases (processed
first) + a random prefix of the other CT cases -> only the 嚴重-vs-陰性 numbers of that run are used (D0 there is 嚴重-enriched).
usage: [EQ5_TAG=..] [EQ5_FEATS=..] python eq5_analyze.py"""
import glob, json, os, sys, time, warnings
import numpy as np, pandas as pd
from scipy import stats

warnings.simplefilter("ignore")
B = os.environ.get("EQ5_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = B + "/work"
TAG = os.environ.get("EQ5_TAG", "")                 # '' = full run; e.g. 'subset_pop' / 'subset_sev'
T = B + "/tables" + (f"/{TAG}" if TAG else "")
FEAT_GLOB = os.environ.get("EQ5_FEATS", "feat_*.jsonl")   # comma list of globs inside work/
os.makedirs(T, exist_ok=True)
NB = 1000
H0 = -1100
REGIONS = ["whole", "upper", "middle", "lower", "shell", "core", "LUL", "LLL", "RUL", "RML", "RLL", "s_whole", "s_upper", "s_lower"]
RI = {r: i for i, r in enumerate(REGIONS)}
t00 = time.time()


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


def matched_auc(y, p, age, tol=2.0):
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


def within_auc(y, s, g, min_pos=5):
    """pooled within-group AUROC: pairs only inside the same group (kernel), weighted by #pairs."""
    y = np.asarray(y, float); s = np.asarray(s, float); g = np.asarray(g)
    num = den = 0.0
    for k in np.unique(g):
        m = (g == k) & ~np.isnan(y) & ~np.isnan(s)
        npos, nneg = (y[m] == 1).sum(), (y[m] == 0).sum()
        if npos < min_pos or nneg < min_pos:
            continue
        a = auroc(y[m], s[m]); num += a * npos * nneg; den += npos * nneg
    return num / den if den else np.nan


def boot_counts(pid, n_boot=NB, seed=0):
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(pid), return_inverse=True)
    ng = inv.max() + 1
    return np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv] for _ in range(n_boot)]).astype(np.float32)


def ci(y, s, Wb):
    v = np.array([auroc(y, s, w) for w in Wb])
    return np.nanpercentile(v, [2.5, 97.5])


def dci(y, s1, s0, Wb):
    v = np.array([auroc(y, s1, w) - auroc(y, s0, w) for w in Wb])
    return np.nanpercentile(v, [2.5, 97.5])


def f3(x):
    return "–" if x is None or not np.isfinite(x) else (f"{x:.3f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.3f}")


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def eps2(v, g):
    """Kruskal-Wallis epsilon^2 (share of rank variance explained by group)."""
    d = pd.DataFrame({"v": v, "g": g}).dropna()
    grp = [x.v.values for _, x in d.groupby("g") if len(x) >= 10]
    if len(grp) < 2:
        return np.nan
    H = stats.kruskal(*grp).statistic
    n = sum(len(x) for x in grp)
    return float(H / (n - 1))


# ------------------------------------------------------------------ load features
rows = []
for f in sorted(sum([glob.glob(W + "/" + g) for g in FEAT_GLOB.split(",")], [])):
    for l in open(f):
        try:
            d = json.loads(l)
        except Exception:
            continue
        if "error" in d:
            continue
        rows.append(d)
F = pd.DataFrame(rows).drop_duplicates("volume", keep="last").set_index("volume")
lin = pd.json_normalize(F.pop("lineage").tolist()).set_index(F.index)
# lineage re-check: every row 5 mm image + 5 mm mask on the same grid (asserted at extraction, re-asserted here)
assert (np.abs(lin.img_zooms.map(lambda z: z[2]) - 5.0) < 1e-3).all() and (np.abs(lin["mask_zooms"].map(lambda z: z[2]) - 5.0) < 1e-3).all()
assert lin.img.str.contains("/all5mm/vol5").all(), "image not from all5mm vol5"
assert (lin["mask"].str.contains("/all5mm/features/masks/") | lin["mask"].str.contains("/nod5/masks5/")).all()
assert not lin.img.str.contains("CTDATA|ft_cache|masks_thin|/owl18/masks/").any()
lin_summary = {"n": len(lin), "img_npz_simT5": int((lin.sim_T_mm == 5.0).sum()), "img_legacy_niigz": int(lin.sim_T_mm.isna().sum()),
               "img_dirs": lin.img.map(os.path.dirname).value_counts().to_dict(), "mask_dirs": lin["mask"].map(os.path.dirname).value_counts().to_dict(),
               "hosts": F.host.value_counts().to_dict(), "sec_median": float(F.sec.median())}
json.dump(lin_summary, open(T + "/lineage_summary.json", "w"), ensure_ascii=False, indent=1)
log("features", F.shape, lin_summary)

M = pd.read_csv(W + "/meta.csv", index_col=0)
assert set(M.split) == {"train", "dev"}
ids = [v for v in M.index if v in F.index]
log("coverage", len(ids), "of", len(M), "train", (M.loc[ids].split == "train").sum(), "dev", (M.loc[ids].split == "dev").sum())
M = M.loc[ids]; F = F.loc[ids]
N = len(ids)

# histograms
Hh = np.zeros((N, len(REGIONS), 602), np.float64)
for i, v in enumerate(ids):
    z = np.load(f"{W}/hist/{v}.npz")
    assert list(z["regions"]) == REGIONS
    Hh[i] = z["hist"]
log("hist loaded")


def laa_fixed(h, Tv):
    """fraction < Tv (integer, scalar or per-row array) from hist rows h [n, 602]."""
    C = np.cumsum(h, 1); tot = C[:, -1]
    j = np.clip(np.asarray(np.rint(Tv), int) + 1100, 0, 601)
    j = np.broadcast_to(j, (h.shape[0],))
    return C[np.arange(h.shape[0]), j] / np.maximum(tot, 1)


def perc_h(h, q):
    C = np.cumsum(h, 1) / np.maximum(h.sum(1, keepdims=True), 1)
    j = (C < q).sum(1)                       # first bin with C >= q
    return np.where(j == 0, H0 - 1, np.where(j >= 601, -500, H0 + j - 1)).astype(float)


tr = (M.split == "train").values; dv = (M.split == "dev").values
age = M.age.values.astype(float)
yD0 = M.emph_binary.values.astype(float)
sev = M.severity.values
kg = M.kgroup.values
young_norm = tr & (age < 40) & (M.neg_type.values == "absent_整體正常句")
log("young normals (train)", young_norm.sum(), pd.Series(kg[young_norm]).value_counts().to_dict())

hw, hs = Hh[:, RI["whole"]], Hh[:, RI["s_whole"]]
X = pd.DataFrame(index=ids)
X["laa950_a"] = laa_fixed(hw, -950); X["laa930_a"] = laa_fixed(hw, -930); X["laa910_a"] = laa_fixed(hw, -910)
X["p15_a"] = F.whole_p15.values
off = np.where(F.air_offset_ok.fillna(False).values.astype(bool), F.air_offset.values.astype(float), 0.0)
X["laa950_d"] = laa_fixed(hw, -950 + off); X["p15_d"] = X.p15_a - off
X["laa950_e"] = laa_fixed(hs, -950); X["p15_e"] = perc_h(hs, 0.15)


def kernel_threshold(h, ref_rows, base=-950):
    """per-kernel threshold T_k: the young-normal pooled distribution of kernel k reaches the pooled (all-kernel) young-normal
    fraction below `base`.  Kernel groups with < 20 young normals keep `base`."""
    hn = h / np.maximum(h.sum(1, keepdims=True), 1)
    pooled = hn[ref_rows].mean(0); p_ref = pooled[:base + 1100 + 1].sum()
    Tk = {}
    for k in np.unique(kg):
        r = ref_rows & (kg == k)
        if r.sum() < 20:
            Tk[k] = float(base); continue
        c = np.cumsum(hn[r].mean(0))
        j = int((c < p_ref).sum())          # first bin j with C >= p_ref -> fraction below HU(-1100 + j) ~ p_ref
        Tk[k] = float(H0 + j)
    return Tk, p_ref


Tk_a, pref_a = kernel_threshold(hw, young_norm)
Tk_e, pref_e = kernel_threshold(hs, young_norm)
X["laa950_c"] = laa_fixed(hw, np.array([Tk_a[k] for k in kg]))
X["laa950_ec"] = laa_fixed(hs, np.array([Tk_e[k] for k in kg]))
q15 = pd.Series(X.p15_a.values[young_norm]).groupby(kg[young_norm]).median(); q15_all = np.median(X.p15_a.values[young_norm])
q15e = pd.Series(X.p15_e.values[young_norm]).groupby(kg[young_norm]).median(); q15e_all = np.median(X.p15_e.values[young_norm])
nyn = pd.Series(kg[young_norm]).value_counts()
X["p15_c"] = X.p15_a - np.array([(q15[k] - q15_all) if nyn.get(k, 0) >= 20 else 0.0 for k in kg])
X["p15_ec"] = X.p15_e - np.array([(q15e[k] - q15e_all) if nyn.get(k, 0) >= 20 else 0.0 for k in kg])
thr = pd.DataFrame({"kgroup": list(Tk_a), "young_normal_n": [int(nyn.get(k, 0)) for k in Tk_a],
                    "T_k_raw": [Tk_a[k] for k in Tk_a], "T_k_smoothed": [Tk_e[k] for k in Tk_a],
                    "p15_shift_raw": [float(q15.get(k, np.nan) - q15_all) for k in Tk_a]})
thr.to_csv(T + "/kernel_thresholds_young_normal.csv", index=False)
log("p_ref raw", pref_a, "smoothed", pref_e); log(thr)


def kpct(col):
    """per-kernel percentile: mid-rank of the value within TRAIN rows of the same kernel group (label-free)."""
    out = np.full(N, np.nan); v = X[col].values
    for k in np.unique(kg):
        ref = np.sort(v[tr & (kg == k)])
        if len(ref) < 20:
            ref = np.sort(v[tr])
        m = kg == k
        out[m] = (np.searchsorted(ref, v[m], "left") + np.searchsorted(ref, v[m], "right")) / 2 / len(ref)
    return out


X["laa950_b"] = kpct("laa950_a"); X["p15_b"] = kpct("p15_a"); X["laa910_b"] = kpct("laa910_a")
X["laa950_eb"] = kpct("laa950_e")
# regional / cluster / QC features (raw)
for r in ["upper", "middle", "lower", "shell", "core", "LUL", "LLL", "RUL", "RML", "RLL"]:
    X[f"{r}_laa950"] = laa_fixed(Hh[:, RI[r]], -950)
    X[f"{r}_laa910"] = laa_fixed(Hh[:, RI[r]], -910)
    X[f"{r}_p15"] = perc_h(Hh[:, RI[r]], 0.15)
X["upper_minus_lower_laa950"] = X.upper_laa950 - X.lower_laa950
X["shell_minus_core_laa950"] = X.shell_laa950 - X.core_laa950
X["lobe_max_laa950"] = X[[f"{l}_laa950" for l in ["LUL", "LLL", "RUL", "RML", "RLL"]]].max(1)
X["upper_laa950_c"] = laa_fixed(Hh[:, RI["upper"]], np.array([Tk_a[k] for k in kg]))
for c in ["whole_mean", "whole_p50", "whole_sd", "whole_p05", "whole_p10", "whole_p90", "lung_ml", "lung_raw_ml",
          "cl950_n", "cl950_n_per_l", "cl950_n5mm", "cl950_n10mm", "cl950_frac10mm", "cl950_max_ml", "cl950_mean_ml", "cl950_D",
          "cl910_n5mm", "cl910_n10mm", "cl910_D", "cl910_frac10mm", "cl950s_n10mm", "cl950s_D", "cl950c_n10mm", "cl950c_D",
          "trach_med", "trach_core_med", "aorta_med", "air_offset"]:
    X[c] = pd.to_numeric(F[c], errors="coerce").values
X["cl950_n10mm_per_l"] = X.cl950_n10mm / (X.lung_ml / 1000)
X.to_csv(W + "/features_5mm.csv.gz")
log("feature matrix", X.shape)

# ------------------------------------------------------------------ 1. kernel confound at 5 mm
neg_tr = tr & (yD0 == 0)
VAR = [("a 原始", "laa950_a", "p15_a"), ("b 核內百分位", "laa950_b", "p15_b"), ("c 年輕正常者門檻", "laa950_c", "p15_c"),
       ("d 氣管空氣校正", "laa950_d", "p15_d"), ("e 平滑 σ1 mm", "laa950_e", "p15_e"), ("e+c", "laa950_ec", "p15_ec"),
       ("e+b", "laa950_eb", None)]
lab = tr & ~np.isnan(yD0)
rows = []
for nm, cl, cp in VAR:
    for feat in [cl, cp]:
        if feat is None:
            continue
        v = X[feat].values
        sgn = 1 if auroc(yD0[lab], v[lab]) >= 0.5 else -1
        r = {"變體": nm, "特徵": feat,
             "核ε²_年輕正常": eps2(v[young_norm], kg[young_norm]), "核ε²_全部陰性": eps2(v[neg_tr], kg[neg_tr]),
             "廠牌ε²_全部陰性": eps2(v[neg_tr], M.manu.values[neg_tr]),
             "原始切片厚度ε²_全部陰性": eps2(v[neg_tr], np.round(M.src_zsp.values[neg_tr], 2)),
             "銳利核AUROC_陰性內": auroc(M.kern_sharp.values[neg_tr].astype(float), sgn * v[neg_tr]),
             "D0 AUROC 整體": auroc(yD0[lab], sgn * v[lab]), "D0 AUROC 核內合併": within_auc(yD0[lab], sgn * v[lab], kg[lab]),
             "嚴重vs陰性 整體": auroc((sev[tr] == "嚴重").astype(float)[np.isin(sev[tr], ["嚴重", "陰性"])],
                                   (sgn * v[tr])[np.isin(sev[tr], ["嚴重", "陰性"])]),
             "嚴重vs陰性 核內": within_auc((sev[tr] == "嚴重").astype(float)[np.isin(sev[tr], ["嚴重", "陰性"])],
                                   (sgn * v[tr])[np.isin(sev[tr], ["嚴重", "陰性"])], kg[tr][np.isin(sev[tr], ["嚴重", "陰性"])])}
        rows.append(r)
KC = pd.DataFrame(rows)
KC.to_csv(T + "/kernel_confound_5mm.csv", index=False)
log("kernel confound\n", KC.round(3).to_string())
# per-kernel medians (young normals; all negatives; positives) of raw LAA-950 % and Perc15
pk = []
for k in ["YA", "Br40f", "Bl56f", "EA", "A", "Bl57d", "B", "其他"]:
    m = kg == k
    pk.append({"核": k, "銳利": bool(M.kern_sharp.values[m].mean() > 0.5), "廠牌": M.manu.values[m][0] if m.any() else "",
               "n_train": int((m & tr).sum()), "陽性率_train": float(np.nanmean(yD0[m & tr])),
               "年輕正常 n": int((m & young_norm).sum()),
               "年輕正常 LAA-950 中位 %": 100 * np.median(X.laa950_a.values[m & young_norm]) if (m & young_norm).any() else np.nan,
               "年輕正常 Perc15 中位": np.median(X.p15_a.values[m & young_norm]) if (m & young_norm).any() else np.nan,
               "全部陰性 LAA-950 中位 %": 100 * np.median(X.laa950_a.values[m & neg_tr]),
               "全部陰性 LAA-950(c) 中位 %": 100 * np.median(X.laa950_c.values[m & neg_tr]),
               "全部陰性 LAA-950(d) 中位 %": 100 * np.median(X.laa950_d.values[m & neg_tr]),
               "全部陰性 LAA-950(e) 中位 %": 100 * np.median(X.laa950_e.values[m & neg_tr]),
               "嚴重 LAA-950 中位 %": 100 * np.median(X.laa950_a.values[m & tr & (sev == "嚴重")]) if (m & tr & (sev == "嚴重")).any() else np.nan,
               "氣管空氣中位 HU(陰性)": np.nanmedian(X.trach_core_med.values[m & neg_tr]),
               "T_k(c)": Tk_a.get(k), "D0 AUROC LAA-950 核內": auroc(yD0[m & lab], X.laa950_a.values[m & lab])})
PK = pd.DataFrame(pk)
PK.to_csv(T + "/kernel_medians_5mm.csv", index=False)
log("per kernel\n", PK.round(3).to_string())

# ------------------------------------------------------------------ 2. single-feature table
FEATS = ["laa950_a", "laa950_b", "laa950_c", "laa950_d", "laa950_e", "laa950_ec", "laa950_eb", "laa930_a", "laa910_a", "laa910_b",
         "p15_a", "p15_b", "p15_c", "p15_d", "p15_e", "p15_ec", "whole_mean", "whole_p50", "whole_p05", "whole_sd", "lung_ml",
         "upper_laa950", "lower_laa950", "upper_laa950_c", "upper_minus_lower_laa950", "shell_laa950", "core_laa950",
         "shell_minus_core_laa950", "lobe_max_laa950", "upper_p15", "lower_p15",
         "cl950_n", "cl950_n5mm", "cl950_n10mm", "cl950_n10mm_per_l", "cl950_frac10mm", "cl950_max_ml", "cl950_D",
         "cl910_n10mm", "cl910_D", "cl950s_n10mm", "cl950c_n10mm", "trach_core_med", "aorta_med", "air_offset"]
grp_y = {"嚴重vs陰性": "嚴重", "輕微vs陰性": "輕微", "未寫程度vs陰性": "未寫程度"}
rows = []
for c in FEATS:
    v = X[c].values.astype(float)
    sgn = 1 if auroc(yD0[lab], v[lab]) >= 0.5 else -1
    s = sgn * v
    r = {"特徵": c, "方向": "+" if sgn > 0 else "−", "D0 train": auroc(yD0[lab], s[lab]),
         "D0 年齡配對": matched_auc(yD0[lab], s[lab], age[lab]), "D0 核內": within_auc(yD0[lab], s[lab], kg[lab])}
    for g, gv in grp_y.items():
        m = tr & np.isin(sev, [gv, "陰性"])
        r[g] = auroc((sev[m] == gv).astype(float), s[m])
        if g == "嚴重vs陰性":
            r["嚴重 年齡配對"] = matched_auc((sev[m] == gv).astype(float), s[m], age[m])
            r["嚴重 核內"] = within_auc((sev[m] == gv).astype(float), s[m], kg[m])
    md_ = dv & ~np.isnan(yD0)
    r["D0 dev"] = auroc(yD0[md_], s[md_])
    m = dv & np.isin(sev, ["嚴重", "陰性"]); r["嚴重vs陰性 dev"] = auroc((sev[m] == "嚴重").astype(float), s[m])
    r["缺值"] = int(np.isnan(v).sum())
    rows.append(r)
SF = pd.DataFrame(rows)
SF.to_csv(T + "/single_feature_auroc_5mm.csv", index=False)
log("single features\n", SF.round(3).to_string())
# CIs for headline single features
pid = M.patient_id.values
Wtr = boot_counts(pid[lab], NB, 0)
msv = tr & np.isin(sev, ["嚴重", "陰性"]); Wsv = boot_counts(pid[msv], NB, 1)
rows = []
for c in ["laa950_a", "laa950_b", "laa950_c", "laa950_d", "laa950_e", "p15_a", "p15_c", "cl950_n10mm", "laa910_a"]:
    v = X[c].values.astype(float); sgn = 1 if auroc(yD0[lab], v[lab]) >= 0.5 else -1
    a = auroc(yD0[lab], sgn * v[lab]); lo, hi = ci(yD0[lab], sgn * v[lab], Wtr)
    ys = (sev[msv] == "嚴重").astype(float); a2 = auroc(ys, sgn * v[msv]); lo2, hi2 = ci(ys, sgn * v[msv], Wsv)
    rows.append({"特徵": c, "D0": a, "D0 lo": lo, "D0 hi": hi, "嚴重vs陰性": a2, "嚴重 lo": lo2, "嚴重 hi": hi2})
pd.DataFrame(rows).to_csv(T + "/single_feature_ci_5mm.csv", index=False)
log("CIs done")

# ------------------------------------------------------------------ 3. LAA by severity group
rows = []
for spl, msk in (("train", tr), ("dev", dv)):
    for g in ["陰性", "輕微", "未寫程度", "嚴重"]:
        m = msk & (sev == g)
        q = lambda v: np.nanpercentile(v[m], [25, 50, 75]) if m.any() else np.full(3, np.nan)
        b, a, c_, p = q(100 * X.laa950_b.values), q(100 * X.laa950_a.values), q(100 * X.laa950_c.values), q(X.p15_a.values)
        n10 = q(X.cl950_n10mm.values); eb = q(100 * X.laa950_eb.values); ec = q(100 * X.laa950_ec.values)
        rows.append({"split": spl, "組別": g, "n": int(m.sum()), "年齡中位": float(np.nanmedian(age[m])),
                     "核內百分位LAA 中位": b[1], "核內百分位LAA IQR": f"{b[0]:.0f}–{b[2]:.0f}",
                     "LAA-950 % 中位": a[1], "LAA-950 % IQR": f"{a[0]:.2f}–{a[2]:.2f}",
                     "LAA(c) % 中位": c_[1], "平滑核內百分位LAA(e+b) 中位": eb[1], "e+b IQR": f"{eb[0]:.0f}–{eb[2]:.0f}",
                     "LAA(e+c) % 中位": ec[1], "LAA(e+c) IQR": f"{ec[0]:.3f}–{ec[2]:.3f}", "Perc15 中位": p[1], "Perc15 IQR": f"{p[0]:.0f}–{p[2]:.0f}",
                     "≥1 cm 低密度簇 中位": n10[1], "≥1 cm 簇 IQR": f"{n10[0]:.0f}–{n10[2]:.0f}",
                     "s5 中位": float(np.median(M.s5.values[m]))})
SG = pd.DataFrame(rows)
SG.to_csv(T + "/laa_by_severity_5mm.csv", index=False)
log("by severity\n", SG.round(3).to_string())

# ------------------------------------------------------------------ 4. quant GBM (+ fusion with the 5 mm score)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

QCOLS = [c for c in X.columns if not c.endswith(("_b", "_eb"))]          # within-kernel ranks are label-free but fold-leaky -> left out
Q = X[QCOLS].copy()
Q["kgroup"] = pd.Categorical(M.kgroup.values).codes; Q["manu"] = pd.Categorical(M.manu.values).codes
QA = Q.copy(); QA["age"] = age; QA["sexM"] = (M.sex.values == "M").astype(float); QA.loc[M.sex.isna().values, "sexM"] = np.nan
cat = np.array([c in ("kgroup", "manu") for c in Q.columns])
cat_a = np.array([c in ("kgroup", "manu") for c in QA.columns])
fold = M.fold.values.astype(int)
P = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, early_stopping=False,
         random_state=0)


def gbm_oof(Xm, y, rows_tr, rows_dv, catm):
    oof = np.full(N, np.nan); dev = np.full(N, np.nan)
    for k in range(5):
        fit = rows_tr & (fold != k); pr = rows_tr & (fold == k)
        m = HistGradientBoostingClassifier(categorical_features=catm, **P).fit(Xm.values[fit], y[fit])
        oof[pr] = m.predict_proba(Xm.values[pr])[:, 1]
    m = HistGradientBoostingClassifier(categorical_features=catm, **P).fit(Xm.values[rows_tr], y[rows_tr])
    dev[rows_dv] = m.predict_proba(Xm.values[rows_dv])[:, 1]
    return oof, dev, m


def fuse(cols, y, rows_tr, rows_dv):
    Z = np.column_stack([logit(c) for c in cols])
    oof = np.full(N, np.nan); dev = np.full(N, np.nan)
    for k in range(5):
        fit = rows_tr & (fold != k); pr = rows_tr & (fold == k)
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(Z[fit], y[fit]); oof[pr] = lr.predict_proba(Z[pr])[:, 1]
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(Z[rows_tr], y[rows_tr]); dev[rows_dv] = lr.predict_proba(Z[rows_dv])[:, 1]
    return oof, dev, lr.coef_[0]


labD = ~np.isnan(yD0)
trD, dvD = tr & labD, dv & labD
yS = np.where(sev == "嚴重", 1.0, np.where(sev == "陰性", 0.0, np.nan))
labS = ~np.isnan(yS); trS, dvS = tr & labS, dv & labS
yDf, ySf = np.nan_to_num(yD0), np.nan_to_num(yS)
log("GBM D0 ...")
gq_o, gq_d, gq_m = gbm_oof(Q, yDf, trD, dvD, cat)
gqa_o, gqa_d, _ = gbm_oof(QA, yDf, trD, dvD, cat_a)
log("GBM sev ...")
gs_o, gs_d, _ = gbm_oof(Q, ySf, trS, dvS, cat)
s5 = M.s5.values.astype(float)
# one column per model: train rows = 5-fold OOF, dev rows = full-train refit
gq_all = np.where(dv, gq_d, gq_o); gs_all = np.where(dv, gs_d, gs_o); gqa_all = np.where(dv, gqa_d, gqa_o)
fD_o, fD_d, cD = fuse([s5, gq_all], yDf, trD, dvD)
fS_o, fS_d, cS = fuse([s5, gs_all], ySf, trS, dvS)
fDa_o, fDa_d, _ = fuse([s5, gqa_all], yDf, trD, dvD)
fD_all = np.where(dv, fD_d, fD_o); fS_all = np.where(dv, fS_d, fS_o); fDa_all = np.where(dv, fDa_d, fDa_o)
log("fusion coef D0", cD, "sev", cS)
np.save(W + "/gbm_fusion_scores.npy", np.column_stack([gq_all, gqa_all, gs_all, fD_all, fDa_all, fS_all]))
pd.DataFrame({"gbm_q": gq_all, "gbm_q_age": gqa_all, "gbm_sev": gs_all, "fusion_D0": fD_all, "fusion_D0_age": fDa_all,
              "fusion_sev": fS_all, "s5": s5, "split": M.split.values}, index=ids).to_csv(W + "/gbm_fusion_scores.csv.gz")

Wd = boot_counts(pid[trD], NB, 0); Wdd = boot_counts(pid[dvD], NB, 2)
Ws = boot_counts(pid[trS], NB, 1); Wsd = boot_counts(pid[dvS], NB, 3)
rows = []
for task, y, mt, md_, Wt, Wv, cands in (
        ("D0 肺氣腫 有/無", yD0, trD, dvD, Wd, Wdd,
         [("s5 (opt6 final 5 mm)", s5), ("GBM 定量", gq_all), ("GBM 定量+年齡性別", gqa_all), ("融合 s5+GBM", fD_all),
          ("融合 s5+GBM(含年齡)", fDa_all)]),
        ("嚴重 vs 陰性", yS, trS, dvS, Ws, Wsd,
         [("s5 (opt6 final 5 mm)", s5), ("GBM 定量 (D0 訓練)", gq_all), ("GBM 定量 (嚴重 訓練)", gs_all), ("融合 D0 版", fD_all),
          ("融合 嚴重版", fS_all)])):
    for nm, s in cands:
        a = auroc(y[mt], s[mt]); lo, hi = ci(y[mt], s[mt], Wt)
        r = {"任務": task, "模型": nm, "陽/陰 train": f"{int(np.nansum(y[mt]))}/{int((y[mt] == 0).sum())}",
             "OOF AUROC": a, "OOF lo": lo, "OOF hi": hi, "OOF 年齡配對": matched_auc(y[mt], s[mt], age[mt]),
             "OOF 核內": within_auc(y[mt], s[mt], kg[mt])}
        if not nm.startswith("s5"):
            d = auroc(y[mt], s[mt]) - auroc(y[mt], s5[mt]); dlo, dhi = dci(y[mt], s[mt], s5[mt], Wt)
            r.update({"Δ vs s5 OOF": d, "Δ lo": dlo, "Δ hi": dhi})
        r["陽/陰 dev"] = f"{int(np.nansum(y[md_]))}/{int((y[md_] == 0).sum())}"
        a = auroc(y[md_], s[md_]); lo, hi = ci(y[md_], s[md_], Wv)
        r.update({"dev AUROC": a, "dev lo": lo, "dev hi": hi})
        if not nm.startswith("s5"):
            r["Δ vs s5 dev"] = auroc(y[md_], s[md_]) - auroc(y[md_], s5[md_]); dlo, dhi = dci(y[md_], s[md_], s5[md_], Wv)
            r.update({"Δdev lo": dlo, "Δdev hi": dhi})
        rows.append(r)
GF = pd.DataFrame(rows)
GF.to_csv(T + "/gbm_fusion_5mm.csv", index=False)
log("GBM / fusion\n", GF.round(3).to_string())
# fusion gains within severity groups (D0 fusion) for 輕微 / 未寫程度 vs 陰性
rows = []
for g in ["嚴重", "輕微", "未寫程度"]:
    for spl, msk in (("train OOF", tr), ("dev", dv)):
        m = msk & np.isin(sev, [g, "陰性"]); yy = (sev[m] == g).astype(float)
        rows.append({"組別 vs 陰性": g, "split": spl, "n 陽": int(yy.sum()), "s5": auroc(yy, s5[m]), "GBM 定量": auroc(yy, gq_all[m]),
                     "融合 D0 版": auroc(yy, fD_all[m]), "Δ 融合−s5": auroc(yy, fD_all[m]) - auroc(yy, s5[m]),
                     "LAA-950(c)": auroc(yy, X.laa950_c.values[m]), "LAA-950(e+c)": auroc(yy, X.laa950_ec.values[m])})
pd.DataFrame(rows).to_csv(T + "/fusion_by_severity_5mm.csv", index=False)
log(pd.DataFrame(rows).round(3).to_string())
# GBM importances (permutation on train OOF is costly; use the dev-refit model's split-gain proxy = permutation on dev, 3 repeats)
from sklearn.inspection import permutation_importance
pi = permutation_importance(gq_m, Q.values[dvD], yDf[dvD], scoring="roc_auc", n_repeats=3, random_state=0, n_jobs=1)
imp = pd.DataFrame({"feature": Q.columns, "perm_auc_drop_dev": pi.importances_mean}).sort_values("perm_auc_drop_dev", ascending=False)
imp.to_csv(T + "/gbm_importance_dev.csv", index=False)
log(imp.head(15).to_string())

# ------------------------------------------------------------------ 5. undiagnosed-emphysema check (descriptive)
UCOL = "laa950_ec"                                     # best harmonised single feature (smoothed + young-normal kernel threshold)
yn_c = X[UCOL].values[young_norm]
p95 = pd.Series(yn_c).groupby(kg[young_norm]).quantile(0.95); p95_all = np.quantile(yn_c, 0.95)
thr95 = np.array([p95[k] if nyn.get(k, 0) >= 20 else p95_all for k in kg])
mild_med = np.median(X[UCOL].values[tr & (sev == "輕微")])
sev_med = np.median(X[UCOL].values[tr & (sev == "嚴重")])
hi95 = X[UCOL].values > thr95; himild = X[UCOL].values > mild_med; hisev = X[UCOL].values > sev_med
rows = []
for nm, m in (("unmentioned ≥50 歲", (M.neg_type.values == "unmentioned") & (age >= 50)),
              ("整體正常句 ≥50 歲", (M.neg_type.values == "absent_整體正常句") & (age >= 50)),
              ("unmentioned <50 歲", (M.neg_type.values == "unmentioned") & (age < 50)),
              ("陽性 輕微", sev == "輕微"), ("陽性 未寫程度", sev == "未寫程度"), ("陽性 嚴重", sev == "嚴重")):
    rows.append({"群": nm, "n": int(m.sum()), "年齡中位": float(np.nanmedian(age[m])),
                 "LAA(e+c) > 年輕正常同核 p95 %": 100 * hi95[m].mean(), "LAA(e+c) > 輕微組中位 %": 100 * himild[m].mean(),
                 "LAA(e+c) > 嚴重組中位 %": 100 * hisev[m].mean(), "≥1 cm 簇 ≥5 個 %": 100 * (X.cl950_n10mm.values[m] >= 5).mean(),
                 "s5 中位": float(np.median(s5[m])),
                 "s5 中位（LAA(e+c)>嚴重中位者）": float(np.median(s5[m & hisev])) if (m & hisev).any() else np.nan})
UD = pd.DataFrame(rows)
UD.to_csv(T + "/undiagnosed_check_5mm.csv", index=False)
log("undiagnosed\n", UD.round(3).to_string())
um = (M.neg_type.values == "unmentioned") & (age >= 50) & hisev
pd.DataFrame({"split": M.split.values[um], "age": age[um], "kgroup": kg[um], "laa950_a_pct": 100 * X.laa950_a.values[um],
              "laa950_c_pct": 100 * X.laa950_c.values[um], "laa950_ec_pct": 100 * X.laa950_ec.values[um], "p15": X.p15_a.values[um], "cl950_n10mm": X.cl950_n10mm.values[um],
              "s5": s5[um]}, index=np.array(ids)[um]).sort_values("laa950_ec_pct", ascending=False).to_csv(T + "/undiagnosed_high_laa_list.csv")
json.dump({"n": N, "train": int(tr.sum()), "dev": int(dv.sum()), "young_normals": int(young_norm.sum()), "p_ref_raw": pref_a,
           "p_ref_smoothed": pref_e, "thr95_by_kernel": p95.to_dict(), "undiag_feature": UCOL, "mild_median": mild_med, "severe_median": sev_med,
           "fusion_coef_D0": cD.tolist(), "fusion_coef_sev": cS.tolist(), "minutes": (time.time() - t00) / 60},
          open(T + "/run_summary.json", "w"), ensure_ascii=False, indent=1)
log("done")
