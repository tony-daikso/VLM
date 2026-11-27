"""neg_quant: do unmentioned negatives in each lung-comorbidity group LOOK like 支氣管周圍增厚 positives or like clean negatives
on the existing image-quant features (airway + density, nodule_feats 7,402-case subset; full extraction was stopped 11-16)?

Read-only inputs: ../work/master.pkl (labels, age, sex, kernel, neg_type, comorbidity labels, current score s),
../../fibrosis_analysis/work/quant_raw.pkl (quant features), ../work/quant_scores.pkl (qg = airway+density GBM score:
train 5-fold OOF, dev = full-train model).  No labels changed, no model trained (only per-kernel OLS age/sex normalisation
fitted on clean negatives), no images read, test_locked never opened.

Steps
 1. groups: positives, clean negatives (y=0 and no other lung finding), unmentioned negatives per comorbidity
 2. z-scores vs a clean-negative reference (per kernel: OLS on age, age^2, sex; robust residual scale; clean train cases
    cross-fitted by fold) -> per group: median z, share >= positives' median z ("像陽性比例"), mixture estimate,
    age-matched AUROC vs clean and vs positives
 3. within comorbidity: positives with c vs unmentioned negatives with c (AUROC, age-matched, age + #other-lung-finding
    matched, patient bootstrap CI)
Writes neg_quant/tables/nq_*.csv, neg_quant/work_nq.pkl (z-scores)."""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/src")
from pt_common import *

NQ = FA + "/neg_quant"
T = NQ + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
Q = pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl")
S = pd.read_pickle(FA + "/work/quant_scores.pkl")
assert not M.index.str.startswith("test").any() and not Q.index.str.startswith("test").any()
idx = Q.index[Q.index.isin(M.index)]
D = M.loc[idx].copy()
D = D[D.y.notna() & D.age.notna()]
D["qg"] = S.qg.reindex(D.index)
D = D[D.qg.notna()]
print("cases", len(D), D.split.value_counts().to_dict(), "pos", int(D.y.sum()), flush=True)

# ---------------- features (transformed) ----------------
eps = 1e-6
X = pd.DataFrame(index=D.index)
LOG = ["a_aw_end_n", "a_aw_end_shell30_n", "a_aw_end_shell20_n", "a_aw_skel_n", "a_aw_branch_n", "a_awwall_inlung_ml",
       "a_awwall_shell30_ml", "a_aw_inlung_ml", "a_ba_in_gt1_n_all"]
for c in LOG:
    X["log_" + c] = np.log1p(Q.loc[D.index, c])
q = Q.loc[D.index]
X["r_end_per_L"] = q.a_aw_end_n / (q.d_lung_vol_ml / 1000 + eps)
X["r_end_shell30_per_L"] = q.a_aw_end_shell30_n / (q.a_shell30_ml / 1000 + eps)
X["r_awwall_lung"] = q.a_awwall_inlung_ml / (q.d_lung_vol_ml + eps) * 1000
X["r_awwall_aw_inlung"] = q.a_awwall_inlung_ml / (q.a_aw_inlung_ml + eps)
RAW = ["a_aw_wt_med_all", "a_aw_wt_p90_all", "a_aw_wt_p90_p30", "a_aw_wtr_med_all", "a_aw_dlum_med_all", "a_ba_in_gt1_all",
       "a_ring1_hu", "a_ring2_hu", "a_ring1_p75", "a_wall_hu",
       "d_lung_laa950", "d_lung_laa856", "d_lung_p15", "d_lung_mean", "d_lung_sd", "d_lung_haa", "d_lung_vol_ml",
       "d_lower_laa950", "d_lower_mean"]
for c in RAW:
    X[c] = q[c]
X["qg"] = logit(D.qg.values)
X["s_current"] = logit(D.s.values)
X = X.replace([np.inf, -np.inf], np.nan)
FEATS = [c for c in X.columns if c not in ("qg", "s_current")]
ZH_F = {"log_a_aw_end_n": "末梢氣道數(log)", "log_a_aw_end_shell30_n": "周邊30mm末梢數(log)", "log_a_aw_end_shell20_n": "周邊20mm末梢數(log)",
        "log_a_aw_skel_n": "氣道骨架長(log)", "log_a_aw_branch_n": "分支點數(log)", "log_a_awwall_inlung_ml": "肺內氣道壁體積(log)",
        "log_a_awwall_shell30_ml": "周邊30mm氣道壁體積(log)", "log_a_aw_inlung_ml": "肺內氣道腔體積(log)", "log_a_ba_in_gt1_n_all": "BA比>1點數(log)",
        "r_end_per_L": "末梢數/肺L", "r_end_shell30_per_L": "周邊末梢數/殼L", "r_awwall_lung": "氣道壁/肺體積‰", "r_awwall_aw_inlung": "氣道壁/腔體積",
        "a_aw_wt_med_all": "壁厚中位", "a_aw_wt_p90_all": "壁厚p90", "a_aw_wt_p90_p30": "周邊壁厚p90", "a_aw_wtr_med_all": "壁厚比中位",
        "a_aw_dlum_med_all": "腔徑中位", "a_ba_in_gt1_all": "BA比>1比例", "a_ring1_hu": "支氣管周圍環1 HU", "a_ring2_hu": "支氣管周圍環2 HU",
        "a_ring1_p75": "環1 HU p75", "a_wall_hu": "氣道壁 HU", "d_lung_laa950": "LAA-950", "d_lung_laa856": "LAA-856",
        "d_lung_p15": "肺HU p15", "d_lung_mean": "肺平均HU", "d_lung_sd": "肺HU SD", "d_lung_haa": "高衰減比例", "d_lung_vol_ml": "肺體積",
        "d_lower_laa950": "下肺LAA-950", "d_lower_mean": "下肺平均HU", "qg": "氣道＋密度 GBM 分數", "s_current": "現行影像模型分數",
        "AWC": "氣道合成 z（預先指定）"}

# ---------------- groups ----------------
OTH = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]
D["n_oth"] = D[["y_" + f for f in OTH]].fillna(0).sum(1)
iso = D.n_oth == 0
neg = D.y == 0
pos = D.y == 1
un = neg & (D.neg_type == "unmentioned")
D["kgrp"] = D.kernel.where(D.kernel.isin(["YA", "Br40f", "Bl56f", "EA", "A", "Bl57d", "B"]), "other")
D["male"] = (D.sex.astype(str).str.upper().str[0] == "M").astype(float)
clean = neg & iso
COM = [("肺氣腫", lambda d: d.y_emphysema == 1), ("支氣管擴張", lambda d: d.y_bronchiectasis == 1),
       ("樹芽／細支氣管炎字眼", lambda d: d.c_tib_any.fillna(False).astype(bool) | d.c_bronchitis_any.fillna(False).astype(bool)),
       ("馬賽克衰減", lambda d: d.y_mosaic_attenuation_pattern == 1), ("小葉間隔增厚", lambda d: d.y_interlobular_septal_thickening == 1),
       ("肺浸潤", lambda d: d.y_lung_opacity == 1), ("實質化", lambda d: d.y_consolidation == 1), ("肺塌陷", lambda d: d.y_atelectasis == 1),
       ("纖維化後遺症", lambda d: d.y_pulmonary_fibrotic_sequela == 1), ("肺結節", lambda d: d.y_lung_nodule == 1)]
GROUPS = [("陽性（全部）", pos), ("乾淨陰性（無其他肺病）", clean), ("　其中 absent 整體正常句", clean & D.neg_type.astype(str).str.startswith("absent")),
          ("　其中 unmentioned", clean & (D.neg_type == "unmentioned")), ("unmentioned 有任一肺共病", un & ~iso)]
GROUPS += [("unmentioned＋" + nm, un & f(D).fillna(False).astype(bool)) for nm, f in COM]
GROUPS += [("unmentioned＋僅" + nm + "（單一共病）", un & f(D).fillna(False).astype(bool) & (D.n_oth == 1)) for nm, f in COM
           if nm != "樹芽／細支氣管炎字眼"]
print({g: int(m.sum()) for g, m in GROUPS}, flush=True)
print("clean per kernel (train)", D[clean & (D.split == "train")].kgrp.value_counts().to_dict(), flush=True)

# ---------------- z-scores vs clean reference (kernel x age, age^2, sex) ----------------
ref = clean & (D.split == "train")
A0 = 50.0


def design(d):
    a = (d.age.values - A0) / 10
    return np.c_[np.ones(len(d)), a, a ** 2, d.male.fillna(.5).values]


def fit_scale(xr, Xr):
    ok = ~np.isnan(xr)
    b = np.linalg.lstsq(Xr[ok], xr[ok], rcond=None)[0]
    r = xr[ok] - Xr[ok] @ b
    s = 1.4826 * np.median(np.abs(r - np.median(r)))
    if not np.isfinite(s) or s < 1e-9:
        s = r.std()
    return b, max(s, 1e-9)


KMIN = 100
kref = D[ref].kgrp.value_counts()
D["kfit"] = D.kgrp.where(D.kgrp.map(kref).fillna(0) >= KMIN, "pooled")
Z = pd.DataFrame(index=D.index, columns=FEATS + ["qg", "s_current"], dtype=float)
for c in FEATS + ["qg", "s_current"]:
    x = X[c].values
    for k, g in D.groupby("kfit"):
        ii = D.index.get_indexer(g.index)
        if k == "pooled":
            rk = ref & (D.kfit == "pooled")
        else:
            rk = ref & (D.kgrp == k)
        Xr_d = D[rk]; xr = X.loc[Xr_d.index, c].values
        b, s = fit_scale(xr, design(Xr_d))
        z = (x[ii] - design(g) @ b) / s
        # cross-fit the clean train reference cases
        for f in sorted(Xr_d.fold.dropna().unique()):
            inf = rk & (D.fold == f)
            if inf.sum() == 0:
                continue
            o = rk & (D.fold != f)
            bf, sf = fit_scale(X.loc[o, c].values, design(D[o]))
            jj = D.index.get_indexer(D.index[inf])
            Z.iloc[jj, Z.columns.get_loc(c)] = (x[jj] - design(D[inf]) @ bf) / sf
            # remove from the generic assignment below
            ii = np.setdiff1d(ii, jj); z = (x[ii] - design(D.iloc[ii]) @ b) / s
        Z.iloc[ii, Z.columns.get_loc(c)] = z
# direction: sign of (median z positives - median z clean) on train
SG = {}
for c in Z.columns:
    tr = D.split == "train"
    SG[c] = 1.0 if np.nanmedian(Z.loc[pos & tr, c]) >= np.nanmedian(Z.loc[clean & tr, c]) else -1.0
SG["qg"] = SG["s_current"] = 1.0
ZS = Z * pd.Series(SG)
AWC_F = ["log_a_aw_end_n", "log_a_aw_end_shell30_n", "log_a_awwall_inlung_ml", "log_a_aw_skel_n"]
ZS["AWC"] = ZS[AWC_F].mean(1)
# AWC in z units of clean (re-standardise by clean robust scale, cross-fitted part already in components)
cz = ZS.loc[clean, "AWC"]
ZS["AWC"] = (ZS["AWC"] - cz.median()) / (1.4826 * np.median(np.abs(cz - cz.median())))
print("sign", {k: v for k, v in SG.items()}, flush=True)
print("clean z check (median, robust sd):", {c: (round(float(ZS.loc[clean, c].median()), 3),
      round(float(1.4826 * (ZS.loc[clean, c] - ZS.loc[clean, c].median()).abs().median()), 3)) for c in ["qg", "AWC", "log_a_aw_end_n"]})
pd.concat([D[["split", "fold", "age", "male", "kgrp", "y", "neg_type", "n_oth"]], ZS.add_prefix("z_"), X.add_prefix("x_")], axis=1).to_pickle(NQ + "/work_nq.pkl")

# ---------------- step 2: group table ----------------
KEYS = ["qg", "AWC", "s_current"] + FEATS
pmed = {c: np.nanmedian(ZS.loc[pos, c]) for c in KEYS}
cl_share = {c: np.nanmean(ZS.loc[clean, c] >= pmed[c]) for c in KEYS}
cl_p90 = {c: np.nanpercentile(ZS.loc[clean, c], 90) for c in KEYS}
raw_thr = np.median(D.loc[pos, "qg"])


def pair_auc(a, b, c, matched=True):
    """AUROC (group a scored higher than group b) on signed z; age-matched (+-2 y) if matched."""
    ya = np.r_[np.ones(a.sum()), np.zeros(b.sum())]
    sa = np.r_[ZS.loc[a, c].values, ZS.loc[b, c].values]
    if not matched:
        return auroc(ya, sa)
    ag = np.r_[D.loc[a, "age"].values, D.loc[b, "age"].values]
    return matched_auc(ya, sa, ag)


rows, long = [], []
for nm, m in GROUPS:
    g = D[m]
    r = {"組": nm, "n": int(m.sum()), "n_train": int((m & (D.split == "train")).sum()), "年齡中位": g.age.median(),
         "男性%": 100 * g.male.mean(), "其他肺病數中位": g.n_oth.median(),
         "未校正：GBM分數≥陽性中位 %": 100 * (g.qg >= raw_thr).mean()}
    for c, tag in [("qg", "GBM"), ("AWC", "氣道合成")]:
        v = ZS.loc[m, c]
        sh = np.nanmean(v >= pmed[c])
        r[f"{tag} z中位"] = np.nanmedian(v)
        r[f"{tag} 像陽性比例%"] = 100 * sh
        r[f"{tag} 混合估計%"] = 100 * float(np.clip((sh - cl_share[c]) / (.5 - cl_share[c]), 0, 1))
        r[f"{tag} >乾淨p90 %"] = 100 * np.nanmean(v > cl_p90[c])
        if m.sum() >= 20 and nm != "乾淨陰性（無其他肺病）":
            r[f"{tag} AUROC對乾淨(年齡配對)"] = pair_auc(m & ~clean, clean, c) if not nm.startswith("　") else np.nan
        if m.sum() >= 20 and nm != "陽性（全部）":
            r[f"{tag} AUROC陽性對本組(年齡配對)"] = pair_auc(pos, m & ~pos, c)
    rows.append(r)
    for c in KEYS:
        v = ZS.loc[m, c]
        long.append({"組": nm, "特徵": c, "中文": ZH_F.get(c, c), "方向": "高→陽性" if SG.get(c, 1) > 0 else "低→陽性", "n": int(m.sum()),
                     "z中位(帶號)": np.nanmedian(v), "像陽性比例%": 100 * np.nanmean(v >= pmed[c]),
                     "混合估計%": 100 * float(np.clip((np.nanmean(v >= pmed[c]) - cl_share[c]) / (.5 - cl_share[c]), 0, 1)),
                     "AUROC對乾淨(年齡配對)": pair_auc(m & ~clean, clean, c) if (m.sum() >= 20 and "乾淨" not in nm and not nm.startswith("　")) else np.nan,
                     "AUROC陽性對本組(年齡配對)": pair_auc(pos, m & ~pos, c) if (m.sum() >= 20 and nm != "陽性（全部）") else np.nan})
G = pd.DataFrame(rows)
G.to_csv(T + "nq_groups_main.csv", index=False)
GL = pd.DataFrame(long)
GL.to_csv(T + "nq_groups_by_feature.csv", index=False)
print(G.round(3).to_string(), flush=True)

# feature screen: which features separate positives from clean at all (age-matched AUROC on z) -> context for step 2/3
fs = []
for c in KEYS:
    fs.append({"特徵": c, "中文": ZH_F.get(c, c), "方向": "高→陽性" if SG.get(c, 1) > 0 else "低→陽性",
               "陽性對乾淨 AUROC(年齡配對,z)": pair_auc(pos, clean, c),
               "陽性對全部陰性 AUROC(年齡配對,z)": pair_auc(pos, neg, c),
               "陽性對 unmentioned有共病 AUROC(年齡配對,z)": pair_auc(pos, un & ~iso, c),
               "唯一值數": int(X[c].nunique()) if c in X else np.nan})
FS = pd.DataFrame(fs).sort_values("陽性對乾淨 AUROC(年齡配對,z)", ascending=False)
FS.to_csv(T + "nq_feature_screen.csv", index=False)
print(FS.round(3).to_string(), flush=True)

# ---------------- step 3: within-comorbidity positives vs unmentioned negatives ----------------
rng = np.random.default_rng(0)
B = 300


def matched2(y, s, age, k, tol=AGE_TOL):
    """age (+-tol) AND exact #other-lung-finding (capped 3) matched AUROC."""
    y = np.asarray(y); s = np.asarray(s, float); age = np.asarray(age, float); k = np.minimum(np.asarray(k), 3)
    ok = ~np.isnan(s)
    y, s, age, k = y[ok], s[ok], age[ok], k[ok]
    P, N = np.where(y == 1)[0], np.where(y == 0)[0]
    near = (np.abs(age[P][:, None] - age[N][None]) <= tol) & (k[P][:, None] == k[N][None])
    d = s[P][:, None] - s[N][None]
    den = near.sum()
    return (((d > 0) & near).sum() + .5 * ((d == 0) & near).sum()) / den if den else np.nan


def boot(a_idx, b_idx, c, fn):
    pa, pb = D.loc[a_idx, "patient_id"].values, D.loc[b_idx, "patient_id"].values
    ua, ub = np.unique(pa), np.unique(pb)
    ia = {u: np.where(pa == u)[0] for u in ua}; ib = {u: np.where(pb == u)[0] for u in ub}
    out = []
    for _ in range(B):
        sa = np.concatenate([ia[u] for u in rng.choice(ua, len(ua))])
        sb = np.concatenate([ib[u] for u in rng.choice(ub, len(ub))])
        out.append(fn(a_idx[sa], b_idx[sb], c))
    return np.nanpercentile(out, [2.5, 97.5])


def f_age(a, b, c):
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    return matched_auc(y, np.r_[ZS.loc[a, c].values, ZS.loc[b, c].values], np.r_[D.loc[a, "age"].values, D.loc[b, "age"].values])


rows3, long3 = [], []
bench = {c: pair_auc(pos, clean, c) for c in ["qg", "AWC", "s_current"]}
for nm, f in COM:
    cm = f(D).fillna(False).astype(bool)
    Pc, Nc = D.index[pos & cm], D.index[un & cm]
    if len(Pc) < 15 or len(Nc) < 15:
        rows3.append({"共病": nm, "n陽性": len(Pc), "n unmentioned陰性": len(Nc)}); continue
    y = np.r_[np.ones(len(Pc)), np.zeros(len(Nc))]
    ag = np.r_[D.loc[Pc, "age"].values, D.loc[Nc, "age"].values]
    ko = np.r_[D.loc[Pc, "n_oth"].values, D.loc[Nc, "n_oth"].values]
    r = {"共病": nm, "n陽性": len(Pc), "n unmentioned陰性": len(Nc), "陽性年齡中位": D.loc[Pc, "age"].median(),
         "陰性年齡中位": D.loc[Nc, "age"].median(), "陽性其他肺病數中位": D.loc[Pc, "n_oth"].median(), "陰性其他肺病數中位": D.loc[Nc, "n_oth"].median()}
    for c, tag in [("qg", "GBM"), ("AWC", "氣道合成"), ("s_current", "現行模型")]:
        s_ = np.r_[ZS.loc[Pc, c].values, ZS.loc[Nc, c].values]
        r[f"{tag} AUROC"] = auroc(y, s_)
        r[f"{tag} 年齡配對"] = matched_auc(y, s_, ag)
        lo, hi = boot(Pc, Nc, c, f_age)
        r[f"{tag} 年齡配對 95%CI"] = f"{lo:.3f}–{hi:.3f}"
        r[f"{tag} 年齡＋共病數配對"] = matched2(y, s_, ag, ko)
        r[f"{tag} 陽性對乾淨基準(年齡配對)"] = bench[c]
        r[f"{tag} 可分性比"] = (r[f"{tag} 年齡配對"] - .5) / (bench[c] - .5)
    rows3.append(r)
    for c in KEYS:
        s_ = np.r_[ZS.loc[Pc, c].values, ZS.loc[Nc, c].values]
        long3.append({"共病": nm, "特徵": c, "中文": ZH_F.get(c, c), "AUROC(陽性高)": auroc(y, s_), "年齡配對": matched_auc(y, s_, ag),
                      "年齡＋共病數配對": matched2(y, s_, ag, ko), "陽性z中位": np.nanmedian(ZS.loc[Pc, c]), "陰性z中位": np.nanmedian(ZS.loc[Nc, c])})
W = pd.DataFrame(rows3)
W.to_csv(T + "nq_within_comorbid.csv", index=False)
WL = pd.DataFrame(long3)
WL.to_csv(T + "nq_within_comorbid_by_feature.csv", index=False)
print(W.round(3).to_string(), flush=True)
top = WL[WL.特徵.isin(FEATS)].copy()
top["d"] = (top["年齡配對"] - .5).abs()
print(top.sort_values("d", ascending=False).groupby("共病").head(4).round(3).to_string(), flush=True)

# within-comorbid: are the c-positives simply more severe on the comorbidity's own marker?
SEVM = {"肺氣腫": "d_lung_laa950", "支氣管擴張": "log_a_ba_in_gt1_n_all", "馬賽克衰減": "d_lung_sd", "小葉間隔增厚": "d_lung_haa",
        "肺浸潤": "d_lung_haa", "實質化": "d_lung_haa", "肺塌陷": "d_lower_mean", "纖維化後遺症": "d_lung_haa", "肺結節": "d_lung_haa",
        "樹芽／細支氣管炎字眼": "d_lung_haa"}
rs = []
for nm, f in COM:
    cm = f(D).fillna(False).astype(bool)
    Pc, Nc = D.index[pos & cm], D.index[un & cm]
    if len(Pc) < 15:
        continue
    c = SEVM[nm]
    raw = np.r_[X.loc[Pc, c].values, X.loc[Nc, c].values]
    y = np.r_[np.ones(len(Pc)), np.zeros(len(Nc))]
    ag = np.r_[D.loc[Pc, "age"].values, D.loc[Nc, "age"].values]
    # AWC AUROC within tertiles of the severity marker (pooled tertiles of the comorbid group)
    tt = pd.qcut(pd.Series(raw).rank(method="first"), 3, labels=False).values
    s_ = np.r_[ZS.loc[Pc, "AWC"].values, ZS.loc[Nc, "AWC"].values]
    q_ = np.r_[ZS.loc[Pc, "qg"].values, ZS.loc[Nc, "qg"].values]
    num = den = numq = 0.
    for t in range(3):
        mm = tt == t
        if y[mm].sum() >= 5 and (1 - y[mm]).sum() >= 5:
            w = y[mm].sum()
            num += matched_auc(y[mm], s_[mm], ag[mm]) * w; numq += matched_auc(y[mm], q_[mm], ag[mm]) * w; den += w
    rs.append({"共病": nm, "嚴重度代理": ZH_F.get(c, c), "代理 AUROC 陽性高(年齡配對)": matched_auc(y, raw, ag),
               "氣道合成 年齡配對(代理三分位內)": num / den if den else np.nan, "GBM 年齡配對(代理三分位內)": numq / den if den else np.nan})
RS = pd.DataFrame(rs); RS.to_csv(T + "nq_within_comorbid_severity_check.csv", index=False)
print(RS.round(3).to_string(), flush=True)
json.dump({"n_cases": len(D), "n_pos": int(pos.sum()), "n_clean": int(clean.sum()), "n_ref_train_clean": int(ref.sum()),
           "kernel_ref_counts": kref.to_dict(), "pooled_kernels_lt": KMIN, "bench_pos_vs_clean": bench, "pos_median_z": {k: float(v) for k, v in pmed.items() if k in ("qg", "AWC")},
           "clean_share_ge_pos_median": {k: float(v) for k, v in cl_share.items() if k in ("qg", "AWC")}},
          open(NQ + "/tables/nq_meta.json", "w"), indent=1, ensure_ascii=False)
print("done", flush=True)
