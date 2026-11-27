"""H1 quantitative error analysis (train OOF main; dev direction only). Patient-level bootstrap 1,000.
Q2 gap decomposition by subgroup (share of 1-AUROC misordered pos x neg pairs), Q5 subgroup AUROC + age/lung-matched AUROC,
Q4 continuous profiles of FP/TN and FN/TP, Q3 D_best vs MIL overlap + oracle bounds + realistic combinations."""
import json, sys, time
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/H_error/H1_quant/src")
from h1_common import *
guard()
T0 = time.time()
TB = H1 + "/tables/"
M = pd.read_pickle(H1 + "/work/master_h1.pkl")
TH = json.load(open(ERR + "/thresholds.json"))
NB = 1000
tr = M[(M.split == "train") & M.y.notna()].copy()
dv = M[(M.split == "dev") & M.y.notna()].copy()
print("train", len(tr), "pos", int(tr.y.sum()), "MIL non-null", int(tr.MIL.notna().sum()), "MIL src", TH["MIL"]["source"], flush=True)
MIL_NA = list(tr.index[tr.MIL.isna()])
print("MIL NaN in F_MIL_oof (imputed with train median, negligible):", MIL_NA, flush=True)
assert len(MIL_NA) <= 5
tr["MIL"] = tr.MIL.fillna(tr.MIL.median())
W = boot_counts(tr.patient_id.values, NB, seed=0)
y = tr.y.values.astype(int)
MODELS = {"D": "D_best", "s5": "s5", "MIL": "MIL"}


class Gap:
    """per-case misordering mass: pos i -> sum_j w_j [s_j > s_i] (+.5 ties) over neg; neg j -> sum_i w_i [s_i < s_j] (+.5)."""
    def __init__(self, y, s):
        self.pos = np.where(y == 1)[0]; self.neg = np.where(y == 0)[0]
        sp, sn = s[self.pos], s[self.neg]
        self.op = np.argsort(sp, kind="mergesort"); self.on = np.argsort(sn, kind="mergesort")
        spS, snS = sp[self.op], sn[self.on]
        self.lo_p, self.hi_p = np.searchsorted(snS, sp, "left"), np.searchsorted(snS, sp, "right")
        self.lo_n, self.hi_n = np.searchsorted(spS, sn, "left"), np.searchsorted(spS, sn, "right")
        self.n = len(y)

    def __call__(self, w):
        wp, wn = w[self.pos], w[self.neg]
        cn = np.r_[0.0, np.cumsum(wn[self.on], dtype=np.float64)]
        cp = np.r_[0.0, np.cumsum(wp[self.op], dtype=np.float64)]
        m = np.zeros(self.n)
        m[self.pos] = (cn[-1] - cn[self.hi_p]) + .5 * (cn[self.hi_p] - cn[self.lo_p])
        m[self.neg] = cp[self.lo_n] + .5 * (cp[self.hi_n] - cp[self.lo_n])
        return m, cp[-1], cn[-1]


# ---------------- subgroup definitions ----------------
OTHER = [f for f in FINDINGS if f != F]
LUNG = ["lung_opacity", "emphysema", "interlobular_septal_thickening", "peribronchial_thickening", "consolidation",
        "atelectasis", "bronchiectasis", "pulmonary_fibrotic_sequela", "lung_nodule", "pleural_effusion"]
tr["n_lung_g"] = pd.cut(tr.n_lung_other, [-1, 0, 1, 2, 3, 99], labels=["0", "1", "2", "3", "≥4"]).astype(str)
dv["n_lung_g"] = pd.cut(dv.n_lung_other, [-1, 0, 1, 2, 3, 99], labels=["0", "1", "2", "3", "≥4"]).astype(str)


def groupings(X):
    G = []  # (side, var, Series of labels; NaN = not in any group)
    both = {"年齡層": X.age_g.replace("nan", np.nan), "性別": X.sex_g, "肺容積十分位": X.lv_dec,
            "廠牌": X.manu_g, "kernel": X.kern_g, "其他肺部發現數": X.n_lung_g,
            "COVID／病毒性肺炎字眼": X.rep_covid.map({True: "有", False: "無"}),
            "毛玻璃字眼": X.rep_ggo.map({True: "有", False: "無"})}
    for f in OTHER:
        both["伴隨 " + ZH[f]] = (X["y_" + f] == 1).map({True: "有", False: "無"})
    for k, v in both.items():
        G += [("陽性端", k, v), ("陰性端", k, v)]
    pos = {"制式句": X.template.map({True: "制式句", False: "非制式句"}), "程度字眼": X.sev,
           "字眼群": X.grp, "雙側／全肺": X.loc_both.map({True: "是", False: "否"}),
           "small airway 字眼": X.kw_smallairway.map({True: "有", False: "無"})}
    for k, v in pos.items():
        G.append(("陽性端", k, v.where(X.y == 1)))
    neg = {"陰性類型": X.neg_type, "標籤狀態": X.status,
           "陰性報告有相關字眼": (X.rep_kw.str.len() > 0).map({True: "有", False: "無"}),
           "陰性報告有 mosaic／air trapping 字眼": X.rep_kw_strong.map({True: "有", False: "無"})}
    for k, v in neg.items():
        G.append(("陰性端", k, v.where(X.y == 0)))
    out = []
    for side, var, v in G:
        v = v.astype(object).where(v.notna(), None)
        sidemask = (X.y == 1) if side == "陽性端" else (X.y == 0)
        for g in sorted(set(v[sidemask & v.notna()].astype(str))):
            if g in ("None", "nan", ""):
                continue
            out.append((side, var, g, (sidemask & (v.astype(str) == g)).values))
    return out


GR = groupings(tr)
print("groups", len(GR), flush=True)
GM = np.stack([m for *_, m in GR])  # (G, n) bool
posm, negm = y == 1, y == 0
SIDEPOS = np.array([s == "陽性端" for s, *_ in GR])

# ---------------- bootstrap loop: gap shares, group AUROC (D, s5, MIL), D - s5 deltas ----------------
calc = {m: Gap(y, tr[m].values) for m in MODELS}
res = {m: {"share": np.zeros((NB + 1, len(GR))), "auc": np.zeros((NB + 1, len(GR))), "all": np.zeros(NB + 1)} for m in MODELS}
cshare = np.zeros((NB + 1, len(GR)))
GMf = GM.astype(np.float64)
for b in range(NB + 1):
    w = np.ones(len(y)) if b == 0 else W[b - 1].astype(np.float64)
    wg = GMf @ w                       # weighted count per group
    Wp, Wn = w[posm].sum(), w[negm].sum()
    cshare[b] = np.where(SIDEPOS, wg / Wp, wg / Wn)
    for m in MODELS:
        mass, _, _ = calc[m](w)
        wm = w * mass; tot = wm[posm].sum()
        gm = GMf @ wm
        res[m]["share"][b] = gm / tot
        res[m]["auc"][b] = 1 - gm / np.where(SIDEPOS, wg * Wn, Wp * wg)
        res[m]["all"][b] = 1 - tot / (Wp * Wn)
    if b % 200 == 0:
        print("boot", b, round(time.time() - T0), flush=True)

rows = []
for k, (side, var, g, msk) in enumerate(GR):
    r = {"side": side, "variable": var, "group": g, "n": int(msk.sum()),
         "share_cases": cshare[0, k], "share_cases_lo": ci(cshare[1:, k])[0], "share_cases_hi": ci(cshare[1:, k])[1]}
    for m, nm in MODELS.items():
        sh, au = res[m]["share"][:, k], res[m]["auc"][:, k]
        r[f"{nm}_gap_share"] = sh[0]; r[f"{nm}_gap_share_lo"], r[f"{nm}_gap_share_hi"] = ci(sh[1:])
        ex = sh - cshare[:, k]
        r[f"{nm}_excess"] = ex[0]; r[f"{nm}_excess_lo"], r[f"{nm}_excess_hi"] = ci(ex[1:])
        r[f"{nm}_auc"] = au[0]; r[f"{nm}_auc_lo"], r[f"{nm}_auc_hi"] = ci(au[1:])
    for a, bm in (("D", "s5"), ("MIL", "D")):
        dd = res[a]["auc"][:, k] - res[bm]["auc"][:, k]
        r[f"d_{MODELS[a]}_vs_{MODELS[bm]}"] = dd[0]; r[f"d_{MODELS[a]}_vs_{MODELS[bm]}_lo"], r[f"d_{MODELS[a]}_vs_{MODELS[bm]}_hi"] = ci(dd[1:])
    rows.append(r)
GD = pd.DataFrame(rows)
for m, nm in MODELS.items():
    print(nm, "overall AUROC", round(res[m]["all"][0], 4), ci(res[m]["all"][1:]), flush=True)
json.dump({MODELS[m]: [res[m]["all"][0], *ci(res[m]["all"][1:])] for m in MODELS}, open(TB + "overall_auc.json", "w"))

# ---------------- matched AUROC (age +-2 y, lung volume +-150 mL) per subgroup, point ----------------
age = tr.age.values.astype(float); lv = tr.lung_raw_ml.values.astype(float)
for m, nm in (("D", "D_best"), ("s5", "s5"), ("MIL", "MIL")):
    vals = []
    for side, var, g, msk in GR:
        sub = (msk | negm) if side == "陽性端" else (msk | posm)
        vals.append(MatchedAUC(y[sub], tr[m].values[sub], [age[sub], lv[sub]], [2, 150])())
    GD[f"{nm}_matched"] = vals
    print("matched", nm, round(time.time() - T0), flush=True)

# dev direction (point AUROC per subgroup, D_best and s5)
GRd = {(s, v, g): msk for s, v, g, msk in groupings(dv)}
yd = dv.y.values.astype(int)
for m, nm in (("D", "D_best"), ("s5", "s5")):
    vals, ns = [], []
    for side, var, g, _ in GR:
        msk = GRd.get((side, var, g))
        if msk is None or msk.sum() == 0:
            vals.append(np.nan); ns.append(0); continue
        sub = (msk | (yd == 0)) if side == "陽性端" else (msk | (yd == 1))
        vals.append(auroc(yd[sub], dv[m].values[sub])); ns.append(int(msk.sum()))
    GD[f"dev_{nm}_auc"] = vals
GD["dev_n"] = ns
GD.to_csv(TB + "q2q5_subgroups_all.csv", index=False, float_format="%.5g")

# ---------------- within-stratum AUROC (both sides in stratum) ----------------
srows = []
for var, col in (("年齡層", "age_g"), ("性別", "sex_g"), ("肺容積十分位", "lv_dec"), ("廠牌", "manu_g"), ("kernel", "kern_g")):
    labs = np.array([str(x) for x in tr[col].values])
    for g in sorted(set(labs)):
        msk = labs == g
        if msk.sum() < 50 or y[msk].sum() < 10 or (y[msk] == 0).sum() < 10:
            continue
        idx = np.where(msk)[0]; yy = y[idx]
        r = {"variable": var, "stratum": g, "n_pos": int(yy.sum()), "n_neg": int((yy == 0).sum())}
        boots = {}
        for m, nm in MODELS.items():
            c = Gap(yy, tr[m].values[idx]); v = np.zeros(NB + 1)
            for b in range(NB + 1):
                w = np.ones(len(idx)) if b == 0 else W[b - 1, idx].astype(np.float64)
                mass, Wp, Wn = c(w); v[b] = 1 - (w * mass)[yy == 1].sum() / (Wp * Wn) if Wp * Wn > 0 else np.nan
            boots[m] = v
            r[f"{nm}_auc"] = v[0]; r[f"{nm}_lo"], r[f"{nm}_hi"] = ci(v[1:])
            r[f"{nm}_matched"] = MatchedAUC(yy, tr[m].values[idx], [age[idx], lv[idx]], [2, 150])()
        dd = boots["D"] - boots["s5"]; r["d_D_vs_s5"] = dd[0]; r["d_D_vs_s5_lo"], r["d_D_vs_s5_hi"] = ci(dd[1:])
        dd = boots["MIL"] - boots["D"]; r["d_MIL_vs_D"] = dd[0]; r["d_MIL_vs_D_lo"], r["d_MIL_vs_D_hi"] = ci(dd[1:])
        dsub = dv[np.array([str(x) for x in dv[col].values]) == g]
        r["dev_D_best_auc"] = auroc(dsub.y, dsub.D) if dsub.y.nunique() == 2 else np.nan
        r["dev_n_pos"] = int(dsub.y.sum())
        srows.append(r)
ST = pd.DataFrame(srows); ST.to_csv(TB + "q5_within_strata.csv", index=False, float_format="%.5g")
print("strata done", round(time.time() - T0), flush=True)

# ---------------- worst 5 subgroups (D_best): min AUROC with n_pos>=40 (pos side) / n_neg>=300 (neg side) ----------------
elig = GD[((GD.side == "陽性端") & (GD.n >= 40)) | ((GD.side == "陰性端") & (GD.n >= 300))].copy()
worst = elig.sort_values("D_best_auc").head(12)
wrows = []
for _, r in worst.iterrows():
    k = [i for i, (s, v, g, _) in enumerate(GR) if (s, v, g) == (r.side, r.variable, r.group)][0]
    msk = GR[k][3]; sub = (msk | negm) if r.side == "陽性端" else (msk | posm)
    o = {"side": r.side, "variable": r.variable, "group": r.group, "n": r.n}
    for m, nm in (("D", "D_best"), ("s5", "s5"), ("MIL", "MIL")):
        MA_ = MatchedAUC(y[sub], tr[m].values[sub], [age[sub], lv[sub]], [2, 150])
        v = np.array([MA_()] + [MA_(W[b, sub]) for b in range(NB)])
        o[f"{nm}_matched"] = v[0]; o[f"{nm}_matched_lo"], o[f"{nm}_matched_hi"] = ci(v[1:]); o[f"_{nm}"] = v
        o["npos_matched" if nm == "D_best" else "_x"] = MA_.npos_matched
    d = o["_D_best"] - o["_s5"]; o["d_matched_D_vs_s5"] = d[0]; o["d_matched_D_vs_s5_lo"], o["d_matched_D_vs_s5_hi"] = ci(d[1:])
    d = o["_MIL"] - o["_D_best"]; o["d_matched_MIL_vs_D"] = d[0]; o["d_matched_MIL_vs_D_lo"], o["d_matched_MIL_vs_D_hi"] = ci(d[1:])
    wrows.append({k_: v_ for k_, v_ in o.items() if not k_.startswith("_")})
WD = worst.merge(pd.DataFrame(wrows), on=["side", "variable", "group", "n"], suffixes=("", "_b"))
WD.to_csv(TB + "q5_worst_subgroups.csv", index=False, float_format="%.5g")
print("worst done", round(time.time() - T0), flush=True)

# ---------------- Q4 continuous profiles at sens80 ----------------
VARS = [("lung_L", "肺容積 (L)"), ("whole_p50", "全肺 HU 中位數"), ("h_R_sd", "殘差離散度 R_sd"), ("h_res_mad", "殘差 MAD res_mad"),
        ("whole_laa950", "LAA-950 比例"), ("age", "年齡")]


def wmedian(v, w):
    o = np.argsort(v); c = np.cumsum(w[o]); return v[o][np.searchsorted(c, c[-1] / 2)]


prow = []
for m, nm in MODELS.items():
    c = cat(y, tr[m].values, TH[m]["sens80"])
    for a, bgrp in (("FP", "TN"), ("FN", "TP")):
        ia, ib = np.where(c == a)[0], np.where(c == bgrp)[0]
        for col, zh in VARS:
            v = tr[col].values.astype(float)
            ka, kb = ia[np.isfinite(v[ia])], ib[np.isfinite(v[ib])]
            yy = np.r_[np.ones(len(ka)), np.zeros(len(kb))]; vv = np.r_[v[ka], v[kb]]; kk = np.r_[ka, kb]
            cd, md = np.zeros(NB + 1), np.zeros(NB + 1)
            for b in range(NB + 1):
                w = np.ones(len(y)) if b == 0 else W[b - 1].astype(np.float64)
                cd[b] = 2 * auroc(yy, vv, w[kk]) - 1
                md[b] = wmedian(v[ka], w[ka] + 1e-12) - wmedian(v[kb], w[kb] + 1e-12)
            prow.append({"model": nm, "compare": f"{a} vs {bgrp}", "variable": zh, "n_a": len(ka), "n_b": len(kb),
                         "median_a": np.median(v[ka]), "median_b": np.median(v[kb]),
                         "median_diff": md[0], "median_diff_lo": ci(md[1:])[0], "median_diff_hi": ci(md[1:])[1],
                         "cliff_delta": cd[0], "cliff_lo": ci(cd[1:])[0], "cliff_hi": ci(cd[1:])[1]})
    print("profile", nm, round(time.time() - T0), flush=True)
PR = pd.DataFrame(prow); PR.to_csv(TB + "q4_continuous_profiles.csv", index=False, float_format="%.5g")

# dev direction for profiles (D only, point)
c = cat(dv.y.values.astype(int), dv.D.values, TH["D"]["sens80"])
dprow = []
for a, bgrp in (("FP", "TN"), ("FN", "TP")):
    for col, zh in VARS:
        v = dv[col].values.astype(float); A_, B_ = v[(c == a) & np.isfinite(v)], v[(c == bgrp) & np.isfinite(v)]
        dprow.append({"compare": f"{a} vs {bgrp}", "variable": zh, "n_a": len(A_), "n_b": len(B_), "median_a": np.median(A_),
                      "median_b": np.median(B_), "cliff_delta": 2 * auroc(np.r_[np.ones(len(A_)), np.zeros(len(B_))], np.r_[A_, B_]) - 1})
pd.DataFrame(dprow).to_csv(TB + "q4_continuous_profiles_dev_D.csv", index=False, float_format="%.5g")
json.dump({"elapsed_s": time.time() - T0, "mil_src": TH["MIL"]["source"], "n_boot": NB}, open(TB + "run_meta_analyze.json", "w"))
print("done", round(time.time() - T0))
