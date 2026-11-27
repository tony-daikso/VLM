"""pbt_wall pilot evaluation (train pilot only; labels read-only; test_locked never read).
Contrasts
  C1 確定(clear) vs 無肺病陰性 (neg_clean)
  C2 確定 vs unmentioned 共病陰性 (unment_comorbid; also split bronchiectasis / emphysema)
AUROC variants (pairs restricted, ties 1/2):
  pooled; kernel-stratified (pos-neg pairs within the same kernel); kernel + age (same kernel, |dage| <= 5 y)
  95% CI: 1,000 case bootstraps (pos and neg resampled separately) of the kernel+age AUROC.
Features: new raw-res wall features (work/feat/*.json), old chamfer airway features (fibrosis_analysis/work/quant_raw.pkl),
old airway+density GBM OOF score (qg), current best image model H·B OOF (pbt3/train3, reference only).
Writes tables/pilot_features.csv, tables/auc_pilot.csv, tables/auc_pilot_by_kernel.csv, tables/timing.csv,
tables/phantom_bias.csv (if phantom_runs.csv exists), figs/*.png."""
import glob, json, os, re, sys
import numpy as np, pandas as pd
ME = "/media/daikso/Tony/CT-rate/owl18/pbt_wall/measure"
O = "/media/daikso/Tony/CT-rate/owl18"
T = ME + "/tables/"
rng = np.random.default_rng(0)

man = pd.read_csv(T + "pilot_manifest.csv").set_index("volume")
assert not man.index.str.startswith("test").any()
rows, tms = [], []
for f in glob.glob(ME + "/work/feat/*.json"):
    j = json.load(open(f))
    r = dict(volume=j["volume"], **{k: (np.nan if v is None else v) for k, v in j["feat"].items()})
    r.update(sp_x=j["zooms"][0], sp_z=j["zooms"][2], max_gen=j["meta"]["max_gen"], n_branch_graph=j["meta"]["n_branch"])
    rows.append(r)
    tms.append(dict(volume=j["volume"], **j["tm"]))
F = pd.DataFrame(rows).set_index("volume")
D = man.join(F, how="inner")
md = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/metadata/train_metadata.csv",
                 usecols=["VolumeName", "Manufacturer", "SeriesDescription", "ManufacturerModelName"])
md["volume"] = md.VolumeName.str.replace(".nii.gz", "", regex=False)
md = md.set_index("volume")
D = D.join(md[["Manufacturer", "SeriesDescription", "ManufacturerModelName"]], how="left")


def thick(s):
    m = re.search(r"(\d+[.,]\d+|\d+)\s*(?:mm)?", str(s))
    if not m:
        return np.nan
    v = float(m.group(1).replace(",", "."))
    return v if 0.3 <= v <= 6 else np.nan


D["slice_thk_desc"] = D.SeriesDescription.map(thick)
Q = pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl")
OLD = ["a_aw_wt_med_all", "a_aw_wt_p90_all", "a_aw_wt_p90_p30", "a_aw_wtr_med_all", "a_aw_dlum_med_all",
       "a_ba_in_gt1_all", "a_ba_out_med_all", "a_ring1_hu", "a_wall_hu"]
for c in OLD:
    D["old_" + c] = Q[c].reindex(D.index)
D["old_awwall_aw_ratio"] = (Q.a_awwall_inlung_ml / Q.a_aw_inlung_ml.replace(0, np.nan)).reindex(D.index)
S = pd.read_pickle(O + "/peribronchial_thickening_analysis/work/quant_scores.pkl")
D["old_qg_gbm"] = S.qg.reindex(D.index)
H = pd.read_csv(O + "/pbt3/train3/oof/scores_train_oof_and_dev.csv", index_col=0)
D["ref_HB_oof"] = H.H_B_p.reindex(D.index)
D.to_csv(T + "pilot_features.csv")

NEW = ["Pi10", "Pi10int", "WT_all", "WT_d1_3", "WT_d3_5", "WTint_all", "WTint_d1_3", "WTint_d3_5", "WAp_all", "WAp_d1_3",
       "WAp_d3_5", "WTr_all", "WT_p90", "WTint_p90", "WT_at_Di3", "WTint_at_Di3", "WT_Da", "WTint_Da", "Do_Da", "Di_Da",
       "Do_Da_gt1", "Di_Da_gt1", "Pp_all", "Pp_d1_3", "mWT_all", "Di_all", "n_xs", "B_med"]
OLDF = ["old_" + c for c in OLD] + ["old_awwall_aw_ratio", "old_qg_gbm"]
REF = ["ref_HB_oof"]
ZH = {"Pi10": "Pi10（FWHM）", "Pi10int": "Pi10（積分法）", "WT_all": "WT FWHM 全部", "WT_d1_3": "WT FWHM 內徑1–3mm",
      "WT_d3_5": "WT FWHM 內徑3–5mm", "WTint_all": "WT 積分 全部", "WTint_d1_3": "WT 積分 內徑1–3mm",
      "WTint_d3_5": "WT 積分 內徑3–5mm", "WAp_all": "WA% 全部", "WAp_d1_3": "WA% 1–3mm", "WAp_d3_5": "WA% 3–5mm",
      "WTr_all": "WT/外徑", "WT_p90": "WT FWHM p90", "WTint_p90": "WT 積分 p90", "WT_at_Di3": "WT@內徑3mm（回歸）",
      "WTint_at_Di3": "WT積分@內徑3mm", "WT_Da": "WT/伴行動脈徑", "WTint_Da": "WT積分/伴行動脈徑", "Do_Da": "外徑/動脈徑",
      "Di_Da": "內徑/動脈徑", "Do_Da_gt1": "外徑>動脈 比例", "Di_Da_gt1": "內徑>動脈 比例", "Pp_all": "壁峰值HU−背景",
      "Pp_d1_3": "壁峰值HU−背景 1–3mm", "mWT_all": "TS 壁標籤 EDT 壁厚", "Di_all": "內徑中位", "n_xs": "有效剖面數",
      "B_med": "壁外背景HU", "old_a_aw_wt_med_all": "舊 壁厚中位(chamfer)", "old_a_aw_wt_p90_all": "舊 壁厚p90",
      "old_a_aw_wt_p90_p30": "舊 周邊壁厚p90", "old_a_aw_wtr_med_all": "舊 壁厚比", "old_a_aw_dlum_med_all": "舊 腔徑中位",
      "old_a_ba_in_gt1_all": "舊 BA>1比例", "old_a_ba_out_med_all": "舊 外徑/動脈", "old_a_ring1_hu": "舊 支氣管周環1 HU",
      "old_a_wall_hu": "舊 氣道壁HU", "old_awwall_aw_ratio": "舊 壁/腔體積", "old_qg_gbm": "舊 氣道＋密度 GBM OOF",
      "ref_HB_oof": "參考：現行最佳 H·B OOF"}


def pair_auc(sp, sn, W):
    d = sp[:, None] - sn[None, :]
    num = (W * ((d > 0) + 0.5 * (d == 0))).sum()
    den = W.sum()
    return num / den if den > 0 else np.nan, den


def auc_set(Dp, Dn, f, nboot=1000):
    p = Dp[[f, "kernel", "age"]].dropna(); n = Dn[[f, "kernel", "age"]].dropna()
    if len(p) < 10 or len(n) < 10:
        return {}
    sp, sn = p[f].to_numpy(float), n[f].to_numpy(float)
    Wk = (p.kernel.to_numpy(str)[:, None] == n.kernel.to_numpy(str)[None, :]).astype(float)
    Wa = Wk * (np.abs(p.age.to_numpy(float)[:, None] - n.age.to_numpy(float)[None, :]) <= 5)
    o = dict(n_pos=len(p), n_neg=len(n))
    o["AUC_pooled"], _ = pair_auc(sp, sn, np.ones_like(Wk))
    o["AUC_kernel"], _ = pair_auc(sp, sn, Wk)
    o["AUC_kernel_age"], o["pairs_kernel_age"] = pair_auc(sp, sn, Wa)
    d = sp[:, None] - sn[None, :]
    G = (d > 0) + 0.5 * (d == 0)
    bs = []
    for _ in range(nboot):
        cp = np.bincount(rng.integers(0, len(p), len(p)), minlength=len(p))
        cn = np.bincount(rng.integers(0, len(n), len(n)), minlength=len(n))
        Wb = Wa * cp[:, None] * cn[None, :]
        if Wb.sum() > 0:
            bs.append((Wb * G).sum() / Wb.sum())
    o["ka_lo"], o["ka_hi"] = np.percentile(bs, [2.5, 97.5])
    return o


pos = D[D.group == "pos_definite_clear"]
CON = [("C1 確定 vs 無肺病陰性", D[D.group == "neg_clean"]),
       ("C2 確定 vs 共病unmentioned", D[D.group == "unment_comorbid"]),
       ("C2a 確定 vs 支擴unmentioned", D[(D.group == "unment_comorbid") & (D.comorbid == "bronchiectasis")]),
       ("C2b 確定 vs 肺氣腫unmentioned", D[(D.group == "unment_comorbid") & (D.comorbid == "emphysema")])]
R = []
for cname, neg in CON:
    for sub, sel in [("all", None), ("old_subset", "in_old_feats")]:
        pp = pos if sel is None else pos[pos[sel]]
        nn = neg if sel is None else neg[neg[sel]]
        for f in NEW + OLDF + REF:
            if f not in D:
                continue
            o = auc_set(pp, nn, f, nboot=300 if sub == "old_subset" else 1000)
            if o:
                R.append(dict(contrast=cname, subset=sub, feature=f, name=ZH.get(f, f),
                              family="new" if f in NEW else ("old" if f in OLDF else "ref"), **o))
A = pd.DataFrame(R)
A.to_csv(T + "auc_pilot.csv", index=False)
# per-kernel AUROC for the key features (C1 and C2)
K = []
for cname, neg in CON[:2]:
    for k in sorted(D.kernel.unique()):
        for f in ["Pi10", "Pi10int", "WT_d1_3", "WTint_d1_3", "WTint_all", "WT_Da", "WTint_Da", "WAp_d1_3",
                  "old_a_aw_wt_p90_all", "old_qg_gbm", "ref_HB_oof"]:
            p = pos[pos.kernel == k][f].dropna(); n = neg[neg.kernel == k][f].dropna()
            if len(p) >= 4 and len(n) >= 4:
                a, _ = pair_auc(p.to_numpy(float), n.to_numpy(float), np.ones((len(p), len(n))))
                K.append(dict(contrast=cname, kernel=k, feature=f, n_pos=len(p), n_neg=len(n), AUC=a))
pd.DataFrame(K).to_csv(T + "auc_pilot_by_kernel.csv", index=False)
TM = pd.DataFrame(tms).set_index("volume")
TM.describe().round(2).to_csv(T + "timing.csv")
# acquisition summary
acq = D.groupby("kernel").agg(n=("group", "size"), sp_xy=("sp_x", "median"), sp_z=("sp_z", "median"),
                              thk=("slice_thk_desc", "median"), n_xs=("n_xs", "median"), fval=("fval_lung", "mean"),
                              n_art=("n_art_pairs", "median"), vendor=("Manufacturer", lambda s: s.mode().iat[0] if len(s.dropna()) else ""))
acq.round(3).to_csv(T + "acq_by_kernel.csv")
print(D.group.value_counts().to_dict()); print(acq.round(2).to_string())
pd.set_option("display.width", 250)
for c in A.contrast.unique():
    a = A[(A.contrast == c) & (A.subset == "all")].sort_values("AUC_kernel_age", ascending=False)
    print("\n==", c); print(a[["name", "n_pos", "n_neg", "AUC_pooled", "AUC_kernel", "AUC_kernel_age", "ka_lo", "ka_hi"]].round(3).head(45).to_string(index=False))
print(TM.describe().round(1).to_string())

# ---------------- phantom bias table
pr = T + "phantom_runs.csv"
if os.path.exists(pr):
    P = pd.read_csv(pr)
    P = P[P.get("err").isna()] if "err" in P else P
    P["bias_WT"] = P.m_WT - P.WT; P["bias_WTint"] = P.m_WTint - P.WT; P["bias_mWT"] = P.m_mWT - P.WT
    P["bias_Di"] = P.m_Di - P.true_Di; P["bias_Da"] = P.m_Da_fwhm - P.true_Da; P["bias_Dam"] = P.m_Da_mask - P.true_Da
    g = P.groupby(["WT"]).agg(n=("bias_WT", "size"), WT_fwhm=("m_WT", "median"), WT_int=("m_WTint", "median"),
                              WT_mask=("m_mWT", "median"), bias_fwhm=("bias_WT", "median"), bias_int=("bias_WTint", "median"),
                              iqr_int=("bias_WTint", lambda s: s.quantile(.75) - s.quantile(.25)),
                              iqr_fwhm=("bias_WT", lambda s: s.quantile(.75) - s.quantile(.25)))
    print("\nphantom by true WT\n", g.round(3).to_string())
    rows = []
    for fac in ["sp_xy", "sp_z", "sig", "sharp", "orient", "Ri"]:
        for lv, d in P.groupby(fac):
            rows.append(dict(factor=fac, level=lv, n=len(d), bias_WT_fwhm=d.bias_WT.median(), bias_WTint=d.bias_WTint.median(),
                             mae_WTint=d.bias_WTint.abs().median(), bias_Di=d.bias_Di.median(), bias_Da_fwhm=d.bias_Da.median(),
                             bias_Da_mask=d.bias_Dam.median(), fval=d.fval.mean(),
                             slope_fwhm=np.polyfit(d.WT, d.m_WT, 1)[0] if d.m_WT.notna().sum() > 3 else np.nan,
                             slope_int=np.polyfit(d.WT, d.m_WTint, 1)[0] if d.m_WTint.notna().sum() > 3 else np.nan))
    PB = pd.DataFrame(rows)
    g.reset_index().assign(factor="true_WT").to_csv(T + "phantom_bias_by_WT.csv", index=False)
    PB.to_csv(T + "phantom_bias.csv", index=False)
    print(PB.round(3).to_string(index=False))

# ---------------- figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
COL = {"pos_definite_clear": "#2a78d6", "neg_clean": "#1baf7a", "unment_comorbid": "#eb6834"}
LAB = {"pos_definite_clear": "確定", "neg_clean": "無肺病陰性", "unment_comorbid": "共病 unmentioned"}
ks = [k for k in ["A", "B", "Bl56f", "Bl57d", "Br40f", "EA", "YA"] if k in D.kernel.unique()]
for f in ["Pi10", "WTint_d1_3", "WT_d1_3", "WT_Da"]:
    if f not in D:
        continue
    fig, ax = plt.subplots(figsize=(10, 4))
    for gi, g in enumerate(["pos_definite_clear", "neg_clean", "unment_comorbid"]):
        for ki, k in enumerate(ks):
            v = D[(D.group == g) & (D.kernel == k)][f].dropna().values
            x = ki + (gi - 1) * 0.25
            ax.scatter(x + rng.uniform(-.07, .07, len(v)), v, s=14, color=COL[g], alpha=.75, edgecolor="none",
                       label=LAB[g] if ki == 0 else None)
            if len(v):
                ax.plot([x - .1, x + .1], [np.median(v)] * 2, color="#333333", lw=2)
    ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks); ax.set_xlabel("重建 kernel"); ax.set_ylabel(ZH.get(f, f))
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e5e5", lw=.6)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.set_title(f"{ZH.get(f, f)}：各 kernel 內三組分布（橫線＝中位數）", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(ME + f"/figs/pilot_{f}_by_kernel.png", dpi=130); plt.close(fig)
if os.path.exists(pr):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (lab, d) in zip(axs, [("平滑 PSF", P[~P.sharp]), ("銳利 PSF（邊緣增強）", P[P.sharp])]):
        for c, m, nm in [("#2a78d6", "m_WT", "FWHM"), ("#eb6834", "m_WTint", "積分法"), ("#1baf7a", "m_mWT", "TS 壁標籤 EDT")]:
            g = d.groupby("WT")[m].agg(["median", lambda s: s.quantile(.1), lambda s: s.quantile(.9)])
            g.columns = ["med", "lo", "hi"]
            ax.plot(g.index, g.med, color=c, lw=2, marker="o", ms=5, label=nm)
            ax.fill_between(g.index, g.lo, g.hi, color=c, alpha=.15, lw=0)
        ax.plot([0, 2.2], [0, 2.2], color="#888888", lw=1, ls="--", label="理想")
        ax.set_title(lab, loc="left", fontsize=11); ax.set_xlabel("真實壁厚 (mm)")
        ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#e5e5e5", lw=.6)
    axs[0].set_ylabel("量測壁厚 (mm)（中位數，帶＝p10–p90）"); axs[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(ME + "/figs/phantom_bias.png", dpi=130); plt.close(fig)
print("done")
