"""Supplement: does the airway-quant score see bronchiectasis independently of co-morbidity?  Per-group AUROC of the current
score vs the airway-quant GBM vs their fusion (7,402 subset, train OOF / dev), share of each negative group that looks like a
positive on airway quant, and figures.  Labels are never changed.  Writes tables/q9_*.csv, figs/*.png, work/quant_scores.pkl"""
import sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/bronchiectasis_analysis/src")
from ba_common import *
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

T = FA + "/tables/"; FG = FA + "/figs/"
P = "peribronchial_thickening"
M = pd.read_pickle(FA + "/work/master.pkl")
Q = pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl"); Q = Q[Q.index.isin(M.index)]
eps = 1e-6
X = Q[[c for c in Q.columns if c.startswith("a_")]].copy()
X["r_aw_art_inlung"] = Q.a_aw_inlung_ml / (Q.a_art_inlung_ml + eps)
X["r_aw_lung"] = Q.a_aw_inlung_ml / (Q.d_lung_vol_ml + eps)
X["r_awwall_aw_inlung"] = Q.a_awwall_inlung_ml / (Q.a_aw_inlung_ml + eps)
X["r_end_per_L"] = Q.a_aw_end_n / (Q.d_lung_vol_ml / 1000 + eps)
for l in ["LUL", "LLL", "RUL", "RML", "RLL"]:
    X[f"r_aw_art_{l}"] = Q[f"a_aw_{l}_ml"] / (Q[f"a_art_{l}_ml"] + eps)
X["d_lung_vol_ml"] = Q.d_lung_vol_ml
X = X.replace([np.inf, -np.inf], np.nan)
D = M.loc[X.index].copy()
trm = D[(D.split == "train") & D.y.notna()]; dvm = D[(D.split == "dev") & D.y.notna()]
y = trm.y.values.astype(int); fo = trm.fold.values
gbm = lambda: HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=.05, min_samples_leaf=40, l2_regularization=2.0, random_state=0)
oq = np.full(len(y), np.nan)
for k in sorted(np.unique(fo)):
    m = fo == k; oq[m] = gbm().fit(X.loc[trm.index].values[~m], y[~m]).predict_proba(X.loc[trm.index].values[m])[:, 1]
dq = gbm().fit(X.loc[trm.index].values, y).predict_proba(X.loc[dvm.index].values)[:, 1]
Z = np.c_[logit(trm.s.values), logit(np.clip(oq, 1e-4, 1 - 1e-4))]; Zd = np.c_[logit(dvm.s.values), logit(np.clip(dq, 1e-4, 1 - 1e-4))]
of = np.full(len(y), np.nan)
for k in sorted(np.unique(fo)):
    m = fo == k; of[m] = LogisticRegression(max_iter=2000).fit(Z[~m], y[~m]).predict_proba(Z[m])[:, 1]
lr = LogisticRegression(max_iter=2000).fit(Z, y); dfu = lr.predict_proba(Zd)[:, 1]
print("fusion coef (current logit, quant logit):", lr.coef_, flush=True)
trm = trm.assign(q=oq, fu=of); dvm = dvm.assign(q=dq, fu=dfu)
pd.concat([trm[["q", "fu"]], dvm[["q", "fu"]]]).to_pickle(FA + "/work/quant_scores.pkl")
OTH = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]


def groups(d):
    p = d.y == 1; n = d.y == 0; iso = d[["y_" + f for f in OTH]].fillna(0).sum(1) == 0
    un = d.neg_type == "unmentioned"
    return {"pos": {"全部陽性": p, "<40 歲陽性": p & (d.age < 40), "圓柱狀": p & (d.grp == "cyl"), "ectasia 慣用句": p & (d.grp == "ectasia"),
                    "輕度字眼陽性": p & d.mild & ~d.severe, "單側／1 葉": p & ((d.nlobes == 1) | d.side.isin(["left", "right"])),
                    "無支氣管周圍增厚的陽性": p & (d["y_" + P] == 0), "單純支擴（無其他肺病）": p & iso},
            "neg": {"全部陰性": n, "整體正常句": d.neg_type == "absent_整體正常句", "unmentioned 無其他肺病": un & iso,
                    "unmentioned 有支氣管周圍增厚": un & (d["y_" + P] == 1),
                    "unmentioned 有纖維化（無周圍增厚）": un & (d["y_" + P] == 0) & (d.y_pulmonary_fibrotic_sequela == 1),
                    "unmentioned 有肺氣腫": un & (d.y_emphysema == 1), "unmentioned ≥60 歲": un & (d.age >= 60)}}


rows = []
for nm, d in (("OOF", trm), ("dev", dvm)):
    G = groups(d); allp = G["pos"]["全部陽性"]; alln = G["neg"]["全部陰性"]
    for side, gg in G.items():
        for g, m in gg.items():
            pm, nm_ = (m, alln) if side == "pos" else (allp, m)
            sel = pm | nm_; yy = pm[sel].astype(int).values
            r = {"集合": nm, "比較": ("陽性子群 對 全部陰性：" if side == "pos" else "全部陽性 對 陰性組：") + g, "n": int(m.sum())}
            for s, lab in (("s", "現行"), ("q", "氣道定量 GBM"), ("fu", "融合")):
                r[lab] = auroc(yy, d.loc[sel, s].values)
                r[lab + "_年齡配對"] = matched_auc(yy, d.loc[sel, s].values, d.loc[sel, "age"].values) if len(yy) > 50 else np.nan
            rows.append(r)
Q9 = pd.DataFrame(rows); Q9.to_csv(T + "q9_quant_by_group.csv", index=False); print(Q9.to_string(), flush=True)

# share of each group above the positive median (OOF), current vs quant
G = groups(trm); rows = []
for s, lab in (("s", "現行"), ("q", "氣道定量 GBM")):
    med = trm.loc[G["pos"]["全部陽性"], s].median()
    for side, gg in G.items():
        for g, m in gg.items():
            rows.append({"分數": lab, "組": g, "n": int(m.sum()), "≥陽性中位數比例": float((trm.loc[m, s] >= med).mean())})
Q9b = pd.DataFrame(rows).pivot(index="組", columns="分數", values="≥陽性中位數比例"); Q9b.to_csv(T + "q9_share_above_pos_median.csv")
print(Q9b.to_string(), flush=True)

# ---------- figures
tr = M[M.split == "train"]
Q1 = pd.read_csv(T + "q1_positive_groups.csv")
fig, ax = plt.subplots(figsize=(8, 4.2))
q1 = Q1.sort_values("AUROC_對全部陰性")
ax.barh(q1["子群"] + " (n=" + q1.n.astype(str) + ")", q1["AUROC_對全部陰性"], color="#4C78A8", label="對全部陰性")
ax.scatter(q1["年齡配對_對全部陰性"], range(len(q1)), color="#E45756", zorder=3, label="年齡配對")
ax.axvline(.9, ls="--", c="grey"); ax.set_xlim(.5, 1); ax.set_xlabel("AUROC（train OOF）"); ax.legend(loc="lower right", fontsize=8)
ax.set_title("支氣管擴張：各陽性子群 AUROC"); fig.tight_layout(); fig.savefig(FG + "fig1_subgroup_auc.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
grp = {"陽性": tr.y == 1, "整體正常句": tr.neg_type == "absent_整體正常句",
       "unmentioned 有支氣管周圍增厚": (tr.neg_type == "unmentioned") & (tr["y_" + P] == 1),
       "unmentioned 有纖維化": (tr.neg_type == "unmentioned") & (tr.y_pulmonary_fibrotic_sequela == 1) & (tr["y_" + P] == 0),
       "unmentioned 其他": (tr.neg_type == "unmentioned") & (tr.y_pulmonary_fibrotic_sequela == 0) & (tr["y_" + P] == 0)}
bins = np.linspace(-6, 2, 50)
for g, m in grp.items():
    ax.hist(logit(tr.loc[m, "s"]), bins=bins, density=True, histtype="step", lw=1.6, label=f"{g} (n={int(m.sum())})")
ax.set_xlabel("現行分數 logit（train OOF）"); ax.set_ylabel("密度"); ax.legend(fontsize=7); ax.set_title("支氣管擴張：分數分布")
fig.tight_layout(); fig.savefig(FG + "fig2_score_by_group.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
t = trm.join(X[["a_ba_in_gt1_n_all"]])
for g, m in groups(t)["neg"].items():
    if g in ("全部陰性",):
        continue
    ax.hist(np.log1p(t.loc[m, "a_ba_in_gt1_n_all"]), bins=40, density=True, histtype="step", lw=1.2, label=f"{g} (n={int(m.sum())})")
ax.hist(np.log1p(t.loc[t.y == 1, "a_ba_in_gt1_n_all"]), bins=40, density=True, histtype="step", lw=2.2, color="k", label=f"陽性 (n={int((t.y == 1).sum())})")
ax.set_xlabel("log(1+ 支氣管/動脈比 >1 的氣道骨架點數)"); ax.legend(fontsize=7); ax.set_title("氣道定量：a_ba_in_gt1_n_all")
fig.tight_layout(); fig.savefig(FG + "fig3_ba_ratio_by_group.png", dpi=130); plt.close(fig)
print("figs done")
