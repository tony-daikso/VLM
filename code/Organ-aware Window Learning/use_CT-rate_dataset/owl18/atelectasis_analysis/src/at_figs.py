"""Figures for the 肺塌陷 analysis (reads tables/, work/master.pkl, work/quant_keyfeats.pkl).  Writes figs/*.png"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/src")
from at_common import *
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
T = FA + "/tables/"; FG = FA + "/figs/"
PE = "pleural_effusion"; FIB = "pulmonary_fibrotic_sequela"
M = pd.read_pickle(FA + "/work/master.pkl"); tr = M[M.split == "train"]
C1, C2, C3 = "#4C78A8", "#E45756", "#72B7B2"

# fig1 subgroup AUROC
Q1 = pd.read_csv(T + "q1_positive_groups.csv")
q1 = Q1[Q1.n >= 30].sort_values("AUROC_對全部陰性")
fig, ax = plt.subplots(figsize=(8.5, 4.6))
yl = q1["子群"] + " (n=" + q1.n.astype(str) + ")"
ax.barh(yl, q1["AUROC_對全部陰性"], color=C1, label="對全部陰性")
ax.scatter(q1["年齡配對_對全部陰性"], range(len(q1)), color=C2, zorder=3, label="年齡配對（±2 歲）")
ax.axvline(.9, ls="--", c="grey"); ax.set_xlim(.5, 1); ax.set_xlabel("AUROC（train OOF）"); ax.legend(loc="lower right", fontsize=8)
ax.set_title("肺塌陷：各陽性子群 AUROC"); fig.tight_layout(); fig.savefig(FG + "fig1_subgroup_auc.png", dpi=130); plt.close(fig)

# fig2 score distribution
fig, ax = plt.subplots(figsize=(8.5, 4))
un = tr.neg_type == "unmentioned"; iso = tr[["y_" + f for f in LUNG10 + [FIB] if f != F]].fillna(0).sum(1) == 0
grp = {"陽性": tr.y == 1, "整體正常句": tr.neg_type == "absent_整體正常句",
       "unmentioned 無其他肺病 <60": un & iso & (tr.age < 60), "unmentioned 無其他肺病 ≥60": un & iso & (tr.age >= 60),
       "unmentioned 有肋膜積液": un & (tr["y_" + PE] == 1), "unmentioned 有纖維化": un & (tr["y_" + FIB] == 1)}
bins = np.linspace(-5, 3, 50)
for g, m in grp.items():
    ax.hist(logit(tr.loc[m, "s"]), bins=bins, density=True, histtype="step", lw=1.6, label=f"{g} (n={int(m.sum())})")
ax.set_xlabel("現行分數 logit（train OOF）"); ax.set_ylabel("密度"); ax.legend(fontsize=7); ax.set_title("肺塌陷：分數分布")
fig.tight_layout(); fig.savefig(FG + "fig2_score_by_group.png", dpi=130); plt.close(fig)

# fig3 age: prevalence, AUROC, mean score by decade
Q4 = pd.read_csv(T + "q4_age_strata.csv"); q4 = Q4[Q4["分層"] == "10 歲"]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
x = np.arange(len(q4))
axs[0].bar(x, q4["陽性率"], color=C1); axs[0].set_title("陽性率"); axs[0].set_xticks(x, q4["年齡層"], rotation=30)
axs[1].plot(x, q4["AUROC"], "o-", color=C1, label="train OOF"); axs[1].plot(x, q4["dev_AUROC"], "s--", color=C3, label="dev")
axs[1].axhline(M.pipe(lambda z: auroc(z[z.split == "train"].y, z[z.split == "train"].s)), color="grey", ls=":", label="整體 OOF")
axs[1].set_title("年齡層內 AUROC"); axs[1].set_xticks(x, q4["年齡層"], rotation=30); axs[1].legend(fontsize=7); axs[1].set_ylim(.55, .85)
axs[2].plot(x, q4["陽性平均分數"], "o-", color=C2, label="陽性"); axs[2].plot(x, q4["陰性平均分數"], "o-", color=C1, label="陰性")
axs[2].set_title("平均分數（機率）"); axs[2].set_xticks(x, q4["年齡層"], rotation=30); axs[2].legend(fontsize=7)
fig.suptitle("肺塌陷：年齡"); fig.tight_layout(); fig.savefig(FG + "fig3_age.png", dpi=130); plt.close(fig)

# fig4 pair decomposition
PD = pd.read_csv(T + "q4_age_pair_decomposition.csv")
fig, ax1 = plt.subplots(figsize=(8, 3.8))
x = np.arange(len(PD))
ax1.bar(x, PD["佔配對"], color=C1, alpha=.6, label="佔配對比例")
ax2 = ax1.twinx(); ax2.plot(x, PD["配對AUROC"], "o-", color=C2, label="配對 AUROC"); ax2.set_ylim(.5, 1)
ax1.set_xticks(x, PD["配對類型"], rotation=20, fontsize=8); ax1.set_ylabel("佔配對"); ax2.set_ylabel("配對 AUROC")
ax1.set_title("肺塌陷：依陽性－陰性年齡差分解的配對 AUROC"); fig.legend(loc="upper left", fontsize=8, bbox_to_anchor=(.08, .9))
fig.tight_layout(); fig.savefig(FG + "fig4_age_pairs.png", dpi=130); plt.close(fig)

# fig5 top quant feature by group
try:
    K = pd.read_pickle(FA + "/work/quant_keyfeats.pkl"); S1 = pd.read_csv(T + "q8_single_feature_auc.csv")
    feats = list(S1.特徵.head(2))
    t = tr.loc[tr.index.intersection(K.index)]
    fig, axs = plt.subplots(1, len(feats), figsize=(11, 3.8))
    for ax, c in zip(np.atleast_1d(axs), feats):
        v = K.loc[t.index, c]
        lo, hi = np.nanpercentile(v, [1, 99]); b = np.linspace(lo, hi, 40)
        un_ = t.neg_type == "unmentioned"; iso_ = t[["y_" + f for f in LUNG10 + [FIB] if f != F]].fillna(0).sum(1) == 0
        for g, m, lw, col in (("陽性", t.y == 1, 2.2, "k"), ("整體正常句", t.neg_type == "absent_整體正常句", 1.3, None),
                              ("unmentioned 無其他肺病", un_ & iso_, 1.3, None), ("unmentioned 有其他肺病", un_ & ~iso_, 1.3, None)):
            ax.hist(v[m].clip(lo, hi), bins=b, density=True, histtype="step", lw=lw, color=col, label=f"{g} (n={int(m.sum())})")
        ax.set_title(c, fontsize=9); ax.legend(fontsize=6)
    fig.suptitle("肺塌陷：定量特徵（7,402 子集，train）"); fig.tight_layout(); fig.savefig(FG + "fig5_quant_top.png", dpi=130); plt.close(fig)
except Exception as e:
    print("fig5 skipped", e)
print("figs done")
