"""Figures (train OOF): fig1 subgroup AUROC raw vs age-matched; fig2 mean score by age per label group; fig3 AUROC / prevalence by kernel."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/src")
from pt_common import *

fams = {f.name for f in font_manager.fontManager.ttflist}
for c in ["Noto Sans CJK TC", "Noto Sans CJK HK", "Noto Sans CJK JP", "Droid Sans Fallback", "AR PL UMing TW"]:
    if c in fams:
        plt.rcParams["font.family"] = c; break
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": .6, "lines.linewidth": 2})
C = ["#2a78d6", "#eb6834", "#1baf7a"]
M = pd.read_pickle(FA + "/work/master.pkl"); tr = M[(M.split == "train") & M.y.notna()]
OOF = auroc(tr.y.values, tr.s.values)

# fig1: strata AUROC
Q = pd.read_csv(FA + "/tables/q1_positive_strata.csv")
keep = ["輕度字眼", "重度／明顯字眼", "瀰漫／雙側字眼", "≥3 葉", "1 葉", "合併支擴", "無支擴", "合併肺氣腫", "單純（無其他 10 類肺部病變）",
        "提到樹芽／小葉中心", "<40 歲", "≥75 歲"]
Q = Q[Q.分層.isin(keep)].sort_values("AUROC_對全部陰性")
fig, ax = plt.subplots(figsize=(7.5, 5))
yy = np.arange(len(Q))
ax.barh(yy + .2, Q["AUROC_對全部陰性"] - .5, left=.5, height=.36, color=C[0], label="AUROC（對全部陰性）")
ax.barh(yy - .2, Q["年齡配對"] - .5, left=.5, height=.36, color=C[1], label="年齡配對 AUROC（±2 歲）")
ax.set_yticks(yy); ax.set_yticklabels([f"{s}（{n}）" for s, n in zip(Q.分層, Q.n)])
ax.set_xlim(.45, .9); ax.axvline(OOF, color="#52514e", lw=1, ls="--"); ax.text(OOF + .003, len(Q) - .6, f"全部 {OOF:.3f}".replace("0.", "."), color="#52514e", fontsize=8)
ax.set_title("支氣管周圍增厚：陽性分層的 AUROC（train OOF）", loc="left"); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(FA + "/figs/fig1_subgroup_auc.png", dpi=150)

# fig2: score by age
G = [("陽性", tr.y == 1), ("absent 整體正常句", tr.neg_type == "absent_整體正常句"), ("unmentioned", tr.neg_type == "unmentioned")]
bins = np.arange(15, 96, 5)
fig, ax = plt.subplots(figsize=(7, 4))
for (nm, m), c in zip(G, C):
    d = tr[m].assign(b=pd.cut(tr.age[m], bins)).groupby("b", observed=True).s.agg(["mean", "size"])
    d = d[d["size"] >= 30]
    ax.plot([b.mid for b in d.index], d["mean"], color=c, marker="o", ms=4, label=f"{nm}（n={int(m.sum()):,}）")
ax.set_xlabel("年齡（5 歲層，≥30 例才畫）"); ax.set_ylabel("現行最佳模型平均分數"); ax.legend(frameon=False)
ax.set_title("分數隨年齡上升；年長層陰陽差距縮小", loc="left"); fig.tight_layout(); fig.savefig(FA + "/figs/fig2_score_by_age.png", dpi=150)

# fig3: kernel
K = pd.read_csv(FA + "/tables/q6_by_scanner.csv"); K = K[K.參數 == "kernel"].sort_values("盛行率")
fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
yy = np.arange(len(K))
axs[0].barh(yy, K.盛行率 * 100, color=C[0], height=.6); axs[0].set_xlabel("盛行率 %")
axs[0].set_yticks(yy); axs[0].set_yticklabels([f"{k}（{n:,}）" for k, n in zip(K.值, K.n)])
axs[1].barh(yy + .18, K.AUROC - .5, left=.5, color=C[0], height=.34, label="AUROC")
axs[1].barh(yy - .18, K.年齡配對 - .5, left=.5, color=C[1], height=.34, label="年齡配對")
axs[1].set_xlim(.5, .9); axs[1].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
fig.suptitle("依 reconstruction kernel：盛行率與 AUROC（train OOF）", x=.02, ha="left")
fig.tight_layout(); fig.savefig(FA + "/figs/fig3_kernel.png", dpi=150)
print("ok", plt.rcParams["font.family"])
