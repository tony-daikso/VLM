"""Figures (train OOF): fig1 age distribution by label group; fig2 mean score by age; fig3 subgroup AUROC raw vs age-matched."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/fibrosis_analysis/src")
from fa_common import *

fams = {f.name for f in font_manager.fontManager.ttflist}
for c in ["Noto Sans CJK TC", "Noto Sans CJK HK", "Noto Sans CJK JP", "Droid Sans Fallback", "AR PL UMing TW"]:
    if c in fams:
        plt.rcParams["font.family"] = c; break
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": .6, "lines.linewidth": 2})
C = ["#2a78d6", "#eb6834", "#1baf7a"]
M = pd.read_pickle(FA + "/work/master.pkl"); tr = M[(M.split == "train") & M.y.notna()]
G = [("陽性", tr.y == 1), ("absent 整體正常句", tr.neg_type == "absent_整體正常句"), ("unmentioned", tr.neg_type == "unmentioned")]
bins = np.arange(15, 96, 5)

fig, ax = plt.subplots(figsize=(7, 4))
for (nm, m), c in zip(G, C):
    h, _ = np.histogram(tr.age[m].dropna(), bins); ax.plot(bins[:-1] + 2.5, 100 * h / h.sum(), color=c, label=f"{nm}（n={int(m.sum()):,}）")
ax.set_xlabel("年齡"); ax.set_ylabel("佔該組 %"); ax.set_title("纖維化後遺症：各標籤組的年齡分布（train）", loc="left")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FA + "/figs/fig1_age_by_group.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 4))
for (nm, m), c in zip(G, C):
    d = tr[m].assign(b=pd.cut(tr.age[m], bins)).groupby("b", observed=True).s.agg(["mean", "size"])
    d = d[d["size"] >= 30]
    ax.plot([b.mid for b in d.index], d["mean"], color=c, marker="o", ms=4, label=nm)
ax.set_xlabel("年齡（5 歲層，≥30 例才畫）"); ax.set_ylabel("現行最佳模型平均分數"); ax.legend(frameon=False)
ax.set_title("分數隨年齡上升；同年齡內陽性與陰性只差一小段", loc="left"); fig.tight_layout(); fig.savefig(FA + "/figs/fig2_score_by_age.png", dpi=150)

Q = pd.read_csv(FA + "/tables/q1_positive_groups.csv")
Q = Q[(Q.n >= 50) & (Q.key != "__all")].sort_values("AUROC 對全部陰性")
fig, ax = plt.subplots(figsize=(7.5, 4.5))
yy = np.arange(len(Q))
ax.barh(yy + .2, Q["AUROC 對全部陰性"] - .5, left=.5, height=.36, color=C[0], label="AUROC（對全部陰性）")
ax.barh(yy - .2, Q["年齡配對 對全部陰性"] - .5, left=.5, height=.36, color=C[1], label="年齡配對 AUROC（±2 歲）")
ax.set_yticks(yy); ax.set_yticklabels([f"{s.split('（')[0]}（{n}）" for s, n in zip(Q["子群"], Q.n)])
ax.set_xlim(.5, .9); ax.axvline(.715, color="#52514e", lw=1, ls="--"); ax.text(.717, len(Q) - .5, "全部 .715", color="#52514e", fontsize=8)
ax.set_title("陽性子群的 AUROC：只有間質性纖維化群明顯可分", loc="left"); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(FA + "/figs/fig3_subgroup_auc.png", dpi=150)
print("ok", plt.rcParams["font.family"])
