"""Figures (train OOF): fig1 age by label group; fig2 mean score by age; fig3 subgroup AUROC raw vs age-matched;
fig4 LAA-950 by kernel for young negatives vs positives (quant subset).  Adapted from fibrosis_analysis/fa_figs.py."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/emphysema_analysis/src")
from em_common import *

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
a0 = auroc(tr.y.values, tr.s.values)

fig, ax = plt.subplots(figsize=(7, 4))
for (nm, m), c in zip(G, C):
    h, _ = np.histogram(tr.age[m].dropna(), bins); ax.plot(bins[:-1] + 2.5, 100 * h / h.sum(), color=c, label=f"{nm}（n={int(m.sum()):,}）")
ax.set_xlabel("年齡"); ax.set_ylabel("佔該組 %"); ax.set_title("肺氣腫：各標籤組的年齡分布（train）", loc="left")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FA + "/figs/fig1_age_by_group.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 4))
for (nm, m), c in zip(G, C):
    d = tr[m].assign(b=pd.cut(tr.age[m], bins)).groupby("b", observed=True).s.agg(["mean", "size"])
    d = d[d["size"] >= 30]
    ax.plot([b.mid for b in d.index], d["mean"], color=c, marker="o", ms=4, label=nm)
ax.set_xlabel("年齡（5 歲層，≥30 例才畫）"); ax.set_ylabel("現行最佳模型平均分數"); ax.legend(frameon=False)
ax.set_title("肺氣腫：分數隨年齡上升", loc="left"); fig.tight_layout(); fig.savefig(FA + "/figs/fig2_score_by_age.png", dpi=150)

Q = pd.read_csv(FA + "/tables/q1_positive_groups.csv")
Q = Q[(Q.n >= 50) & (Q.key != "__all")].sort_values("AUROC 對全部陰性")
fig, ax = plt.subplots(figsize=(7.5, 4.5))
yy = np.arange(len(Q))
ax.barh(yy + .2, Q["AUROC 對全部陰性"] - .5, left=.5, height=.36, color=C[0], label="AUROC（對全部陰性）")
ax.barh(yy - .2, Q["年齡配對 對全部陰性"] - .5, left=.5, height=.36, color=C[1], label="年齡配對 AUROC（±2 歲）")
ax.set_yticks(yy); ax.set_yticklabels([f"{s.split('（')[0]}（{n}）" for s, n in zip(Q["子群"], Q.n)])
ax.set_xlim(.5, 1.0); ax.axvline(a0, color="#52514e", lw=1, ls="--"); ax.text(a0 + .003, len(Q) - .5, f"全部 {fmt(a0)}", color="#52514e", fontsize=8)
ax.set_title("肺氣腫陽性子群的 AUROC", loc="left"); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(FA + "/figs/fig3_subgroup_auc.png", dpi=150)

K = pd.read_csv(FA + "/tables/q6_kernel_confound.csv")
K = K[K.kernel != "其他"]
fig, ax = plt.subplots(figsize=(7.5, 4))
xx = np.arange(len(K))
ax.bar(xx - .2, K["陰性<50歲 LAA950 中位數%"], width=.38, color=C[0], label="陰性、<50 歲")
ax.bar(xx + .2, K["陽性 LAA950 中位數%"], width=.38, color=C[1], label="肺氣腫陽性")
ax.set_xticks(xx); ax.set_xticklabels([f"{k}{'（銳利）' if s else ''}\nn={n}" for k, s, n in zip(K.kernel, K["銳利"], K.n)], fontsize=8)
ax.set_ylabel("LAA-950 中位數（%）"); ax.legend(frameon=False)
ax.set_title("LAA-950 主要反映重建 kernel，不是肺氣腫", loc="left")
fig.tight_layout(); fig.savefig(FA + "/figs/fig4_laa950_by_kernel.png", dpi=150)
print("ok", plt.rcParams["font.family"])
