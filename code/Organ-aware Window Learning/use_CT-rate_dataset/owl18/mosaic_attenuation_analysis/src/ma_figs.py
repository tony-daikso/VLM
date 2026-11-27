"""Figures (train OOF): fig1 age distribution by label group; fig2 mean score by age; fig3 positive-stratum AUROC raw vs
age-matched; fig4 lung volume (inspiration level) by group and sex on the 7,402 quant subset."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_attenuation_analysis/src")
from ma_common import *

fams = {f.name for f in font_manager.fontManager.ttflist}
for c in ["Noto Sans CJK TC", "Noto Sans CJK HK", "Noto Sans CJK JP", "Droid Sans Fallback", "AR PL UMing TW"]:
    if c in fams:
        plt.rcParams["font.family"] = c; break
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": .6, "lines.linewidth": 2})
C = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"]
M = pd.read_pickle(FA + "/work/master.pkl"); tr = M[(M.split == "train") & M.y.notna()]
G = [("陽性", tr.y == 1), ("absent 整體正常句", tr.neg_type == "absent_整體正常句"), ("unmentioned", tr.neg_type == "unmentioned")]
bins = np.arange(15, 96, 5)

fig, ax = plt.subplots(figsize=(7, 4))
for (nm, m), c in zip(G, C):
    h, _ = np.histogram(tr.age[m].dropna(), bins); ax.plot(bins[:-1] + 2.5, 100 * h / h.sum(), color=c, label=f"{nm}（n={int(m.sum()):,}）")
ax.set_xlabel("年齡"); ax.set_ylabel("佔該組 %"); ax.set_title("馬賽克衰減：各標籤組的年齡分布（train）", loc="left")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FA + "/figs/fig1_age_by_group.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 4))
for (nm, m), c in zip(G, C):
    d = tr[m].assign(b=pd.cut(tr.age[m], bins)).groupby("b", observed=True).s.agg(["mean", "size"])
    d = d[d["size"] >= 30]
    ax.plot([b.mid for b in d.index], d["mean"], color=c, marker="o", ms=4, label=nm)
ax.set_xlabel("年齡（5 歲層，≥30 例才畫）"); ax.set_ylabel("現行最佳模型平均分數"); ax.legend(frameon=False)
ax.set_title("分數隨年齡上升；同年齡內陽性仍明顯高於陰性", loc="left"); fig.tight_layout(); fig.savefig(FA + "/figs/fig2_score_by_age.png", dpi=150)

Q = pd.read_csv(FA + "/tables/q1_positive_strata.csv")
Q = Q[(Q.n >= 100)].copy()
Q["lab"] = Q["分層"].str.split("=").str[1] + "（" + Q.n.astype(str) + "）"
Q = Q.sort_values("AUROC 對全部陰性")
fig, ax = plt.subplots(figsize=(8, 7))
yy = np.arange(len(Q))
ax.barh(yy + .2, Q["AUROC 對全部陰性"] - .5, left=.5, height=.36, color=C[0], label="AUROC（對全部陰性）")
ax.barh(yy - .2, Q["年齡配對 對全部陰性"] - .5, left=.5, height=.36, color=C[1], label="年齡配對 AUROC（±2 歲）")
ax.set_yticks(yy); ax.set_yticklabels(Q.lab, fontsize=8)
ax.set_xlim(.5, 1.0); ax.axvline(.864, color="#52514e", lw=1, ls="--"); ax.text(.866, len(Q) - .6, "全部 .864", color="#52514e", fontsize=8)
ax.set_title("陽性分層的 AUROC：年齡配對後各層都落在 .78–.87", loc="left"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.06), ncol=2)
fig.tight_layout(); fig.savefig(FA + "/figs/fig3_subgroup_auc.png", dpi=150)

X = pd.read_pickle(FA + "/work/quant.pkl")["X"]
t = tr[tr.index.isin(X.index)]
grp = np.select([t.y == 1, t.neg_type == "absent_整體正常句", t.y == 0], ["陽性", "整體正常句", "unmentioned"], "")
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, sx, sxn in [(axs[0], "F", "女性"), (axs[1], "M", "男性")]:
    for (nm, c) in zip(["陽性", "整體正常句", "unmentioned"], C):
        m = (grp == nm) & (t.sex == sx).values
        v = X.loc[t.index[m], "q_lung_ml"].dropna() / 1000
        h, e = np.histogram(v, np.arange(1, 8.01, .25)); ax.plot(e[:-1] + .125, 100 * h / max(h.sum(), 1), color=c, label=f"{nm}（n={m.sum()}）")
    ax.set_xlabel("TS 肺容積（L）"); ax.set_title(f"{sxn}", loc="left"); ax.legend(frameon=False, fontsize=8)
axs[0].set_ylabel("佔該組 %")
fig.suptitle("陽性的肺容積較小（吸氣較淺／肺較密），男女皆然（7,402 例定量子集）", x=.01, ha="left")
fig.tight_layout(); fig.savefig(FA + "/figs/fig4_lung_volume_by_group.png", dpi=150)
print("ok", plt.rcParams["font.family"])
