#!/usr/bin/env python3
"""Figures (train OOF): 1) median 5 mm lung volume per age band by label; 2) share of the D0 AUROC gap per subgroup."""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/A_labels_age/src")
from ma5_common import *
font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .6, "axes.axisbelow": True})
NEG, POS, INK = "#2a78d6", "#eb6834", "#333"
M = pd.read_pickle(A + "/work/master_scored.pkl"); tr = M[(M.split == "train") & M.y.notna()].copy()
bins = list(range(20, 95, 5)); tr["ab"] = pd.cut(tr.age, bins, right=False)
g = tr.groupby(["ab", "y"], observed=True).lung_raw_ml.agg(["median", "size"]).reset_index()
g = g[g["size"] >= 20]; g["x"] = g.ab.map(lambda i: i.left + 2.5).astype(float)
fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
for yv, c, nm in ((0, NEG, "陰性"), (1, POS, "陽性")):
    d = g[g.y == yv]
    ax.plot(d.x, d["median"] / 1000, color=c, lw=2, marker="o", ms=5, mec="white", mew=1.5)
    ax.annotate(nm, (d.x.iloc[-1], d["median"].iloc[-1] / 1000), xytext=(6, 0), textcoords="offset points", color=INK, va="center")
ax.set_xlabel("年齡（5 歲一層，每層每組 ≥20 例）", color=INK); ax.set_ylabel("5 mm mask 肺容積中位數（L）", color=INK)
ax.set_title("馬賽克衰減：同年齡層內陽性肺容積仍較小（train）", color=INK, loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(A + "/figs/fig1_lungvol_by_age.png"); plt.close(fig)
G = pd.read_csv(A + "/tables/q4_gap_decomposition.csv")
fig, axs = plt.subplots(1, 2, figsize=(11, 5.5), dpi=150)
for ax, side, c in ((axs[0], "陽性", POS), (axs[1], "陰性", NEG)):
    d = G[(G["側"] == side) & G["切法"].isin(["字眼／制式句", "伴隨發現", "陰性類型", "肺容積"])].copy()
    d["lab"] = d["切法"] + "｜" + d["子群"].astype(str) + f"（n=" + d.n.astype(str) + "）"
    d = d.iloc[::-1]
    ax.barh(d.lab, d["占缺口%"], color=c, height=.6, edgecolor="white", linewidth=2)
    for yy, v, s in zip(range(len(d)), d["占缺口%"], d["占該側%"]):
        ax.text(v + .5, yy, f"{v:.0f}%（占{side} {s:.0f}%）", va="center", fontsize=7.5, color=INK)
    ax.set_title(f"{side}子群占 D0 缺口（1−AUROC）的比例", loc="left", fontsize=10.5, color=INK)
    ax.tick_params(labelsize=7.5); ax.set_xlim(0, max(d["占缺口%"]) * 1.45)
fig.tight_layout(); fig.savefig(A + "/figs/fig2_gap_decomposition.png"); plt.close(fig)
print("figs done")
