"""Figures for the 小葉間隔增厚 pure-5 mm analysis (tables from sa_analyze.py)."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sa_common import *

for p in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",):
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "font.size": 10})
T = FA + "/tables/"; G = FA + "/figs/"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#b9b8b3"

# fig1: 18-finding ranking, OOF AUROC with CI; septal highlighted
rk = pd.read_csv(T + "t1_rank18_5mm.csv").sort_values("OOF AUROC")
fig, ax = plt.subplots(figsize=(7.5, 6.2))
col = [ORANGE if f == F else BLUE for f in rk.finding]
yy = np.arange(len(rk))
ax.barh(yy, rk["OOF AUROC"] - 0.5, left=0.5, color=col, height=0.62)
ax.errorbar(rk["OOF AUROC"], yy, xerr=[rk["OOF AUROC"] - rk["OOF lo"], rk["OOF hi"] - rk["OOF AUROC"]], fmt="none", ecolor="#0b0b0b", lw=1)
ax.scatter(rk["dev AUROC"], yy, marker="D", s=22, color="#0b0b0b", zorder=3, label="dev（只看方向）")
ax.set_yticks(yy, rk["疾病"]); ax.set_xlim(0.5, 1.0); ax.set_xlabel("AUROC（純 5 mm，train OOF，95% CI）")
ax.grid(axis="x", color="#e4e3df", lw=0.8); ax.set_axisbelow(True)
ax.legend(loc="lower right", frameon=False)
ax.set_title("18 類疾病 5 mm OOF AUROC 排名（橘＝小葉間隔增厚）", loc="left")
fig.tight_layout(); fig.savefig(G + "fig1_rank18_5mm.png", dpi=150); plt.close(fig)

# fig2: gap decomposition, AUROC of all positives vs each negative group + share of misordered pairs
gd = pd.read_csv(T + "t5_gap_negative_groups.csv").sort_values("陰性分組", ascending=False)
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True, gridspec_kw={"width_ratios": [1.2, 1]})
yy = np.arange(len(gd)); lab = [g.split(" ", 1)[1] if " " in g else g for g in gd["陰性分組"]]
lab = [f"{l}\n（n={n:,}）" for l, n in zip(lab, gd["陰性數"])]
a = axs[0]
a.barh(yy, gd["AUROC（全部陽性 vs 此組）"] - 0.5, left=0.5, color=BLUE, height=0.6)
a.errorbar(gd["AUROC（全部陽性 vs 此組）"], yy, xerr=[gd["AUROC（全部陽性 vs 此組）"] - gd["lo"], gd["hi"] - gd["AUROC（全部陽性 vs 此組）"]], fmt="none", ecolor="#0b0b0b", lw=1)
a.set_yticks(yy, lab, fontsize=8.5); a.set_xlim(0.5, 1.0); a.set_xlabel("AUROC（全部陽性 vs 此陰性組）")
a.grid(axis="x", color="#e4e3df", lw=0.8); a.set_axisbelow(True)
b = axs[1]
b.barh(yy, gd["占錯序對 %"], color=ORANGE, height=0.6)
for i, v in enumerate(gd["占錯序對 %"]):
    b.text(v + 0.8, i, f"{v:.0f}%", va="center", fontsize=9, color="#0b0b0b")
b.set_xlabel("占全部錯序（陰性分數 > 陽性）配對 %"); b.set_xlim(0, max(gd["占錯序對 %"]) * 1.2)
b.grid(axis="x", color="#e4e3df", lw=0.8); b.set_axisbelow(True)
fig.suptitle("小葉間隔增厚：AUROC 差距來自哪一群陰性（train OOF，純 5 mm）", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(G + "fig2_gap_negative_groups.png", dpi=150); plt.close(fig)

# fig3: subtypes + age bands
sb = pd.read_csv(T + "t9_subtypes.csv"); ab = pd.read_csv(T + "t3_age_band.csv").dropna(subset=["lo"])
rows = [(f"年齡 {r['年齡帶']}", r["AUROC"], r["lo"], r["hi"], int(r["陽性"])) for _, r in ab.iterrows()]
rows += [(f"{r['子類']}", r["AUROC（vs 全部陰性）"], r["lo"], r["hi"], int(r["陽性數"])) for _, r in sb[sb["維度"].isin(["型態", "範圍", "程度字眼", "側別", "臨床脈絡"])].iterrows()]
rows = rows[::-1]
fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(rows) + 1.2))
yy = np.arange(len(rows))
v = np.array([r[1] for r in rows]); lo_ = np.array([r[2] for r in rows]); hi_ = np.array([r[3] for r in rows])
ax.errorbar(v, yy, xerr=[v - lo_, hi_ - v], fmt="o", color=BLUE, ecolor=BLUE, ms=6, lw=1.2)
ax.axvline(pd.read_csv(T + "t1_rank18_5mm.csv").set_index("finding").loc[F, "OOF AUROC"], color=ORANGE, lw=1.2, ls="--")
ax.set_yticks(yy, [f"{r[0]}（{r[4]}）" for r in rows], fontsize=8.5)
ax.set_xlabel("AUROC（此陽性子群 vs 全部陰性；年齡帶為帶內 AUROC）；虛線＝整體 OOF")
ax.grid(axis="x", color="#e4e3df", lw=0.8); ax.set_axisbelow(True)
ax.set_title("小葉間隔增厚：子類與年齡帶 AUROC（train OOF，純 5 mm）", loc="left")
fig.tight_layout(); fig.savefig(G + "fig3_subtypes_age.png", dpi=150); plt.close(fig)
print("figs ok")
