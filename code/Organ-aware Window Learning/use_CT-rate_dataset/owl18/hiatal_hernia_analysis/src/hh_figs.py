"""Figures for the 食道裂孔疝氣 report (static PNG, light surface).  Reads tables/ + work/."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_analysis/src")
from hh_common import *

for f in ["Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans CJK SC", "AR PL UMing TW", "WenQuanYi Zen Hei", "Droid Sans Fallback"]:
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f; break
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": .6, "axes.unicode_minus": False})
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
T = FA + "/tables/"; Fg = FA + "/figs/"

# fig1 subgroup AUROC
q = pd.read_csv(T + "q1_positive_groups.csv")
q = q[(q.n >= 20)]
lab = q.子群.str.replace("（", "\n（", regex=False).tolist()
y = np.arange(len(q))
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.barh(y + .2, q["AUROC 對全部陰性"], .38, color=C1, label="AUROC")
ax.barh(y - .2, q["年齡配對"], .38, color=C2, label="年齡配對 AUROC（±2 歲）")
for i, (a, b, n) in enumerate(zip(q["AUROC 對全部陰性"], q["年齡配對"], q.n)):
    ax.text(a + .003, i + .2, f"{a:.3f}", va="center", fontsize=8, color="#0b0b0b")
    ax.text(b + .003, i - .2, f"{b:.3f}", va="center", fontsize=8, color="#0b0b0b")
ax.set_yticks(y, [f"{l}  n={n}" for l, n in zip(lab, q.n)], fontsize=8)
ax.set_xlim(.6, 1.0); ax.invert_yaxis(); ax.set_xlabel("AUROC（train 5-fold OOF，陽性子群 對 全部陰性）")
ax.axvline(.9, color="#52514e", lw=.8, ls="--"); ax.legend(loc="lower right", fontsize=8, frameon=False)
ax.set_title("食道裂孔疝氣：陽性子群的 AUROC", fontsize=11, loc="left")
fig.tight_layout(); fig.savefig(Fg + "fig1_subgroup_auc.png", dpi=150); plt.close(fig)

# fig2 reporting style
s = pd.read_csv(T + "q3d_style_negatives.csv")
fig, ax = plt.subplots(figsize=(7, 4.8))
ax.scatter(s["觀察／預期"], s["陰性分數 − 同年齡陰性平均"], s=s.n / 12, color=C1, edgecolor="#fcfcfb", linewidth=2, zorder=3)
for _, r in s.iterrows():
    ax.annotate(f"群 {int(r.文字風格群)}（n={int(r.n)}，{r.報告盛行率 * 100:.1f}%）", (r["觀察／預期"], r["陰性分數 − 同年齡陰性平均"]),
                xytext=(6, 3), textcoords="offset points", fontsize=7.5, color="#52514e")
ax.axhline(0, color="#52514e", lw=.8); ax.axvline(1, color="#52514e", lw=.8, ls="--")
ax.set_xscale("log"); ax.set_xlabel("報告盛行率 ÷ 年齡性別預期盛行率（log）")
ax.set_ylabel("此群陰性的模型分數 − 同年齡陰性平均")
ax.set_title("報告寫法群：越少寫疝氣的群，陰性分數越高（疑似漏報）", fontsize=11, loc="left")
fig.tight_layout(); fig.savefig(Fg + "fig2_reporting_style.png", dpi=150); plt.close(fig)

# fig3 distal oesophagus calibre by group
M = pd.read_pickle(FA + "/work/master.pkl").join(pd.read_pickle(FA + "/work/quant_all.pkl")[["q_eso_distal_max_mm2"]])
tr = M[M.split == "train"]
groups = [("陰性 <40 歲", (tr.y == 0) & (tr.age < 40)), ("陰性 40–59", (tr.y == 0) & (tr.age >= 40) & (tr.age < 60)),
          ("陰性 ≥60", (tr.y == 0) & (tr.age >= 60)), ("小×滑動型", (tr.sizeg == "small") & (tr.typeg == "sliding")),
          ("滑動型（未寫大小）", (tr.sizeg == "nosize") & (tr.typeg == "sliding")), ("泛稱", (tr.typeg == "notype")),
          ("混合型／大", (tr.typeg == "parae") | (tr.sizeg == "large"))]
data = [tr.loc[m, "q_eso_distal_max_mm2"].dropna().values for _, m in groups]
fig, ax = plt.subplots(figsize=(8, 4.6))
bp = ax.boxplot(data, vert=True, showfliers=False, widths=.55, patch_artist=True, medianprops=dict(color="#0b0b0b", lw=1.5))
for i, b in enumerate(bp["boxes"]):
    b.set_facecolor(C1 if i < 3 else C2); b.set_alpha(.75); b.set_edgecolor("#52514e")
ax.set_xticks(range(1, len(groups) + 1), [f"{g}\nn={len(d)}" for (g, _), d in zip(groups, data)], fontsize=8)
ax.set_ylabel("遠端食道最大截面積（mm²）")
ax.set_title("TS 把疝囊標成 esophagus：遠端截面積隨疝氣程度上升", fontsize=11, loc="left")
fig.tight_layout(); fig.savefig(Fg + "fig3_eso_distal_by_group.png", dpi=150); plt.close(fig)
print("figs done", plt.rcParams["font.family"])
