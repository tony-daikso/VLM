"""Figures for the 小葉間隔增厚 analysis (train OOF).  fig1 AUROC by stratum, fig2 score by group, fig3 mean score by age."""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/septal_thickening_analysis/src")
from st_common import *
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, INK, MUTED, SURF = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#fcfcfb"
FG = FA + "/figs/"; T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
tr = M[(M.split == "train") & M.y.notna()]


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


# fig1: AUROC within strata
c = pd.read_csv(T + "q3_context_strata.csv").set_index("分層")
co = pd.read_csv(T + "q3_cooccurrence.csv").set_index("其他疾病")
rows = [("全部（現行 OOF）", auroc(tr.y, tr.s)),
        ("肺浸潤陰性內", co.loc["肺浸潤", "間隔增厚AUROC_該病陰性內"]), ("肺浸潤陽性內", co.loc["肺浸潤", "間隔增厚AUROC_該病陽性內"]),
        ("肋膜積液陰性內", co.loc["肋膜積液", "間隔增厚AUROC_該病陰性內"]), ("肋膜積液陽性內", co.loc["肋膜積液", "間隔增厚AUROC_該病陽性內"]),
        ("實質化陽性內", co.loc["實質化", "間隔增厚AUROC_該病陽性內"]), ("心臟肥大陽性內", co.loc["心臟肥大", "間隔增厚AUROC_該病陽性內"]),
        ("報告未提 COVID", c.loc["報告未提 COVID", "AUROC"]), ("報告提 COVID／病毒性肺炎", c.loc["報告提 COVID／病毒性肺炎", "AUROC"]),
        ("報告提水腫／鬱血", c.loc["報告提水腫／鬱血", "AUROC"]), ("肺浸潤陽性且提 COVID", c.loc["肺浸潤陽性且報告提 COVID", "AUROC"])]
lab = [r[0] for r in rows][::-1]; val = [r[1] for r in rows][::-1]
fig, ax = plt.subplots(figsize=(7.5, 5.2), facecolor=SURF); style(ax)
ax.barh(lab, val, color=[BLUE if v >= .9 else ORANGE if v < .8 else "#8fb5e6" for v in val], height=.6)
ax.axvline(.90, color=INK, ls="--", lw=1); ax.text(.902, len(lab) - .4, "目標 .90", color=INK, fontsize=9)
for i, v in enumerate(val):
    ax.text(v + .004, i, f"{v:.3f}".replace("0.", "."), va="center", fontsize=8, color=MUTED)
ax.set_xlim(.6, 1.0); ax.set_xlabel("小葉間隔增厚 AUROC（train 5-fold OOF）", color=MUTED)
ax.set_title("分層後的 AUROC：在「有肺浸潤／水腫」病例中掉到 .68–.78", color=INK, fontsize=11)
plt.tight_layout(); plt.savefig(FG + "fig1_auc_by_stratum.png", dpi=150); plt.close()

# fig2: score distribution by group
OP = "y_lung_opacity"
G = [("陽性＋肺浸潤", (tr.y == 1) & (tr[OP] == 1)), ("陽性 無肺浸潤", (tr.y == 1) & (tr[OP] == 0)),
     ("陰性＋肺浸潤", (tr.y == 0) & (tr[OP] == 1)), ("陰性 無肺浸潤\n（unmentioned）", (tr.y == 0) & (tr[OP] == 0) & (tr.neg_type == "unmentioned")),
     ("陰性 整體正常句", tr.neg_type == "absent_整體正常句")]
fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURF); style(ax)
data = [logit(tr.s[m].values) for _, m in G]
bp = ax.boxplot(data, vert=True, widths=.5, showfliers=False, patch_artist=True)
for i, b in enumerate(bp["boxes"]):
    b.set_facecolor(BLUE if i < 2 else ORANGE); b.set_alpha(.75); b.set_edgecolor(MUTED)
for k in ("medians",):
    for l in bp[k]:
        l.set_color(INK)
ax.set_xticks(range(1, len(G) + 1)); ax.set_xticklabels([f"{g}\nn={int(m.sum()):,}" for g, m in G], fontsize=8)
ax.set_ylabel("現行分數 logit", color=MUTED)
ax.set_title("有肺浸潤的陰性分數接近陽性；無肺浸潤的陽性被壓低", color=INK, fontsize=11)
plt.tight_layout(); plt.savefig(FG + "fig2_score_by_group.png", dpi=150); plt.close()

# fig3: mean score (logit) by age, positives vs negatives
bins = np.arange(15, 95, 5)
tr2 = tr.assign(ab=pd.cut(tr.age, bins), ls=logit(tr.s.values))
fig, ax = plt.subplots(figsize=(7.5, 4.0), facecolor=SURF); style(ax)
for yv, col, nm in ((1, BLUE, "陽性"), (0, ORANGE, "陰性")):
    g = tr2[tr2.y == yv].groupby("ab", observed=True).ls.agg(["median", "size"])
    g = g[g["size"] >= 20]
    x = [iv.mid for iv in g.index]
    ax.plot(x, g["median"], color=col, lw=2, marker="o", ms=5, label=nm)
    ax.text(x[-1] + 1, g["median"].iloc[-1], nm, color=INK, fontsize=9, va="center")
ax.set_xlabel("年齡", color=MUTED); ax.set_ylabel("分數 logit 中位數", color=MUTED); ax.legend(frameon=False)
ax.set_title("陰性分數隨年齡上升（Spearman .59），年輕陽性難抓", color=INK, fontsize=11)
plt.tight_layout(); plt.savefig(FG + "fig3_score_by_age.png", dpi=150); plt.close()
print("figs done")
