"""Figures for pbt3 eval_existing (train OOF): fig1 score distribution by 3-class group; fig2 AUROC forest L0/L1/L2;
fig3 per-kernel AUROC L0 vs L1."""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/src")
from pt_common import *

E = os.environ.get("PBT3_E", O + "/pbt3/eval_existing"); LD = os.environ.get("PBT3_LD", O + "/pbt3/labels")
os.makedirs(E + "/figs", exist_ok=True)
fams = {f.name for f in font_manager.fontManager.ttflist}
for c in ["Noto Sans CJK TC", "Noto Sans CJK HK", "Noto Sans CJK JP", "Droid Sans Fallback", "AR PL UMing TW"]:
    if c in fams:
        plt.rcParams["font.family"] = c; break
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": .6, "lines.linewidth": 2})
C = {"L0": "#2a78d6", "L1": "#eb6834", "L2": "#1baf7a", "L3": "#6250d6"}
VER = str(json.load(open(LD + "/DONE.json")).get("version", "?"))

M = pd.read_pickle(FA + "/work/master.pkl")
L = pd.read_csv(LD + "/pbt3_labels.csv"); L = L.set_index("volume" if "volume" in L.columns else L.columns[0])
L = L[L.index.isin(M.index)].rename(columns=lambda c: "L_" + c)
D = M.join(L)
OTH = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]
D["n_oth"] = D[["y_" + f for f in OTH]].fillna(0).sum(1)
tr = D[(D.split == "train") & D.s.notna()]
EO = json.load(open(E + "/logs/eval_out.json")); thr = EO["thr_spec80"]; VERS = EO.get("versions", ["L0", "L1", "L2"])

# fig1: score (logit) distribution by 3-class group, one figure per version
for V in VERS[1:]:
    c1 = pd.to_numeric(tr["L_y3_" + V], errors="coerce"); lung = tr.n_oth > 0
    G = [("確定：有其他肺病", (c1 == 2) & lung), ("確定：單純", (c1 == 2) & ~lung), ("可能", c1 == 1),
         ("陰性：有其他肺病", (c1 == 0) & lung), ("陰性：無其他肺病", (c1 == 0) & ~lung)]
    col = ["#eb6834", "#eb6834", "#eda100", "#2a78d6", "#2a78d6"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    data = [logit(tr.s[m].values) for _, m in G]
    bp = ax.boxplot(data, vert=False, widths=.55, showfliers=False, patch_artist=True, medianprops=dict(color="#0b0b0b", lw=1.5))
    for b, c in zip(bp["boxes"], col):
        b.set_facecolor(c); b.set_alpha(.55); b.set_edgecolor(c)
    ax.set_yticks(range(1, len(G) + 1)); ax.set_yticklabels([f"{nm}（n={int(m.sum()):,}）" for nm, m in G])
    for v, ls in (("L0", "--"), (V, ":")):
        ax.axvline(logit(thr[v]), color="#52514e", lw=1, ls=ls)
        ax.text(logit(thr[v]) + (.05 if v == "L0" else -.05), len(G) + .45, f"{v} spec .80", fontsize=8, color="#52514e",
                ha="left" if v == "L0" else "right")
    ax.set_xlabel("現行最佳模型分數（logit；盒＝四分位、鬚＝1.5 IQR）")
    ax.set_title(f"支氣管周圍增厚 {V} 三分類：各組分數分佈（train OOF，標籤 {VER}）", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(E + f"/figs/fig1_score_by_group_{V}.png", dpi=150); plt.close(fig)

# fig2: forest of AUROC (OOF) with CI, L0/L1/L2
R = pd.read_csv(E + "/tables/t1_contrasts.csv"); R = R[R.set == "OOF"]
order = ["主：確定 vs 陰性", "防捷徑：確定 vs 有其他肺病的陰性", "防捷徑：確定（有其他肺病）vs 有其他肺病的陰性",
         "防捷徑：確定（單純，無其他肺病）vs 陰性", "防捷徑：確定（單純）vs 無其他肺病的陰性", "明確增厚（clear）vs 陰性",
         "確定 vs 可能", "可能 vs 陰性"]
order = [o for o in order if o in set(R["比較"])]
fig, ax = plt.subplots(figsize=(8.5, 6.2))
nv = len(VERS); off = lambda j: (nv - 1) / 2 * .2 - j * .2
for j, v in enumerate(VERS):
    for i, nm in enumerate(order):
        r = R[(R.label == v) & (R["比較"] == nm)]
        if r.empty or pd.isna(r.AUROC.iloc[0]):
            continue
        r = r.iloc[0]; yy = len(order) - 1 - i + off(j)
        ax.plot([r.CI_lo, r.CI_hi], [yy, yy], color=C.get(v, "#52514e"), lw=2)
        ax.plot(r.AUROC, yy, "o", color=C[v], ms=6, mec="#fcfcfb", mew=1.5, label=v if i == 0 else None)
        ax.plot(r["年齡配對"], yy, "D", color=C[v], ms=4, mfc="#fcfcfb", label=f"{v} 年齡配對" if i == 0 else None)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order[::-1], fontsize=8.5)
ax.set_xlabel("AUROC（實心＝AUROC 與 95% CI；空心菱形＝年齡配對 ±2 歲）")
ax.axvline(.5, color="#52514e", lw=.8)
ax.legend(frameon=False, fontsize=7.5, ncol=nv, loc="upper center", bbox_to_anchor=(.35, -.12))
ax.set_title("只換標籤：主指標與防捷徑指標（train OOF，現行最佳分數，不重訓）", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(E + "/figs/fig2_auc_forest.png", dpi=150); plt.close(fig)

# fig3: per-kernel
K = pd.read_csv(E + "/tables/t2_kernel.csv"); K = K[K.set == "OOF"].sort_values("n")
fig, ax = plt.subplots(figsize=(7, 3.8))
yy = np.arange(len(K))
nv = len(VERS); h = .8 / nv
for j, v in enumerate(VERS):
    ax.barh(yy + ((nv - 1) / 2 - j) * h, K[f"{v}_AUROC"] - .5, left=.5, height=h * .9, color=C.get(v, "#52514e"), label=v)
ax.set_yticks(yy); ax.set_yticklabels([f"{k}（{n:,}）" for k, n in zip(K.kernel, K.n)])
ax.set_xlim(.5, 1); ax.set_xlabel("確定 vs 陰性 AUROC（kernel 內）"); ax.legend(frameon=False, loc="lower right")
ax.set_title("各 reconstruction kernel 內 AUROC（train OOF）", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(E + "/figs/fig3_kernel_auc.png", dpi=150); plt.close(fig)
print("ok", plt.rcParams["font.family"])
