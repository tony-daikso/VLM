#!/usr/bin/env python3
"""B 組 figure: ΔAUROC forest plot (gain over the comparison baseline, 95 % patient / pair bootstrap CI), train OOF vs dev."""
import os
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T = B + "/tables"
for p in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
          "/usr/share/fonts/truetype/arphic/uming.ttc"):
    if os.path.exists(p):
        fm.fontManager.addfont(p); plt.rcParams["font.family"] = fm.FontProperties(fname=p).get_name(); break
g = pd.read_csv(T + "/fusion_gain_bootstrap.csv"); c = pd.read_csv(T + "/confound_gain_bootstrap.csv")
w = pd.read_csv(T + "/within_pair_groups.csv")
rows = []
r = g[g.model == "fuse_lr"]
for s in ("train_OOF", "dev"):
    x = r[r.set == s].iloc[0]; rows.append(("① 全部特徵 vs s5（未校正）", s, x.gain, x.CI95_lo, x.CI95_hi))
for (f, b_), lab in [(("s5+年齡性別", "s5"), "② 只加年齡性別 vs s5"), (("s5+年齡性別+全部特徵", "s5+年齡性別"), "③ 全部特徵 vs s5+年齡性別"),
                     (("s5+年齡性別+只異質性(G2-G6)", "s5+年齡性別"), "④ 只異質性 vs s5+年齡性別")]:
    for s in ("train_OOF", "dev"):
        x = c[(c.fused == f) & (c.base == b_) & (c.set == s)].iloc[0]; rows.append((lab, s, x.gain, x.CI95_lo, x.CI95_hi))
x = w[w.model == "s5+全部特徵"].iloc[0]
for s, gcol, ccol in (("train_OOF", "OOF_gain", "OOF_CI"), ("dev", "dev_gain", "dev_CI")):
    lo, hi = [float(v) for v in x[ccol].split("~")]; rows.append(("⑤ 配對內（條件式）全部特徵 vs s5", s, x[gcol], lo, hi))
d = pd.DataFrame(rows, columns=["cmp", "set", "gain", "lo", "hi"])
labs = list(dict.fromkeys(d.cmp))
fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=150); fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
for i, lab in enumerate(labs):
    for s, off, col, mk in (("train_OOF", -0.14, "#2a78d6", "o"), ("dev", 0.14, "#52514e", "s")):
        x = d[(d.cmp == lab) & (d.set == s)].iloc[0]; y = len(labs) - 1 - i + off
        ax.plot([x.lo, x.hi], [y, y], color=col, lw=2, solid_capstyle="round")
        ax.plot(x.gain, y, mk, color=col, ms=8, mec="#fcfcfb", mew=2, label=("train 5-fold OOF" if s == "train_OOF" else "dev") if i == 0 else None)
        ax.text(x.hi + 0.002, y, f"{x.gain:+.3f}", va="center", fontsize=8, color="#52514e")
ax.axvline(0, color="#0b0b0b", lw=1)
ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs[::-1], fontsize=9, color="#0b0b0b")
ax.set_xlabel("ΔAUROC（①–④）／Δ配對一致率（⑤），95% bootstrap CI", fontsize=9, color="#52514e")
ax.grid(axis="x", color="#e4e3df", lw=0.6); [s.set_visible(False) for s in ax.spines.values()]
ax.tick_params(colors="#52514e", labelsize=8); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
ax.set_title("馬賽克衰減：5 mm 小葉異質性特徵的增益（case-control 子集 3,636 例）", fontsize=10, color="#0b0b0b", loc="left")
fig.tight_layout(); fig.savefig(B + "/figs/gain_forest.png", facecolor=fig.get_facecolor()); print("ok")
