"""neg_quant supplementary table + figures (reads neg_quant/work_nq.pkl, tables/nq_*.csv, ../work/master.pkl, quant_raw.pkl).
 tables/nq_like_same_comorbid_pos.csv : share of unmentioned-c negatives with GBM z >= median of c-positives, and the
   clean-referenced mixture bound (upper bound: comorbidity's own effect on the score is attributed to thickening)
 figs/nq_fig1_poslike.png  : 像陽性比例 per group (age+sex+kernel corrected GBM z vs uncorrected)
 figs/nq_fig2_within.png   : within-comorbidity positives vs unmentioned negatives, age-matched AUROC + CI
 figs/nq_fig3_wallthk.png  : quantisation of the existing wall-thickness features"""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/src")
from pt_common import *

NQ = FA + "/neg_quant"
fams = {f.name for f in font_manager.fontManager.ttflist}
for c in ["Noto Sans CJK TC", "Noto Sans CJK HK", "Noto Sans CJK JP", "Droid Sans Fallback", "AR PL UMing TW"]:
    if c in fams:
        plt.rcParams["font.family"] = c; break
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": .6, "lines.linewidth": 2})
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"

W = pd.read_pickle(NQ + "/work_nq.pkl")
M = pd.read_pickle(FA + "/work/master.pkl").loc[W.index]
pos, neg = W.y == 1, W.y == 0
iso = W.n_oth == 0
clean = neg & iso
un = neg & (W.neg_type == "unmentioned")
COM = [("肺氣腫", M.y_emphysema == 1), ("支氣管擴張", M.y_bronchiectasis == 1),
       ("樹芽／細支氣管炎字眼", M.c_tib_any.fillna(False).astype(bool) | M.c_bronchitis_any.fillna(False).astype(bool)),
       ("馬賽克衰減", M.y_mosaic_attenuation_pattern == 1), ("小葉間隔增厚", M.y_interlobular_septal_thickening == 1),
       ("肺浸潤", M.y_lung_opacity == 1), ("實質化", M.y_consolidation == 1), ("肺塌陷", M.y_atelectasis == 1),
       ("纖維化後遺症", M.y_pulmonary_fibrotic_sequela == 1), ("肺結節", M.y_lung_nodule == 1)]
z = W.z_qg
rows = []
for nm, cm in COM:
    Pc, Nc = pos & cm, un & cm
    med = z[Pc].median()
    sh_n, sh_c = (z[Nc] >= med).mean(), (z[clean] >= med).mean()
    # age-restricted version: clean and Nc restricted to the c-positives' age IQR
    lo, hi = W.age[Pc].quantile([.25, .75])
    a_n, a_c = Nc & W.age.between(lo, hi), clean & W.age.between(lo, hi)
    rows.append({"共病": nm, "n陽性": int(Pc.sum()), "n unmentioned陰性": int(Nc.sum()),
                 "同共病陽性 GBM z 中位": med, "unmentioned 陰性 ≥ 同共病陽性中位 %": 100 * sh_n, "乾淨陰性 ≥ 同共病陽性中位 %": 100 * sh_c,
                 "混合上限 %（以乾淨為無增厚參考）": 100 * float(np.clip((sh_n - sh_c) / (.5 - sh_c), 0, 1)),
                 "陽性年齡 IQR 內：unmentioned ≥ 中位 %": 100 * (z[a_n] >= med).mean(), "陽性年齡 IQR 內：乾淨 ≥ 中位 %": 100 * (z[a_c] >= med).mean(),
                 "n 乾淨（年齡 IQR 內）": int(a_c.sum())})
S = pd.DataFrame(rows)
S.to_csv(NQ + "/tables/nq_like_same_comorbid_pos.csv", index=False)
print(S.round(2).to_string(), flush=True)

# ---- fig1
G = pd.read_csv(NQ + "/tables/nq_groups_main.csv")
G = G[G.n >= 20].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(8.2, .36 * len(G) + 1.4))
yy = np.arange(len(G))[::-1]
ax.hlines(yy, G["未校正：GBM分數≥陽性中位 %"], G["GBM 像陽性比例%"], color="#c3c2b7", lw=1.2, zorder=1)
ax.scatter(G["未校正：GBM分數≥陽性中位 %"], yy, s=40, facecolor="#fcfcfb", edgecolor=GREY, lw=1.5, zorder=2, label="未校正（原始 GBM 分數）")
ax.scatter(G["GBM 像陽性比例%"], yy, s=46, color=BLUE, edgecolor="#fcfcfb", lw=1.5, zorder=3, label="年齡＋性別＋kernel 校正後（z）")
cl = G.loc[G.組 == "乾淨陰性（無其他肺病）", "GBM 像陽性比例%"].iloc[0]
ax.axvline(50, color=ORANGE, lw=1, ls="--"); ax.text(50.5, yy[0] + .3, "陽性 = 50%", color="#52514e", fontsize=8)
ax.axvline(cl, color=AQUA, lw=1, ls="--"); ax.text(cl + .5, yy[0] + .3, f"乾淨陰性 {cl:.0f}%", color="#52514e", fontsize=8)
for y_, (_, r) in zip(yy, G.iterrows()):
    ax.text(max(r["GBM 像陽性比例%"], r["未校正：GBM分數≥陽性中位 %"]) + 1, y_, f"{r['GBM 像陽性比例%']:.0f}%  (n={int(r.n)})",
            va="center", fontsize=7.5, color="#52514e")
ax.set_yticks(yy); ax.set_yticklabels(G.組, fontsize=8.5)
ax.set_xlim(0, 68); ax.set_xlabel("氣道＋密度 GBM 分數 ≥ 陽性中位數的比例（%）")
ax.set_title("各群「像陽性」比例（7,399 例子集，train OOF＋dev）", fontsize=10, loc="left")
ax.legend(loc="lower right", fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(NQ + "/figs/nq_fig1_poslike.png", dpi=160); plt.close(fig)

# ---- fig2
Wc = pd.read_csv(NQ + "/tables/nq_within_comorbid.csv").dropna(subset=["GBM 年齡配對"])
fig, ax = plt.subplots(figsize=(7.6, .42 * len(Wc) + 1.5))
yy = np.arange(len(Wc))[::-1]
for k, (tag, col, off) in enumerate([("GBM", BLUE, .13), ("現行模型", ORANGE, -.13)]):
    ci = Wc[f"{tag} 年齡配對 95%CI"].str.split("–", expand=True).astype(float)
    ax.hlines(yy + off, ci[0], ci[1], color=col, lw=1.6)
    ax.scatter(Wc[f"{tag} 年齡配對"], yy + off, s=34, color=col, edgecolor="#fcfcfb", lw=1.2, zorder=3,
               label={"GBM": "氣道＋密度 GBM（z）", "現行模型": "現行影像模型"}[tag])
    ax.axvline(Wc[f"{tag} 陽性對乾淨基準(年齡配對)"].iloc[0], color=col, lw=1, ls=":")
ax.axvline(.5, color=GREY, lw=1)
ax.set_yticks(yy); ax.set_yticklabels([f"{r.共病}（{int(r.n陽性)} 對 {int(r['n unmentioned陰性'])}）" for _, r in Wc.iterrows()], fontsize=8.5)
ax.set_xlim(.45, .85); ax.set_xlabel("同共病內：陽性 對 unmentioned 陰性，年齡配對 AUROC（95% CI）")
ax.set_title("共病內可分性（點線＝陽性對乾淨陰性的基準）", fontsize=10, loc="left")
ax.legend(loc="lower right", fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(NQ + "/figs/nq_fig2_within.png", dpi=160); plt.close(fig)

# ---- fig3: wall-thickness quantisation
Q = pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl")
fig, axs = plt.subplots(1, 3, figsize=(10, 2.8))
for ax, c, t in zip(axs, ["a_aw_wt_med_all", "a_aw_wt_p90_all", "a_aw_dlum_med_all"], ["壁厚中位（mm）", "壁厚 p90（mm）", "腔徑中位（mm）"]):
    vc = Q[c].round(3).value_counts().sort_index()
    vc = vc[vc >= 5]
    ax.bar(range(len(vc)), 100 * vc.values / vc.sum(), color=BLUE, width=.6)
    ax.set_xticks(range(len(vc))); ax.set_xticklabels([f"{v:.2f}" for v in vc.index], fontsize=8)
    ax.set_title(f"{t}：{Q[c].nunique()} 種值", fontsize=9, loc="left"); ax.set_ylabel("% 病例", fontsize=8)
fig.suptitle("現有壁厚特徵被量化（單位 ≈ 0.395 mm = chamfer 距離 ×½×0.79 mm 體素）", fontsize=9.5, x=.01, ha="left")
fig.tight_layout(); fig.savefig(NQ + "/figs/nq_fig3_wallthk.png", dpi=160); plt.close(fig)
print("ok", plt.rcParams["font.family"])
