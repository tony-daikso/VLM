"""Supplement: (a) fusion of the current lung_opacity score with the existing det5mm nodule 3-class predictions (old+new detector,
labels v3; train OOF main 15,421 rows whose patients never trained the detector + dev) — does nodule evidence separate nodular
opacities / nodule-vs-opacity confusion?  (b) figures.  CPU only, no images, labels never changed.  Writes tables/q9_*.csv, figs/*.png"""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/lung_opacity_analysis/src")
from lo_common import *
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
T = FA + "/tables/"; FG = FA + "/figs/"
M = pd.read_pickle(FA + "/work/master.pkl")
DC = O + "/det5mm/cls/"
a = pd.read_csv(DC + "pred_oof_main_v3.csv", index_col="volume")[["both_logp0", "both_logp1", "both_logp2"]]
a.columns = ["lp0", "lp1", "lp2"]
b = pd.read_csv(DC + "pred_dev_v3_both.csv", index_col="volume"); b.columns = ["lp0", "lp1", "lp2"]
Dn = pd.concat([a, b])
D = M.join(Dn, how="inner")
tr = D[(D.split == "train") & D.y.notna()]; dv = D[(D.split == "dev") & D.y.notna()]
print("det5mm subset", len(tr), int(tr.y.sum()), len(dv), int(dv.y.sum()), flush=True)
yt = tr.y.values.astype(int); yd = dv.y.values.astype(int); fo = tr.fold.values


def cv(X, Xd):
    o = np.full(len(yt), np.nan)
    for k in sorted(np.unique(fo)):
        m = fo == k
        o[m] = LogisticRegression(max_iter=3000).fit(X[~m], yt[~m]).predict_proba(X[m])[:, 1]
    return o, LogisticRegression(max_iter=3000).fit(X, yt).predict_proba(Xd)[:, 1]


W = boot_counts(tr.patient_id.values, 1000, seed=7)
s0 = logit(tr.s.values); s0d = logit(dv.s.values)
base = np.array([auroc(yt, s0, w) for w in W])
rows = []
for nm, o, od in [("現行最佳（子集）", s0, s0d), ("結節偵測 3 類（單獨）", *cv(tr[["lp0", "lp1", "lp2"]].values, dv[["lp0", "lp1", "lp2"]].values)),
                  ("融合：現行＋結節偵測 3 類", *cv(np.c_[s0, tr[["lp0", "lp1", "lp2"]].values], np.c_[s0d, dv[["lp0", "lp1", "lp2"]].values])),
                  ("融合：現行＋結節分數 logit（opt6）", *cv(np.c_[s0, logit(tr.s_lung_nodule.values)], np.c_[s0d, logit(dv.s_lung_nodule.values)]))]:
    bs = np.array([auroc(yt, o, w) for w in W]) - base
    pn = (tr.y == 0).values | ((tr.y == 1) & tr.grp.isin(["nodular", "tib"])).values
    pnd = (dv.y == 0).values | ((dv.y == 1) & dv.grp.isin(["nodular", "tib"])).values
    rows.append({"模型": nm, "OOF": auroc(yt, o), "ΔOOF_CI": f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]",
                 "OOF年齡配對": matched_auc(yt, o, tr.age.values), "OOF 結節狀／樹芽陽性 對 全部陰性": auroc(yt[pn], o[pn]),
                 "dev": auroc(yd, od), "dev 結節狀／樹芽陽性": auroc(yd[pnd], od[pnd])})
Q9 = pd.DataFrame(rows); Q9.to_csv(T + "q9_det5mm_fusion.csv", index=False); print(Q9.to_string(), flush=True)

# ---------- figures
tr = M[M.split == "train"]
Q1 = pd.read_csv(T + "q1_positive_groups.csv")
q1 = Q1[Q1["子群"] != "全部陽性"].sort_values("AUROC_對全部陰性")
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.barh(q1["子群"] + " (n=" + q1.n.astype(str) + ")", q1["AUROC_對全部陰性"], color="#4C78A8", label="對全部陰性")
ax.scatter(q1["年齡配對_對全部陰性"], range(len(q1)), color="#E45756", zorder=3, label="年齡配對")
ax.axvline(.9, ls="--", c="grey"); ax.set_xlim(.5, 1); ax.set_xlabel("AUROC（train OOF）"); ax.legend(loc="lower right", fontsize=8)
ax.set_title("肺浸潤：各陽性子群 AUROC"); fig.tight_layout(); fig.savefig(FG + "fig1_subgroup_auc.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
grp = {"陽性 GGO 型": (tr.y == 1) & (tr.pattern == "ground_glass"), "陽性 含實質化": (tr.y == 1) & tr.pattern.isin(["mixed", "consolidation"]),
       "absent（否認句）": tr.status == "absent", "unmentioned 無積液／肺塌陷": (tr.status == "unmentioned") & (tr.y_pleural_effusion == 0) & (tr.y_atelectasis == 0),
       "unmentioned 有積液或肺塌陷": (tr.status == "unmentioned") & ((tr.y_pleural_effusion == 1) | (tr.y_atelectasis == 1))}
bins = np.linspace(-7, 6, 60)
for g, m in grp.items():
    ax.hist(logit(tr.loc[m, "s"]), bins=bins, density=True, histtype="step", lw=1.6, label=f"{g} (n={int(m.sum())})")
ax.set_xlabel("現行分數 logit（train OOF）"); ax.set_ylabel("密度"); ax.legend(fontsize=7); ax.set_title("肺浸潤：分數分布")
fig.tight_layout(); fig.savefig(FG + "fig2_score_by_group.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
t = tr[tr.y.notna()].copy(); t["ab"] = (t.age // 5) * 5
for lab_, m, c in (("陽性", t.y == 1, "#E45756"), ("absent", t.status == "absent", "#4C78A8"), ("unmentioned", t.status == "unmentioned", "#F58518")):
    g = t[m].groupby("ab").s.mean(); ax.plot(g.index, g.values, marker="o", ms=3, label=lab_, c=c)
ax.set_xlabel("年齡（5 歲一組）"); ax.set_ylabel("平均分數"); ax.legend(); ax.set_title("肺浸潤：各年齡的平均分數")
fig.tight_layout(); fig.savefig(FG + "fig3_score_by_age.png", dpi=130); plt.close(fig)
print("figs done")
