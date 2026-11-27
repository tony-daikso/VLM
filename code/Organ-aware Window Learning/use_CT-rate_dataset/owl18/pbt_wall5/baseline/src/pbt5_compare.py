#!/usr/bin/env python3
"""pbt_wall5/baseline: paired comparison 5 mm baseline vs thin-slice references, same rows, same patient bootstrap.
PBT (支氣管周圍增厚): labels L0 (v6 binary) and L1/L2/L3 確定 vs 陰性 (pbt3 v3, unchanged);
  thin refs = H.B (pbt3/train3 final, H_B_p) and opt6 v6 calibrated (master s).
BRX (支氣管擴張): v6 binary; thin ref = opt6 v6 calibrated (master s_bronchiectasis).
Metrics: AUROC, age-matched AUROC (radar_probe.matched_auc, exact +-2 y), kernel-stratified AUROC (within-kernel, weighted by
#positives, kernels with >=20 pos & >=20 neg), proxy-decile-stratified AUROC (proxy = LR on the thin opt6 scores of the other
17 classes + age, train 5-fold OOF by split.csv fold; dev proxy = train-fit; deciles within each set, strata >=10/10).
Patient-level bootstrap 1000 (OOF seed 0, dev seed 1); delta CI = percentile of paired replicate differences.
Note: thin scores are used only as references and (proxy) as an evaluation stratifier, never as 5 mm model inputs.
Writes tables/compare_long.csv, tables/compare_main.md"""
import os
import sys

import numpy as np
import pandas as pd

O18 = "/media/daikso/Tony/CT-rate/owl18"
OUT = O18 + "/pbt_wall5/baseline"
sys.path.insert(0, O18 + "/peribronchial_thickening_analysis/src")
sys.path.insert(0, OUT + "/src")
from pt_common import FINDINGS, auroc, boot_counts, fmt, logit, md_table  # noqa: E402

NB = int(os.environ.get("NB", 1000))
M = pd.read_pickle(O18 + "/peribronchial_thickening_analysis/work/master.pkl")
L = pd.read_csv(O18 + "/pbt3/labels/pbt3_labels.csv").set_index("volume").reindex(M.index)
S5 = pd.read_csv(OUT + "/scores_train_oof_and_dev.csv").set_index("volume").reindex(M.index)
TH = pd.read_csv(O18 + "/pbt3/train3/oof/scores_train_oof_and_dev.csv", index_col=0).reindex(M.index)
assert S5.score_pbt.notna().all() and TH.H_B_p.notna().all()
assert np.allclose(TH.ref.values, M.s.values, atol=1e-5)
VARIANT = S5.variant.iloc[0]


class AgeM:
    """exact +-tol matched AUROC (radar_probe.matched_auc) with bootstrap weights (copied from pbt3_train.py)."""

    def __init__(self, y, s, age, tol=2):
        ok = ~np.isnan(y) & ~np.isnan(s) & ~np.isnan(age)
        self.idx = np.where(ok)[0]
        y, s, age = y[ok], s[ok], np.round(age[ok]).astype(int)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        self.g = []
        for a in np.unique(age[pos]):
            p = pos[age[pos] == a]; n = neg[np.abs(age[neg] - a) <= tol]
            if len(n):
                n = n[np.argsort(s[n], kind="mergesort")]; sn = s[n]
                self.g.append((p, n, np.searchsorted(sn, s[p], "left"), np.searchsorted(sn, s[p], "right")))

    def __call__(self, w=None):
        w = np.ones(len(self.idx)) if w is None else np.asarray(w, float)[self.idx]
        num = den = 0.0
        for p, n, lo, hi in self.g:
            cw = np.r_[0.0, np.cumsum(w[n])]; wp = w[p]
            num += (wp * (cw[lo] + .5 * (cw[hi] - cw[lo]))).sum(); den += wp.sum() * cw[-1]
        return num / den if den else np.nan


def strata_auc(y, s, st, w=None, minp=20, minn=20):
    w = np.ones(len(y)) if w is None else w
    num = den = 0.
    for k in np.unique(st):
        m = st == k
        if (y[m] == 1).sum() < minp or (y[m] == 0).sum() < minn:
            continue
        wp = (w[m] * (y[m] == 1)).sum()
        if wp == 0 or (w[m] * (y[m] == 0)).sum() == 0:
            continue
        num += auroc(y[m], s[m], w[m]) * wp; den += wp
    return num / den if den else np.nan


oth17 = {"pbt": [f for f in FINDINGS if f != "peribronchial_thickening"], "brx": [f for f in FINDINGS if f != "bronchiectasis"]}


def proxy(y, d_all, tgt, trm_all):
    """proxy score for all rows of d_all with label y (NaN = unused): train OOF by fold, dev from train fit."""
    from sklearn.linear_model import LogisticRegression
    X = np.c_[logit(d_all[["s_" + f for f in oth17[tgt]]].values), d_all.age.fillna(50).values[:, None] / 50]
    ok = ~np.isnan(y); P = np.full(len(y), np.nan)
    fo = d_all.fold.values
    for k in np.unique(fo[trm_all]):
        f = trm_all & ok & (fo != k); s_ = trm_all & (fo == k)
        P[s_] = LogisticRegression(max_iter=3000).fit(X[f], y[f]).predict_proba(X[s_])[:, 1]
    f = trm_all & ok
    P[~trm_all] = LogisticRegression(max_iter=3000).fit(X[f], y[f]).predict_proba(X[~trm_all])[:, 1]
    return P


y3 = {v: L["y3_" + v].values for v in ("L1", "L2", "L3")}
TGT = [("pbt", "L0", "支氣管周圍增厚 L0（v6 二元）", L.y_L0.values.astype(float))]
for v in ("L1", "L2", "L3"):
    TGT.append(("pbt", v, f"支氣管周圍增厚 {v} 確定 vs 陰性", np.where(y3[v] == 2, 1.0, np.where(y3[v] == 0, 0.0, np.nan))))
TGT.append(("pbt", "L1p", "支氣管周圍增厚 L1 確定＋可能 vs 陰性", np.where(y3["L1"] >= 1, 1.0, np.where(y3["L1"] == 0, 0.0, np.nan))))
TGT.append(("brx", "v6", "支氣管擴張（v6 二元）", M.y_bronchiectasis.values.astype(float)))

SC = {"pbt": {"5mm": S5.score_pbt.values, "thin_HB": TH.H_B_p.values, "thin_opt6": M.s.values},
      "brx": {"5mm": S5.score_bronchiectasis.values, "thin_opt6": M["s_bronchiectasis"].values}}
REF = {"pbt": ["thin_HB", "thin_opt6"], "brx": ["thin_opt6"]}
trm_all = (M.split == "train").values
rows = []
for tgt, lv, name, yall in TGT:
    pr_all = proxy(yall, M, tgt, trm_all)
    for setn, sm, seed in (("OOF", trm_all, 0), ("dev", ~trm_all, 1)):
        m = sm & ~np.isnan(yall)
        d = M[m]; y = yall[m]; age = d.age.values.astype(float); kern = d.kernel.astype(str).values
        dec = pd.qcut(pd.Series(pr_all[m]).rank(method="first"), 10, labels=False).values
        W = boot_counts(d.patient_id.values, NB, seed)
        vals, boots = {}, {}
        for sn, sall in SC[tgt].items():
            s = sall[m]; am = AgeM(y, s, age)
            vals[sn] = {"AUROC": auroc(y, s), "年齡配對": am(), "kernel層內": strata_auc(y, s, kern),
                        "proxy十分位層內": strata_auc(y, s, dec, minp=10, minn=10)}
            boots[sn] = {"AUROC": np.array([auroc(y, s, w) for w in W]), "年齡配對": np.array([am(w) for w in W]),
                         "kernel層內": np.array([strata_auc(y, s, kern, w) for w in W]),
                         "proxy十分位層內": np.array([strata_auc(y, s, dec, w, 10, 10) for w in W])}
        for met in ("AUROC", "年齡配對", "kernel層內", "proxy十分位層內"):
            r = {"target": tgt, "label": lv, "名稱": name, "set": setn, "指標": met,
                 "n陽性": int((y == 1).sum()), "n陰性": int((y == 0).sum())}
            for sn in SC[tgt]:
                r[sn] = vals[sn][met]
                r[sn + "_lo"], r[sn + "_hi"] = np.nanpercentile(boots[sn][met], [2.5, 97.5])
            for rf in REF[tgt]:
                dlt = boots["5mm"][met] - boots[rf][met]
                r[f"Δ5mm-{rf}"] = vals["5mm"][met] - vals[rf][met]
                r[f"Δ5mm-{rf}_lo"], r[f"Δ5mm-{rf}_hi"] = np.nanpercentile(dlt, [2.5, 97.5])
            rows.append(r)
            print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()}, flush=True)
R = pd.DataFrame(rows)
R.insert(0, "variant_5mm", VARIANT)
R.to_csv(OUT + "/tables/compare_long.csv", index=False)


def ci(x, lo, hi):
    return f"{fmt(x)} [{fmt(lo)}, {fmt(hi)}]"


def dci(x, lo, hi):
    return f"{x:+.3f} [{lo:+.3f}, {hi:+.3f}]".replace("0.", ".")


lines = [f"# 5 mm 基準分類器 vs 薄切參考（配對，同一病例、同一病人 bootstrap {NB} 次）", "",
         f"5 mm 模型：`{VARIANT}`（nodule_enc cases_t5 模擬 5 mm 輸入特徵）。薄切＝H·B（pbt3/train3 final）與 opt6 v6 calibrated，只當參考。",
         "train 5-fold OOF 為主；dev 只看方向。test_locked 未讀。", ""]
for tgt in ("pbt", "brx"):
    refs = REF[tgt]
    hdr = "| 標籤 | set | 指標 | n陽/陰 | 5 mm | " + " | ".join(f"薄切 {r_[5:]}" for r_ in refs) + " | " + \
        " | ".join(f"Δ 5mm−{r_[5:]} [CI]" for r_ in refs) + " |"
    lines += [f"## {'支氣管周圍增厚' if tgt == 'pbt' else '支氣管擴張'}", "", hdr, "|" + "---|" * (5 + 2 * len(refs))]
    for _, r in R[R.target == tgt].iterrows():
        lines.append(f"| {r['名稱']} | {r.set} | {r['指標']} | {r.n陽性}/{r.n陰性} | {ci(r['5mm'], r['5mm_lo'], r['5mm_hi'])} | " +
                     " | ".join(ci(r[rf], r[rf + '_lo'], r[rf + '_hi']) for rf in refs) + " | " +
                     " | ".join(dci(r[f'Δ5mm-{rf}'], r[f'Δ5mm-{rf}_lo'], r[f'Δ5mm-{rf}_hi']) for rf in refs) + " |")
    lines.append("")
open(OUT + "/tables/compare_main.md", "w").write("\n".join(lines))
print("\n".join(lines))
print("DONE ok")
