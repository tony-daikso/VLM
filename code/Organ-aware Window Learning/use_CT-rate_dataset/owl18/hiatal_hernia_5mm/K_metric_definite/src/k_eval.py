#!/usr/bin/env python3
"""食道裂孔疝氣 5 mm — K_metric_definite：新主指標「明確 vs 陰性」重算整張階梯表（只評估，不重新訓練任何模型、不改標籤）。

新主指標
  明確（陽性）＝label=1 且 A_baseline/work/strata_cols.csv 的 tier＝「T1_大型或混合／食道旁」（train 134、dev 16）
  陰性      ＝label=0（train 18,471、dev 2,031）
  可能      ＝其他 label=1（小型、滑動型、未寫大小、T2b 中度）→ 排除，不參與計算
舊主指標（次要欄位）＝全部陽性 vs 陰性（與 D_fusion 相同）。
每個 AUROC：病人層級 bootstrap 95% CI（1000 次）、年齡配對 AUROC（±2 歲，實作逐字取自 D_fusion/src/d_fusion.py）及其 95% CI（1000 次）。
bootstrap 權重與 D_fusion 相同（train seed 0、dev seed 1、同列順序），新指標只是在同一組權重上取子集 → 新舊指標、各模型之間都是配對的。
資產全部 5 mm 血統（A／B／C／D／G_r4／H_trunk／I_mil 既有分數檔）；test_locked 只讀 id 清單做斷言；dev 只評一次；選模型只看 train OOF。
輸出：K_metric_definite/tables/*.csv、K_metric_definite/work/k_eval_log.txt。不改任何既有檔案。
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

R = "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm"
O = "/media/daikso/Tony/CT-rate/owl18"
A5 = O + "/all5mm"
K = R + "/K_metric_definite"
for d in ("tables", "work"):
    os.makedirs(K + "/" + d, exist_ok=True)
T1N = "T1_大型或混合／食道旁"
AGE_TOL = 2.0; NB = 1000; EPS = 1e-6
NJ = int(os.environ.get("NJ", "6"))
FORBID = ("/masks/", "ctrate_radar.h5", "ft_cache", "A6000", "hiatal_hernia_analysis", "_thin", "thinhw", "out_repro",
          "deprecated", "Tony_backup", "test_locked")
LOG = []
t0 = time.time()


def say(*a):
    s = " ".join(str(x) for x in a)
    LOG.append(s); print(s, flush=True)


def guard(p):
    assert not any(f in p for f in FORBID), "forbidden (thin / locked) path: " + p
    return p


# ======================================================================= metrics：逐字取自 D_fusion/src/d_fusion.py
def auroc(y, s, w=None):
    y = np.asarray(y, float); s = np.asarray(s, float)
    ok = ~np.isnan(y) & ~np.isnan(s); y, s = y[ok], s[ok]
    w = np.ones_like(y) if w is None else np.asarray(w, float)[ok]
    if y.min() == y.max():
        return np.nan
    o = np.argsort(s, kind="mergesort"); s, y, w = s[o], y[o], w[o]
    _, inv = np.unique(s, return_inverse=True)
    negw = np.bincount(inv, w * (1 - y)); posw = np.bincount(inv, w * y)
    below = np.cumsum(negw) - negw + .5 * negw
    d = posw.sum() * negw.sum()
    return float((posw * below).sum() / d) if d > 0 else np.nan


def matched_auc(y, p, age, w=None, tol=AGE_TOL):
    """each positive vs negatives within ±tol years, (bootstrap-)weighted; exact, grouped by positive age value."""
    y = np.asarray(y, float); p = np.asarray(p, float); age = np.asarray(age, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    ok = ~np.isnan(y) & ~np.isnan(age) & ~np.isnan(p) & (w > 0)
    y, p, age, w = y[ok], p[ok], age[ok], w[ok]
    pos = y == 1; neg = ~pos
    pa, pp, pw = age[pos], p[pos], w[pos]
    na, npp, nw = age[neg], p[neg], w[neg]
    num = den = 0.0
    for a in np.unique(pa):
        ci = pa == a; nj = np.abs(na - a) <= tol
        if not nj.any():
            continue
        s = npp[nj]; ww = nw[nj]; o = np.argsort(s, kind="mergesort"); s = s[o]; ww = ww[o]
        cw = np.concatenate([[0], np.cumsum(ww)])
        lo = np.searchsorted(s, pp[ci], "left"); hi = np.searchsorted(s, pp[ci], "right")
        num += (pw[ci] * (cw[lo] + .5 * (cw[hi] - cw[lo]))).sum(); den += pw[ci].sum() * cw[-1]
    return num / den if den else np.nan


def boot_w(pid, n=NB, seed=0):
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(pid), return_inverse=True); ng = inv.max() + 1
    return np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv] for _ in range(n)]).astype(np.float32)


lg = lambda p: np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
pct = lambda b: (float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5)))


def boot_one(y, s, age, W):
    """point + 1000 bootstrap AUROC and age-matched AUROC (rows already subset)."""
    a = auroc(y, s); m = matched_auc(y, s, age)
    ba = np.array([auroc(y, s, w) for w in W]); bm = np.array([matched_auc(y, s, age, w) for w in W])
    return a, m, ba, bm


# ======================================================================= load
say("K_metric_definite k_eval.py 開始", time.strftime("%Y-%m-%d %H:%M"))
locked = set(open(O + "/ids_test_locked.txt").read().split())   # 只讀 id 清單做斷言（影像、分數都不讀）
A = pd.read_csv(guard(R + "/A_baseline/baseline_scores.csv")).set_index("case_id")
Q = pd.read_csv(guard(R + "/B_quant/quant_oof.csv")).set_index("volume")
C = pd.concat([pd.read_csv(guard(R + "/C_cnn/cnn_oof.csv")), pd.read_csv(guard(R + "/C_cnn/cnn_dev.csv"))]).set_index("case_id")
S = pd.read_csv(guard(R + "/A_baseline/work/strata_cols.csv")).set_index("volume")
SP = pd.read_csv(guard(A5 + "/lists/split_traindev.csv")).set_index("volume")
DF = pd.read_csv(guard(R + "/D_fusion/tables/all_fusion_scores.csv")).set_index("case_id")
GS = pd.read_csv(guard(R + "/G_r4/stack/scores_all.csv")).set_index("case_id")
FS = pd.read_csv(guard(R + "/D_fusion/final_scores.csv")).set_index("case_id")
ids = A.index
assert not (set(ids) & locked), "test_locked id present"
for X, nm in ((Q, "quant"), (C, "cnn"), (S, "strata"), (SP, "split"), (DF, "D all_fusion"), (GS, "G_r4 scores_all"), (FS, "D final")):
    assert set(X.index) == set(ids), nm
assert set(A.split) == {"train", "dev"}

# base(OWL) E0、base(RADAR) lin_gate：直接讀原始 5 mm out5mm 分數檔（a_build.py 的同一路徑）
BASEF = {"owl_E0": A5 + "/heads/U4_owl_probe/out5mm/E0__sel__stdunit", "radar_lin_gate": A5 + "/heads/U3_radar_base/out5mm/lin_gate"}
M = A[["split", "fold", "label", "age", "score"]].copy()
M["patient_id"] = Q.patient_id.reindex(ids)
for k, d in BASEF.items():
    guard(d); assert "/out5mm/" in d
    a = pd.read_csv(d + "/oof_scores.csv", index_col="volume"); b = pd.read_csv(d + "/dev_scores.csv", index_col="volume")
    assert set(a.index) == set(ids[A.split == "train"]) and set(b.index) == set(ids[A.split == "dev"]), k
    assert (a.fold.reindex(ids[A.split == "train"]).values == A.fold[A.split == "train"].values).all(), k
    M[k] = pd.concat([a["hiatal_hernia"], b["hiatal_hernia"]]).reindex(ids)
M = M.join(S[["tier", "sizeg", "typeg"]])
tr_ = M.split == "train"
assert (Q.fold.reindex(ids)[tr_] == M.fold[tr_]).all() and (Q.y.reindex(ids) == M.label).all()
assert (SP.fold.reindex(ids)[tr_] == M.fold[tr_]).all() and (SP.split.reindex(ids) == M.split).all()
assert (GS.label.reindex(ids) == M.label).all() and (FS.label.reindex(ids) == M.label).all()

# 新指標分組
M["grp"] = np.where(M.label == 0, "neg", np.where(M.tier == T1N, "def", "poss"))
cnt = M.groupby(["split", "grp"]).size().unstack()
say("分組人數：\n" + cnt.to_string())
n_def = {s: int(cnt.loc[s, "def"]) for s in ("train", "dev")}
if n_def != {"train": 134, "dev": 16} or int(cnt.loc["train", "neg"]) != 18471 or int(cnt.loc["dev", "neg"]) != 2031:
    say("!! T1 人數與 label_dist.txt 第 3 節不一致，停止：", n_def); open(K + "/work/k_eval_log.txt", "w").write("\n".join(LOG)); sys.exit(2)
say("[OK] T1 明確陽性 train 134、dev 16；陰性 train 18,471、dev 2,031（與 G_r4/heads_b/label_dist.txt 第 3 節一致）")
poss_detail = M[M.grp == "poss"].groupby(["split", "tier"]).size()
say("排除的「可能」：\n" + poss_detail.to_string())

# ---- 分數集合
SC = {}
SC["base(OWL)：OWL E0"] = M.owl_E0.values
SC["base(RADAR)：RADAR lin_gate"] = M.radar_lin_gate.values
for c in DF.columns:
    SC[c] = DF[c].reindex(ids).values
GCOLS = [c for c in GS.columns if c not in ("split", "fold", "label")]
for c in GCOLS:
    if c not in SC:
        SC[c] = GS[c].reindex(ids).values
# 交叉核對
for a_, b_ in (("5 mm 基準（A）", None), ("基準＋定量＋CNN｜LR", None)):
    pass
chk = []
yy = M.label.values; trm = tr_.values
def eqauc(s1, s2, m):
    return abs(auroc(yy[m], s1[m]) - auroc(yy[m], s2[m]))
for nm, s2 in (("5 mm 基準（A）", M.score.values), ("通用頭 OWL:E0", M.owl_E0.values), ("通用頭 RADAR:lin_gate", M.radar_lin_gate.values)):
    s1 = GS[nm].reindex(ids).values if nm in GS else SC[nm]
    for part, m in (("OOF", trm), ("dev", ~trm)):
        d = eqauc(s1, s2, m); chk.append((f"{nm} 與原始分數檔 AUROC 一致（{part}）", d < 1e-9, f"|Δ|={d:.1e}"))
d3 = np.nanmax(np.abs(GS["基準＋定量＋CNN｜LR"].reindex(ids).values - DF["基準＋定量＋CNN｜LR"].reindex(ids).values))
chk.append(("G_r4 三方分數＝D_fusion 三方（逐例，CSV 精度內）", d3 < 1e-5, f"max|Δ|={d3:.1e}"))
for part, m in (("OOF", trm), ("dev", ~trm)):
    d = eqauc(GS["基準＋定量＋CNN｜LR"].reindex(ids).values, DF["基準＋定量＋CNN｜LR"].reindex(ids).values, m)
    chk.append((f"G_r4 三方 AUROC＝D_fusion 三方（{part}）", d < 1e-6, f"|Δ|={d:.1e}"))
fsl = lg(FS.score.reindex(ids).values)
for part, m in (("OOF", trm), ("dev", ~trm)):
    d = eqauc(fsl, DF["基準＋定量＋CNN｜LR"].reindex(ids).values, m)
    chk.append((f"D final_scores.csv 與 all_fusion 三方 AUROC 一致（{part}）", d < 1e-9, f"|Δ|={d:.1e}"))
for t, ok, info in chk:
    say(("  [OK] " if ok else "  [!!] ") + t + "  " + info)
assert all(ok for _, ok, _ in chk)

tr = M[M.split == "train"]; dv = M[M.split == "dev"]
PART = {}
for part, X, seed in (("OOF", tr, 0), ("dev", dv, 1)):
    W = boot_w(X.patient_id.values, NB, seed)      # 與 D_fusion 相同（列順序＝A 的順序、seed 0／1）
    sel_new = (X.grp != "poss").values
    PART[part] = dict(X=X, W=W, idx=np.where(M.split == ("train" if part == "OOF" else "dev"))[0],
                      sel={"new": sel_new, "old": np.ones(len(X), bool)},
                      y={"new": (X.grp == "def").values.astype(float), "old": X.label.values.astype(float)},
                      age=X.age.values)

# ======================================================================= 全資料 bootstrap（新、舊指標 × OOF、dev × 所有分數）
NAMES = list(SC)
jobs = []
for part, P in PART.items():
    for met in ("new", "old"):
        sel = P["sel"][met]
        for nm in NAMES:
            s = SC[nm][P["idx"]]
            jobs.append(((part, met, nm), (P["y"][met][sel], s[sel], P["age"][sel], P["W"][:, sel])))
say(f"bootstrap 工作 {len(jobs)} 個（NJ={NJ}）…")
res = Parallel(n_jobs=NJ, verbose=0)(delayed(boot_one)(*args) for _, args in jobs)
BOOT = {k: r for (k, _), r in zip(jobs, res)}
say("bootstrap 完成", round(time.time() - t0), "s")


def row_stats(part, met, nm):
    a, m, ba, bm = BOOT[(part, met, nm)]
    lo, hi = pct(ba); mlo, mhi = pct(bm)
    return dict(auroc=a, ci_lo=lo, ci_hi=hi, matched=m, m_ci_lo=mlo, m_ci_hi=mhi)


def delta(part, met, a_, b_):
    a1, m1, ba1, bm1 = BOOT[(part, met, a_)]; a0, m0, ba0, bm0 = BOOT[(part, met, b_)]
    return dict(d_auroc=a1 - a0, d_lo=pct(ba1 - ba0)[0], d_hi=pct(ba1 - ba0)[1],
                d_matched=m1 - m0, dm_lo=pct(bm1 - bm0)[0], dm_hi=pct(bm1 - bm0)[1])


# ---- 1. 階梯表
LAD = [(1, "base(OWL)", "base(OWL)：OWL E0", "all5mm/heads/U4_owl_probe/out5mm/E0__sel__stdunit/{oof,dev}_scores.csv"),
       (2, "base(RADAR)", "base(RADAR)：RADAR lin_gate", "all5mm/heads/U3_radar_base/out5mm/lin_gate/{oof,dev}_scores.csv"),
       (3, "5 mm 基準（opt6 final 5 mm）", "5 mm 基準（A）", "A_baseline/baseline_scores.csv:score"),
       (4, "＋定量（基準＋定量 LR）", "基準＋定量｜LR", "D_fusion/tables/all_fusion_scores.csv"),
       (5, "＋CNN（基準＋CNN LR）", "基準＋CNN｜LR", "D_fusion/tables/all_fusion_scores.csv"),
       (6, "三方最終（基準＋定量＋CNN LR）", "基準＋定量＋CNN｜LR", "D_fusion/tables/all_fusion_scores.csv（＝final_scores.csv）"),
       (7, "R4 堆疊（四方，未採用）", "四方：基準＋定量＋CNN＋R4-like｜LR", "G_r4/stack/scores_all.csv")]
NOTION = {1: (.819, .811, .827, .810, .784, .836, 3), 2: (.815, .806, .823, .827, .802, .852, 3),
          3: (.839, .831, .847, .841, .817, .865, 3), 4: (.855, .847, .862, .856, .833, .877, 3),
          5: (.860, .853, .868, .864, .841, .886, 3), 6: (.8614, .8539, .8688, .8653, .8423, .8865, 4),
          7: (.8617, .8542, .8690, .8658, .8430, .8869, 4)}
rows = []
for no, lab, nm, src in LAD:
    r = dict(no=no, model=lab, score_col=nm, source=src)
    for part in ("OOF", "dev"):
        P = PART[part]; X = P["X"]
        r[f"{part}_n_def"] = int((X.grp == "def").sum()); r[f"{part}_n_neg"] = int((X.grp == "neg").sum())
        r[f"{part}_n_pos_all"] = int((X.label == 1).sum())
        for met in ("new", "old"):
            for k, v in row_stats(part, met, nm).items():
                r[f"{part}_{met}_{k}"] = v
    rows.append(r)
LT = pd.DataFrame(rows)
LT.to_csv(K + "/tables/k1_ladder.csv", index=False)
say("\n舊指標核對（與 Notion 階梯表）：")
for _, r in LT.iterrows():
    n = NOTION[r.no]; dg = n[6]
    vals = [r.OOF_old_auroc, r.OOF_old_ci_lo, r.OOF_old_ci_hi, r.dev_old_auroc, r.dev_old_ci_lo, r.dev_old_ci_hi]
    ok = all(abs(round(v, dg) - t) < 10 ** (-dg) * 1.01 for v, t in zip(vals, n[:6]))
    say(f"  [{'OK' if ok else '!!'}] #{r.no} {r.model}: OOF {vals[0]:.4f} [{vals[1]:.4f},{vals[2]:.4f}] dev {vals[3]:.4f} [{vals[4]:.4f},{vals[5]:.4f}]"
        f"  Notion OOF {n[0]} ({n[1]}–{n[2]}) dev {n[3]} ({n[4]}–{n[5]})")
say("\n新指標階梯表：")
for _, r in LT.iterrows():
    say(f"  #{r.no} {r.model:28s} OOF {r.OOF_new_auroc:.4f} [{r.OOF_new_ci_lo:.4f},{r.OOF_new_ci_hi:.4f}] 配對 {r.OOF_new_matched:.4f} "
        f"[{r.OOF_new_m_ci_lo:.4f},{r.OOF_new_m_ci_hi:.4f}] | dev {r.dev_new_auroc:.4f} [{r.dev_new_ci_lo:.4f},{r.dev_new_ci_hi:.4f}] "
        f"配對 {r.dev_new_matched:.4f} [{r.dev_new_m_ci_lo:.4f},{r.dev_new_m_ci_hi:.4f}]")

# ---- 1b. 每一步 Δ（階梯相鄰步）＋ 加進三方是否有增益（R4 各版本）＋ 三方 vs 雙方／單獨
PAIRS = [("step", "base(RADAR)：RADAR lin_gate", "base(OWL)：OWL E0"),
         ("step", "5 mm 基準（A）", "base(RADAR)：RADAR lin_gate"),
         ("step", "基準＋定量｜LR", "5 mm 基準（A）"),
         ("step", "基準＋CNN｜LR", "5 mm 基準（A）"),
         ("step", "基準＋定量＋CNN｜LR", "基準＋CNN｜LR"),
         ("step", "基準＋定量＋CNN｜LR", "5 mm 基準（A）"),
         ("R4", "四方：基準＋定量＋CNN＋R4-like｜LR", "基準＋定量＋CNN｜LR"),
         ("R4", "四方去重版：基準＋定量＋CNN＋R4-like 去重｜LR", "基準＋定量＋CNN｜LR"),
         ("R4", "R4-like 取代基準：R4-like＋定量＋CNN｜LR", "基準＋定量＋CNN｜LR"),
         ("R4", "R4-like 去重版取代基準：R4D＋定量＋CNN｜LR", "基準＋定量＋CNN｜LR"),
         ("R4", "三方＋專用頭堆疊：基準＋定量＋CNN＋H｜LR", "基準＋定量＋CNN｜LR"),
         ("R4", "8base 專用堆疊取代基準：S8H＋定量＋CNN｜LR", "基準＋定量＋CNN｜LR"),
         ("R4", "R4-like 堆疊（RADAR5＋專用頭）", "RADAR5 通用頭堆疊（無專用頭，對照）"),
         ("R4", "8 base＋專用頭 堆疊", "5 mm 基準（A）"),
         ("sel", "基準＋定量＋CNN｜LR", "CNN＋定量｜LR"),
         ("sel", "基準＋定量＋CNN｜LR", "基準＋定量｜LR"),
         ("sel", "基準＋定量＋CNN｜LR", "裂孔 CNN（C）"),
         ("sel", "基準＋定量＋CNN｜LR", "基準＋定量＋CNN｜rank"),
         ("sel", "基準＋CNN｜LR", "裂孔 CNN（C）"),
         ("sel", "CNN＋定量｜LR", "裂孔 CNN（C）"),
         ("sel", "裂孔 CNN（C）", "5 mm 基準（A）"),
         ("sel", "定量 GBM（B）", "5 mm 基準（A）")]
pr = []
for kind, a_, b_ in PAIRS:
    for part in ("OOF", "dev"):
        for met in ("new", "old"):
            pr.append(dict(kind=kind, part=part, metric="明確vs陰性" if met == "new" else "全部陽性vs陰性", A=a_, B=b_, **delta(part, met, a_, b_)))
PT = pd.DataFrame(pr); PT.to_csv(K + "/tables/k4_delta_full.csv", index=False)

# ---- 全部分數的新舊指標（OOF、dev）
ALL = []
for nm in NAMES:
    r = dict(model=nm)
    for part in ("OOF", "dev"):
        for met in ("new", "old"):
            for k, v in row_stats(part, met, nm).items():
                r[f"{part}_{met}_{k}"] = v
    ALL.append(r)
AT = pd.DataFrame(ALL); AT.to_csv(K + "/tables/k1b_all_scores.csv", index=False)

# ---- 5. 模型選擇（只看 OOF）：D_fusion 規則＝融合（不含敏感度）中 OOF 年齡配對最高，再以 OOF AUROC 決勝
cand_D = [c for c in DF.columns if "｜" in c and "敏感度" not in c]
cand_G = [c for c in GCOLS if "｜LR" in c and c != "基準＋定量＋CNN｜LR"]
singles = ["5 mm 基準（A）", "定量 GBM（B）", "裂孔 CNN（C）"]
sel_rows = []
for nm in cand_D + cand_G + singles:
    r = dict(model=nm, set="D 融合（正式候選）" if nm in cand_D else ("G_r4 融合（未採用實驗）" if nm in cand_G else "單一分數（對照）"))
    for met in ("new", "old"):
        s = row_stats("OOF", met, nm)
        r[f"OOF_{met}_auroc"] = s["auroc"]; r[f"OOF_{met}_matched"] = s["matched"]
    sel_rows.append(r)
SL = pd.DataFrame(sel_rows)
for met in ("new", "old"):
    sub = SL[SL.set == "D 融合（正式候選）"].sort_values([f"OOF_{met}_matched", f"OOF_{met}_auroc"], ascending=False)
    SL[f"rankD_{met}_rule"] = SL.model.map({m: i + 1 for i, m in enumerate(sub.model)})
    sub2 = SL[SL.set == "D 融合（正式候選）"].sort_values(f"OOF_{met}_auroc", ascending=False)
    SL[f"rankD_{met}_auroc"] = SL.model.map({m: i + 1 for i, m in enumerate(sub2.model)})
    SL[f"rank_all_{met}_rule"] = SL.sort_values([f"OOF_{met}_matched", f"OOF_{met}_auroc"], ascending=False).model.pipe(
        lambda s: SL.model.map({m: i + 1 for i, m in enumerate(s)}))
SL.sort_values("rankD_new_rule").to_csv(K + "/tables/k5_selection_oof.csv", index=False)
bestD = {met: SL.loc[SL[f"rankD_{met}_rule"] == 1, "model"].iloc[0] for met in ("new", "old")}
bestD_auc = {met: SL.loc[SL[f"rankD_{met}_auroc"] == 1, "model"].iloc[0] for met in ("new", "old")}
say(f"\n模型選擇（OOF，D 規則：配對→AUROC）：舊指標選 {bestD['old']}；新指標選 {bestD['new']}")
say(f"模型選擇（OOF，只看 AUROC）：舊指標選 {bestD_auc['old']}；新指標選 {bestD_auc['new']}")
say(SL.sort_values("rankD_new_rule")[["model", "set", "OOF_new_auroc", "OOF_new_matched", "OOF_old_auroc", "OOF_old_matched",
                                      "rankD_new_rule", "rankD_old_rule", "rank_all_new_rule"]].round(4).to_string(index=False))
# 新指標下被選中的模型 vs 三方（若換掉）
extra_pairs = set()
for met in ("new",):
    for b in (bestD[met], bestD_auc[met]):
        if b != "基準＋定量＋CNN｜LR":
            extra_pairs.add(b)
top_all = SL.sort_values("rank_all_new_rule").model.head(3).tolist()
for b in top_all:
    if b != "基準＋定量＋CNN｜LR":
        extra_pairs.add(b)
xp = []
for b in sorted(extra_pairs):
    for part in ("OOF", "dev"):
        for met in ("new", "old"):
            xp.append(dict(kind="sel_switch", part=part, metric="明確vs陰性" if met == "new" else "全部陽性vs陰性", A=b,
                           B="基準＋定量＋CNN｜LR", **delta(part, met, b, "基準＋定量＋CNN｜LR")))
if xp:
    pd.DataFrame(xp).to_csv(K + "/tables/k5b_selection_switch_delta.csv", index=False)

# ======================================================================= 8. MIL（只有 fold 0）
say("\n=== MIL fold 0 ===")
F0 = tr[tr.fold == 0].copy()
z = lambda col: lg(col)
F0["z_base"] = lg(F0.score.values); F0["z_q"] = lg(Q.s_gbm.reindex(F0.index).values); F0["z_cnn"] = lg(C.score.reindex(F0.index).values)
F0["s3"] = DF["基準＋定量＋CNN｜LR"].reindex(F0.index).values; F0["s2"] = DF["基準＋CNN｜LR"].reindex(F0.index).values
for tag in ("gated_s0", "topk4_s0"):
    f = guard(R + f"/I_mil/scores/{tag}/oof_fold0.csv")
    ms = pd.read_csv(f)
    assert not ms.case_id.duplicated().any() and set(ms.case_id) == set(F0.index), tag
    ms = ms.set_index("case_id").reindex(F0.index)
    assert (ms.fold == 0).all() and (ms.split == "train").all()
    F0["mil_" + tag.split("_")[0]] = ms.score_logit.values
yF = {"new": (F0.grp == "def").values.astype(float), "old": F0.label.values.astype(float)}
selF = {"new": (F0.grp != "poss").values, "old": np.ones(len(F0), bool)}
W0 = boot_w(F0.patient_id.values, NB, 0)
say(f"fold 0：{len(F0)} 例；明確陽性 {int((F0.grp=='def').sum())}（大型 {int(((F0.grp=='def')&(F0.sizeg=='large')).sum())}、"
    f"混合／食道旁 {int(((F0.grp=='def')&(F0.typeg=='parae')).sum())}）、陰性 {int((F0.grp=='neg').sum())}、全部陽性 {int(F0.label.sum())}")
MILS = {"MIL 注意力（gated）": "mil_gated", "MIL top-4": "mil_topk4", "5 mm 基準（A）": "z_base", "裂孔 CNN（C）": "z_cnn",
        "定量 GBM（B）": "z_q", "基準＋CNN｜LR（OOF）": "s2", "三方最終｜LR（OOF）": "s3"}
jobs = []
for met in ("new", "old"):
    sel = selF[met]
    for nm, c in MILS.items():
        jobs.append(((met, nm), (yF[met][sel], F0[c].values[sel], F0.age.values[sel], W0[:, sel])))
res = Parallel(n_jobs=NJ)(delayed(boot_one)(*a) for _, a in jobs)
BM = {k: r for (k, _), r in zip(jobs, res)}
mr = []
for nm in MILS:
    r = dict(model=nm, n_def=int((F0.grp == "def").sum()), n_neg=int((F0.grp == "neg").sum()), n_pos_all=int(F0.label.sum()))
    for met in ("new", "old"):
        a, m, ba, bm = BM[(met, nm)]
        r.update({f"{met}_auroc": a, f"{met}_ci_lo": pct(ba)[0], f"{met}_ci_hi": pct(ba)[1], f"{met}_matched": m,
                  f"{met}_m_ci_lo": pct(bm)[0], f"{met}_m_ci_hi": pct(bm)[1]})
    for ref in ("裂孔 CNN（C）", "5 mm 基準（A）", "三方最終｜LR（OOF）"):
        if nm == ref:
            continue
        for met in ("new", "old"):
            a1, m1, ba1, bm1 = BM[(met, nm)]; a0, m0, ba0, bm0 = BM[(met, ref)]
            r[f"{met}_d_vs_{ref}"] = a1 - a0; r[f"{met}_d_vs_{ref}_lo"], r[f"{met}_d_vs_{ref}_hi"] = pct(ba1 - ba0)
    mr.append(r)
MT = pd.DataFrame(mr); MT.to_csv(K + "/tables/k2_mil_fold0.csv", index=False)
for _, r in MT.iterrows():
    say(f"  {r.model:20s} 新 {r.new_auroc:.4f} [{r.new_ci_lo:.4f},{r.new_ci_hi:.4f}] 配對 {r.new_matched:.4f} | 舊 {r.old_auroc:.4f} 配對 {r.old_matched:.4f}")

# MIL 加進合併：fold 0 內 5 次重複 5-fold CV LR（logit 輸入，C=1；訓練用原本 label，評估用新／舊指標）
yo = F0.label.values.astype(int)
CFG = {"三方（基準＋定量＋CNN）": ["z_base", "z_q", "z_cnn"], "三方＋MIL": ["z_base", "z_q", "z_cnn", "mil_gated"],
       "基準＋CNN": ["z_base", "z_cnn"], "基準＋CNN＋MIL": ["z_base", "z_cnn", "mil_gated"], "基準＋MIL（取代 CNN）": ["z_base", "mil_gated"]}
NREP = 5
cvp = {}
for nm, cols in CFG.items():
    X = F0[cols].values; ps = []
    for rep in range(NREP):
        p = np.zeros(len(F0))
        for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=rep).split(X, yo):
            p[b_] = LogisticRegression(C=1.0, max_iter=1000).fit(X[a_], yo[a_]).decision_function(X[b_])
        ps.append(p)
    cvp[nm] = ps
cvp["CNN 與 MIL 直接平均"] = [(F0.z_cnn.values + F0.mil_gated.values) / 2] * NREP


def cv_eval(ps, met, Wb, yv, selv, agev):
    s = [p[selv] for p in ps]
    pt = np.mean([auroc(yv[selv], q) for q in s]); pm = np.mean([matched_auc(yv[selv], q, agev[selv]) for q in s])
    return pt, pm, s


def cv_delta(psA, psB, yv, selv, agev, Wb):
    ys, ag = yv[selv], agev[selv]; Wsub = Wb[:, selv]
    dA = np.array([[auroc(ys, a[selv], w) - auroc(ys, b[selv], w) for a, b in zip(psA, psB)] for w in Wsub]).mean(1)
    dM = np.array([[matched_auc(ys, a[selv], ag, w) - matched_auc(ys, b[selv], ag, w) for a, b in zip(psA, psB)] for w in Wsub]).mean(1)
    return dA, dM


mf = []
for nm in cvp:
    r = dict(config=nm)
    for met in ("new", "old"):
        pt, pm, _ = cv_eval(cvp[nm], met, W0, yF[met], selF[met], F0.age.values)
        r[f"{met}_auroc"] = pt; r[f"{met}_matched"] = pm
    mf.append(r)
MF = pd.DataFrame(mf)
CMP = [("三方＋MIL", "三方（基準＋定量＋CNN）"), ("基準＋CNN＋MIL", "基準＋CNN"), ("基準＋MIL（取代 CNN）", "基準＋CNN"),
       ("CNN 與 MIL 直接平均", "基準＋CNN")]
dres = Parallel(n_jobs=NJ)(delayed(cv_delta)(cvp[a], cvp[b], yF[met], selF[met], F0.age.values, W0)
                           for a, b in CMP for met in ("new", "old"))
mfd = []
i = 0
for a, b in CMP:
    for met in ("new", "old"):
        dA, dM = dres[i]; i += 1
        pa = MF.set_index("config").loc[a, f"{met}_auroc"] - MF.set_index("config").loc[b, f"{met}_auroc"]
        pm = MF.set_index("config").loc[a, f"{met}_matched"] - MF.set_index("config").loc[b, f"{met}_matched"]
        per = [auroc(yF[met][selF[met]], x[selF[met]]) - auroc(yF[met][selF[met]], y_[selF[met]]) for x, y_ in zip(cvp[a], cvp[b])]
        mfd.append(dict(A=a, B=b, metric="明確vs陰性" if met == "new" else "全部陽性vs陰性", d_auroc=pa, d_lo=pct(dA)[0], d_hi=pct(dA)[1],
                        d_matched=pm, dm_lo=pct(dM)[0], dm_hi=pct(dM)[1], reps_pos=int(np.sum(np.array(per) > 0)), reps=NREP))
MF.to_csv(K + "/tables/k2b_mil_fold0_cv_fusion.csv", index=False)
pd.DataFrame(mfd).to_csv(K + "/tables/k2c_mil_fold0_cv_delta.csv", index=False)
say(MF.round(4).to_string(index=False)); say(pd.DataFrame(mfd).round(4).to_string(index=False))

# ======================================================================= 9. trunk_cavities（train 300 例試驗）
say("\n=== trunk_cavities pilot ===")
H = R + "/H_trunk"
P_ = pd.read_csv(guard(H + "/pilot_cases.csv")).set_index("case_id")
Ft = pd.read_csv(guard(H + "/feat/pilot_feats.csv")).set_index("case_id")
assert not (set(P_.index) & locked) and (A.loc[P_.index, "split"] == "train").all()
assert (A.loc[P_.index, "label"].values == P_.label.values).all()
Dp = P_.join(Ft.drop(columns=[c for c in Ft.columns if c in P_.columns]), how="left")
Dp["base"] = A.score.reindex(Dp.index); Dp["q_gbm"] = Q.s_gbm.reindex(Dp.index); Dp["final"] = FS.score.reindex(Dp.index)
Dp["pid"] = Q.patient_id.reindex(Dp.index); Dp["age"] = A.age.reindex(Dp.index)
Dp["tier"] = S.tier.reindex(Dp.index)
E = Dp[Dp.group.isin(["pos", "neg"])].copy()
E["grp"] = np.where(E.label == 0, "neg", np.where(E.tier == T1N, "def", "poss"))
say(f"pilot 評估 300 例：陽性 {int(E.label.sum())}（明確 T1 {int((E.grp=='def').sum())}：大型 {int(((E.grp=='def')&(E['size']=='large')).sum())}、"
    f"混合／食道旁 {int(((E.grp=='def')&(E['type']=='parae')).sum())}，兩者重疊 {int(((E.grp=='def')&(E['size']=='large')&(E['type']=='parae')).sum())}）、陰性 {int((E.grp=='neg').sum())}")
assert ((E.grp == "def") == ((E.label == 1) & ((E["size"] == "large") | (E["type"] == "parae")))).all()
NEG_SIGN = {"eso_in_abd_ml", "sto_in_abd_ml"}
TRUNK_FEATS = ["sto_in_thor_ml", "sto_in_thor_frac", "sto_in_thorU_ml", "sto_in_thorU_frac", "sto_in_med_ml",
               "sto_in_abd_ml", "eso_in_abd_ml", "eso_in_med_frac", "eso_bot_rel_junc_mm", "eso_bot_rel_junc_s_mm",
               "junc_local_minus_s_mm", "sto_top_rel_junc_local_mm", "sto_top_rel_J_mm", "sto_top_rel_Js_mm",
               "sto_above_J_ml", "sto_above_J_frac", "sto_above_Js_ml", "sto_above_Js_frac", "sto_above_J5_ml",
               "sto_above_J_maxcsa_mm2", "sto_above_Js_maxcsa_mm2", "sto_thorU_maxcsa_mm2", "sto_unlab_frac",
               "hb_med_ml", "hb_unl_ml", "hb_medunl_ml", "hb_abd_ml", "hb_air_ml", "hb_soft_unl_ml", "hb_air_any_ml"]
LR_SET = ["sto_in_thorU_frac", "sto_above_Js_ml", "eso_bot_rel_junc_mm", "sto_in_med_ml", "eso_in_abd_ml"]
TF = [c for c in TRUNK_FEATS if c in E]
yP = {"new": (E.grp == "def").values.astype(float), "old": E.label.values.astype(float)}
selP = {"new": (E.grp != "poss").values, "old": np.ones(len(E), bool)}
ageP = E.age.values
WP = boot_w(E.pid.fillna(pd.Series(E.index, index=E.index)).values, NB, seed=0)   # 與 h_c_eval.py 相同
cols = ["base", "q_gbm", "final"] + TF
jobs = []
for met in ("new", "old"):
    sel = selP[met]
    for c in cols:
        s = (-1 if c in NEG_SIGN else 1) * E[c].values.astype(float)
        jobs.append(((met, c), (yP[met][sel], s[sel], ageP[sel], WP[:, sel])))
res = Parallel(n_jobs=NJ)(delayed(boot_one)(*a) for _, a in jobs)
BP = {k: r for (k, _), r in zip(jobs, res)}
tr_rows = []
for c in cols:
    r = dict(score=c, kind="比較對象" if c in ("base", "q_gbm", "final") else "trunk 特徵", sign="-" if c in NEG_SIGN else "+",
             n_def=int((E.grp == "def").sum()), n_neg=int((E.grp == "neg").sum()), n_pos_all=int(E.label.sum()))
    for met in ("new", "old"):
        a, m, ba, bm = BP[(met, c)]
        r.update({f"{met}_auroc": a, f"{met}_ci_lo": pct(ba)[0], f"{met}_ci_hi": pct(ba)[1], f"{met}_matched": m,
                  f"{met}_m_ci_lo": pct(bm)[0], f"{met}_m_ci_hi": pct(bm)[1]})
    tr_rows.append(r)
TT = pd.DataFrame(tr_rows)
best_old = TT[TT.kind == "trunk 特徵"].sort_values("old_auroc", ascending=False).score.iloc[0]
best_new = TT[TT.kind == "trunk 特徵"].sort_values("new_auroc", ascending=False).score.iloc[0]
TT["note"] = ""
TT.loc[TT.score == best_old, "note"] += "舊指標最好的 trunk 特徵（Notion 第 9 列用的）；"
TT.loc[TT.score == best_new, "note"] += "新指標最好的 trunk 特徵（在同一批病例上事後挑選，偏樂觀）；"
for ref in ("base", "final"):
    for c in (best_old, best_new, "final", "q_gbm"):
        if c == ref:
            continue
        for met in ("new", "old"):
            a1, m1, ba1, bm1 = BP[(met, c)]; a0, m0, ba0, bm0 = BP[(met, ref)]
            TT.loc[TT.score == c, f"{met}_d_vs_{ref}"] = a1 - a0
            TT.loc[TT.score == c, f"{met}_d_vs_{ref}_lo"], TT.loc[TT.score == c, f"{met}_d_vs_{ref}_hi"] = pct(ba1 - ba0)
TT.to_csv(K + "/tables/k3_trunk_pilot.csv", index=False)
say(f"舊指標最好的 trunk 特徵＝{best_old}；新指標最好＝{best_new}")
say(TT[TT.score.isin(["base", "q_gbm", "final", best_old, best_new])][["score", "new_auroc", "new_ci_lo", "new_ci_hi", "new_matched",
                                                                       "old_auroc", "old_matched"]].round(4).to_string(index=False))


# trunk 加進三方：完全照 h_c_eval.py 的 cv()（20 seed、5-fold、StratifiedKFold(shuffle, random_state=seed)、訓練用原本 label）
def prep(X, tr):
    X = X.copy()
    for j in range(X.shape[1]):
        med = np.nanmedian(X[tr, j]); X[np.isnan(X[:, j]), j] = med
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    return (X - mu) / sd


def tfv(c):
    v = E[c].values.astype(float)
    if c.endswith("_ml") or c.endswith("_mm2"):
        v = np.log1p(np.clip(v, 0, None))
    return v


yo_p = E.label.values.astype(float)


def cvp_trunk(cols_in, seeds=20):
    X = np.column_stack([lg(E["final"].values) if c == "final" else (lg(E["base"].values) if c == "base" else tfv(c)) for c in cols_in])
    out = []
    for sd in range(seeds):
        p = np.zeros(len(E))
        for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=sd).split(X, yo_p):
            Z = prep(X, a_)
            p[b_] = LogisticRegression(C=1.0, max_iter=2000).fit(Z[a_], yo_p[a_]).decision_function(Z[b_])
        out.append(p)
    return out


best3_old = TT[TT.kind == "trunk 特徵"].sort_values("old_auroc", ascending=False).score.head(3).tolist()
TCFG = [("三方最終 單獨", ["final"]), ("5 mm 基準 單獨", ["base"])] + [("三方最終＋" + c, ["final", c]) for c in LR_SET] + \
       [("三方最終＋LR_SET 全部（事先指定 5 個）", ["final"] + LR_SET), ("5 mm 基準＋LR_SET 全部", ["base"] + LR_SET)] + \
       [("（事後挑選，樂觀）三方最終＋" + c, ["final", c]) for c in best3_old]
if best_new not in best3_old:
    TCFG.append(("（新指標事後挑選，更樂觀）三方最終＋" + best_new, ["final", best_new]))
TP = {nm: cvp_trunk(cs) for nm, cs in TCFG}
tj = []
for nm, cs in TCFG:
    if nm in ("三方最終 單獨", "5 mm 基準 單獨"):
        continue
    ref = "5 mm 基準 單獨" if cs[0] == "base" else "三方最終 單獨"
    for met in ("new", "old"):
        tj.append((nm, ref, met))
tres = Parallel(n_jobs=NJ)(delayed(cv_delta)(TP[a], TP[b], yP[met], selP[met], ageP, WP) for a, b, met in tj)
trows = []
for (nm, ref, met), (dA, dM) in zip(tj, tres):
    sel = selP[met]; ys = yP[met][sel]
    pa = [auroc(ys, p[sel]) for p in TP[nm]]; pb = [auroc(ys, p[sel]) for p in TP[ref]]
    ma = [matched_auc(ys, p[sel], ageP[sel]) for p in TP[nm]]; mb = [matched_auc(ys, p[sel], ageP[sel]) for p in TP[ref]]
    d = np.array(pa) - np.array(pb)
    trows.append(dict(config=nm, ref=ref, metric="明確vs陰性" if met == "new" else "全部陽性vs陰性", n_pos=int(ys.sum()),
                      n_neg=int((ys == 0).sum()), auroc=np.mean(pa), ref_auroc=np.mean(pb), d_auroc=d.mean(),
                      d_lo=pct(dA)[0], d_hi=pct(dA)[1], seeds_pos=int((d > 0).sum()), seeds=len(d),
                      matched=np.mean(ma), d_matched=np.mean(ma) - np.mean(mb), dm_lo=pct(dM)[0], dm_hi=pct(dM)[1]))
TD = pd.DataFrame(trows); TD.to_csv(K + "/tables/k3b_trunk_cv_delta.csv", index=False)
say(TD.round(4).to_string(index=False))

say("\n完成", round(time.time() - t0), "s")
open(K + "/work/k_eval_log.txt", "w").write("\n".join(LOG) + "\n")
