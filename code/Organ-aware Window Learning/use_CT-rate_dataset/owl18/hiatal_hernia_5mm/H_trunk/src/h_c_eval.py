#!/usr/bin/env python3
"""H_trunk agent C: evaluate trunk_cavities features on the 320-case pilot (150 pos / 150 neg / 20 suspect, train only).
AUROC with patient bootstrap (1000) CI, age-matched AUROC (+-2 y, same implementation as D_fusion/src/d_fusion.py),
strata (small / sliding / large / paraesophageal positives vs all pilot negatives), comparison with the 5 mm baseline,
the strongest 5 mm quant features, quant GBM OOF and the three-way final score on the same cases, and a 5-fold CV LR
"final + trunk features" (direction only; 300 cases).  suspect cases are never in an AUROC.
Inputs: H_trunk/pilot_cases.csv, H_trunk/feat/pilot_feats.csv, A_baseline/baseline_scores.csv, B_quant/quant_5mm.csv,
B_quant/quant_oof.csv, B_quant/tables/single_feature_auc.csv, D_fusion/final_scores.csv (all 5 mm lineage).
usage: h_c_eval.py [--feats CSV] [--out TXT]"""
import argparse, os, sys, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

R = "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm"
H = R + "/H_trunk"
AGE_TOL = 2.0; NB = 1000; EPS = 1e-6


# ---------------------------------------------------------------- metrics (verbatim from D_fusion/src/d_fusion.py)
def auroc(y, s, w=None):
    y = np.asarray(y, float); s = np.asarray(s, float)
    ok = ~np.isnan(y) & ~np.isnan(s)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    y, s, w = y[ok], s[ok], w[ok]
    if y.min() == y.max():
        return np.nan
    o = np.argsort(s, kind="mergesort"); s, y, w = s[o], y[o], w[o]
    _, inv = np.unique(s, return_inverse=True)
    negw = np.bincount(inv, w * (1 - y)); posw = np.bincount(inv, w * y)
    below = np.cumsum(negw) - negw + .5 * negw
    d = posw.sum() * negw.sum()
    return float((posw * below).sum() / d) if d > 0 else np.nan


def matched_auc(y, p, age, w=None, tol=AGE_TOL):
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
f3 = lambda v: "  nan" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}".replace("0.", ".", 1)

# Chinese names for the report
ZH = {
    "sto_in_thor_ml": "胃∩胸腔（僅 thoracic_cavity）ml", "sto_in_thor_frac": "胃在胸腔比例（僅 thoracic_cavity）",
    "sto_in_thorU_ml": "胃∩胸腔聯集（胸腔＋心包＋縱膈）ml", "sto_in_thorU_frac": "胃在胸腔聯集比例",
    "sto_in_med_ml": "胃∩縱膈 ml", "sto_in_abd_ml": "胃∩腹腔 ml", "sto_unlab_frac": "胃未落在任何腔室比例",
    "eso_in_abd_ml": "食道∩腹腔 ml", "eso_in_med_frac": "食道在縱膈比例",
    "eso_bot_rel_junc_mm": "食道最下端−局部交界（mm）", "eso_bot_rel_junc_s_mm": "食道最下端−平滑交界（mm）",
    "junc_local_minus_s_mm": "局部交界−平滑交界（裂孔處交界上凸 mm）", "sto_top_rel_junc_local_mm": "胃最高點−局部交界（mm）",
    "sto_top_rel_J_mm": "胃最高點−同欄交界（mm）", "sto_top_rel_Js_mm": "胃最高點−同欄平滑交界（mm）",
    "sto_above_J_ml": "胃在同欄交界上方 ml", "sto_above_J_frac": "胃在同欄交界上方比例",
    "sto_above_Js_ml": "胃在平滑交界上方 ml", "sto_above_Js_frac": "胃在平滑交界上方比例",
    "sto_above_J5_ml": "胃在交界上方 >1 slab ml", "sto_above_J_maxcsa_mm2": "交界上方胃最大橫截面積 mm²",
    "sto_above_Js_maxcsa_mm2": "平滑交界上方胃最大橫截面積 mm²", "sto_thorU_maxcsa_mm2": "胸腔聯集內胃最大橫截面積 mm²",
    "hb_med_ml": "平滑交界上方 0–50 mm 縱膈（裂孔 60 mm 內）ml", "hb_unl_ml": "同帶胸腔聯集內 TS 無器官標籤 ml",
    "hb_medunl_ml": "同帶縱膈內 TS 無器官標籤 ml", "hb_abd_ml": "腹腔凸到平滑交界上方（裂孔 60 mm 內）ml",
    "hb_air_ml": "同帶胸腔內非肺氣體（無標籤或胃）ml", "hb_soft_unl_ml": "同帶胸腔內無標籤軟組織 ml",
    "hb_air_any_ml": "同帶胸腔內非肺氣體（任何非肺標籤）ml",
    "base": "5 mm 基準 score", "q_gbm": "定量 GBM（OOF）", "final": "三方最終分數（OOF）",
}
NEG_SIGN = {"eso_in_abd_ml", "sto_in_abd_ml"}   # prespecified: lower = hernia
TRUNK_FEATS = ["sto_in_thor_ml", "sto_in_thor_frac", "sto_in_thorU_ml", "sto_in_thorU_frac", "sto_in_med_ml",
               "sto_in_abd_ml", "eso_in_abd_ml", "eso_in_med_frac", "eso_bot_rel_junc_mm", "eso_bot_rel_junc_s_mm",
               "junc_local_minus_s_mm", "sto_top_rel_junc_local_mm", "sto_top_rel_J_mm", "sto_top_rel_Js_mm",
               "sto_above_J_ml", "sto_above_J_frac", "sto_above_Js_ml", "sto_above_Js_frac", "sto_above_J5_ml",
               "sto_above_J_maxcsa_mm2", "sto_above_Js_maxcsa_mm2", "sto_thorU_maxcsa_mm2", "sto_unlab_frac",
               "hb_med_ml", "hb_unl_ml", "hb_medunl_ml", "hb_abd_ml", "hb_air_ml", "hb_soft_unl_ml", "hb_air_any_ml"]
LR_SET = ["sto_in_thorU_frac", "sto_above_Js_ml", "eso_bot_rel_junc_mm", "sto_in_med_ml", "eso_in_abd_ml"]  # prespecified


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default=H + "/feat/pilot_feats.csv"); ap.add_argument("--out", default=H + "/feat/eval.txt")
    a = ap.parse_args()
    P = pd.read_csv(H + "/pilot_cases.csv").set_index("case_id")
    F = pd.read_csv(a.feats).set_index("case_id")
    A = pd.read_csv(R + "/A_baseline/baseline_scores.csv").set_index("case_id")
    Q5 = pd.read_csv(R + "/B_quant/quant_5mm.csv").set_index("volume")
    QO = pd.read_csv(R + "/B_quant/quant_oof.csv").set_index("volume")
    FS = pd.read_csv(R + "/D_fusion/final_scores.csv").set_index("case_id")
    SF = pd.read_csv(R + "/B_quant/tables/single_feature_auc.csv")
    locked = set(open(R + "/../ids_test_locked.txt").read().split())
    assert not (set(P.index) & locked)
    assert (A.loc[P.index, "split"] == "train").all(), "pilot must be train only"
    assert (A.loc[P.index, "label"].values == P.label.values).all()
    D = P.join(F.drop(columns=[c for c in F.columns if c in P.columns]), how="left")
    D["base"] = A.score.reindex(D.index); D["q_gbm"] = QO.s_gbm.reindex(D.index); D["final"] = FS.score.reindex(D.index)
    D["fold"] = A.fold.reindex(D.index); D["pid"] = QO.patient_id.reindex(D.index)
    D["age"] = A.age.reindex(D.index)
    topq = SF.sort_values("train_matched", ascending=False).feature.head(4).tolist()
    for extra in ("sto_above_hb_ml", "sto_above_hb_frac", "eso_bot_rel_heart_mm"):
        if extra not in topq:
            topq.append(extra)
    qsign = dict(zip(SF.feature, SF.sign))
    for c in topq:
        D["Q:" + c] = Q5[c].reindex(D.index)
    feats_present = [c for c in TRUNK_FEATS if c in D]
    out = []
    pr = lambda s="": out.append(s)

    E = D[D.group.isin(["pos", "neg"])].copy()
    y = E.label.values.astype(float); age = E.age.values
    W = boot_w(E.pid.fillna(pd.Series(E.index, index=E.index)).values, NB, seed=0)
    pr("食道裂孔疝氣 5 mm：TS trunk_cavities 特徵 pilot 評估（H_trunk agent C）")
    pr("=" * 72)
    pr(f"pilot：{len(D)} 例（陽性 {int((D.group=='pos').sum())}、陰性 {int((D.group=='neg').sum())}、suspect {int((D.group=='suspect').sum())}；全部 train split）。")
    pr("AUROC 只用陽性 vs 陰性，suspect 不算。CI＝以病人為單位的 bootstrap 1000 次（pilot 每位病人一例）。")
    pr("年齡配對＝每個陽性只和 ±2 歲的陰性比（實作與 D_fusion/src/d_fusion.py 相同）。")
    pr("比較對象全部是同一批病例上的分數：5 mm 基準＝A_baseline score；定量 GBM 與三方最終＝train OOF。")
    pr("只用 5 mm 衍生資產：trunk_cavities 是在 all5mm vol5 影像上跑；TS total 是 all5mm/features/masks。test_locked、dev 都沒有開。")
    pr("")
    # ---- quality flags
    pr("0. 品質旗標（全部 320 例；% 為比例）")
    qcols = [("err", "特徵計算失敗（含交界完全找不到）"), ("q_resampled", "trunk 與 total 網格不同需重取樣"),
             ("q_thor_empty", "胸腔聯集 <50 ml"), ("q_abd_empty", "腹腔 <50 ml"), ("q_junc_any", "整體交界找得到"),
             ("q_junc_local", "食道最下端附近局部交界找得到"), ("q_sto", "TS 有胃"), ("q_eso", "TS 有食道"),
             ("q_sto_below_trunk", "胃有一部分低於 trunk mask 的 z 範圍")]
    for c, nm in qcols:
        if c not in D:
            continue
        v = D[c].notna() if c == "err" else D[c]
        line = f"  {nm:28s} 全體 {np.nanmean(v.astype(float))*100:5.1f}%"
        for g in ("pos", "neg", "suspect"):
            line += f" | {g} {np.nanmean(v[D.group==g].astype(float))*100:5.1f}%"
        pr(line)
    for c, nm in (("q_sto_slab_cov", "胃所在 slab 有 trunk 標籤的比例（中位）"), ("q_direct_frac", "身體欄位中有直接交界的比例（中位）"),
                  ("q_sto_direct_frac", "胃所在欄位有直接交界的比例（中位）"), ("junc_local_spread_mm", "局部交界 10–90% 範圍 mm（中位）"),
                  ("dz_mm", "slab 間距 dz mm（中位）"), ("sec", "每例秒數（中位）")):
        if c in D:
            pr(f"  {nm:34s} {D[c].median():.3f}  [min {D[c].min():.3f}, max {D[c].max():.3f}]")
    if "err" in D and D.err.notna().any():
        pr("  失敗原因：" + "; ".join(f"{k}={v}" for k, v in D.err.value_counts().items()))
    pr("")

    # ---- per-score evaluation
    strata = {"全體": np.ones(len(E), bool), "小型": (E["size"] == "small").values, "滑動型": (E["type"] == "sliding").values,
              "大型": (E["size"] == "large").values, "食道旁": (E["type"] == "parae").values}
    neg = E.label.values == 0
    rows = []
    cols = ["base", "q_gbm", "final"] + ["Q:" + c for c in topq] + feats_present
    for c in cols:
        raw = c[2:] if c.startswith("Q:") else c
        sgn = -1 if (raw in NEG_SIGN or (c.startswith("Q:") and qsign.get(raw) == "-")) else 1
        s = sgn * E[c].values.astype(float)
        r = {"score": c, "sign": "+" if sgn > 0 else "-", "n_nan": int(np.isnan(s).sum())}
        for sn, m in strata.items():
            sel = m | neg
            if m.all():
                sel = np.ones(len(E), bool)
            ys, ss, ag = y[sel], s[sel], age[sel]
            r[f"auc_{sn}"] = auroc(ys, ss); r[f"mat_{sn}"] = matched_auc(ys, ss, ag)
            r[f"npos_{sn}"] = int(ys.sum())
            if sn == "全體":
                b = np.array([auroc(ys, ss, W[i][sel]) for i in range(NB)])
                bm = np.array([matched_auc(ys, ss, ag, W[i][sel]) for i in range(NB)])
                r["auc_lo"], r["auc_hi"] = np.nanpercentile(b, [2.5, 97.5])
                r["mat_lo"], r["mat_hi"] = np.nanpercentile(bm, [2.5, 97.5])
        # group medians
        for g in ("pos", "neg", "suspect"):
            r[f"med_{g}"] = float(np.nanmedian(D.loc[D.group == g, c].astype(float))) if (D.group == g).any() else np.nan
        rows.append(r)
    T = pd.DataFrame(rows).set_index("score")
    T.to_csv(H + "/feat/eval_table.csv")
    pr("1. 單一分數／特徵 AUROC（陽性 vs 陰性；sign 為事先指定方向，- 代表數值越小越像疝氣）")
    pr("   分層＝該分層陽性 vs 全部 150 陰性。陽性數：" + "、".join(f"{s} {T[f'npos_{s}'].iloc[0]}" for s in strata))
    hdr = f"  {'分數／特徵':44s} sgn  nan | {'AUROC [95% CI]':20s} | {'年齡配對 [95% CI]':20s} | " + " | ".join(f"{s} AUC/配對" for s in list(strata)[1:])
    pr(hdr)

    def line(c):
        r = T.loc[c]; nm = ZH.get(c, c.replace("Q:", "定量 "))
        s = f"  {nm[:44]:44s} {r['sign']}  {r['n_nan']:4d} | {f3(r['auc_全體'])} [{f3(r['auc_lo'])},{f3(r['auc_hi'])}]     | {f3(r['mat_全體'])} [{f3(r['mat_lo'])},{f3(r['mat_hi'])}]     | "
        s += " | ".join(f"{f3(r[f'auc_{sn}'])}/{f3(r[f'mat_{sn}'])}" for sn in list(strata)[1:])
        return s
    pr("  -- 比較對象（同一批病例）")
    for c in ["base", "q_gbm", "final"] + ["Q:" + c for c in topq]:
        pr(line(c))
    pr("  -- trunk_cavities 特徵（依全體 AUROC 排序）")
    for c in T.loc[feats_present].sort_values("auc_全體", ascending=False).index:
        pr(line(c))
    pr("")
    pr("2. 各組中位數（陽性／陰性／suspect）")
    for c in ["final"] + T.loc[feats_present].sort_values("auc_全體", ascending=False).index.tolist():
        r = T.loc[c]
        pr(f"  {ZH.get(c, c)[:44]:44s} pos {r['med_pos']:9.3f} | neg {r['med_neg']:9.3f} | suspect {r['med_suspect']:9.3f}")
    pr("")

    # ---- LR: final (+ base) + trunk features, 5-fold CV repeated
    def prep(X, tr):
        X = X.copy()
        for j in range(X.shape[1]):
            med = np.nanmedian(X[tr, j]); X[np.isnan(X[:, j]), j] = med
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        return (X - mu) / sd

    def tf(c):
        v = E[c].values.astype(float)
        if c.endswith("_ml") or c.endswith("_mm2"):
            v = np.log1p(np.clip(v, 0, None))
        return v

    def cv(cols_in, seeds=20):
        aucs, mats, preds = [], [], []
        X = np.column_stack([lg(E["final"].values) if c == "final" else (lg(E["base"].values) if c == "base" else tf(c))
                             for c in cols_in])
        for sd in range(seeds):
            p = np.zeros(len(E))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=sd).split(X, y):
                Z = prep(X, tr)
                m = LogisticRegression(C=1.0, max_iter=2000).fit(Z[tr], y[tr]); p[te] = m.decision_function(Z[te])
            aucs.append(auroc(y, p)); mats.append(matched_auc(y, p, age)); preds.append(p)
        return np.array(aucs), np.array(mats)
    pr("3. 方向性融合：5-fold CV LR（重複 20 個 seed，pilot 陽性+陰性 300 例；結果只當方向）")
    pr("   輸入：分數取 logit；ml / mm² 特徵取 log1p；缺值以訓練 fold 中位數補；標準化；C=1。")
    pr("   LR_SET（事先指定、未依本資料挑選）：" + ", ".join(LR_SET))
    a0, m0 = cv(["final"])
    pr(f"  三方最終 單獨（CV LR）             AUROC {a0.mean():.3f}（seed 範圍 {a0.min():.3f}–{a0.max():.3f}） 年齡配對 {m0.mean():.3f}")
    res = []
    best_single = T.loc[feats_present].sort_values("auc_全體", ascending=False).index[:3].tolist()
    configs = [("三方最終＋" + c, ["final", c]) for c in LR_SET] + \
              [("三方最終＋LR_SET 全部", ["final"] + LR_SET),
               ("5 mm 基準＋LR_SET 全部", ["base"] + LR_SET), ("LR_SET 全部（無分數）", LR_SET)] + \
              [("（事後挑選，樂觀）三方最終＋單獨最強 " + c, ["final", c]) for c in best_single]
    b0, bm0 = cv(["base"])
    for nm, cs in configs:
        a1, m1 = cv(cs)
        ref_a, ref_m = (b0, bm0) if cs[0] == "base" else (a0, m0)
        d = a1 - ref_a; dm = m1 - ref_m
        pr(f"  {nm[:60]:60s} AUROC {a1.mean():.3f} Δ {d.mean():+.4f}（seed Δ 範圍 {d.min():+.4f}～{d.max():+.4f}，Δ>0 的 seed {int((d>0).sum())}/20）"
           f" | 年齡配對 {m1.mean():.3f} Δ {dm.mean():+.4f}")
        res.append((nm, a1.mean(), d.mean(), m1.mean(), dm.mean()))
    pr(f"  （對照：5 mm 基準 單獨 CV LR AUROC {b0.mean():.3f}，年齡配對 {bm0.mean():.3f}）")
    pr("")
    txt = "\n".join(out)
    open(a.out, "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
