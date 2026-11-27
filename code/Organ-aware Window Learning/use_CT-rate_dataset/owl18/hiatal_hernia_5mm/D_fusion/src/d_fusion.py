#!/usr/bin/env python3
"""食道裂孔疝氣 5 mm redo round 2, agent D: three-way fusion (5 mm baseline A + 5 mm quant B + 5 mm hiatus CNN C).
Inputs are all pure 5 mm lineage (A opt6 final 5 mm, B quant on vol5 + 5 mm TS masks, C crops on vol5 + 5 mm masks).
train 5-fold OOF (split_traindev folds, patient grouped) = main evidence; dev = direction only.
test_locked / official valid are never opened (asserted).
Fusion: (a) LR on logits, OOF fold-wise fit on the other folds' OOF rows, dev fit on all train OOF; (b) rank average.
Outputs -> D_fusion/{tables,models,final_scores.csv}."""
import os, json, pickle, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

R = "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm"
O = "/media/daikso/Tony/CT-rate/owl18"
D = R + "/D_fusion"
os.makedirs(D + "/tables", exist_ok=True); os.makedirs(D + "/models", exist_ok=True)
AGE_TOL = 2.0; NB = 1000; NBM = 200; EPS = 1e-6
HI_STYLES = [4, 6, 8, 11, 0]      # A s3_summary.csv hi_styles (觀察／預期 ≥1)


# ---------------------------------------------------------------- metrics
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
    return float((posw * below).sum() / (posw.sum() * negw.sum()))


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
rk = lambda s: pd.Series(s).rank(pct=True).values

# ---------------------------------------------------------------- load + checks
t0 = time.time()
A = pd.read_csv(R + "/A_baseline/baseline_scores.csv").set_index("case_id")
Q = pd.read_csv(R + "/B_quant/quant_oof.csv").set_index("volume")
C = pd.concat([pd.read_csv(R + "/C_cnn/cnn_oof.csv"), pd.read_csv(R + "/C_cnn/cnn_dev.csv")]).set_index("case_id")
S = pd.read_csv(R + "/A_baseline/work/strata_cols.csv").set_index("volume")
SP = pd.read_csv(O + "/all5mm/lists/split_traindev.csv").set_index("volume")
locked = set(open(O + "/ids_test_locked.txt").read().split())
assert not C.index.duplicated().any()
ids = A.index
for X, nm in ((Q, "quant"), (C, "cnn"), (S, "strata"), (SP, "split")):
    assert set(X.index) == set(ids), nm
assert not (set(ids) & locked), "test_locked id present"
assert set(A.split) == {"train", "dev"}
M = A[["split", "fold", "label", "age", "score"]].rename(columns={"score": "base"})
M["q_gbm"] = Q.s_gbm.reindex(ids); M["q_lr"] = Q.s_lr.reindex(ids); M["cnn"] = C.score.reindex(ids)
M["patient_id"] = Q.patient_id.reindex(ids)
tr_ = M.split == "train"
assert (Q.fold.reindex(ids)[tr_] == M.fold[tr_]).all() and (Q.y.reindex(ids) == M.label).all() and (Q.split.reindex(ids) == M.split).all()
assert (SP.fold.reindex(ids)[tr_] == M.fold[tr_]).all() and (SP.split.reindex(ids) == M.split).all()
assert M[["base", "q_gbm", "q_lr", "cnn"]].notna().all().all()
M = M.join(S)
for c in ("base", "q_gbm", "q_lr", "cnn"):
    M["z_" + c] = lg(M[c].values)
print("loaded", M.shape, M.groupby("split").label.agg(["size", "sum"]).to_dict(), flush=True)

tr = M[M.split == "train"].copy(); dv = M[M.split == "dev"].copy()
ytr = tr.label.values.astype(int); ydv = dv.label.values.astype(int)
folds = sorted(tr.fold.unique())

COMBOS = {  # name -> inputs
    "基準＋定量": ["base", "q_gbm"],
    "基準＋CNN": ["base", "cnn"],
    "CNN＋定量": ["cnn", "q_gbm"],
    "基準＋定量＋CNN": ["base", "q_gbm", "cnn"],
    "基準＋定量LR＋CNN（敏感度）": ["base", "q_lr", "cnn"],
    "基準＋定量LR＋定量GBM＋CNN（敏感度）": ["base", "q_lr", "q_gbm", "cnn"],
}
SINGLE = {"5 mm 基準（A）": "base", "定量 GBM（B）": "q_gbm", "定量 LR（B）": "q_lr", "裂孔 CNN（C）": "cnn"}

scores_tr, scores_dv, coefs = {}, {}, {}
for k, c in SINGLE.items():
    scores_tr[k] = tr["z_" + c].values; scores_dv[k] = dv["z_" + c].values
for name, inp in COMBOS.items():
    cols = ["z_" + c for c in inp]
    Xtr, Xdv = tr[cols].values, dv[cols].values
    st = np.full(len(tr), np.nan); fc = {}
    for f in folds:
        te = (tr.fold == f).values
        m = LogisticRegression(C=1.0, max_iter=1000).fit(Xtr[~te], ytr[~te])
        st[te] = m.decision_function(Xtr[te]); fc[int(f)] = dict(coef=m.coef_[0].tolist(), intercept=float(m.intercept_[0]))
    mf = LogisticRegression(C=1.0, max_iter=1000).fit(Xtr, ytr)
    scores_tr[name + "｜LR"] = st; scores_dv[name + "｜LR"] = mf.decision_function(Xdv)
    coefs[name] = dict(inputs=inp, logit_inputs=cols, eps_clip=EPS, sklearn="LogisticRegression(C=1.0)",
                       fulltrain=dict(coef=mf.coef_[0].tolist(), intercept=float(mf.intercept_[0])), per_fold=fc)
    scores_tr[name + "｜rank"] = sum(rk(tr[c].values) for c in cols) / len(cols)
    scores_dv[name + "｜rank"] = sum(rk(dv[c].values) for c in cols) / len(cols)
    print(name, "fulltrain coef", np.round(mf.coef_[0], 3), round(float(mf.intercept_[0]), 3), flush=True)
names = list(scores_tr)

# ---------------------------------------------------------------- main table with paired patient bootstrap Δ vs base
W = boot_w(tr.patient_id.values, NB, 0); Wd = boot_w(dv.patient_id.values, NB, 1)
atr, adv = tr.age.values, dv.age.values
BASEK = "5 mm 基準（A）"
boot = {}
for part, yy, SS, WW, ag in (("OOF", ytr, scores_tr, W, atr), ("dev", ydv, scores_dv, Wd, adv)):
    boot[part] = {}
    for k in names:
        ba = np.array([auroc(yy, SS[k], w) for w in WW])
        bm = np.array([matched_auc(yy, SS[k], ag, w) for w in WW[:NBM]])
        boot[part][k] = (ba, bm)
    print("boot done", part, round(time.time() - t0), flush=True)

rows = []
for part, yy, SS, ag in (("OOF", ytr, scores_tr, atr), ("dev", ydv, scores_dv, adv)):
    b0a, b0m = boot[part][BASEK]
    for k in names:
        ba, bm = boot[part][k]
        a = auroc(yy, SS[k]); am = matched_auc(yy, SS[k], ag)
        a0 = auroc(yy, SS[BASEK]); am0 = matched_auc(yy, SS[BASEK], ag)
        rows.append(dict(part=part, model=k, n=len(yy), pos=int(yy.sum()), auroc=a,
                         ci_lo=np.percentile(ba, 2.5), ci_hi=np.percentile(ba, 97.5), matched=am,
                         m_ci_lo=np.percentile(bm, 2.5), m_ci_hi=np.percentile(bm, 97.5),
                         d_auroc=a - a0, d_lo=np.percentile(ba - b0a, 2.5), d_hi=np.percentile(ba - b0a, 97.5),
                         d_matched=am - am0, dm_lo=np.percentile(bm - b0m, 2.5), dm_hi=np.percentile(bm - b0m, 97.5)))
T1 = pd.DataFrame(rows); T1.to_csv(D + "/tables/t1_fusion_main.csv", index=False)
print(T1.round(4).to_string(index=False), flush=True)

# pairwise: 3-way vs each 2-way and vs CNN alone (OOF & dev)
pr = []
for part, yy, SS, ag in (("OOF", ytr, scores_tr, atr), ("dev", ydv, scores_dv, adv)):
    for a_, b_ in (("基準＋定量＋CNN｜LR", "基準＋CNN｜LR"), ("基準＋定量＋CNN｜LR", "CNN＋定量｜LR"),
                   ("基準＋定量＋CNN｜LR", "基準＋定量｜LR"), ("基準＋定量＋CNN｜LR", "裂孔 CNN（C）"),
                   ("基準＋定量＋CNN｜LR", "基準＋定量＋CNN｜rank"), ("基準＋CNN｜LR", "裂孔 CNN（C）"),
                   ("CNN＋定量｜LR", "裂孔 CNN（C）"), ("基準＋定量LR＋定量GBM＋CNN（敏感度）｜LR", "基準＋定量＋CNN｜LR")):
        (aa, am_), (ba, bm) = boot[part][a_], boot[part][b_]
        pr.append(dict(part=part, A=a_, B=b_, d_auroc=auroc(yy, SS[a_]) - auroc(yy, SS[b_]),
                       d_lo=np.percentile(aa - ba, 2.5), d_hi=np.percentile(aa - ba, 97.5),
                       d_matched=matched_auc(yy, SS[a_], ag) - matched_auc(yy, SS[b_], ag),
                       dm_lo=np.percentile(am_ - bm, 2.5), dm_hi=np.percentile(am_ - bm, 97.5)))
T1b = pd.DataFrame(pr); T1b.to_csv(D + "/tables/t1b_pairwise.csv", index=False)
print(T1b.round(4).to_string(index=False), flush=True)

# ---------------------------------------------------------------- per fold
pf = []
for f in folds:
    te = (tr.fold == f).values
    for k in names:
        pf.append(dict(fold=int(f), model=k, n=int(te.sum()), pos=int(ytr[te].sum()), auroc=auroc(ytr[te], scores_tr[k][te]),
                       matched=matched_auc(ytr[te], scores_tr[k][te], atr[te])))
T2 = pd.DataFrame(pf)
T2["d_auroc"] = T2.auroc - T2.fold.map(T2[T2.model == BASEK].set_index("fold").auroc)
T2["d_matched"] = T2.matched - T2.fold.map(T2[T2.model == BASEK].set_index("fold").matched)
T2.to_csv(D + "/tables/t2_per_fold.csv", index=False)
print(T2.pivot(index="model", columns="fold", values="auroc").round(3).to_string(), flush=True)


# ---------------------------------------------------------------- sub-metrics
def submasks(X):
    pos = X.label == 1; neg = X.label == 0
    return {
        "小 × 滑動": (pos & (X.sizeg == "small") & (X.typeg == "sliding"), neg),
        "小型／輕度": (pos & (X.tier == "T3_小型／輕度"), neg),
        "滑動型": (pos & (X.typeg == "sliding"), neg),
        "大型或混合／食道旁": (pos & (X.tier == "T1_大型或混合／食道旁"), neg),
        "全部陽性 對 高通報群陰性": (pos, neg & X.rstyle.isin(HI_STYLES)),
        "全部陽性 對 全部陰性": (pos, neg),
    }


sub = []
for part, X, SS, WW in (("OOF", tr, scores_tr, W), ("dev", dv, scores_dv, Wd)):
    for g, (mp, mn) in submasks(X).items():
        sel = (mp | mn).values
        yy = X.label.values[sel]; ag = X.age.values[sel]
        if yy.sum() < 5:
            continue
        wb = WW[:, sel]
        b0 = np.array([auroc(yy, SS[BASEK][sel], w) for w in wb])
        a0 = auroc(yy, SS[BASEK][sel]); am0 = matched_auc(yy, SS[BASEK][sel], ag)
        for k in names:
            a = auroc(yy, SS[k][sel]); am = matched_auc(yy, SS[k][sel], ag)
            bk = np.array([auroc(yy, SS[k][sel], w) for w in wb]) if k != BASEK else b0
            sub.append(dict(part=part, subgroup=g, npos=int(yy.sum()), nneg=int((yy == 0).sum()), model=k, auroc=a, matched=am,
                            d_auroc=a - a0, d_lo=np.percentile(bk - b0, 2.5), d_hi=np.percentile(bk - b0, 97.5), d_matched=am - am0))
    print("sub done", part, round(time.time() - t0), flush=True)
T3 = pd.DataFrame(sub); T3.to_csv(D + "/tables/t3_submetrics.csv", index=False)
print(T3[T3.model.str.contains("基準（A）|CNN（C）|基準＋定量＋CNN｜LR|基準＋CNN｜LR")].round(3).to_string(index=False), flush=True)

# ---------------------------------------------------------------- recommendation (OOF only): best OOF age-matched among fusions
fus = T1[(T1.part == "OOF") & T1.model.str.contains("｜") & ~T1.model.str.contains("敏感度")].copy()
best = fus.sort_values(["matched", "auroc"], ascending=False).iloc[0].model
print("best OOF (matched) =", best, flush=True)
REC = os.environ.get("REC", best)
assert REC.endswith("｜LR"), "recommended combo must be the LR fusion (deployable)"
cname = REC.split("｜")[0]
sig = lambda z: 1 / (1 + np.exp(-z))
F = pd.DataFrame({"case_id": list(tr.index) + list(dv.index), "split": ["train"] * len(tr) + ["dev"] * len(dv),
                  "fold": list(tr.fold.astype(int)) + [np.nan] * len(dv), "label": list(ytr) + list(ydv),
                  "score": np.r_[sig(scores_tr[REC]), sig(scores_dv[REC])]})
F["fold"] = F.fold.astype("Int64")
F.to_csv(D + "/final_scores.csv", index=False)
spec = dict(recommended=REC, combo=cname, score="sigmoid(intercept + sum(coef_i * logit(clip(p_i, eps, 1-eps))))",
            inputs_source={"base": "A_baseline/baseline_scores.csv:score (opt6 final 5 mm)",
                           "q_gbm": "B_quant/quant_oof.csv:s_gbm (models/quant_gbm_fulltrain.joblib for new cases)",
                           "q_lr": "B_quant/quant_oof.csv:s_lr (models/quant_lr_fulltrain.joblib)",
                           "cnn": "C_cnn cnn_oof/cnn_dev score (mean of 3 seeds x 5 fold models for new cases)"},
            oof_scores="per-fold LR fitted on other folds' OOF rows", dev_scores="fulltrain LR on all train OOF",
            all_combos=coefs)
json.dump(spec, open(D + "/models/fusion_coef.json", "w"), indent=1, ensure_ascii=False)
pickle.dump(spec, open(D + "/models/fusion_coef.pkl", "wb"))
# all fusion scores for downstream
AS = pd.DataFrame(index=list(tr.index) + list(dv.index))
for k in names:
    AS[k] = np.r_[scores_tr[k], scores_dv[k]]
AS.index.name = "case_id"; AS.to_csv(D + "/tables/all_fusion_scores.csv")
print("final", REC, F.groupby("split").score.describe().round(3).to_string(), "time", round(time.time() - t0), flush=True)
