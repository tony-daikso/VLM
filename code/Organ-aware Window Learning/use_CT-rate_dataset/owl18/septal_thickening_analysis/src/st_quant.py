"""Q8: image quantitative density / airway features (nodule_feats 7,402 train/dev cases) and subpleural-shell densitometry
(2,520-case random subset), both read from the already-parsed fibrosis_analysis/work/quant.pkl (read-only), for 小葉間隔增厚.
Single-feature AUROC (overall and WITHIN lung_opacity-positive cases, where the model is weakest), small sklearn
HistGradientBoosting on the subset, cross-fitted fusion with the current best score.  CPU only, labels never changed.
Writes tables/q8_*.csv, work/quant_scores.pkl"""
import sys, json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/septal_thickening_analysis/src")
from st_common import *

T = FA + "/tables/"
OP = "y_lung_opacity"
M = pd.read_pickle(FA + "/work/master.pkl")
QQ = pd.read_pickle(O + "/fibrosis_analysis/work/quant.pkl")
Xq = QQ["Xq"]; S = QQ["S"]
Xq = Xq[Xq.index.isin(M.index)]; S = S[S.index.isin(M.index)]
print("Xq", Xq.shape, "S", S.shape, flush=True)
W = M.loc[Xq.index].copy()
y = W.y.values; lab = ~np.isnan(y)
tr = (W.split == "train").values; dv = (W.split == "dev").values
fold = W.fold.values; folds = sorted(set(fold[tr]))
op = (W[OP] == 1).values
S2 = S.reindex(W.index); shm = S2.notna().any(axis=1).values
print("subset train", int((tr & lab).sum()), "pos", int(np.nansum(y[tr])), "dev", int((dv & lab).sum()), "pos", int(np.nansum(y[dv])),
      "| shell train", int((tr & lab & shm).sum()), "pos", int(np.nansum(y[tr & shm])), "dev", int((dv & lab & shm).sum()), "pos", int(np.nansum(y[dv & shm])), flush=True)


def single_auc(X, sel):
    rows = []
    for c in X.columns:
        v = X[c].values
        m = sel & lab & ~np.isnan(v)
        if m.sum() < 300:
            continue
        a = auroc(y[m], v[m]); sgn = 1 if a >= .5 else -1
        mo = m & op
        mn = m & ~op
        rows.append({"特徵": c, "n": int(m.sum()), "AUROC（方向校正）": max(a, 1 - a), "方向": "高→陽性" if sgn > 0 else "低→陽性",
                     "年齡配對": matched_auc(y[m], sgn * v[m], W.age.values[m]),
                     "肺浸潤陽性內": auroc(y[mo], sgn * v[mo]), "肺浸潤陰性內": auroc(y[mn], sgn * v[mn]),
                     "與年齡 Spearman（陰性）": pd.Series(v[m & (y == 0)]).corr(pd.Series(W.age.values[m & (y == 0)]), method="spearman"),
                     "dev": auroc(y[dv & lab & ~np.isnan(v)], sgn * v[dv & lab & ~np.isnan(v)])})
    return pd.DataFrame(rows)


A1 = single_auc(Xq, tr).sort_values("肺浸潤陽性內", ascending=False); A1.to_csv(T + "q8_single_feature_auc.csv", index=False)
A2 = single_auc(S2, tr & shm).sort_values("肺浸潤陽性內", ascending=False); A2.to_csv(T + "q8_single_feature_auc_shell.csv", index=False)
print(md_table(A1.head(20))); print(md_table(A1.sort_values("年齡配對", ascending=False).head(12)))
print(md_table(A2.head(20)), flush=True)

gbm = lambda: HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=.05, min_samples_leaf=40,
                                             l2_regularization=2.0, random_state=0)


def gbm_oof(X, mask=None):
    X = np.asarray(X, np.float32)
    mask = np.ones(len(y), bool) if mask is None else mask
    p = np.full(len(y), np.nan)
    for k in folds + ["dev"]:
        a = tr & lab & mask & ((fold != k) if k != "dev" else True)
        b = (tr & mask & (fold == k)) if k != "dev" else (dv & mask)
        p[b] = gbm().fit(X[a], y[a].astype(int)).predict_proba(X[b])[:, 1]
    return p


def lr_fuse(cols, mask=None):
    X = np.column_stack(cols); mask = np.ones(len(y), bool) if mask is None else mask
    p = np.full(len(y), np.nan)
    for k in folds + ["dev"]:
        a = tr & lab & mask & ((fold != k) if k != "dev" else True)
        b = (tr & mask & (fold == k)) if k != "dev" else (dv & mask)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(X[a], y[a].astype(int)); p[b] = m.predict_proba(X[b])[:, 1]
    return p


cl = lambda p: logit(np.clip(p, 1e-4, 1 - 1e-4))
ls = logit(W.s.values)
L18 = logit(W[["s_" + f for f in FINDINGS]].values)
P = pd.DataFrame(index=W.index)
P["現行最佳"] = W.s.values
P["Q 定量 GBM"] = gbm_oof(Xq.values)
P["融合：現行＋Q GBM 分數（logistic）"] = lr_fuse([ls, cl(P["Q 定量 GBM"].values)])
P["GBM：現行 logit＋Q"] = gbm_oof(np.c_[ls, Xq.values])
P["GBM：18 類 logit（對照）"] = gbm_oof(L18)
P["GBM：18 類 logit＋Q"] = gbm_oof(np.c_[L18, Xq.values])
print("subset models done", flush=True)
P["SH 殼層 GBM"] = gbm_oof(S2.values, mask=shm)
P["Q＋SH GBM"] = gbm_oof(np.c_[Xq.values, S2.values], mask=shm)
P["融合：現行＋Q＋SH GBM 分數（logistic）"] = lr_fuse([ls, cl(P["Q＋SH GBM"].values)], mask=shm)
P["GBM：現行 logit＋Q＋SH"] = gbm_oof(np.c_[ls, Xq.values, S2.values], mask=shm)
P.to_pickle(FA + "/work/quant_scores.pkl")


def evalrow(col, base_mask, tag):
    r = {"分數": col, "子集": tag}
    for nm, sel in [("OOF", tr), ("dev", dv)]:
        m = sel & lab & base_mask & ~np.isnan(P[col].values)
        r[f"{nm} n陽"] = int(y[m].sum())
        r[f"{nm} AUROC"] = auroc(y[m], P[col].values[m])
        r[f"{nm} 年齡配對"] = matched_auc(y[m], P[col].values[m], W.age.values[m])
        mo = m & op
        r[f"{nm} 肺浸潤陽性內"] = auroc(y[mo], P[col].values[mo])
        mn = m & ~op
        r[f"{nm} 肺浸潤陰性內"] = auroc(y[mn], P[col].values[mn])
    return r


rows = [evalrow(c, np.ones(len(y), bool), "7,402 子集") for c in P.columns[:6]]
rows += [evalrow(c, shm, f"殼層子集（{int(shm.sum())} 例）") for c in P.columns]
R = pd.DataFrame(rows); R.to_csv(T + "q8_models.csv", index=False)
print(md_table(R), flush=True)

# fusion inside the lung-opacity stratum only (does quant help separate crazy-paving / septal from plain GGO?)
rows = []
for nm, cols, mask in (("現行 logit（肺浸潤陽性內重新擬合，對照）", [ls], op), ("現行＋Q GBM 分數", [ls, cl(P["Q 定量 GBM"].values)], op),
                       ("現行＋Q＋SH GBM 分數", [ls, cl(P["Q＋SH GBM"].values)], op & shm), ("現行 logit（殼層子集肺浸潤陽性內）", [ls], op & shm)):
    p = lr_fuse(cols, mask)
    r = {"模型（只在肺浸潤陽性病例內）": nm}
    for sn, sel in [("OOF", tr), ("dev", dv)]:
        m = sel & lab & mask & ~np.isnan(p)
        r[f"{sn} n（陽／全）"] = f"{int(y[m].sum())}／{int(m.sum())}"; r[f"{sn} AUROC"] = auroc(y[m], p[m])
        r[f"{sn} 年齡配對"] = matched_auc(y[m], p[m], W.age.values[m])
    rows.append(r)
R2 = pd.DataFrame(rows); R2.to_csv(T + "q8_within_opacity.csv", index=False); print(md_table(R2), flush=True)

# descriptive medians of top features by group
grp = np.select([(y == 1) & op, (y == 1) & ~op, (y == 0) & op, (y == 0) & ~op & (W.neg_type.values == "absent_整體正常句"), (y == 0) & ~op],
                ["陽性＋肺浸潤", "陽性無肺浸潤", "陰性＋肺浸潤", "陰性 整體正常句", "陰性 其他無肺浸潤"], "其他")
top = list(A1.head(6)["特徵"]) + list(A2.head(6)["特徵"])
Z = pd.concat([Xq, S2], axis=1)
G = Z.loc[tr, top].groupby(grp[tr]).median().T
G.to_csv(T + "q8_feature_medians_by_group.csv"); print(G.to_string())
