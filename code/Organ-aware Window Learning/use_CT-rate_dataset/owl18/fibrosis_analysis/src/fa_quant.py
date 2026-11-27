"""Q6: image quantitative features (nodule_feats/cases/*.npz densitometry + airway json; 7,402 train/dev cases) and,
when available, the subpleural shell features from fa_shell.py (work/shell/*.npz, random-order subset).
Single-feature AUROC, small GBM / logistic OOF on the subset, fusion with the current best score, and a descriptive look at
unmentioned elderly cases.  Labels are never changed.  Writes tables/q6_*.csv, work/quant.pkl"""
import sys, os, json, time
import numpy as np, pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/fibrosis_analysis/src")
from fa_common import *

t0 = time.time()
M = pd.read_pickle(FA + "/work/master.pkl")
CASES = O + "/nodule_feats/cases"
ids = sorted(x[:-4] for x in os.listdir(CASES))
ids = [i for i in ids if i in M.index]
REG = ["lung", "left", "right", "upper", "lower", "LUL", "LLL", "RUL", "RML", "RLL", "zlow", "zmid", "zup",
       "L_zlow", "L_zmid", "L_zup", "R_zlow", "R_zmid", "R_zup"]
ST = ["vol_ml", "mean", "sd", "laa950", "laa856", "haa", "dense250", "p15", "p50", "p85", "p95"]
cache = FA + "/work/quant_raw.pkl"
if os.path.exists(cache):
    Q = pd.read_pickle(cache)
else:
    rows = []
    for i in ids:
        z = np.load(f"{CASES}/{i}.npz")
        d = json.loads(str(z["dens"])); a = json.loads(str(z["aw"]))
        r = {"id": i}
        for g in REG:
            for s in ST:
                r[f"d_{g}_{s}"] = d.get(g, {}).get(s, np.nan)
        for k, v in a.items():
            r["a_" + k] = v
        rows.append(r)
    Q = pd.DataFrame(rows).set_index("id"); Q.to_pickle(cache)
print("quant rows", Q.shape, time.time() - t0, flush=True)
# derived
D = pd.DataFrame(index=Q.index)
for s in ["mean", "haa", "dense250", "p85", "p95", "sd", "laa950"]:
    D[f"x_up_minus_low_{s}"] = Q[f"d_zup_{s}"] - Q[f"d_zlow_{s}"]
    D[f"x_LR_absdiff_{s}"] = (Q[f"d_left_{s}"] - Q[f"d_right_{s}"]).abs()
    D[f"x_upperL_R_absdiff_{s}"] = (Q[f"d_L_zup_{s}"] - Q[f"d_R_zup_{s}"]).abs()
    D[f"x_lowerL_R_absdiff_{s}"] = (Q[f"d_L_zlow_{s}"] - Q[f"d_R_zlow_{s}"]).abs()
    lob = Q[[f"d_{l}_{s}" for l in ["LUL", "LLL", "RUL", "RML", "RLL"]]]
    D[f"x_lobe_max_{s}"] = lob.max(1); D[f"x_lobe_range_{s}"] = lob.max(1) - lob.min(1)
for l in ["LUL", "LLL", "RUL", "RML", "RLL"]:
    D[f"x_{l}_volfrac"] = Q[f"d_{l}_vol_ml"] / Q.d_lung_vol_ml
D["x_upper_volfrac"] = Q.d_upper_vol_ml / Q.d_lung_vol_ml
D["x_LR_volratio"] = Q.d_left_vol_ml / Q.d_right_vol_ml
Xq = pd.concat([Q, D], axis=1).replace([np.inf, -np.inf], np.nan)

# shell features
SH = FA + "/work/shell"
sh_ids = [f[:-4] for f in os.listdir(SH)] if os.path.isdir(SH) else []
HMIN, BW, NB = -1100, 25, 65
hu = HMIN + BW * np.arange(NB) + BW / 2


def hstats(h):
    n = h.sum()
    if n < 200:
        return dict(mean=np.nan, haa=np.nan, dense=np.nan, p85=np.nan, p95=np.nan, n=n)
    c = np.cumsum(h) / n
    return dict(mean=(h * hu).sum() / n, haa=h[(hu >= -600) & (hu <= -250)].sum() / n, dense=h[hu > -250].sum() / n,
                p85=hu[np.searchsorted(c, .85)], p95=hu[np.searchsorted(c, .95)], n=n)


rows = []
for i in sh_ids:
    if i not in M.index:
        continue
    z = np.load(f"{SH}/{i}.npz"); H = z["H"].reshape(2, 3, 4, 2, NB).astype(float)   # side(R=0,L=1), zone(low,mid,up), band, ap(P=0,A=1)
    SDs = z["SDsum"].reshape(2, 3, 4, 2)
    r = {"id": i}
    def put(nm, h, sdsum):
        st = hstats(h)
        for k in ["mean", "haa", "dense", "p85", "p95"]:
            r[f"sh_{nm}_{k}"] = st[k]
        r[f"sh_{nm}_lsd"] = sdsum / max(st["n"], 1)
    sh = lambda sel: (H[sel].reshape(-1, NB).sum(0), SDs[sel].sum())
    put("b1", *sh((slice(None), slice(None), 0))); put("b2", *sh((slice(None), slice(None), 1)))
    put("b12", *sh((slice(None), slice(None), slice(0, 2)))); put("b3", *sh((slice(None), slice(None), 2)))
    put("core", *sh((slice(None), slice(None), 3)))
    for zi, zn in enumerate(["low", "mid", "up"]):
        put(f"b12_{zn}", *sh((slice(None), zi, slice(0, 2))))
        for si, sn in enumerate(["R", "L"]):
            put(f"b12_{sn}{zn}", *sh((si, zi, slice(0, 2))))
        put(f"b12_{zn}_post", *sh((slice(None), zi, slice(0, 2), 0))); put(f"b12_{zn}_ant", *sh((slice(None), zi, slice(0, 2), 1)))
    for si, sn in enumerate(["R", "L"]):
        put(f"b12_{sn}", *sh((si, slice(None), slice(0, 2))))
    rows.append(r)
S = pd.DataFrame(rows).set_index("id") if len(rows) >= 500 else pd.DataFrame()   # shell part only once >=500 cases exist
if len(S):
    for k in ["mean", "haa", "dense", "p95", "lsd"]:
        S[f"shx_shell_minus_core_{k}"] = S[f"sh_b12_{k}"] - S[f"sh_core_{k}"]
        S[f"shx_up_minus_low_{k}"] = S[f"sh_b12_up_{k}"] - S[f"sh_b12_low_{k}"]
        S[f"shx_LR_absdiff_{k}"] = (S[f"sh_b12_L_{k}"] - S[f"sh_b12_R_{k}"]).abs()
        S[f"shx_upLR_absdiff_{k}"] = (S[f"sh_b12_Lup_{k}"] - S[f"sh_b12_Rup_{k}"]).abs()
        S[f"shx_lowLR_absdiff_{k}"] = (S[f"sh_b12_Llow_{k}"] - S[f"sh_b12_Rlow_{k}"]).abs()
        S[f"shx_low_post_minus_ant_{k}"] = S[f"sh_b12_low_post_{k}"] - S[f"sh_b12_low_ant_{k}"]
        lobs = S[[f"sh_b12_{a}{b}_{k}" for a in "RL" for b in ["low", "mid", "up"]]]
        S[f"shx_sixzone_max_{k}"] = lobs.max(1); S[f"shx_sixzone_range_{k}"] = lobs.max(1) - lobs.min(1)
print("shell rows", S.shape, time.time() - t0, flush=True)

W = M.loc[Xq.index]
pd.to_pickle(dict(Xq=Xq, S=S), FA + "/work/quant.pkl")
tr = (W.split == "train").values; dv = (W.split == "dev").values
y = W.y.values; lab = ~np.isnan(y)
fold = W.fold.values; folds = sorted(set(fold[tr]))


def single_auc(X, sel):
    rows = []
    yy = y[sel]; ok = ~np.isnan(yy)
    for c in X.columns:
        v = X[c].values[sel]
        m = ok & ~np.isnan(v)
        if m.sum() < 200:
            continue
        a = auroc(yy[m], v[m])
        sgn = 1 if a >= .5 else -1
        old = m & (W.age.values[sel] >= 60)
        rows.append({"特徵": c, "n": int(m.sum()), "AUROC（方向校正）": max(a, 1 - a), "方向": "高→陽性" if sgn > 0 else "低→陽性",
                     "年齡配對": matched_auc(yy[m], sgn * v[m], W.age.values[sel][m]),
                     "≥60 歲內": auroc(yy[old], sgn * v[old]),
                     "陽性 對 整體正常句": auroc(yy[m & ((W.y.values[sel] == 1) | (W.neg_type.values[sel] == "absent_整體正常句"))],
                                         sgn * v[m & ((W.y.values[sel] == 1) | (W.neg_type.values[sel] == "absent_整體正常句"))]),
                     "與年齡 Spearman（陰性）": pd.Series(v[m & (yy == 0)]).corr(pd.Series(W.age.values[sel][m & (yy == 0)]), method="spearman")})
    return pd.DataFrame(rows).sort_values("年齡配對", ascending=False)


A1 = single_auc(Xq, tr); A1.to_csv(FA + "/tables/q6_single_feature_auc.csv", index=False)
if len(S):
    Wi = W.index
    S2 = S.reindex(Wi)
    A2 = single_auc(S2, tr & S2.notna().any(axis=1).values); A2.to_csv(FA + "/tables/q6_single_feature_auc_shell.csv", index=False)


def gbm_oof(X, extra=None, mask=None, rounds=300):
    X = X.values.astype(np.float32) if hasattr(X, "values") else X
    if extra is not None:
        X = np.c_[X, extra]
    mask = np.ones(len(y), bool) if mask is None else mask
    p = np.full(len(y), np.nan)
    prm = dict(max_depth=3, eta=.05, subsample=.8, colsample_bytree=.5, min_child_weight=20, objective="binary:logistic",
               eval_metric="auc", nthread=4, seed=0)
    for k in folds + ["dev"]:
        a = tr & lab & mask & ((fold != k) if k != "dev" else True)
        b = (tr & mask & (fold == k)) if k != "dev" else (dv & mask)
        bst = xgb.train(prm, xgb.DMatrix(X[a], label=y[a]), rounds)
        p[b] = bst.predict(xgb.DMatrix(X[b]))
    return p


def lr_fuse(cols, mask=None):
    X = np.column_stack(cols); mask = np.ones(len(y), bool) if mask is None else mask
    p = np.full(len(y), np.nan)
    for k in folds + ["dev"]:
        a = tr & lab & mask & ((fold != k) if k != "dev" else True)
        b = (tr & mask & (fold == k)) if k != "dev" else (dv & mask)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X[a], y[a]); p[b] = m.predict_proba(X[b])[:, 1]
    return p


ls = logit(W.s.values); age = W.age.fillna(W.age.median()).values
P = pd.DataFrame(index=W.index)
P["現行最佳"] = W.s.values
P["Q 定量 GBM"] = gbm_oof(Xq)
P["Q 定量 GBM＋年齡"] = gbm_oof(Xq, age[:, None])
P["融合：現行＋Q（GBM 含現行 logit）"] = gbm_oof(Xq, ls[:, None])
P["融合：現行＋Q GBM 分數（logistic）"] = lr_fuse([ls, logit(P["Q 定量 GBM"].values)])
OTH = np.c_[[logit(W["s_" + f].values) for f in LUNG10 if f != F]].T
P["融合：現行＋其他 9 類肺部分數（logistic）"] = lr_fuse([ls] + [OTH[:, j] for j in range(OTH.shape[1])])
P["融合：現行＋Q＋其他肺部分數（GBM）"] = gbm_oof(Xq, np.c_[ls, OTH])
print("gbm done", time.time() - t0, flush=True)
shmask = None
if len(S):
    S2 = S.reindex(W.index)
    shmask = S2.notna().any(axis=1).values
    P["SH 胸膜下殼層 GBM"] = gbm_oof(S2, mask=shmask)
    P["Q＋SH GBM"] = gbm_oof(pd.concat([Xq, S2], axis=1), mask=shmask)
    P["融合：現行＋Q＋SH（GBM 含現行 logit）"] = gbm_oof(pd.concat([Xq, S2], axis=1), ls[:, None], mask=shmask)
    P["融合：現行＋SH（GBM 含現行 logit）"] = gbm_oof(S2, ls[:, None], mask=shmask)
P.to_pickle(FA + "/work/quant_scores.pkl")

uni = W.side.isin(["left", "right"]).values


def evalrow(col, base_mask, tag):
    r = {"分數": col, "子集": tag}
    for nm, sel in [("OOF", tr), ("dev", dv)]:
        m = sel & lab & base_mask & ~np.isnan(P[col].values)
        r[f"{nm} n"] = int(m.sum())
        r[f"{nm} AUROC"] = auroc(y[m], P[col].values[m])
        r[f"{nm} 年齡配對"] = matched_auc(y[m], P[col].values[m], W.age.values[m])
        mu = m & ((y == 0) | uni)
        r[f"{nm} 單側陽性"] = auroc(y[mu], P[col].values[mu])
        mi = m & ((y == 0) | (W.grp.values == "ild"))
        r[f"{nm} 間質性纖維化群"] = auroc(y[mi], P[col].values[mi])
    return r


rows = [evalrow(c, np.ones(len(y), bool), "7,402 子集") for c in P.columns if not c.startswith(("SH", "Q＋SH", "融合：現行＋Q＋SH", "融合：現行＋SH"))]
if shmask is not None:
    rows += [evalrow(c, shmask, f"殼層子集（{int(shmask.sum())} 例）") for c in P.columns]
R = pd.DataFrame(rows); R.to_csv(FA + "/tables/q6_models.csv", index=False)

# descriptive: unmentioned elderly vs positives (no label change)
grp = np.select([W.y.values == 1, W.neg_type.values == "absent_整體正常句", (W.neg_type.values == "unmentioned") & (W.age.values >= 60),
                 (W.neg_type.values == "unmentioned") & (W.age.values < 60)], ["陽性", "absent 整體正常句", "unmentioned ≥60", "unmentioned <60"], "其他")
grp2 = np.where((grp == "陽性") & (W.age.values >= 60), "陽性 ≥60", np.where(grp == "陽性", "陽性 <60", grp))
topf = list(A1.head(8)["特徵"])
if len(S):
    topf += list(A2.head(4)["特徵"])
Z = pd.concat([Xq, S.reindex(W.index) if len(S) else pd.DataFrame(index=W.index)], axis=1)
rows = []
for g in ["陽性 <60", "陽性 ≥60", "absent 整體正常句", "unmentioned <60", "unmentioned ≥60"]:
    m = (grp2 == g) & tr
    r = {"組": g, "n": int(m.sum()), "年齡中位數": np.nanmedian(W.age.values[m]),
         "Q GBM 分數中位數": np.nanmedian(P["Q 定量 GBM"].values[m])}
    for f in topf:
        r[f] = np.nanmedian(Z[f].values[m])
    rows.append(r)
pd.DataFrame(rows).to_csv(FA + "/tables/q6_unmentioned_elderly_profile.csv", index=False)
# within >=60: is unmentioned closer to positives or to (few) blanket negatives? fraction above positive median
old = tr & (W.age.values >= 60)
desc = {}
for f in ["Q 定量 GBM"] + (["SH 胸膜下殼層 GBM"] if len(S) else []):
    v = P[f].values
    pm = np.nanmedian(v[old & (W.y.values == 1)])
    desc[f] = {g: float(np.nanmean(v[old & (grp == g) & ~np.isnan(v)] >= pm)) for g in ["陽性", "unmentioned ≥60", "absent 整體正常句"]}
    desc[f]["auc_pos_vs_unm_old"] = auroc(np.r_[np.ones((old & (grp == "陽性") & ~np.isnan(v)).sum()), np.zeros((old & (grp == "unmentioned ≥60") & ~np.isnan(v)).sum())],
                                          np.r_[v[old & (grp == "陽性") & ~np.isnan(v)], v[old & (grp == "unmentioned ≥60") & ~np.isnan(v)]])
json.dump(desc, open(FA + "/work/quant_desc.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(desc, ensure_ascii=False, indent=1))
print(md_table(A1.head(25)))
if len(S):
    print(md_table(A2.head(25)))
print(md_table(R))
print(md_table(pd.read_csv(FA + "/tables/q6_unmentioned_elderly_profile.csv")))
print("done", time.time() - t0)
