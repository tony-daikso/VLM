"""pbt_wall5/s0_eval shared pieces (CT-rate CPU).  Everything here is copied VERBATIM from pbt_wall/s0_eval/src/s0_eval.py
(the thin-slice S0 protocol) so that the 5 mm run is like-for-like; only paths / feature sources are parameterised.

Read-only inputs: master.pkl, pbt3 labels (y3_L1), pbt3/train3 H·B scores, airway_emb_pilot (thin emb matrix + pilot_meta),
airway_emb_5mm/{emb5,emb_thin,quant5mm} (owned by the airway_emb_5mm workstream; never written), fibrosis_analysis quant_raw.pkl.
All writes go to pbt_wall5/s0_eval/.  test_locked never read (master.pkl = train/dev only).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/peribronchial_thickening_analysis/src")
from pt_common import *  # noqa: F401,F403  (O, FA, F, FINDINGS, LUNG10, auroc, matched_auc, boot_counts, logit, fmt, md_table, AGE_TOL)

_src = open(O + "/pbt3/eval_existing/src/pbt3_eval.py").read()
exec(_src[_src.index("# ---------- metric helpers"):_src.index("BOOT = {}")])  # strata_auc, matched_counts, age_noth_matched

R = O + "/pbt_wall5/s0_eval/"
A5 = O + "/airway_emb_5mm"
PIL = O + "/airway_emb_pilot"
for s in ("tables", "logs", "work"):
    os.makedirs(R + s, exist_ok=True)
NB = 1000
N_PC, C_LR = 64, 0.1


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def L(p):
    return logit(np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4))


# ---------------------------------------------------------------- data (same as thin s0_eval.py)
M = pd.read_pickle(FA + "/work/master.pkl")
assert set(M.split.unique()) <= {"train", "dev"} and not M.index.str.startswith("test").any()
Lb = pd.read_csv(O + "/pbt3/labels/pbt3_labels.csv", index_col="volume")
Lb = Lb[Lb.index.isin(M.index)]                       # train/dev rows only
S = pd.read_csv(O + "/pbt3/train3/oof/scores_train_oof_and_dev.csv", index_col=0)
P = pd.read_csv(PIL + "/lists/pilot_meta.csv", index_col=0)
M["L1"] = Lb.y3_L1.reindex(M.index)
M["H_B"] = S.H_B_p.reindex(M.index)
assert (M.loc[P.index, "fold"].values == P.fold.values).all()

TGT = {
    "thickening": dict(zh="支氣管周圍增厚（pbt3 L1 確定 vs 陰性）", f="peribronchial_thickening", base="H_B", base_zh="H·B",
                       y=lambda d: d.L1.map({2: 1.0, 0: 0.0}), other="bronchiectasis"),
    "bronchiectasis": dict(zh="支氣管擴張（v6 標籤）", f="bronchiectasis", base="s_bronchiectasis", base_zh="現行最佳 opt6",
                           y=lambda d: d.y_bronchiectasis, other="thickening_L1pos"),
}


def proxy_full_train(t):
    """as_paired.py P3 (verbatim from thin s0_eval.py)."""
    f = t["f"]; oth17 = [g for g in FINDINGS if g != f]
    y_all = t["y"](M)
    tr = (M.split == "train") & y_all.notna(); dv = (M.split == "dev") & y_all.notna()
    X = lambda d: np.c_[logit(d[["s_" + g for g in oth17]].values), d.age.fillna(50).values[:, None] / 50]
    d = M[tr]; y = y_all[tr].values.astype(int); fo = d.fold.values; Xt = X(d)
    p = np.full(len(y), np.nan)
    for k in np.unique(fo):
        m = fo == k
        p[m] = LogisticRegression(max_iter=3000).fit(Xt[~m], y[~m]).predict_proba(Xt[m])[:, 1]
    pd_ = LogisticRegression(max_iter=3000).fit(Xt, y).predict_proba(X(M[dv]))[:, 1]
    return pd.concat([pd.Series(p, d.index), pd.Series(pd_, M.index[dv])]), auroc(y, p)


# ---------------------------------------------------------------- feature sources
def load_emb_npz(ids, d, cache, mode):
    """= ae_eval.load_emb (block order / names identical), parameterised directory + own cache under pbt_wall5."""
    if os.path.exists(cache):
        E = pd.read_pickle(cache)
        if set(ids) <= set(E.index):
            return E.loc[ids]
    rows, names = [], None
    for i in ids:
        z = np.load(f"{d}/{i}.npz")
        if "input_mode" in z.files:
            assert str(z["input_mode"]) == mode, (i, str(z["input_mode"]), d)
        v, nm = [], []
        for k in sorted(f for f in z.files if f.startswith("g_")):
            a = z[k].astype(np.float32); v.append(a); nm += [f"{k}_{j}" for j in range(a.size)]
        for k in sorted(f for f in z.files if f.startswith("l_")):
            a = z[k].astype(np.float32)
            with np.errstate(all="ignore"):
                mx, sd = np.nanmax(a, 0), np.nanstd(a, 0)
            v += [mx, sd]; nm += [f"{k}_lmax_{j}" for j in range(a.shape[1])] + [f"{k}_lstd_{j}" for j in range(a.shape[1])]
        for k in sorted(f for f in z.files if f.startswith("n_")):
            a = np.atleast_1d(z[k]).astype(np.float32); v.append(np.log1p(a)); nm += [f"{k}_{j}" for j in range(a.size)]
        rows.append(np.concatenate(v))
        if names is None:
            names = nm
        else:
            assert nm == names
    E = pd.DataFrame(np.stack(rows), index=list(ids), columns=names)
    E.to_pickle(cache)
    return E


def emb_matrix(variant, ids):
    if variant == "thin":
        return pd.read_pickle(PIL + "/work/emb_matrix.pkl").loc[ids]
    if variant == "5mm":
        E = load_emb_npz(ids, A5 + "/emb5", R + "work/emb5_matrix.pkl", "5mm")
        ref = pd.read_pickle(PIL + "/work/emb_matrix.pkl").columns
        assert list(E.columns) == list(ref), "emb5 column layout differs from the thin pilot matrix"
        return E
    raise SystemExit(variant)


def quant_raw(variant, ids):
    """raw airway_stats + densitometry table (quant_raw.pkl column names)."""
    if variant == "thin":
        return pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl").reindex(ids)
    cache = R + "work/quant5mm_raw.pkl"
    if os.path.exists(cache):
        Q = pd.read_pickle(cache)
        if set(ids) <= set(Q.index):
            return Q.loc[ids]
    rows = []
    for i in ids:
        q = json.load(open(f"{A5}/quant5mm/{i}.json"))
        r = {"id": i}
        for g, dd in q["d"].items():
            if isinstance(dd, dict):
                for s_, v in dd.items():
                    r[f"d_{g}_{s_}"] = v if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan
        for k, v in q["a"].items():
            r["a_" + k] = v
        rows.append(r)
    Q = pd.DataFrame(rows).set_index("id").apply(pd.to_numeric, errors="coerce")
    Q.to_pickle(cache)
    return Q


def derive(Q):
    """= ae_eval.quant_matrix / ae5_eval.derive derived features."""
    X = Q.copy(); eps = 1e-6
    X["r_aw_art_inlung"] = Q.a_aw_inlung_ml / (Q.a_art_inlung_ml + eps)
    X["r_aw_lung"] = Q.a_aw_inlung_ml / (Q.d_lung_vol_ml + eps)
    X["r_awwall_aw_inlung"] = Q.a_awwall_inlung_ml / (Q.a_aw_inlung_ml + eps)
    X["r_awwall_lung"] = Q.a_awwall_inlung_ml / (Q.d_lung_vol_ml + eps)
    for s in ("10", "20", "30"):
        X[f"r_aw_art_shell{s}"] = Q[f"a_aw_shell{s}_ml"] / (Q[f"a_art_shell{s}_ml"] + eps)
        X[f"r_aw_shell{s}_frac"] = Q[f"a_aw_shell{s}_ml"] / (Q[f"a_shell{s}_ml"] + eps)
        X[f"r_awwall_shell{s}_frac"] = Q[f"a_awwall_shell{s}_ml"] / (Q[f"a_shell{s}_ml"] + eps)
        X[f"r_end_shell{s}_per_L"] = Q[f"a_aw_end_shell{s}_n"] / (Q[f"a_shell{s}_ml"] / 1000 + eps)
    X["r_end_per_L"] = Q.a_aw_end_n / (Q.d_lung_vol_ml / 1000 + eps)
    X["r_skel_per_L"] = Q.a_aw_skel_n / (Q.d_lung_vol_ml / 1000 + eps)
    X["r_aw_art_skel"] = Q.a_aw_skel_n / (Q.a_art_skel_n + eps)
    for l in ["LUL", "LLL", "RUL", "RML", "RLL"]:
        X[f"r_aw_art_{l}"] = Q[f"a_aw_{l}_ml"] / (Q[f"a_art_{l}_ml"] + eps)
    X["r_aw_art_lobe_max"] = X[[f"r_aw_art_{l}" for l in ["LUL", "LLL", "RUL", "RML", "RLL"]]].max(1)
    X["r_aw_art_lower"] = (Q.a_aw_LLL_ml + Q.a_aw_RLL_ml) / (Q.a_art_LLL_ml + Q.a_art_RLL_ml + eps)
    X = X.replace([np.inf, -np.inf], np.nan)
    feats = [c for c in X.columns if c.startswith(("a_", "r_", "d_lung_", "d_lower_", "d_upper_"))]
    return X, feats


def quant_common(ids):
    """5 mm and thin derived quant on the SAME feature list (intersection), as ae5_eval.py does."""
    Q5 = quant_raw("5mm", ids)
    QT = quant_raw("thin", ids)
    X5, f5 = derive(Q5)
    XT, fT = derive(QT[[c for c in QT.columns if c in Q5.columns]])
    feats = [c for c in f5 if c in fT]
    return X5[feats], XT[feats], feats


# ---------------------------------------------------------------- heads (thin s0_eval.py verbatim + GBM for quant)
def fit_tf(X):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         PCA(N_PC, whiten=True, random_state=0, svd_solver="randomized")).fit(X)


def gbm():
    from sklearn.ensemble import HistGradientBoostingClassifier  # = ae_eval.gbm settings
    return HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=.05, min_samples_leaf=40,
                                          l2_regularization=2.0, random_state=0)


class EmbHead:
    names = ("LR", "MLP")

    @staticmethod
    def fit_predict(Xtr, y, Xte):
        tf = fit_tf(Xtr)
        Ztr, Zte = tf.transform(Xtr), tf.transform(Xte)
        lr = LogisticRegression(C=C_LR, max_iter=5000).fit(Ztr, y).predict_proba(Zte)[:, 1]
        mlp = np.mean([MLPClassifier((32,), alpha=1e-2, early_stopping=True, validation_fraction=.15, n_iter_no_change=20,
                                     max_iter=500, learning_rate_init=1e-3, random_state=s).fit(Ztr, y).predict_proba(Zte)[:, 1]
                       for s in range(3)], 0)
        return {"LR": lr, "MLP": mlp}


class QuantHead:
    names = ("GBM",)

    @staticmethod
    def fit_predict(Xtr, y, Xte):
        return {"GBM": gbm().fit(Xtr, y).predict_proba(Xte)[:, 1]}


def cv_heads(H, X, y, fo):
    out = {n: np.full(len(y), np.nan) for n in H.names}
    for k in np.unique(fo):
        m = fo == k
        h = H.fit_predict(X[~m], y[~m], X[m])
        for n in out:
            out[n][m] = h[n]
    return out


def nested_stack(H, X, y, fo, b):
    """thin s0_eval.nested_stack: OOF head scores + OOF stacked (nested cross-fit, stacker LR C=1 on [logit base, logit head])."""
    e_oof = {n: np.full(len(y), np.nan) for n in H.names}
    st_oof = {n: np.full(len(y), np.nan) for n in H.names}
    for k in np.unique(fo):
        m = fo == k
        inner = cv_heads(H, X[~m], y[~m], fo[~m])
        h = H.fit_predict(X[~m], y[~m], X[m])
        for n in e_oof:
            e_oof[n][m] = h[n]
            st = LogisticRegression(C=1.0, max_iter=2000).fit(np.c_[L(b[~m]), L(inner[n])], y[~m])
            st_oof[n][m] = st.predict_proba(np.c_[L(b[m]), L(h[n])])[:, 1]
        say(f"  outer fold {k} done")
    return e_oof, st_oof


# ---------------------------------------------------------------- metrics (thin s0_eval.py verbatim)
def wmatched(y, s, age, w, tol=AGE_TOL):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    num = den = 0.
    for i in range(0, len(pos), 256):
        c = pos[i:i + 256]
        ww = w[c][:, None] * w[neg][None] * (np.abs(age[c][:, None] - age[neg][None]) <= tol)
        d = s[c][:, None] - s[neg][None]
        num += (ww * ((d > 0) + .5 * (d == 0))).sum(); den += ww.sum()
    return num / den if den else np.nan


def metric_set(y, s, ctx, w=None, full=True):
    w_ = np.ones(len(y)) if w is None else w
    r = {"AUROC": auroc(y, s, w), "年齡配對": wmatched(y, s, ctx["age"], w_),
         "proxy十分位層內": strata_auc(y, s, ctx["dec"], w, 10, 10)[0],
         "肺病數配對": strata_auc(y, s, ctx["nb"], w, 5, 5)[0]}
    if full:
        r["kernel層內"] = strata_auc(y, s, ctx["kern"], w, 20, 20)[0]
        r["年齡+肺病數配對"] = age_noth_matched(y, s, ctx["age"], ctx["nb"])
        thr = np.quantile(s[y == 0], .80)
        r["spec80_單純確定敏感度"] = float((s[(y == 1) & ctx["iso"]] >= thr).mean()) if ((y == 1) & ctx["iso"]).any() else np.nan
        r["spec80_單純確定命中"] = f"{int((s[(y == 1) & ctx['iso']] >= thr).sum())}/{int(((y == 1) & ctx['iso']).sum())}"
        r["spec80_敏感度"] = float((s[y == 1] >= thr).mean())
        oth = ctx["oth_neg"]
        r["對方陰性內AUROC"] = auroc(y[oth], s[oth])
    return r


DKEYS = ["AUROC", "年齡配對", "proxy十分位層內", "肺病數配對", "kernel層內"]


def paired(y, sa, sb, ctx, W):
    """Δ = sb − sa with paired patient bootstrap CI over the same replicate weights (verbatim)."""
    out = {}
    base_a = metric_set(y, sa, ctx, full=False); base_b = metric_set(y, sb, ctx, full=False)
    ka = strata_auc(y, sa, ctx["kern"], None, 20, 20)[0]; kb = strata_auc(y, sb, ctx["kern"], None, 20, 20)[0]
    bd = {k: [] for k in DKEYS}
    for w in W:
        a = metric_set(y, sa, ctx, w, full=False); b = metric_set(y, sb, ctx, w, full=False)
        for k in DKEYS[:4]:
            bd[k].append(b[k] - a[k])
        bd["kernel層內"].append(strata_auc(y, sb, ctx["kern"], w, 20, 20)[0] - strata_auc(y, sa, ctx["kern"], w, 20, 20)[0])
    for k in DKEYS:
        pt = (kb - ka) if k == "kernel層內" else (base_b[k] - base_a[k])
        v = np.array(bd[k], float)
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        out["Δ" + k] = pt; out["Δ" + k + "_lo"] = lo; out["Δ" + k + "_hi"] = hi; out["P(Δ" + k + ">0)"] = float(np.nanmean(v > 0))
    return out


def context(d, y, prox, f):
    oth = [g for g in LUNG10 + ["pulmonary_fibrotic_sequela"] if g != f]
    n_oth = d[["y_" + g for g in oth]].fillna(0).sum(1).values
    dec = pd.qcut(pd.Series(prox.reindex(d.index).values).rank(method="first"), 10, labels=False).values
    if f == "peribronchial_thickening":
        oth_neg = (d.y_bronchiectasis.fillna(0) == 0).values
    else:
        oth_neg = (d.L1 == 0).values
    return dict(age=d.age.values.astype(float), nb=np.clip(n_oth, 0, 5), iso=n_oth == 0, kern=d.kernel.astype(str).values,
                dec=dec, oth_neg=oth_neg)


def gate_g1(g):
    return bool(g["ΔAUROC"] >= .010 and g["ΔAUROC_lo"] > 0 and g["Δproxy十分位層內"] >= .015 and g["Δproxy十分位層內_lo"] > 0)


def gate_g3(g):
    return bool(g["ΔAUROC"] >= .02 and g["ΔAUROC_lo"] > 0 and g["Δ年齡配對"] > 0)
