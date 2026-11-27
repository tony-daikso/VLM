#!/usr/bin/env python3
"""pbt_wall S0 (CT-rate CPU, 0 NT): re-evaluate the frozen Dataset117 (TS lung_vessels) airway embeddings
(airway_emb_pilot/work/emb_matrix.pkl, 3,567 pilot cases) under the pbt3 v3 L1 label + anti-shortcut metrics.

Pre-registered (fixed before any number was seen):
  targets   thickening: y3_L1 (2 = 確定 vs 0 = 陰性; 1 = 可能 masked in training and scoring)
            bronchiectasis: original v6 18-class label y_bronchiectasis
  baseline  thickening: H·B (pbt3/train3 final, column H_B_p of scores_train_oof_and_dev.csv; train = OOF, dev = full refit)
            bronchiectasis: current best opt6 score s_bronchiectasis (master.pkl; train = OOF, dev = final)
  emb head  PRIMARY = median-impute -> standardise -> PCA 64 whitened -> L2 logistic C = 0.1 (= ae_eval PRIMARY);
            SECONDARY = same PCA 64 -> sklearn MLP (32 hidden, alpha 1e-2, early stopping), mean of 3 seeds.
            transform fit on the labelled training-fold cases only.
  stack     logistic (C = 1) on [logit baseline, logit emb head]; nested cross-fit: for outer fold k the stacker is
            trained on inner-OOF emb scores of the training folds, the emb head is refit on all training folds.
  folds     pbt3 / split.csv fold (master.fold); pilot train n = 2,699.
  metrics   eval_existing/src/pbt3_eval.py helpers exec'd verbatim (strata_auc, age_noth_matched); proxy deciles exactly
            as train3/src/as_paired.py (P3 = LR on the other 17 opt6 scores + age/50, 5-fold, fit on the FULL train
            確定-vs-陰性 set), deciles re-cut within the evaluated subset; spec .80 threshold = 80th pct of the score
            among the evaluated negatives.  paired patient bootstrap 1,000 (same replicate weights for both scores).
  gates     PLAN.md §5 G1 (Δ AUROC ≥ +.010 & CI>0 and Δ proxy-decile ≥ +.015 & CI>0), G3 (Δ ≥ +.02 & CI>0 and
            Δ age-matched > 0), S0 rule (Δ proxy-decile ≤ +.005 -> lower the A1 prior).  Applied to PRIMARY on train OOF.
  dev       one shot: `--dev` (refuses to run twice, work/dev.done); test_locked never read (master.pkl = train/dev only).
usage: python s0_eval.py [--dev]"""
import argparse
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

R = O + "/pbt_wall/s0_eval/"
for s in ("tables", "logs", "work"):
    os.makedirs(R + s, exist_ok=True)
NB = 1000
N_PC, C_LR = 64, 0.1


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def L(p):
    return logit(np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4))


# ---------------------------------------------------------------- data
M = pd.read_pickle(FA + "/work/master.pkl")
Lb = pd.read_csv(O + "/pbt3/labels/pbt3_labels.csv", index_col="volume")
Lb = Lb[Lb.index.isin(M.index)]                       # train/dev rows only
S = pd.read_csv(O + "/pbt3/train3/oof/scores_train_oof_and_dev.csv", index_col=0)
P = pd.read_csv(O + "/airway_emb_pilot/lists/pilot_meta.csv", index_col=0)
E = pd.read_pickle(O + "/airway_emb_pilot/work/emb_matrix.pkl").loc[P.index]
M["L1"] = Lb.y3_L1.reindex(M.index)
M["H_B"] = S.H_B_p.reindex(M.index)
assert (M.loc[P.index, "fold"].values == P.fold.values).all()
say(f"pilot {len(P)} (train {(P.split == 'train').sum()}, dev {(P.split == 'dev').sum()}), emb {E.shape}")

TGT = {
    "thickening": dict(zh="支氣管周圍增厚（pbt3 L1 確定 vs 陰性）", f="peribronchial_thickening", base="H_B", base_zh="H·B",
                       y=lambda d: d.L1.map({2: 1.0, 0: 0.0}), other="bronchiectasis"),
    "bronchiectasis": dict(zh="支氣管擴張（v6 標籤）", f="bronchiectasis", base="s_bronchiectasis", base_zh="現行最佳 opt6",
                           y=lambda d: d.y_bronchiectasis, other="thickening_L1pos"),
}


def proxy_full_train(t):
    """as_paired.py P3: LR on the other 17 opt6 scores + age/50, 5-fold OOF on the full train labelled set;
    dev scored by the model fit on the full train set."""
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


# ---------------------------------------------------------------- embedding heads
def fit_tf(X):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         PCA(N_PC, whiten=True, random_state=0, svd_solver="randomized")).fit(X)


def head_scores(Ztr, y, Zte):
    lr = LogisticRegression(C=C_LR, max_iter=5000).fit(Ztr, y).predict_proba(Zte)[:, 1]
    mlp = np.mean([MLPClassifier((32,), alpha=1e-2, early_stopping=True, validation_fraction=.15, n_iter_no_change=20,
                                 max_iter=500, learning_rate_init=1e-3, random_state=s).fit(Ztr, y).predict_proba(Zte)[:, 1]
                   for s in range(3)], 0)
    return {"LR": lr, "MLP": mlp}


def cv_heads(X, y, fo):
    out = {"LR": np.full(len(y), np.nan), "MLP": np.full(len(y), np.nan)}
    for k in np.unique(fo):
        m = fo == k
        tf = fit_tf(X[~m])
        h = head_scores(tf.transform(X[~m]), y[~m], tf.transform(X[m]))
        for n in out:
            out[n][m] = h[n]
    return out


def nested_stack(X, y, fo, b):
    """returns OOF emb-only scores and OOF stacked scores (nested cross-fit) for both heads."""
    e_oof = {"LR": np.full(len(y), np.nan), "MLP": np.full(len(y), np.nan)}
    st_oof = {"LR": np.full(len(y), np.nan), "MLP": np.full(len(y), np.nan)}
    for k in np.unique(fo):
        m = fo == k
        inner = cv_heads(X[~m], y[~m], fo[~m])                    # inner OOF on training folds
        tf = fit_tf(X[~m])
        h = head_scores(tf.transform(X[~m]), y[~m], tf.transform(X[m]))
        for n in e_oof:
            e_oof[n][m] = h[n]
            st = LogisticRegression(C=1.0, max_iter=2000).fit(np.c_[L(b[~m]), L(inner[n])], y[~m])
            st_oof[n][m] = st.predict_proba(np.c_[L(b[m]), L(h[n])])[:, 1]
        say(f"  outer fold {k} done")
    return e_oof, st_oof


# ---------------------------------------------------------------- metrics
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
    """Δ = sb − sa with paired patient bootstrap CI over the same replicate weights."""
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
        oth_neg = (d.L1 == 0).values                         # thickening L1 陰性 (確定 & 可能 excluded)
    return dict(age=d.age.values.astype(float), nb=np.clip(n_oth, 0, 5), iso=n_oth == 0, kern=d.kernel.astype(str).values,
                dec=dec, oth_neg=oth_neg)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dev", action="store_true"); a = ap.parse_args()
    if a.dev and os.path.exists(R + "work/dev.done"):
        sys.exit("dev already evaluated once (work/dev.done) - refusing")
    rows, drows, dev_rows, preds = [], [], [], {}
    gates = {}
    for key, t in TGT.items():
        say(f"=== {t['zh']}")
        prox, prox_auc = proxy_full_train(t)
        say(f"proxy P3 full-train OOF AUROC {prox_auc:.4f}")
        D = M.loc[P.index].copy(); D["y_t"] = t["y"](D)
        tr = D[(D.split == "train") & D.y_t.notna()]; dv = D[(D.split == "dev") & D.y_t.notna()]
        y = tr.y_t.values.astype(int); fo = tr.fold.values; b = tr[t["base"]].values; X = E.loc[tr.index].values
        say(f"train n={len(y)} pos={y.sum()} | dev n={len(dv)} pos={int(dv.y_t.sum())}")
        ck = R + f"work/oof_{key}.pkl"
        if os.path.exists(ck):
            e_oof, st_oof = pd.read_pickle(ck)
        else:
            e_oof, st_oof = nested_stack(X, y, fo, b)
            pd.to_pickle((e_oof, st_oof), ck)
        sc = {f"{t['base_zh']}（基準）": b, "嵌入單獨・LR": e_oof["LR"], "嵌入單獨・MLP": e_oof["MLP"],
              f"{t['base_zh']}＋嵌入・LR（主）": st_oof["LR"], f"{t['base_zh']}＋嵌入・MLP": st_oof["MLP"]}
        if key == "thickening":
            sc = {"只改標籤 opt6（ref）": tr.s.values, **sc}
        ctx = context(tr, y, prox, t["f"])
        yf = y.astype(float)
        for nm, s in sc.items():
            r = {"疾病": t["zh"], "set": "train OOF（子集）", "模型": nm, "n陽": int(y.sum()), "n陰": int((y == 0).sum()),
                 **metric_set(yf, s, ctx)}
            rows.append(r); say({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
        pd.DataFrame({"y": y, "fold": fo, **sc}, index=tr.index).to_csv(R + f"work/oof_scores_{key}.csv")
        W = boot_counts(tr.patient_id.values, NB, 7)
        for nm in ("LR", "MLP"):
            say(f"bootstrap Δ {nm} ...")
            dd = paired(yf, b, st_oof[nm], ctx, W)
            drows.append({"疾病": t["zh"], "比較": f"{t['base_zh']}＋嵌入・{nm} − {t['base_zh']}", **dd})
            say({k: round(v, 4) for k, v in dd.items()})
        # full-train reference of the baseline (context: subset vs all cases)
        Dall = M[(M.split == "train")].copy(); Dall["y_t"] = t["y"](Dall); Dall = Dall[Dall.y_t.notna()]
        ctx_all = context(Dall, Dall.y_t.values, prox, t["f"])
        rows.append({"疾病": t["zh"], "set": "train OOF（全量參考）", "模型": f"{t['base_zh']}（基準）", "n陽": int(Dall.y_t.sum()),
                     "n陰": int((Dall.y_t == 0).sum()), **metric_set(Dall.y_t.values.astype(float), Dall[t["base"]].values, ctx_all)})
        # gates (PRIMARY = LR, train OOF)
        g = [r for r in drows if r["疾病"] == t["zh"] and "LR" in r["比較"]][0]
        if key == "thickening":
            gates["G1_frozen_equiv"] = dict(
                dAUROC=g["ΔAUROC"], dAUROC_CI=[g["ΔAUROC_lo"], g["ΔAUROC_hi"]], dProxy=g["Δproxy十分位層內"],
                dProxy_CI=[g["Δproxy十分位層內_lo"], g["Δproxy十分位層內_hi"]],
                pass_=bool(g["ΔAUROC"] >= .010 and g["ΔAUROC_lo"] > 0 and g["Δproxy十分位層內"] >= .015 and g["Δproxy十分位層內_lo"] > 0),
                S0_rule_lower_A1_prior=bool(g["Δproxy十分位層內"] <= .005))
        else:
            gates["G3_frozen_equiv"] = dict(
                dAUROC=g["ΔAUROC"], dAUROC_CI=[g["ΔAUROC_lo"], g["ΔAUROC_hi"]], dAgeMatched=g["Δ年齡配對"],
                dAgeMatched_CI=[g["Δ年齡配對_lo"], g["Δ年齡配對_hi"]],
                pass_=bool(g["ΔAUROC"] >= .02 and g["ΔAUROC_lo"] > 0 and g["Δ年齡配對"] > 0))
        if a.dev:
            Xd = E.loc[dv.index].values; yd = dv.y_t.values.astype(float); bd = dv[t["base"]].values
            tf = fit_tf(X); h = head_scores(tf.transform(X), y, tf.transform(Xd))
            sd = {f"{t['base_zh']}（基準）": bd, "嵌入單獨・LR": h["LR"], "嵌入單獨・MLP": h["MLP"]}
            for nm in ("LR", "MLP"):
                st = LogisticRegression(C=1.0, max_iter=2000).fit(np.c_[L(b), L(e_oof[nm])], y)
                sd[f"{t['base_zh']}＋嵌入・{nm}" + ("（主）" if nm == "LR" else "")] = st.predict_proba(np.c_[L(bd), L(h[nm])])[:, 1]
            if key == "thickening":
                sd = {"只改標籤 opt6（ref）": dv.s.values, **sd}
            ctxd = context(dv, yd, prox, t["f"])
            Wd = boot_counts(dv.patient_id.values, NB, 11)
            for nm, s in sd.items():
                r = {"疾病": t["zh"], "set": "dev（子集，一次）", "模型": nm, "n陽": int(yd.sum()), "n陰": int((yd == 0).sum()),
                     **metric_set(yd, s, ctxd)}
                dev_rows.append(r)
            for nm in ("LR", "MLP"):
                k2 = [k for k in sd if k.startswith(f"{t['base_zh']}＋嵌入・{nm}")][0]
                dd = paired(yd, bd, sd[k2], ctxd, Wd)
                drows.append({"疾病": t["zh"], "比較": f"[dev] {t['base_zh']}＋嵌入・{nm} − {t['base_zh']}", **dd})
            pd.DataFrame({"y": yd, **sd}, index=dv.index).to_csv(R + f"work/dev_scores_{key}.csv")
    suf = "_dev" if a.dev else ""
    T = pd.DataFrame(rows + dev_rows); T.to_csv(R + f"tables/s0_metrics{suf}.csv", index=False)
    Dl = pd.DataFrame(drows); Dl.to_csv(R + f"tables/s0_paired_delta{suf}.csv", index=False)
    json.dump(gates, open(R + f"tables/s0_gates{suf}.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(T.round(4).to_string()); print(Dl.round(4).to_string()); print(json.dumps(gates, ensure_ascii=False, default=float))
    if a.dev:
        json.dump({"time": time.strftime("%F %T")}, open(R + "work/dev.done", "w"))
    say("DONE")


if __name__ == "__main__":
    main()
