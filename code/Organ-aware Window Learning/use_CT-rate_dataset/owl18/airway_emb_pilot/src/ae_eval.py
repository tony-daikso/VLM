"""airway_emb_pilot step 3 (CT-rate CPU): do Dataset117 intermediate embeddings add to the airway quant features?
Same evidence frame as bronchiectasis_analysis/src/ba_quant.py (Q8):
  s0 = current best score (opt6 final v6 calibrated, master.pkl s_<f>) as logit
  q  = HistGradientBoosting on airway+density quant features (ba_quant settings, trained with 5-fold CV on the full 7.4k quant
       subset train part = 6.5k, fold column of master.pkl; dev = fit on all 6.5k)
  e  = embedding head on the pilot train (2,700) with the same folds: median-impute -> standardise -> PCA (fit on the training
       folds only) -> L2 logistic.  Primary config fixed in advance: PCA 64 whitened, C = 0.1; grid only as sensitivity.
  fusion = cross-fitted logistic on [s0, logit q] (quant-only fusion, = ba_quant) vs [s0, logit q, logit e] (+emb)
Metrics on the pilot train cases: OOF AUROC, age-matched AUROC (radar_probe matched_auc, ±2 y), patient-bootstrap CI of the
delta.  dev only with --dev (one shot at the end; config frozen in results/frozen_config.json before).  test_locked never read.
usage: python ae_eval.py [--dev]"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/bronchiectasis_analysis/src")
from ba_common import O, auroc, matched_auc, logit, fmt, md_table, boot_counts  # noqa: E402

A = O + "/airway_emb_pilot"
R = os.environ.get("AE_RES", A + "/results/")
W = A + "/work/"
TARGETS = {"bronchiectasis": "支氣管擴張", "peribronchial_thickening": "支氣管周圍增厚", "emphysema": "肺氣腫", "atelectasis": "肺塌陷"}
LEVELS = ["d1", "d2", "e4", "e8", "e16"]
PRIMARY = dict(n_pc=64, C=0.1, blocks="all")
os.makedirs(R + "models", exist_ok=True)


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ------------------------------------------------------------------ data
def load_emb(ids):
    cache = W + "emb_matrix.pkl"
    if os.path.exists(cache):
        E = pd.read_pickle(cache)
        if set(ids) <= set(E.index):
            return E.loc[ids]
    rows, names = [], None
    for i in ids:
        z = np.load(A + f"/emb/{i}.npz")
        v, nm = [], []
        for k in sorted(f for f in z.files if f.startswith("g_")):
            a = z[k].astype(np.float32); v.append(a); nm += [f"{k}_{j}" for j in range(a.size)]
        for k in sorted(f for f in z.files if f.startswith("l_")):
            a = z[k].astype(np.float32)                     # (5, C) lobe means
            with np.errstate(all="ignore"):
                mx, sd = np.nanmax(a, 0), np.nanstd(a, 0)
            v += [mx, sd]; nm += [f"{k}_lmax_{j}" for j in range(a.shape[1])] + [f"{k}_lstd_{j}" for j in range(a.shape[1])]
        for k in sorted(f for f in z.files if f.startswith("n_")):
            a = np.atleast_1d(z[k]).astype(np.float32); v.append(np.log1p(a)); nm += [f"{k}_{j}" for j in range(a.size)]
        rows.append(np.concatenate(v))
        if names is None:
            names = nm
    E = pd.DataFrame(np.stack(rows), index=ids, columns=names)
    E.to_pickle(cache)
    return E


def quant_matrix():
    """= ba_quant.py X / feats (airway + derived ratios + density)."""
    Q = pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl")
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


gbm = lambda: HistGradientBoostingClassifier(max_iter=300, max_depth=3, learning_rate=.05, min_samples_leaf=40,
                                             l2_regularization=2.0, random_state=0)
lrf = lambda: LogisticRegression(C=1.0, max_iter=2000)


def emb_model(n_pc, C):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PCA(n_pc, whiten=True, random_state=0, svd_solver="randomized"),
                         LogisticRegression(C=C, max_iter=5000))


def cv(model_fn, X, y, folds, Xd=None):
    oof = np.full(len(y), np.nan)
    for k in sorted(np.unique(folds)):
        m = folds == k
        oof[m] = model_fn().fit(X[~m], y[~m]).predict_proba(X[m])[:, 1]
    if Xd is None:
        return oof, None
    fin = model_fn().fit(X, y)
    return oof, fin.predict_proba(Xd)[:, 1], fin


def L(p):
    return logit(np.clip(p, 1e-4, 1 - 1e-4))


def block_cols(cols, blocks):
    if blocks == "all":
        return cols
    if blocks == "dec":
        return [c for c in cols if c.split("_")[1] in ("d1", "d2") or c.startswith("n_")]
    if blocks == "enc":
        return [c for c in cols if c.split("_")[1] in ("e4", "e8", "e16") or c.startswith("n_")]
    if blocks == "global":
        return [c for c in cols if c.startswith(("g_", "n_"))]
    if blocks == "airway":   # airway-centred regions only (no whole-lung / artery pooling)
        return [c for c in cols if c.startswith("l_") or c.startswith("n_") or (c.startswith("g_") and c.split("_")[2] in ("lum", "wall", "skel", "ring", "per"))]
    raise ValueError(blocks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args()
    M = pd.read_pickle(O + "/bronchiectasis_analysis/work/master.pkl")
    P = pd.read_csv(A + "/lists/pilot_meta.csv", index_col=0)
    fake = os.environ.get("AE_FAKE")   # code-path test only: random embeddings
    have = list(P.index) if fake else [i for i in P.index if os.path.exists(A + f"/emb/{i}.npz")]
    say(f"pilot {len(P)}, embeddings present {len(have)}")
    P = P.loc[have]
    if fake:
        rng = np.random.default_rng(0)
        E = pd.DataFrame(rng.standard_normal((len(P), 400)), index=P.index,
                         columns=[f"g_{lv}_lum_mean_{j}" for lv in LEVELS for j in range(40)] + [f"l_{lv}_skel_lmax_{j}" for lv in LEVELS for j in range(40)])
    else:
        E = load_emb(list(P.index))
    say(f"embedding matrix {E.shape}")
    X, qf = quant_matrix()
    D = M.loc[X.index.intersection(M.index)]
    trQ = D[D.split == "train"]
    dvQ = D[D.split == "dev"]
    ptr = P[P.split == "train"].index
    pdv = P[P.split == "dev"].index
    if a.dev:
        frozen = json.load(open(R + "frozen_config.json"))
        say(f"DEV one-shot with frozen config {frozen}")
    rows, grid_rows, boot_rows = [], [], []
    for f, zh in TARGETS.items():
        # --- quant GBM on the full 6.5k quant train subset (identical to ba_quant)
        t = trQ[trQ["y_" + f].notna()]
        yq = t["y_" + f].values.astype(int)
        oq, odq, fq = cv(gbm, X.loc[t.index, qf].values, yq, t.fold.values, X.loc[dvQ.index, qf].values)
        q_oof = pd.Series(oq, t.index)
        q_dev = pd.Series(odq, dvQ.index)
        say(f"{zh}: quant GBM on 6.5k OOF {auroc(yq, oq):.3f} (ba_quant 支擴 .769)")
        # --- pilot train
        tp = M.loc[ptr]
        tp = tp[tp["y_" + f].notna()]
        y = tp["y_" + f].values.astype(int); fo = tp.fold.values; age = tp.age.values
        s0 = L(tp["s_" + f].values); q = L(q_oof.loc[tp.index].values)
        cols = list(E.columns)
        # sensitivity grid (OOF only)
        cache_e = {}
        for blocks in (("all",) if fake else ("all", "dec", "enc", "global", "airway")):
            cb = block_cols(cols, blocks)
            Xe = E.loc[tp.index, cb].values
            for n_pc in ((64,) if fake else (16, 32, 64, 128)):
                for C in ((0.1,) if fake else (0.01, 0.1, 1.0)):
                    if blocks != "all" and not (n_pc == PRIMARY["n_pc"] and C == PRIMARY["C"]):
                        continue
                    oe, _ = cv(lambda: emb_model(n_pc, C), Xe, y, fo)
                    cache_e[(blocks, n_pc, C)] = oe
                    ofe, _ = cv(lrf, np.c_[s0, q, L(oe)], y, fo)
                    grid_rows.append({"疾病": zh, "blocks": blocks, "n_pc": n_pc, "C": C, "emb_OOF": auroc(y, oe),
                                      "q+emb融合_OOF": auroc(y, ofe), "q+emb融合_年齡配對": matched_auc(y, ofe, age)})
        say(f"{zh}: grid done")
        cfg = (PRIMARY["blocks"], PRIMARY["n_pc"], PRIMARY["C"])
        oe = cache_e[cfg]
        e = L(oe)
        of_q, _ = cv(lrf, np.c_[s0, q], y, fo)
        of_qe, _ = cv(lrf, np.c_[s0, q, e], y, fo)
        of_e, _ = cv(lrf, np.c_[s0, e], y, fo)
        res = {"現行最佳": s0, "定量 GBM 單獨": q, "嵌入單獨（emb-only）": e, "融合：現行＋定量（quant-only）": of_q,
               "融合：現行＋嵌入": of_e, "融合：現行＋定量＋嵌入（+emb）": of_qe}
        dev_pred = {}
        if a.dev:
            d = M.loc[pdv]; d = d[d["y_" + f].notna()]
            yd = d["y_" + f].values.astype(int)
            s0d = L(d["s_" + f].values); qd = L(q_dev.loc[d.index].values)
            Xe_tr = E.loc[tp.index, block_cols(cols, frozen["blocks"])].values
            Xe_dv = E.loc[d.index, block_cols(cols, frozen["blocks"])].values
            em = emb_model(frozen["n_pc"], frozen["C"]).fit(Xe_tr, y)
            ed = L(em.predict_proba(Xe_dv)[:, 1])
            fu_q = lrf().fit(np.c_[s0, q], y); fu_qe = lrf().fit(np.c_[s0, q, e], y); fu_e = lrf().fit(np.c_[s0, e], y)
            dev_pred = {"現行最佳": s0d, "定量 GBM 單獨": qd, "嵌入單獨（emb-only）": ed,
                        "融合：現行＋定量（quant-only）": fu_q.predict_proba(np.c_[s0d, qd])[:, 1],
                        "融合：現行＋嵌入": fu_e.predict_proba(np.c_[s0d, ed])[:, 1],
                        "融合：現行＋定量＋嵌入（+emb）": fu_qe.predict_proba(np.c_[s0d, qd, ed])[:, 1]}
            import joblib
            joblib.dump(dict(emb_head=em, fusion_q=fu_q, fusion_qe=fu_qe, fusion_e=fu_e, quant_gbm=fq, quant_feats=qf,
                             emb_cols=block_cols(cols, frozen["blocks"]), config=frozen, target=f,
                             note="emb_head: pilot train 2.7k; quant_gbm: 6.5k quant-subset train; fusion inputs = [logit s0, logit q, logit e]"),
                        R + f"models/{f}.joblib")
            pd.DataFrame({"y": yd, **{k: v for k, v in dev_pred.items()}}, index=d.index).to_csv(R + f"dev_pred_{f}.csv")
        for nm, s in res.items():
            r = {"疾病": zh, "模型": nm, "OOF": auroc(y, s), "OOF年齡配對": matched_auc(y, s, age), "n_train": len(y), "npos_train": int(y.sum())}
            if a.dev:
                r.update({"dev": auroc(yd, dev_pred[nm]), "dev年齡配對": matched_auc(yd, dev_pred[nm], d.age.values), "n_dev": len(yd), "npos_dev": int(yd.sum())})
            rows.append(r)
        pd.DataFrame({"y": y, "fold": fo, **res}, index=tp.index).to_csv(R + f"oof_pred_{f}.csv")
        # patient bootstrap of the delta (+emb minus quant-only fusion)
        Bw = boot_counts(tp.patient_id.values, 500, seed=1)
        dl = np.array([auroc(y, of_qe, w) - auroc(y, of_q, w) for w in Bw])
        boot_rows.append({"疾病": zh, "Δ OOF (+emb − quant-only)": auroc(y, of_qe) - auroc(y, of_q),
                          "95% CI 下": np.percentile(dl, 2.5), "95% CI 上": np.percentile(dl, 97.5), "P(Δ>0)": (dl > 0).mean(),
                          "Δ 年齡配對": matched_auc(y, of_qe, age) - matched_auc(y, of_q, age)})
        say(f"{zh}: " + " | ".join(f"{k} {auroc(y, v):.3f}" for k, v in res.items()))
    T = pd.DataFrame(rows)
    G = pd.DataFrame(grid_rows)
    B = pd.DataFrame(boot_rows)
    suf = "_dev" if a.dev else ""
    T.to_csv(R + f"main_table{suf}.csv", index=False)
    G.to_csv(R + "grid_oof.csv", index=False)
    B.to_csv(R + "delta_boot_oof.csv", index=False)
    print(T.to_string()); print(B.to_string()); print(G.to_string())
    with open(R + f"results{suf}.md", "w") as fh:
        fh.write(f"# airway_emb_pilot results{' (dev one-shot)' if a.dev else ' (OOF only)'}\n\nprimary config {PRIMARY}; pilot train n={len(ptr)}, dev n={len(pdv)}\n\n")
        fh.write(md_table(T) + "\n\n" + md_table(B) + "\n\n## grid (OOF, sensitivity only)\n\n" + md_table(G) + "\n")
    if not a.dev and not fake:
        json.dump(PRIMARY, open(R + "frozen_config.json", "w"))


if __name__ == "__main__":
    main()
