#!/usr/bin/env python3
"""pbt_wall5/baseline: 5 mm-input classifier baseline for 支氣管周圍增厚 (PBT) and 支氣管擴張 (bronchiectasis).

WHY THIS RECIPE (not H.B): the thin H.B stack (pbt3/train3) needs OWL lobe embeddings (16 units x 4 windows x 448) and
RADAR organ embeddings computed on 5 mm input; neither exists (inventory 2026-11-19: CT-rate owl18, nano5 /work Tony,
Spark ~/Desktop/Tony). The only 5 mm-input image features covering ALL train+dev rows (23,868) are the nodule_enc
cases_t5 features: TS lung_nodules (Dataset913) nnU-Net encoder run on the det5mm-style simulated 5 mm volume
(ft_cache C 1.5 mm lung crop -> 0.5 mm z upsample -> contiguous 5 mm boxcar slabs -> back to 1.5 mm; extraction tag t5,
DONE_t5*.json thick=5.0).  Used here:
  lung (1984) = bottleneck (320 ch) / s8 (256 ch) per-channel max, top-k mean, mean over lung cells + s8 nodule-weighted mean
  S5   (99)   = detector statistics (signed log1p; NaN -> train median inside the pipeline)
NOT used (thin-derived): data.npz `cross` (thin opt6 scores), R4A/R4B (thin RADAR).
Targets (labels unchanged):
  pbt : pbt3 v3 variant B = y3_L1 確定(2)=1 vs 陰性(0)=0, 可能 masked (= thin H.B final_config target)
  brx : v6 binary y_bronchiectasis (master.pkl), NaN masked
Bases: (1) LR (impute, StandardScaler, L2, class_weight balanced), C grid on train OOF
       (2) HistGradientBoosting (balanced), #iterations chosen on train OOF via staged predictions
       (3) stack = LR(C=1) on [logit LR, logit HGB], nested by fold
Selection per target on train 5-fold OOF primary AUROC only (pbt: 確定 vs 陰性 L1; brx: v6 binary).  Dev = full-train refits,
labels of dev read only by the evaluation scripts.  test_locked / official valid never read (rows = train/dev of master.pkl).
CPU only.  Sub-commands: lr | hgb | final"""
import argparse
import json
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
O18 = "/media/daikso/Tony/CT-rate/owl18"
OUT = O18 + "/pbt_wall5/baseline"
NE = O18 + "/nodule_enc/s3/cache/data.npz"
MASTER = O18 + "/peribronchial_thickening_analysis/work/master.pkl"
LABELS = O18 + "/pbt3/labels/pbt3_labels.csv"
sys.path.insert(0, O18 + "/peribronchial_thickening_analysis/src")
from pt_common import auroc, logit  # noqa: E402

CS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
HGB_ITERS = (100, 200, 300, 400, 600)
TARGETS = ("pbt", "brx")
for d in ("src", "logs", "models", "oof", "tables", "work"):
    os.makedirs(os.path.join(OUT, d), exist_ok=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load():
    z = np.load(NE, allow_pickle=True)
    vol = z["vol"].astype(str)
    assert set(z["S"]) <= {"train", "dev"}
    M = pd.read_pickle(MASTER).reindex(vol)
    assert M.split.notna().all() and (M.split.values == z["S"]).all()
    tr = (M.split == "train").values
    assert (M.fold.values[tr].astype(int) == z["fold"][tr]).all()
    L = pd.read_csv(LABELS).set_index("volume").reindex(vol)
    assert L.y_L0.isna().sum() == 3
    S5 = z["S5"].astype(np.float64)
    S5 = np.sign(S5) * np.log1p(np.abs(S5))
    X = np.c_[z["lung"].astype(np.float64), S5]
    y3 = L.y3_L1.values
    Y = {"pbt": np.where(y3 == 2, 1.0, np.where(y3 == 0, 0.0, np.nan)),
         "brx": M.y_bronchiectasis.values.astype(float)}
    info = {"n": len(vol), "n_train": int(tr.sum()), "n_dev": int((~tr).sum()), "dim": X.shape[1],
            "features": "nodule_enc cases_t5 (5 mm boxcar sim) lung[1984] + S5[99]",
            "fit_pos_neg_train": {t: [int(np.nansum(Y[t][tr] == 1)), int(np.nansum(Y[t][tr] == 0))] for t in TARGETS}}
    return vol, M, X, Y, tr, info


def lr_pipe(C):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=3000))


def fold_ids(M, tr):
    fo = np.full(len(M), -1)
    fo[tr] = M.fold.values[tr].astype(int)
    return fo, sorted(set(fo[tr]))


def cmd_lr(a):
    vol, M, X, Y, tr, info = load()
    fo, folds = fold_ids(M, tr)
    res = {}
    for t in TARGETS:
        y = Y[t]; ok = ~np.isnan(y)
        best = None
        for C in CS:
            P = np.full(len(vol), np.nan); fm = {}
            for k in folds:
                fit = tr & (fo != k) & ok
                m = lr_pipe(C).fit(X[fit], y[fit].astype(int))
                s_ = tr & (fo == k); P[s_] = m.predict_proba(X[s_])[:, 1]; fm[k] = m
            sc = auroc(y[tr], P[tr])
            log(t, "LR C", C, "OOF", round(sc, 4))
            if best is None or sc > best[0]:
                best = (sc, C, P, fm)
        sc, C, P, fm = best
        full = lr_pipe(C).fit(X[tr & ok], y[tr & ok].astype(int))
        P[~tr] = full.predict_proba(X[~tr])[:, 1]
        pickle.dump({"fold_models": fm, "full_model": full, "C": C, "oof_auroc": sc, "target": t, "features": info["features"]},
                    open(OUT + f"/models/lr_{t}.pkl", "wb"))
        res[t] = {"P": P, "C": C, "oof": sc}
        log(t, "LR best C", C, "OOF", round(sc, 4))
    pickle.dump(res, open(OUT + "/work/lr.pkl", "wb"))
    write_scores({t: res[t]["P"] for t in TARGETS}, vol, M, "d5enc_LR_prelim", prelim=True)
    json.dump({**info, "lr": {t: {"C": res[t]["C"], "oof": res[t]["oof"]} for t in TARGETS}},
              open(OUT + "/work/lr.json", "w"), indent=1, ensure_ascii=False)


def cmd_hgb(a):
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    vol, M, X, Y, tr, info = load()
    fo, folds = fold_ids(M, tr)

    def mk(n):
        return H(learning_rate=0.05, max_iter=n, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
                 class_weight="balanced", early_stopping=False, random_state=0)
    for t in [x for x in TARGETS if x in a.targets.split(",")]:
        y = Y[t]; ok = ~np.isnan(y)
        Ps = {n: np.full(len(vol), np.nan) for n in HGB_ITERS}; fm = {}
        for k in folds:
            t0 = time.time()
            fit = tr & (fo != k) & ok
            m = mk(max(HGB_ITERS)).fit(X[fit], y[fit].astype(int))
            s_ = tr & (fo == k)
            for i, p in enumerate(m.staged_predict_proba(X[s_]), 1):
                if i in Ps:
                    Ps[i][s_] = p[:, 1]
            fm[k] = m
            log(t, "HGB fold", k, round(time.time() - t0), "s")
        grid = {n: auroc(y[tr], Ps[n][tr]) for n in HGB_ITERS}
        n = max(grid, key=grid.get)
        log(t, "HGB grid", {k: round(v, 4) for k, v in grid.items()}, "best", n)
        P = Ps[n]
        full = mk(n).fit(X[tr & ok], y[tr & ok].astype(int))
        P[~tr] = full.predict_proba(X[~tr])[:, 1]
        pickle.dump({"fold_models": fm, "fold_models_note": f"fit with {max(HGB_ITERS)} iters; OOF uses first {n} stages",
                     "full_model": full, "n_iter": n, "grid": grid, "target": t, "features": info["features"]},
                    open(OUT + f"/models/hgb_{t}.pkl", "wb"))
        pickle.dump({"P": P, "n_iter": n, "oof": grid[n], "grid": grid}, open(OUT + f"/work/hgb_{t}.pkl", "wb"))


def cmd_final(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    vol, M, X, Y, tr, info = load()
    fo, folds = fold_ids(M, tr)
    LR = pickle.load(open(OUT + "/work/lr.pkl", "rb")); HG = {t: pickle.load(open(OUT + f"/work/hgb_{t}.pkl", "rb")) for t in TARGETS}
    final, sel = {}, {}
    for t in TARGETS:
        y = Y[t]; ok = ~np.isnan(y)
        Z = np.c_[logit(LR[t]["P"]), logit(HG[t]["P"])]
        Ps = np.full(len(vol), np.nan); fm = {}
        for k in folds:
            fit = tr & (fo != k) & ok
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced")).fit(Z[fit], y[fit].astype(int))
            s_ = tr & (fo == k); Ps[s_] = m.predict_proba(Z[s_])[:, 1]; fm[k] = m
        full = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced")).fit(Z[tr & ok], y[tr & ok].astype(int))
        Ps[~tr] = full.predict_proba(Z[~tr])[:, 1]
        pickle.dump({"fold_models": fm, "full_model": full, "inputs": ["logit LR", "logit HGB"], "target": t},
                    open(OUT + f"/models/stack_{t}.pkl", "wb"))
        cand = {"LR": LR[t]["P"], "HGB": HG[t]["P"], "stack": Ps}
        oof = {k: auroc(y[tr], v[tr]) for k, v in cand.items()}
        b = max(oof, key=oof.get)
        final[t] = cand[b]
        sel[t] = {"oof_primary": oof, "chosen": b, "LR_C": LR[t]["C"], "HGB_iter": HG[t]["n_iter"]}
        log(t, {k: round(v, 4) for k, v in oof.items()}, "->", b)
    var = "d5enc_" + "_".join(f"{t}-{sel[t]['chosen']}" for t in TARGETS)
    write_scores(final, vol, M, var, prelim=False,
                 extra={f"{t}_{k}": (LR[t]["P"] if k == "LR" else HG[t]["P"] if k == "HGB" else None) for t in TARGETS for k in ("LR", "HGB")})
    cfg = {**info, "variant": var, "selection": sel,
           "rule": "per target max train-OOF AUROC (pbt: 確定 vs 陰性 L1 = H.B target; brx: v6 binary) among LR / HGB / stack",
           "models": {t: OUT + f"/models/{ {'LR': 'lr', 'HGB': 'hgb', 'stack': 'stack'}[sel[t]['chosen']] }_{t}.pkl" for t in TARGETS},
           "input_resolution": "simulated 5 mm (nodule_enc cases_t5, --thick 5, DONE_t5*.json thick=5.0)",
           "protocol": "train 5-fold OOF (split.csv folds, patient-grouped); dev = full-train refit; test_locked never read",
           "time": time.strftime("%F %T")}
    json.dump(cfg, open(OUT + "/final_config.json", "w"), indent=1, ensure_ascii=False, default=float)


def write_scores(S, vol, M, variant, prelim, extra=None):
    df = pd.DataFrame({"volume": vol, "split": M.split.values,
                       "fold": np.where(M.split.values == "train", M.fold.values, np.nan),
                       "score_pbt": S["pbt"], "score_bronchiectasis": S["brx"], "variant": variant})
    df["fold"] = df.fold.astype("Int64")
    assert df[["score_pbt", "score_bronchiectasis"]].notna().all().all()
    p = OUT + "/scores_train_oof_and_dev.csv"
    df.to_csv(p + ".tmp", index=False, float_format="%.6f"); os.replace(p + ".tmp", p)
    if extra:
        ex = df[["volume", "split", "fold"]].copy()
        for k, v in extra.items():
            if v is not None:
                ex[k] = v
        ex.to_csv(OUT + "/oof/all_bases_train_oof_and_dev.csv", index=False, float_format="%.6f")
    st = {"status": "prelim" if prelim else "final", "variant": variant, "file": p, "n": len(df),
          "split_counts": df.split.value_counts().to_dict(), "time": time.strftime("%F %T"),
          "note": "score columns: train rows = 5-fold OOF (split.csv folds), dev rows = full-train refit. Simulated 5 mm input."}
    json.dump(st, open(OUT + "/SCORES_STATUS.json", "w"), indent=1, ensure_ascii=False)
    log("wrote", p, variant)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["lr", "hgb", "final"]); ap.add_argument("--targets", default="pbt,brx")
    a = ap.parse_args()
    {"lr": cmd_lr, "hgb": cmd_hgb, "final": cmd_final}[a.cmd](a)
