#!/usr/bin/env python3
"""E_R4 step 3: R4 stack for mosaic (base_radar + opt6_radar + emb_radar), s5 + R4 fusion, evaluation (CT-rate CPU).

Stacker = u6_n3_stack.nested / fit_bin verbatim (StandardScaler + LogisticRegression(max_iter 5000), C grid
(.001,.003,.01,.03,.1,1), fold-k stacker fitted on the other folds' OOF rows, C on train OOF AUROC, dev = refit on all train).
Schemes:
  R4        12 logits: 5 U3 RADAR bases + 6 opt6 rflat heads + lin_r A               (the recipe)
  R4+s5 融合 nested LR on [logit s5, logit R4]                                          (main fusion)
  R4特徵+s5  nested LR on the 12 R4 logits + logit s5 in one stack                     (alternative fusion)
Metrics: OOF / dev AUROC; matched AUROC (shared ma5_common.MatchedAUC): 年齡 ±2、肺容積 ±150 mL、年齡＋肺容積;
1:1 年齡＋性別＋肺容積 matched-pair subset AUROC (shared lungvol_age_sex_matched_pairs.csv).  Δ vs s5 with patient-level
bootstrap (1,000; shared boot_counts, seed 0).  Uncertain (label NaN) rows are not scored.
"""
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e_common as C  # noqa: E402

C.guard()
sys.path.insert(0, C.SH)
import ma5_common as M  # noqa: E402

CS = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0)
OPT6 = ["ma_rflat2_w0", "ma_rflat2_age", "ma_rflat2_unm05", "ma_rflat2_kg_age", "ma_rflat_lb_w0", "ma_rflat_lb_kg"]
NB = int(os.environ.get("E_NBOOT", "1000"))


def fit_bin(X, y, Cc):
    ok = ~np.isnan(y)
    return make_pipeline(StandardScaler(), LogisticRegression(C=Cc, max_iter=5000)).fit(X[ok], y[ok])


def nested(Xo, Xd, y, fold, folds, n_jobs=3):
    best = None
    for Cc in CS:
        ms = Parallel(n_jobs=n_jobs)(delayed(fit_bin)(Xo[fold != k], y[fold != k], Cc) for k in folds)
        P = np.full(len(y), np.nan)
        for k, m in zip(folds, ms):
            P[fold == k] = m.predict_proba(Xo[fold == k])[:, 1]
        sc = M.auroc(y, P)
        if best is None or sc > best[0]:
            best = (sc, Cc, P, ms)
    sc, Cb, P, ms = best
    full = fit_bin(Xo, y, Cb)
    return {"oof_score": sc, "C": Cb, "p_oof": P, "p_dev": full.predict_proba(Xd)[:, 1], "fold_models": dict(zip(folds, ms)),
            "full_model": full}


def read(path, vols, col):
    d = pd.read_csv(path).set_index("volume")
    assert set(vols) <= set(d.index), path
    return d.loc[vols, col].values.astype(float)


def main():
    t0 = time.time()
    D = C.rows()
    tr = np.where(D.split == "train")[0]; dv = np.where(D.split == "dev")[0]
    vo, vd = D.volume_name.values[tr], D.volume_name.values[dv]
    fold = D.fold.values[tr]; folds = sorted(set(fold))
    y = D.label.values
    # ---- blocks
    names, Xo, Xd = [], [], []
    for b in C.RADAR_BASES:
        p = os.path.join(C.U3, b)
        fo = pd.read_csv(os.path.join(p, "oof_scores.csv")).set_index("volume").loc[vo, "fold"].values
        assert (fo == fold).all(), b
        Xo.append(C.logit(read(os.path.join(p, "oof_scores.csv"), vo, C.F))); Xd.append(C.logit(read(os.path.join(p, "dev_scores.csv"), vd, C.F)))
        names.append("radar:" + b)
    for r in OPT6:
        p = os.path.join(C.E, "opt6_radar", r)
        m = json.load(open(os.path.join(p, "meta.json"))); assert m["head"] == "rflat" and m["tasks"] == [C.F]
        fo = pd.read_csv(os.path.join(p, "oof_scores.csv")).set_index("volume").loc[vo, "fold"].values
        assert (fo == fold).all(), r
        Xo.append(C.logit(read(os.path.join(p, "oof_scores.csv"), vo, C.F))); Xd.append(C.logit(read(os.path.join(p, "dev_scores.csv"), vd, C.F)))
        names.append(r)
    p = os.path.join(C.E, "emb_radar", "lin_r_A")
    fo = pd.read_csv(os.path.join(p, "oof_scores.csv")).set_index("volume").loc[vo, "fold"].values
    assert (fo == fold).all()
    Xo.append(C.logit(read(os.path.join(p, "oof_scores.csv"), vo, "A"))); Xd.append(C.logit(read(os.path.join(p, "dev_scores.csv"), vd, "A")))
    names.append("lin_r:A")
    Xo, Xd = np.stack(Xo, 1), np.stack(Xd, 1)
    assert np.isfinite(Xo).all() and np.isfinite(Xd).all()
    # ---- s5 (pure 5 mm opt6 final, A-group verified)
    s5o = read(os.path.join(C.R5F, "scores_train_oof_prob.csv"), vo, C.F); s5d = read(os.path.join(C.R5F, "scores_dev_prob.csv"), vd, C.F)
    assert np.allclose(s5o, D.s5.values[tr], atol=2e-6) and np.allclose(s5d, D.s5.values[dv], atol=2e-6)
    yo, yd = y[tr], y[dv]
    # ---- stacks
    R = {}
    R["R4"] = nested(Xo, Xd, yo, fold, folds)
    F2o = np.c_[C.logit(s5o), C.logit(R["R4"]["p_oof"])]; F2d = np.c_[C.logit(s5d), C.logit(R["R4"]["p_dev"])]
    R["fus"] = nested(F2o, F2d, yo, fold, folds)
    R["fus13"] = nested(np.c_[Xo, C.logit(s5o)], np.c_[Xd, C.logit(s5d)], yo, fold, folds)
    R["R2like"] = nested(Xo[:, :11], Xd[:, :11], yo, fold, folds)            # ablation: without emb_radar
    R["base5"] = nested(Xo[:, :5], Xd[:, :5], yo, fold, folds)               # ablation: RADAR bases only
    for k, r in R.items():
        print(k, "C", r["C"], "OOF", round(r["oof_score"], 4), "dev", round(M.auroc(yd, r["p_dev"]), 4), flush=True)
    # coefficients of the full-train R4 / fusion stacker (on standardized inputs)
    coef = {"R4": dict(zip(names, R["R4"]["full_model"][-1].coef_[0].round(4).tolist())),
            "fus": dict(zip(["s5", "R4"], R["fus"]["full_model"][-1].coef_[0].round(4).tolist()))}
    # ---- save models / scores
    os.makedirs(os.path.join(C.E, "models"), exist_ok=True)
    for k, fn in (("R4", "R4_mosaic_5mm.pkl"), ("fus", "fusion_s5_R4_mosaic_5mm.pkl"), ("fus13", "fusion13_R4feats_s5_mosaic_5mm.pkl")):
        pickle.dump({"inputs": names if k == "R4" else (["logit s5", "logit R4"] if k == "fus" else names + ["logit s5"]),
                     "C": R[k]["C"], "fold_models": R[k]["fold_models"], "full_model": R[k]["full_model"],
                     "note": "sklearn Pipeline(StandardScaler, LogisticRegression); inputs are logits of the listed 5 mm scores"},
                    open(os.path.join(C.E, "models", fn), "wb"))
    sc_dir = os.path.join(C.SH, "scores"); os.makedirs(sc_dir, exist_ok=True)
    for k, tag in (("R4", "E_R4"), ("fus", "E_R4_s5fus")):
        pd.DataFrame({"volume_name": vo, "split": "train", "fold": fold, "score": R[k]["p_oof"]}).to_csv(os.path.join(sc_dir, f"{tag}_oof.csv"), index=False, float_format="%.6f")
        pd.DataFrame({"volume_name": vd, "split": "dev", "fold": -1, "score": R[k]["p_dev"]}).to_csv(os.path.join(sc_dir, f"{tag}_dev.csv"), index=False, float_format="%.6f")
    st = os.path.join(C.E, "stack"); os.makedirs(st, exist_ok=True)
    pd.DataFrame({"volume": vo, "fold": fold, **{k: R[k]["p_oof"] for k in R}, "s5": s5o}).to_csv(os.path.join(st, "oof_scores.csv"), index=False, float_format="%.6f")
    pd.DataFrame({"volume": vd, **{k: R[k]["p_dev"] for k in R}, "s5": s5d}).to_csv(os.path.join(st, "dev_scores.csv"), index=False, float_format="%.6f")
    # ---- evaluation
    S = {"s5": (s5o, s5d), "R4": (R["R4"]["p_oof"], R["R4"]["p_dev"]), "R4+s5 融合": (R["fus"]["p_oof"], R["fus"]["p_dev"]),
         "R4特徵+s5 一層": (R["fus13"]["p_oof"], R["fus13"]["p_dev"]), "R4 去 emb（消融）": (R["R2like"]["p_oof"], R["R2like"]["p_dev"]),
         "RADAR 5 base（消融）": (R["base5"]["p_oof"], R["base5"]["p_dev"])}
    for j, n in enumerate(names):
        S["單頭 " + n] = (1 / (1 + np.exp(-Xo[:, j])), 1 / (1 + np.exp(-Xd[:, j])))
    pairs = pd.read_csv(os.path.join(C.SH, "lungvol_age_sex_matched_pairs.csv"))
    out, dl = [], []
    for part, idx, sidx in (("OOF", tr, 0), ("dev", dv, 1)):
        Dp = D.iloc[idx].reset_index(drop=True)
        yy = Dp.label.values
        W = M.boot_counts(Dp.patient_id.values, NB, seed=0)
        inpair = np.isin(Dp.volume_name.values, pairs.volume_name.values)
        conds = {"不配對": None, "年齡 ±2": ([Dp.age.values], [2]), "肺容積 ±150 mL": ([Dp.lung_ml.values], [150]),
                 "年齡＋肺容積": ([Dp.age.values, Dp.lung_ml.values], [2, 150]), "1:1 年齡＋性別＋肺容積配對子集": "pairs"}
        evals = {}
        for cn, cv in conds.items():
            for sn, (so, sd) in S.items():
                s = so if sidx == 0 else sd
                if cv is None:
                    f = (lambda w, s=s: M.auroc(yy, s, w))
                elif cv == "pairs":
                    f = (lambda w, s=s: M.auroc(yy[inpair], s[inpair], None if w is None else w[inpair]))
                else:
                    ma = M.MatchedAUC(yy, s, cv[0], cv[1])
                    f = (lambda w, ma=ma: ma(w))
                evals[(cn, sn)] = f
        main_s = ["s5", "R4", "R4+s5 融合", "R4特徵+s5 一層"]
        BS = {}
        for (cn, sn), f in evals.items():
            pt = f(None)
            if sn in main_s:
                BS[(cn, sn)] = bs = np.array([f(w) for w in W])
                lo, hi = M.ci(bs)
            else:
                lo = hi = np.nan
            out.append({"part": part, "條件": cn, "分數": sn, "AUROC": pt, "lo": lo, "hi": hi})
            print(part, cn, sn, round(pt, 4), f"{time.time() - t0:.0f}s", flush=True)
        for cn in conds:
            p0 = evals[(cn, "s5")](None)
            for sn in main_s[1:]:
                d_ = BS[(cn, sn)] - BS[(cn, "s5")]
                l2, h2 = M.ci(d_)
                dl.append({"part": part, "條件": cn, "分數": sn, "Δ vs s5": evals[(cn, sn)](None) - p0, "lo": l2, "hi": h2,
                           "P(Δ>0)": float(np.mean(d_ > 0))})
            if "R4+s5 融合" in main_s:
                d_ = BS[(cn, "R4+s5 融合")] - BS[(cn, "R4")]
                l2, h2 = M.ci(d_)
                dl.append({"part": part, "條件": cn, "分數": "融合 − R4 單獨", "Δ vs s5": evals[(cn, "R4+s5 融合")](None) - evals[(cn, "R4")](None),
                           "lo": l2, "hi": h2, "P(Δ>0)": float(np.mean(d_ > 0))})
    T = pd.DataFrame(out); Dd = pd.DataFrame(dl)
    tb = os.path.join(C.E, "tables"); os.makedirs(tb, exist_ok=True)
    T.to_csv(os.path.join(tb, "metrics.csv"), index=False, float_format="%.4f")
    Dd.to_csv(os.path.join(tb, "deltas_vs_s5.csv"), index=False, float_format="%.4f")
    meta = {"features_R4": names, "C": {k: R[k]["C"] for k in R}, "oof_auroc": {k: R[k]["oof_score"] for k in R},
            "dev_auroc": {k: M.auroc(yd, R[k]["p_dev"]) for k in R}, "coef_full": coef, "n_boot": NB,
            "n_train_scored": int((~np.isnan(yo)).sum()), "n_dev_scored": int((~np.isnan(yd)).sum()),
            "pairs_subset_n": {"train": int(np.isin(vo, pairs.volume_name).sum()), "dev": int(np.isin(vd, pairs.volume_name).sum())},
            "sec": round(time.time() - t0)}
    json.dump(meta, open(os.path.join(st, "meta.json"), "w"), indent=1, ensure_ascii=False)
    json.dump(C.opened_summary(), open(os.path.join(tb, "opened_files_e3.json"), "w"), indent=0)
    print(json.dumps(meta, ensure_ascii=False)[:3000])
    print("E3 DONE", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
