#!/usr/bin/env python3
"""U6 fibrosis R2 = opt6 final v6 binary stacker for pulmonary_fibrotic_sequela + its Platt calibration.

Copied from opt6.py (A6000 backup) run_final / stack_one / fit_lr, restricted to the one finding, logic unchanged:
  inputs (28) = 8 stack_radar5_owl3 base logits (fibrosis column) + extras ens8_mt_age, mt6_rules, fs_meanr2_w0 (opt6 v6
                choice) + cross17 (mean base logit of each of the other 17 findings)  [same loader as u6_fib3 arm A]
  stacker     = StandardScaler + LogisticRegression(class_weight balanced, max_iter 3000), nested by split.csv fold
                (fold-k stacker fitted on the other folds' train rows), C in (0.003, 0.01, 0.1, 1.0) [cross=True grid]
                chosen on the nested OOF AUROC (original run chose C=0.1); dev = full-train refit.
  calibration = Platt LogisticRegression(C=1e6, max_iter 2000) on logit(OOF), train labelled rows only.
Labels: v6 binary y_v6 of fibrosis_3class/labels_fib3_v1.csv (== opt6 D.Y; fib3 sanity reproduced opt6 OOF .714617).
Outputs (<out>/R2/):
  oof_scores.csv (volume, fold, pulmonary_fibrotic_sequela) / dev_scores.csv (volume, pulmonary_fibrotic_sequela) = the
     CALIBRATED probabilities (= opt6/final/v6/calibrated/scores_*_prob.csv = fibrosis_analysis master.pkl `s`, the R2
     that fibrosis_mil reads); uncalibrated/{oof_scores.csv,dev_scores.csv} = stacker output before Platt (= final/v6/*_scores.csv);
  stacker.pkl (fold models, full model, C, Platt model), meta.json (C, OOF AUROC, Platt a/b, inputs). No dev metric is computed.
test_locked / official valid are never opened."""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import u6_cfg as UC  # noqa: E402
import u6_fib3 as R3  # noqa: E402
sys.path.insert(0, os.path.join(UC.BK, "src"))
from radar_probe import auroc  # noqa: E402   (= opt6's auroc)
import radar_models as RM  # noqa: E402

F = "pulmonary_fibrotic_sequela"
CS = (0.003, 0.01, 0.1, 1.0)


def fit_lr(X, y, C, sw=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ok = ~np.isnan(y)
    kw = {} if sw is None else {"logisticregression__sample_weight": sw[ok]}
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight=None if sw is not None else "balanced",
                                                               max_iter=3000)).fit(X[ok], y[ok], **kw)


def stack_one(Xo, Xd, y, fold, folds, Cs=(0.01, 0.1, 1.0), sw=None, n_jobs=8):
    """= opt6.stack_one (verbatim)."""
    from joblib import Parallel, delayed
    best = None
    for C in Cs:
        ms = Parallel(n_jobs=n_jobs)(delayed(fit_lr)(Xo[fold != k], y[fold != k], C, None if sw is None else sw[fold != k]) for k in folds)
        P = np.full(len(y), np.nan)
        for k, m in zip(folds, ms):
            P[fold == k] = m.predict_proba(Xo[fold == k])[:, 1]
        sc = auroc(y, P)
        if best is None or sc > best[0]:
            best = (sc, C, P, ms)
    sc, C, P, ms = best
    full = fit_lr(Xo, y, C, sw)
    return {"oof_auroc": sc, "C": C, "p_oof": P, "p_dev": full.predict_proba(Xd)[:, 1] if Xd is not None else None,
            "fold_models": dict(zip(folds, ms)), "full_model": full}


def main():
    from sklearn.linear_model import LogisticRegression
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=5)
    UC.add_args(ap)
    a = ap.parse_args()
    UC.resolve(a)
    R3.CFG = a
    od = os.path.join(a.out, "R2")
    assert os.path.realpath(od).startswith(os.path.realpath(UC.U6)), "U6 writes only under U6_stacks/"
    os.makedirs(os.path.join(od, "uncalibrated"), exist_ok=True)
    t0 = time.time()
    L = pd.read_csv(R3.LABF).set_index("volume")
    tr, dv = np.where((L.split == "train").values)[0], np.where((L.split == "dev").values)[0]
    X, names = R3.load_stack_feats(L.index)          # [n, 28], volumes = labels_fib3 train + dev rows
    Xo, Xd = X[tr], X[dv]
    yo = L.y_v6.values[tr].astype(float)
    fold = L.fold.values[tr].astype(int)
    folds = sorted(set(fold))
    r = stack_one(Xo, Xd, yo, fold, folds, Cs=CS, n_jobs=a.n_jobs)
    ok = ~np.isnan(yo)
    m = LogisticRegression(C=1e6, max_iter=2000).fit(RM.logit(r["p_oof"][ok])[:, None], yo[ok])
    platt = {"a": float(m.coef_[0, 0]), "b": float(m.intercept_[0])}
    co = m.predict_proba(RM.logit(r["p_oof"])[:, None])[:, 1]; cd = m.predict_proba(RM.logit(r["p_dev"])[:, None])[:, 1]
    vo, vd = L.index.values[tr], L.index.values[dv]
    pd.DataFrame({"volume": vo, "fold": fold, F: r["p_oof"]}).to_csv(os.path.join(od, "uncalibrated", "oof_scores.csv"), index=False, float_format="%.6f")
    pd.DataFrame({"volume": vd, F: r["p_dev"]}).to_csv(os.path.join(od, "uncalibrated", "dev_scores.csv"), index=False, float_format="%.6f")
    pd.DataFrame({"volume": vo, "fold": fold, F: co}).to_csv(os.path.join(od, "oof_scores.csv"), index=False, float_format="%.6f")
    pd.DataFrame({"volume": vd, F: cd}).to_csv(os.path.join(od, "dev_scores.csv"), index=False, float_format="%.6f")
    pickle.dump({"finding": F, "inputs": names, "C": r["C"], "fold_models": r["fold_models"], "full_model": r["full_model"],
                 "platt_model": m, "platt": platt}, open(os.path.join(od, "stacker.pkl"), "wb"))
    meta = {"finding": F, "C": r["C"], "Cs": CS, "oof_auroc_v6": r["oof_auroc"], "oof_auroc_calibrated": auroc(yo, co),
            "n_train": int(len(tr)), "n_dev": int(len(dv)), "n_inputs": len(names), "inputs": names, "platt": platt,
            "cfg": UC.describe(a), "sec": round(time.time() - t0),
            "protocol": "opt6 final v6 recipe; C on train nested OOF; dev = full-train refit (dev labels not read); test_locked never read"}
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1, ensure_ascii=False, default=float)
    print({k: v for k, v in meta.items() if k not in ("inputs",)}, flush=True)


if __name__ == "__main__":
    main()
