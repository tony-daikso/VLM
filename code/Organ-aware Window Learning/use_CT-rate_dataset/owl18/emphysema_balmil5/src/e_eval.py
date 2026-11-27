#!/usr/bin/env python3
"""emphysema_balmil5 step 3 (CT-rate CPU, nice 10): gain of the 肺氣腫 MIL over s5 and over the CURRENT BEST official D0 model.
usage: e_eval.py <cfg> [--hosts_spark] [--dev] [--write_scores]
scores (all pure-5 mm lineage): s5 = opt6 final 5 mm 18-class emphysema score (train OOF);  best = emphysema_5mm official D0 F_D_nk
  (s5 + 5 mm quant GBM, train OOF / final model on dev);  MIL = runs/<cfg>/oof.csv (5-fold OOF) / dev.csv (final model, dev once).
fusions: logistic regression (StandardScaler, C=1) cross-fit over the cohort folds on the evaluated train rows; dev = fit on all
  train OOF rows once.   s5+MIL, best+MIL.
metrics: AUROC; MatchedAUC (mosaic_5mm/shared/ma5_common) age +-2 y, lung volume +-150 mL, age+lung volume; 1:1 age+sex+lung-volume
  pair subset (emphysema-specific pairs from e_cohort.py; pilot = within-host pairs); kernel-stratified AUROC (emphysema_5mm kgroup)
  and kernel x age x lung volume.  CI / Delta: patient-level bootstrap 1,000 (same draws for every score -> paired Delta).
test_locked / official valid never opened."""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/shared")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ma5_common as M  # noqa: E402
import e_common as C  # noqa: E402

C.guard(); M.guard()
cfg = sys.argv[1]
DEV = "--dev" in sys.argv
SPARK = "--hosts_spark" in sys.argv
WRITE = "--write_scores" in sys.argv
NB = int(os.environ.get("E_NB", 1000))
R = C.ROOT
co = pd.read_csv(R + "/work/cohort.csv").set_index("volume")
pairs = pd.read_csv(R + "/work/" + ("pairs_emph_age_sex_lv_byhost.csv" if SPARK else "pairs_emph_age_sex_lv.csv"))
MISS = {}


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))


def build(part):
    m = pd.read_csv(f"{R}/runs/{cfg}/{'oof' if part == 'oof' else 'dev'}.csv").set_index("volume")
    sp = "train" if part == "oof" else "dev"
    d = co[co.split == sp].copy()
    if SPARK:
        d = d[d.host == "spark"]
    d["mil"] = m.logit.reindex(d.index)
    MISS[part] = d.index[d.mil.isna()].tolist()
    assert not MISS[part], MISS[part][:5]
    d["ls5"] = M.logit(d.s5)
    d["lbest"] = M.logit(d.best)
    d["kernel"] = d.kgroup.fillna("其他")
    d = d[d.label.notna()]
    assert d.ls5.notna().all() and d.lbest.notna().all()
    return d


def fuse(d, cols, ref=None):
    out = np.full(len(d), np.nan)
    X, y = d[cols].values, d.label.values.astype(int)
    if ref is None:
        for k in sorted(d.fold.unique()):
            te = d.fold.values == k
            out[te] = lr().fit(X[~te], y[~te]).decision_function(X[te])
    else:
        out = lr().fit(ref[cols].values, ref.label.values.astype(int)).decision_function(X)
    return out


def evaluate(d, part, ref=None):
    S = {"s5": d.ls5.values, "MIL": d.mil.values, "s5+MIL": fuse(d, ["ls5", "mil"], ref),
         "best": d.lbest.values, "best+MIL": fuse(d, ["lbest", "mil"], ref)}
    y = d.label.values
    age = d.age.values.astype(float); lv = d.lung_ml_5mm.values.astype(float)
    pr = pairs[pairs.split == ("train" if part == "oof" else "dev")]
    pid_ok = pr.groupby("pair_id").volume_name.transform(lambda s: s.isin(d.index).all())
    inpair = d.index.isin(pr.volume_name[pid_ok])
    kc = pd.factorize(d.kernel)[0].astype(float)
    W = M.boot_counts(d.patient_id.values, NB, seed=20261126)
    metrics = {}
    for nm, s in S.items():
        metrics[nm] = {"AUROC": (lambda w, s=s: M.auroc(y, s, w)),
                       "年齡配對": M.MatchedAUC(y, s, [age], [2]), "肺容積配對": M.MatchedAUC(y, s, [lv], [150]),
                       "年齡＋肺容積配對": M.MatchedAUC(y, s, [age, lv], [2, 150]),
                       "1:1 年齡性別肺容積配對子集": (lambda w, s=s: M.auroc(y[inpair], s[inpair], None if w is None else w[inpair])),
                       "kernel 層內": M.MatchedAUC(y, s, [age], [1e9], strata=kc),
                       "kernel＋年齡＋肺容積配對": M.MatchedAUC(y, s, [age, lv], [2, 150], strata=kc)}
    point = {nm: {k: f(None) for k, f in mm.items()} for nm, mm in metrics.items()}
    boot = {nm: {k: np.array([f(W[b]) for b in range(NB)]) for k, f in mm.items()} for nm, mm in metrics.items()}
    rows = []
    for nm in S:
        for k in metrics[nm]:
            lo, hi = M.ci(boot[nm][k])
            r = dict(part=part, score=nm, metric=k, n_pos=int(y.sum()), n_neg=int((y == 0).sum()), auc=point[nm][k], lo=lo, hi=hi)
            for base, tgt in (("s5", None), ("best", "best+MIL")):
                if nm != base and (tgt is None or nm == tgt):
                    dd = boot[nm][k] - boot[base][k]; dl, dh = M.ci(dd)
                    r[f"d_vs_{base}"] = point[nm][k] - point[base][k]; r[f"d_vs_{base}_lo"] = dl; r[f"d_vs_{base}_hi"] = dh
            rows.append(r)
    out = pd.DataFrame(rows)
    te_ = np.full(len(d), np.nan)
    if ref is None:
        for k in sorted(d.fold.unique()):
            m_ = d.fold.values == k
            te_[m_] = d.loc[d.index[m_], "kernel"].map(d.loc[d.index[~m_]].groupby("kernel").label.mean()).fillna(y[~m_].mean()).values
    else:
        te_ = d.kernel.map(ref.groupby("kernel").label.mean()).fillna(ref.label.mean()).values
    sp = lambda a, b: float(pd.Series(a).corr(pd.Series(b), method="spearman"))  # noqa: E731
    extra = dict(n_rows=len(d), n_pair_rows=int(inpair.sum()), npos_matched_agelv=metrics["MIL"]["年齡＋肺容積配對"].npos_matched,
                 kernel_only_auc=M.auroc(y, te_),
                 spearman_mil=dict(lung_ml=sp(d.mil.values, lv), age=sp(d.mil.values, age), s5=sp(d.mil.values, d.ls5.values),
                                   best=sp(d.mil.values, d.lbest.values)),
                 spearman_best_lung_ml=sp(d.lbest.values, lv), spearman_best_age=sp(d.lbest.values, age),
                 per_fold_mil_auc={int(k): M.auroc(y[d.fold.values == k], d.mil.values[d.fold.values == k]) for k in sorted(d.fold.unique())},
                 by_severity_mil_vs_neg={sv: M.auroc(np.r_[np.ones((d.severity == sv).sum()), np.zeros((y == 0).sum())],
                                                     np.r_[d.mil.values[(d.severity == sv).values], d.mil.values[y == 0]])
                                         for sv in ("未寫程度", "輕微", "嚴重")},
                 by_severity_best_vs_neg={sv: M.auroc(np.r_[np.ones((d.severity == sv).sum()), np.zeros((y == 0).sum())],
                                                      np.r_[d.lbest.values[(d.severity == sv).values], d.lbest.values[y == 0]])
                                          for sv in ("未寫程度", "輕微", "嚴重")})
    return out, extra, S


def main():
    os.makedirs(R + "/tables", exist_ok=True); os.makedirs(R + "/scores", exist_ok=True)
    res, ex = [], {}
    d = build("oof")
    o, e, S = evaluate(d, "oof"); res.append(o); ex["oof"] = e
    if WRITE:
        pd.DataFrame(dict(volume=d.index, split=d.split.values, fold=d.fold.values, label=d.label.values, mil_logit=S["MIL"],
                          best_plus_mil=S["best+MIL"], s5_plus_mil=S["s5+MIL"])).to_csv(f"{R}/scores/{cfg}_train_oof.csv", index=False)
    if DEV:
        dv = build("dev")
        o2, e2, S2 = evaluate(dv, "dev", ref=d); res.append(o2); ex["dev"] = e2
        if WRITE:
            pd.DataFrame(dict(volume=dv.index, split=dv.split.values, label=dv.label.values, mil_logit=S2["MIL"],
                              best_plus_mil=S2["best+MIL"], s5_plus_mil=S2["s5+MIL"])).to_csv(f"{R}/scores/{cfg}_dev.csv", index=False)
    T = pd.concat(res)
    T.to_csv(f"{R}/scores/metrics_{cfg}.csv", index=False)
    json.dump(ex, open(f"{R}/scores/extra_{cfg}.json", "w"), indent=1, ensure_ascii=False)
    json.dump(C.opened_dirs(), open(f"{R}/scores/opened_dirs_eval_{cfg}.json", "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(T.round(4).to_string())
    print(json.dumps(ex, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
