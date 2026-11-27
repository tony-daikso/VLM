#!/usr/bin/env python3
"""F_MIL step 3 (CT-rate CPU, nice 10): gain of the mosaic MIL over s5 (and over s5 + C-group lung-density quant).
usage: f_eval.py <cfg> [--dev]
scores (all pure-5 mm lineage): s5 = A-group lung5mm_table (redo5mm/atelectasis/opt6_5mm/final, OOF on train);
  dens = C-group pred_dens.pkl column f (HistGBM on emphysema_5mm/B_quant 5 mm lung-density features, OOF on train / refit for dev);
  MIL = runs/<cfg>/oof.csv (5-fold OOF) / dev.csv (final model, dev predicted once).
fusions: logistic regression (StandardScaler, C=1) cross-fit over split.csv folds on the evaluated train rows; dev = fit on all
  train OOF rows once.   s5+MIL, s5+dens, s5+dens+MIL.
metrics: AUROC; MatchedAUC (ma5_common) age +-2 y, lung volume +-150 mL, age+lung volume; 1:1 age+sex+lung-volume pair subset
  (shared/lungvol_age_sex_matched_pairs.csv, both members evaluated).  CI / Delta: patient-level bootstrap 1,000 (same draws for
  every score -> paired Delta).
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
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/F_MIL/src")
import ma5_common as M  # noqa: E402
import f_common as C  # noqa: E402

C.guard(); M.guard()
cfg = sys.argv[1]
DEV = "--dev" in sys.argv
FULL = "--write_scores" in sys.argv
MISS = {}
NB = int(os.environ.get("F_NB", 1000))
R = C.ROOT
co = pd.read_csv(R + "/work/cohort.csv").set_index("volume")
dens = pd.read_pickle(M.O + "/mosaic_5mm/C_existing_feats/work/pred_dens.pkl")["f"]
pairs = pd.read_csv(M.SH + "/lungvol_age_sex_matched_pairs.csv")
# kernel / manufacturer: A 組 master.pkl (CT-RATE train_metadata.csv text columns, read by A under hdd.lock; dev ids are train_* rows)
_ma = pd.read_pickle(M.A + "/work/master.pkl")[["kernel", "manufacturer"]]
_kc = _ma.kernel.value_counts()
KER = _ma.kernel.where(_ma.kernel.map(_kc) >= 50, "other")          # kernels with < 50 scans lumped
MAN = _ma.manufacturer.replace({"SIEMENS": "Siemens Healthineers"})
NORM = pd.read_csv(R + "/work/case_norm_stats.csv").set_index("volume")   # per-case residual MAD etc. (f_extract meta, pure 5 mm)
DB = {p: pd.read_csv(f"{M.SH}/scores/D_best_{p}.csv").set_index("volume_name").score for p in ("oof", "dev")}


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))


def build(part):
    """all labelled rows of the part (train OOF / dev); a row without a MIL score (extraction failure) gets the median MIL logit."""
    m = pd.read_csv(f"{R}/runs/{cfg}/{'oof' if part == 'oof' else 'dev'}.csv").set_index("volume")
    sp = "train" if part == "oof" else "dev"
    d = co[(co.split == sp)].copy()
    if "--hosts_spark" in sys.argv:
        d = d[d.host == "spark"]
    d["mil"] = m.logit.reindex(d.index)
    MISS[part] = d.index[d.mil.isna()].tolist()
    d["mil"] = d.mil.fillna(m.logit.median())
    d["ls5"] = M.logit(d.s5)
    d["dens"] = dens.reindex(d.index).values
    d["dbest"] = M.logit(DB[part].reindex(d.index).values)
    d["mad"] = NORM.mad_res.reindex(d.index).fillna(NORM.mad_res.median()).values
    d["kernel"] = KER.reindex(d.index).fillna("other").values
    d["manuf"] = MAN.reindex(d.index).fillna("other").values
    if FULL:
        sc = pd.DataFrame(dict(volume_name=d.index, split=d.split.values, fold=d.fold.values, score=m.logit.reindex(d.index).values))
        sc.to_csv(f"{M.SH}/scores/F_MIL_{part}.csv", index=False)
    d = d[d.label.notna()]
    assert d.dens.notna().all() and d.ls5.notna().all() and d.dbest.notna().all()
    return d


def fuse(d, cols, ref=None):
    """cross-fit over folds (oof) or fit on ref (dev)."""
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
    S = {"s5": d.ls5.values, "MIL": d.mil.values,
         "s5+MIL": fuse(d, ["ls5", "mil"], ref), "s5+dens": fuse(d, ["ls5", "dens"], ref),
         "s5+dens+MIL": fuse(d, ["ls5", "dens", "mil"], ref), "D_best": d.dbest.values,
         "D_best+MIL": fuse(d, ["dbest", "mil"], ref), "s5+mad": fuse(d, ["ls5", "mad"], ref),
         "s5+mad+MIL": fuse(d, ["ls5", "mad", "mil"], ref)}
    y = d.label.values
    age = d.age.values.astype(float); lv = d.lung_ml_5mm.values.astype(float)
    pr = pairs[pairs.split == ("train" if part == "oof" else "dev")]
    pid_ok = pr.groupby("pair_id").volume_name.transform(lambda s: s.isin(d.index).all())
    inpair = d.index.isin(pr.volume_name[pid_ok])
    kc = pd.factorize(d.kernel)[0].astype(float)
    W = M.boot_counts(d.patient_id.values, NB, seed=20261126)
    metrics = {}
    for nm, s in S.items():
        f_all = lambda w, s=s: M.auroc(y, s, w)
        ma = M.MatchedAUC(y, s, [age], [2]); mv = M.MatchedAUC(y, s, [lv], [150]); mav = M.MatchedAUC(y, s, [age, lv], [2, 150])
        f_pair = lambda w, s=s: M.auroc(y[inpair], s[inpair], None if w is None else w[inpair])
        mk = M.MatchedAUC(y, s, [age], [1e9], strata=kc)
        mkav = M.MatchedAUC(y, s, [age, lv], [2, 150], strata=kc)
        metrics[nm] = {"AUROC": f_all, "年齡配對": ma, "肺容積配對": mv, "年齡＋肺容積配對": mav, "1:1 配對子集": f_pair,
                       "kernel 層內": mk, "kernel＋年齡＋肺容積配對": mkav}
    point = {nm: {k: f(None) for k, f in mm.items()} for nm, mm in metrics.items()}
    boot = {nm: {k: np.array([f(W[b]) for b in range(NB)]) for k, f in mm.items()} for nm, mm in metrics.items()}
    rows = []
    for nm in S:
        for k in metrics[nm]:
            lo, hi = M.ci(boot[nm][k])
            r = dict(part=part, score=nm, metric=k, n_pos=int(y.sum()), n_neg=int((y == 0).sum()), auc=point[nm][k], lo=lo, hi=hi)
            for base, tgt in (("s5", None), ("s5+dens", "s5+dens+MIL"), ("D_best", "D_best+MIL"), ("s5+mad", "s5+mad+MIL")):
                if nm != base and (tgt is None or nm == tgt):
                    dd = boot[nm][k] - boot[base][k]; dl, dh = M.ci(dd)
                    r[f"d_vs_{base}"] = point[nm][k] - point[base][k]; r[f"d_vs_{base}_lo"] = dl; r[f"d_vs_{base}_hi"] = dh
            rows.append(r)
    out = pd.DataFrame(rows)
    conf = {}
    for col in ("kernel", "manuf"):
        te_ = np.full(len(d), np.nan)
        if ref is None:
            for k in sorted(d.fold.unique()):
                m_ = d.fold.values == k
                te_[m_] = d.loc[d.index[m_], col].map(d.loc[d.index[~m_]].groupby(col).label.mean()).fillna(y[~m_].mean()).values
        else:
            te_ = d[col].map(ref.groupby(col).label.mean()).fillna(ref.label.mean()).values
        bt = np.array([M.auroc(y, te_, W[b]) for b in range(NB)])
        conf[col] = dict(auc=M.auroc(y, te_), ci=list(M.ci(bt)),
                         table=d.groupby(col).label.agg(["size", "sum", "mean"]).round(4).reset_index().values.tolist())
    conf["mad_single_auc"] = M.auroc(y, d.mad.values)
    conf["spearman_mil_mad"] = float(pd.Series(d.mil.values).corr(pd.Series(d.mad.values), method="spearman"))
    conf["spearman_mil_mad_within_kernel"] = {k_: float(g.mil.corr(g.mad, method="spearman")) for k_, g in d.groupby("kernel") if len(g) > 200}
    extra = dict(confound=conf, n_rows=len(d), mil_missing_filled=MISS.get(part), n_pair_rows=int(inpair.sum()),
                 spearman_mil=dict(lung_ml=float(pd.Series(d.mil.values).corr(pd.Series(lv), method="spearman")),
                                   age=float(pd.Series(d.mil.values).corr(pd.Series(age), method="spearman")),
                                   s5=float(pd.Series(d.mil.values).corr(pd.Series(d.ls5.values), method="spearman")),
                                   dens=float(pd.Series(d.mil.values).corr(pd.Series(d.dens.values), method="spearman"))),
                 spearman_s5_lung_ml=float(pd.Series(d.ls5.values).corr(pd.Series(lv), method="spearman")),
                 per_fold_mil_auc={int(k): M.auroc(y[d.fold.values == k], d.mil.values[d.fold.values == k]) for k in sorted(d.fold.unique())})
    return out, extra, S


def main():
    res, ex = [], {}
    d = build("oof")
    o, e, S = evaluate(d, "oof"); res.append(o); ex["oof"] = e
    if DEV:
        dv = build("dev")
        o2, e2, _ = evaluate(dv, "dev", ref=d); res.append(o2); ex["dev"] = e2
    T = pd.concat(res)
    T.to_csv(f"{R}/tables/metrics_{cfg}.csv", index=False)
    json.dump(ex, open(f"{R}/tables/extra_{cfg}.json", "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(T.round(4).to_string())
    print(json.dumps(ex, indent=1))


if __name__ == "__main__":
    main()
