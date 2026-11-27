#!/usr/bin/env python3
"""I2_MILv2 step 3 (CPU; inputs = small score / table files only, no image): evaluation identical in definition to F_MIL f_eval.py.
usage: i2_eval.py pilot <cfg> [<cfg> ...]        (train OOF, Spark-host rows = F pilot_spark rows; reference = F v1 pilot_spark)
       i2_eval.py full  <tag> <cfg_v2>[,<cfg_v2_seed2>...]   (train OOF + dev; reference = F v1 full; ens = mean z-logit of v1 + v2 seeds)
metrics: AUROC; MatchedAUC (ma5_common) age +-2 y, lung volume +-150 mL, age+lung volume; 1:1 age+sex+lung-volume pair subset
  (shared/lungvol_age_sex_matched_pairs.csv, both members present); kernel-stratified; kernel+age+lung.  Fusions: LR (StandardScaler,
  C=1) cross-fit over split.csv folds (OOF) / fit on all train OOF rows (dev), as F.  CI / Delta: patient-level bootstrap 1,000
  (same draws for every score -> paired Delta).
subgroups (MIL alone; AUROC and age+lung matched AUROC): H1 worst-5 (neg side: lung-volume D01, cardiomegaly, age>=70; pos side:
  lung-volume D09, D08) + MIL weak spots (neg side: emphysema-positive, kernel EA).  neg-side subgroup = subgroup negatives vs ALL
  positives; pos-side = subgroup positives vs ALL negatives (H1 definition).
inputs: work/in (cohort = F cohort.csv; sub_h1.csv = H1 master_h1 columns; D_best scores; pairs), runs/<cfg>/{oof,dev}.csv."""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = HERE + "/work/in"
sys.path.insert(0, IN)
import ma5_common as M  # noqa: E402

NB = int(os.environ.get("I2_NB", 1000))
MODE = sys.argv[1]
co = pd.read_csv(IN + "/cohort.csv").set_index("volume")
SUB = pd.read_csv(IN + "/sub_h1.csv").set_index("volume_name")
pairs = pd.read_csv(IN + "/lungvol_age_sex_matched_pairs.csv")
DB = {p: pd.read_csv(f"{IN}/D_best_{p}.csv").set_index("volume_name").score for p in ("oof", "dev")}
SUBG = [("陰性端", "肺容積十分位 D01", lambda s: s.lv_dec == "D01"), ("陰性端", "伴隨 心臟肥大", lambda s: s.y_cardiomegaly == 1),
        ("陽性端", "肺容積十分位 D09", lambda s: s.lv_dec == "D09"), ("陽性端", "肺容積十分位 D08", lambda s: s.lv_dec == "D08"),
        ("陰性端", "年齡 ≥70", lambda s: s.age_g == "≥70"), ("陰性端", "伴隨 肺氣腫", lambda s: s.y_emphysema == 1),
        ("陰性端", "kernel EA", lambda s: s.kern_g == "EA")]


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))


def read_score(path):
    return pd.read_csv(path).set_index("volume").logit


def z(s, ref):
    return (s - np.nanmean(ref)) / np.nanstd(ref)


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


def evaluate(d, part, S, deltas, sub_scores):
    y = d.label.values
    age = d.age.values.astype(float); lv = d.lung_ml_5mm.values.astype(float)
    pr = pairs[pairs.split == ("train" if part == "oof" else "dev")]
    pid_ok = pr.groupby("pair_id").volume_name.transform(lambda s: s.isin(d.index).all())
    inpair = d.index.isin(pr.volume_name[pid_ok])
    kc = pd.factorize(d.kern_g.fillna("NA"))[0].astype(float)
    W = M.boot_counts(d.patient_id.values, NB, seed=20261126)
    metrics = {}
    for nm, s in S.items():
        f_all = lambda w, s=s: M.auroc(y, s, w)
        f_pair = lambda w, s=s: M.auroc(y[inpair], s[inpair], None if w is None else w[inpair])
        metrics[nm] = {"AUROC": f_all, "年齡配對": M.MatchedAUC(y, s, [age], [2]), "肺容積配對": M.MatchedAUC(y, s, [lv], [150]),
                       "年齡＋肺容積配對": M.MatchedAUC(y, s, [age, lv], [2, 150]), "1:1 配對子集": f_pair,
                       "kernel 層內": M.MatchedAUC(y, s, [age], [1e9], strata=kc),
                       "kernel＋年齡＋肺容積配對": M.MatchedAUC(y, s, [age, lv], [2, 150], strata=kc)}
    for nm in sub_scores:
        s = S[nm]
        for side, gname, fn in SUBG:
            g = fn(SUB.reindex(d.index)).fillna(False).values.astype(bool)
            sub = (g & (y == 1)) | (y == 0) if side == "陽性端" else (g & (y == 0)) | (y == 1)
            metrics[nm][f"子群 {side} {gname}：AUROC"] = (lambda w, s=s, sub=sub: M.auroc(y[sub], s[sub], None if w is None else w[sub]))
            ma = M.MatchedAUC(y[sub], s[sub], [age[sub], lv[sub]], [2, 150])
            metrics[nm][f"子群 {side} {gname}：年齡＋肺容積配對"] = (lambda w, ma=ma, sub=sub: ma(None if w is None else w[sub]))
    point = {nm: {k: f(None) for k, f in mm.items()} for nm, mm in metrics.items()}
    boot = {nm: {k: np.array([f(W[b]) for b in range(NB)]) for k, f in mm.items()} for nm, mm in metrics.items()}
    rows = []
    for nm in S:
        for k in metrics[nm]:
            lo, hi = M.ci(boot[nm][k])
            rows.append(dict(part=part, score=nm, metric=k, n_pos=int(y.sum()), n_neg=int((y == 0).sum()), auc=point[nm][k], lo=lo, hi=hi))
    drows = []
    for a, b in deltas:
        for k in metrics[a]:
            if k not in metrics[b]:
                continue
            dd = boot[a][k] - boot[b][k]; dl, dh = M.ci(dd)
            drows.append(dict(part=part, comparison=f"{a} − {b}", metric=k, delta=point[a][k] - point[b][k], lo=dl, hi=dh,
                              p_le0=float((dd <= 0).mean())))
    return pd.DataFrame(rows), pd.DataFrame(drows)


def base_rows(part, hosts_spark):
    sp = "train" if part == "oof" else "dev"
    d = co[co.split == sp].copy()
    if hosts_spark:
        d = d[d.host == "spark"]
    d = d[d.label.notna()]
    d["ls5"] = M.logit(d.s5)
    d["dbest"] = M.logit(DB[part].reindex(d.index).values)
    d["kern_g"] = SUB.kern_g.reindex(d.index).values
    assert d.ls5.notna().all() and d.dbest.notna().all()
    return d


def attach(d, name, s):
    v = s.reindex(d.index)
    miss = int(v.isna().sum())
    d[name] = v.fillna(s.median()).values
    return miss


def main():
    out = HERE + "/tables"
    if MODE == "pilot":
        d = base_rows("oof", True)
        miss = {"v1": attach(d, "v1", read_score(IN + "/ref_pilot/oof.csv"))}
        for cfg in sys.argv[2:]:
            miss[cfg] = attach(d, cfg, read_score(f"{HERE}/runs/{cfg}/oof.csv"))
            S = {"v1": d.v1.values, cfg: d[cfg].values, "s5+v1": fuse(d, ["ls5", "v1"]), f"s5+{cfg}": fuse(d, ["ls5", cfg])}
            deltas = [(cfg, "v1"), (f"s5+{cfg}", "s5+v1")]
            T, D = evaluate(d, "oof", S, deltas, ["v1", cfg])
            T.to_csv(f"{out}/pilot_{cfg}_metrics.csv", index=False); D.to_csv(f"{out}/pilot_{cfg}_delta.csv", index=False)
            print(cfg, "missing filled", miss[cfg], flush=True)
            print(D[D.comparison == f"{cfg} − v1"].round(4).to_string(), flush=True)
        return
    tag, v2s = sys.argv[2], sys.argv[3].split(",")
    res, dres, ex = [], [], {}
    ref = None
    for part in ("oof", "dev"):
        d = base_rows(part, False)
        f = "oof" if part == "oof" else "dev"
        miss = {"v1": attach(d, "v1", read_score(f"{IN}/ref_full/{f}.csv"))}
        for i, c in enumerate(v2s):
            miss[c] = attach(d, f"v2_{i}", read_score(f"{HERE}/runs/{c}/{f}.csv"))
        if part == "oof":
            ref = d
        # z-scoring uses train-OOF moments for both parts (dev never sets anything)
        zc = lambda col: z(d[col].values, ref[col].values)
        d["v2"] = np.mean([zc(f"v2_{i}") for i in range(len(v2s))], 0)
        d["ens"] = np.mean([zc("v1")] + [zc(f"v2_{i}") for i in range(len(v2s))], 0)
        if part == "oof":
            ref = d
        rf = None if part == "oof" else ref
        S = {"v1": d.v1.values, "v2": d.v2.values, "ens(v1+v2)": d.ens.values, "s5": d.ls5.values, "D_best": d.dbest.values,
             "s5+v1": fuse(d, ["ls5", "v1"], rf), "s5+v2": fuse(d, ["ls5", "v2"], rf), "s5+ens": fuse(d, ["ls5", "ens"], rf),
             "D_best+v1": fuse(d, ["dbest", "v1"], rf), "D_best+v2": fuse(d, ["dbest", "v2"], rf), "D_best+ens": fuse(d, ["dbest", "ens"], rf)}
        if len(v2s) > 1:
            S["v2 seed0"] = d.v2_0.values
        deltas = [("v2", "v1"), ("ens(v1+v2)", "v1"), ("s5+v2", "s5+v1"), ("D_best+v2", "D_best+v1"), ("s5+ens", "s5+v1"),
                  ("D_best+ens", "D_best+v1"), ("s5+v2", "s5"), ("D_best+v2", "D_best")]
        if len(v2s) > 1:
            deltas.append(("v2 seed0", "v1"))
        T, D = evaluate(d, part, S, deltas, ["v1", "v2", "ens(v1+v2)"])
        res.append(T); dres.append(D); ex[part] = dict(missing_filled=miss, n=len(d))
        if part == "oof":
            ref = d
        # shared score file: v2 (seed-mean z-logit) for ALL rows of the part, incl. unlabelled
        allr = co[co.split == ("train" if part == "oof" else "dev")]
        sc = pd.DataFrame(dict(volume_name=allr.index, split=allr.split.values, fold=allr.fold.values))
        zz = []
        for c in v2s:
            s = read_score(f"{HERE}/runs/{c}/{f}.csv").reindex(allr.index).values
            r0 = read_score(f"{HERE}/runs/{c}/oof.csv").values
            zz.append(z(s, r0))
        sc["score"] = np.mean(zz, 0)
        for i, c in enumerate(v2s):
            sc[f"logit_{c}"] = read_score(f"{HERE}/runs/{c}/{f}.csv").reindex(allr.index).values
        sc.to_csv(f"{out}/I2_MILv2_{part}.csv", index=False)
    pd.concat(res).to_csv(f"{out}/full_{tag}_metrics.csv", index=False)
    pd.concat(dres).to_csv(f"{out}/full_{tag}_delta.csv", index=False)
    json.dump(ex, open(f"{out}/full_{tag}_extra.json", "w"), indent=1)
    print(pd.concat(dres).round(4).to_string())


if __name__ == "__main__":
    main()
