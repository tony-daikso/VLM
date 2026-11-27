#!/usr/bin/env python3
"""fibrosis_balmil5 step 3 (Spark CPU, nice 10): baseline + gain of the confounder-balanced MIL over the fib5 official 5 mm stack.
usage: fb_eval.py <tag> [--bal cfg1,cfg2,..] [--nobal cfg,..] [--dev] [--write_scores] [--nb 1000]
  --bal / --nobal: run dirs under runs/; several = seed ensemble (each seed's logit z-standardised by its train-OOF mean / sd,
  then averaged; dev uses the same train-OOF mean / sd).  No --bal = baseline only (step 1).
scores (all pure 5 mm): STACK = fib5/stack/final_5mm (official; MIL5 + R3-5mm + R2-5mm multinomial LR) OOF / dev;
  MIL5 = fib5 runs/full_c1_5mm (3-class, unbalanced); BAL / NOBAL = this work;  STACK+BAL = fib5 stack recipe UNCHANGED
  (StandardScaler + multinomial LR C=1 balanced, nested by cohort fold; dev = refit on all train) with BAL logit as 6th input.
  Reproduction check: 5-input refit == stack_oof.npz.
metrics (= fib5_stack.METRICS + v6): M1 明顯 vs 陰性【主】, M1abs 明顯 vs 明確否認陰性, M2 輕微 vs 陰性, M3 任一陽性 vs 陰性,
  V6 v6 二元 (y_v6 1 vs 0, all rows).  3-class scores use ov / ov / mild / any / any; single-logit scores use the logit.
  rows with age NaN excluded (as fib5).  Each: AUROC; ±2 y age-matched; lung volume ±150 mL; age ±2 y + lung volume ±150 mL
  (ma5_common.MatchedAUC); 1:1 age±2+sex+lung volume±150 greedy pair subset (per metric, within split/fold/sex) AUROC.
  CI / Δ: patient bootstrap (same draws for every score -> paired Δ).  test_locked / official valid never opened."""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fb_common as C  # noqa: E402

sys.path.insert(0, C.IN + "/mosaic_5mm/shared")
import ma5_common as M  # noqa: E402

C.guard()
args = sys.argv[1:]
TAG = args[0]


def opt(k, d=None):
    return args[args.index(k) + 1] if k in args else d


BAL = [c for c in (opt("--bal") or "").split(",") if c]
NOBAL = [c for c in (opt("--nobal") or "").split(",") if c]
DEV = "--dev" in args
WRITE = "--write_scores" in args
NB = int(opt("--nb", 1000))
R = C.ROOT
I = C.IN
co = pd.read_csv(R + "/work/cohort.csv").set_index("volume")


def scores3(P):
    lp = np.log(np.clip(P, 1e-12, 1.0))
    return {"ov": lp[:, 2] - lp[:, 0], "mild": lp[:, 1] - lp[:, 0], "any": np.log(np.clip(1 - P[:, 0], 1e-12, 1.0)) - lp[:, 0]}


def fit_stack(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)).fit(X, y)


def stack_oof(X, y, f):
    P = np.full((len(X), 3), np.nan)
    for k in sorted(set(f)):
        tr = (f != k) & ~np.isnan(y)
        P[f == k] = fit_stack(X[tr], y[tr].astype(int)).predict_proba(X[f == k])
    return P


def mil_logits(cfgs, part, stats):
    zs = []
    for c in cfgs:
        o = pd.read_csv(f"{R}/runs/{c}/oof.csv").set_index("volume").logit
        if c not in stats:
            stats[c] = (float(o.mean()), float(o.std()))
        s = o if part == "oof" else pd.read_csv(f"{R}/runs/{c}/dev.csv").set_index("volume").logit
        zs.append((s - stats[c][0]) / stats[c][1])
    return pd.concat(zs, axis=1).mean(1)


STATS = {}
REPRO = {}


def build(part):
    sp = "train" if part == "oof" else "dev"
    d = co[co.split == sp].copy()
    z = np.load(f"{I}/fib5/stack/final_5mm/stack_{part}.npz", allow_pickle=True)
    S = pd.DataFrame(z["P"], index=z["vol"].astype(str), columns=["s0", "s1", "s2"])
    m5 = pd.read_csv(f"{I}/fib5/runs/full_c1_5mm/{'oof' if part == 'oof' else 'dev'}.csv").set_index("volume")[["p0", "p1", "p2"]]
    z = np.load(f"{I}/fib5/r3x/R3/{'oof' if part == 'oof' else 'dev'}_probs.npz", allow_pickle=True)
    R3 = pd.DataFrame(z["P"], index=z["vol"].astype(str), columns=["r0", "r1", "r2"])
    R2 = pd.read_csv(f"{I}/fib5/r3x/R2/{'oof' if part == 'oof' else 'dev'}_scores.csv").set_index("volume")["pulmonary_fibrotic_sequela"]
    n0 = len(d)
    d = d.join(S, how="inner").join(m5, how="inner").join(R3, how="inner")
    d["s_r2"] = R2.reindex(d.index)
    d = d[d.s_r2.notna()]
    if BAL:
        d["bal"] = mil_logits(BAL, part, STATS).reindex(d.index)
        assert d.bal.notna().all(), "BAL missing rows"
    if NOBAL:
        d["nobal"] = mil_logits(NOBAL, part, STATS).reindex(d.index)
        assert d.nobal.notna().all()
    print(part, "cohort", n0, "-> with official scores", len(d), flush=True)
    return d


def base_X(d):
    a = scores3(d[["p0", "p1", "p2"]].values); r = scores3(d[["r0", "r1", "r2"]].values)
    return np.c_[a["ov"], a["mild"], r["ov"], r["mild"], M.logit(d.s_r2.values)]


def stacks(d, ref=None):
    out = {}
    combos = {"STACK(重擬合)": []}
    if BAL:
        combos["STACK+BAL"] = ["bal"]
    if NOBAL:
        combos["STACK+NOBAL"] = ["nobal"]
    for nm, extra in combos.items():
        X = np.c_[base_X(d), d[extra].values] if extra else base_X(d)
        if ref is None:
            out[nm] = stack_oof(X, d.fib3.values, d.fold.values.astype(int))
        else:
            Xr = np.c_[base_X(ref), ref[extra].values] if extra else base_X(ref)
            ok = ref.fib3.notna().values
            out[nm] = fit_stack(Xr[ok], ref.fib3.values[ok].astype(int)).predict_proba(X)
    return out


METRICS = [("M1", "明顯纖維化 vs 陰性【主】", "ov", lambda d: d.fib3 == 2, lambda d: d.fib3 == 0),
           ("M1abs", "明顯 vs 明確否認陰性", "ov", lambda d: d.fib3 == 2, lambda d: (d.fib3 == 0) & (d.status_v6 == "absent")),
           ("M2", "輕微疤痕或條帶 vs 陰性", "mild", lambda d: d.fib3 == 1, lambda d: d.fib3 == 0),
           ("M3", "任一陽性 vs 陰性", "any", lambda d: d.fib3.isin([1, 2]), lambda d: d.fib3 == 0),
           ("V6", "v6 二元欄 pulmonary_fibrotic_sequela", "any", lambda d: d.y_v6 == 1, lambda d: d.y_v6 == 0)]
MT = ["AUROC", "年齡±2配對", "肺容積±150配對", "年齡＋肺容積配對", "1:1 年齡性別肺容積配對子集"]


def make_pairs(d, pos, neg):
    """greedy 1:1: per positive (random order, seed 0) nearest unused negative, same split/fold/sex, |age|<=2, |lung|<=150."""
    used = set(); keep = np.zeros(len(d), bool)
    idx = np.arange(len(d))
    age = d.age.values; lv = d.lung_ml_5mm.values; sx = d.sex.fillna("U").values; fo = d.fold.values
    rng = np.random.default_rng(0)
    P = idx[pos & (sx != "U")]; P = P[rng.permutation(len(P))]
    N = idx[neg & (sx != "U")]
    for p in P:
        c = N[(sx[N] == sx[p]) & (fo[N] == fo[p]) & (np.abs(age[N] - age[p]) <= 2) & (np.abs(lv[N] - lv[p]) <= 150)]
        c = c[[j not in used for j in c]] if used else c
        if not len(c):
            continue
        j = c[np.argmin(np.abs(age[c] - age[p]) / 2 + np.abs(lv[c] - lv[p]) / 150)]
        used.add(j); keep[p] = keep[j] = True
    return keep


def one_metric(job):
    mid, nm, key, part, d, S, W = job
    pos = METRICS_D[mid][0](d).values; neg = METRICS_D[mid][1](d).values
    ok = (pos | neg) & ~np.isnan(d.age.values)
    dd = d[ok]; y = pos[ok].astype(float)
    age = dd.age.values.astype(float); lv = dd.lung_ml_5mm.values.astype(float)
    inpair = make_pairs(dd, pos[ok], neg[ok])
    Wk = W[:, ok]
    point, boot = {}, {}
    for sn, sv in S.items():
        s = (sv[key] if isinstance(sv, dict) else sv)[ok]
        fs = {"AUROC": lambda w, s=s: M.auroc(y, s, w),
              "年齡±2配對": M.MatchedAUC(y, s, [age], [2]),
              "肺容積±150配對": M.MatchedAUC(y, s, [lv], [150]),
              "年齡＋肺容積配對": M.MatchedAUC(y, s, [age, lv], [2, 150]),
              "1:1 年齡性別肺容積配對子集": lambda w, s=s: M.auroc(y[inpair], s[inpair], None if w is None else w[inpair])}
        point[sn] = {k: f(None) for k, f in fs.items()}
        boot[sn] = {k: np.array([f(Wk[b]) for b in range(len(Wk))]) for k, f in fs.items()}
    rows = []
    refs = [("STACK", None), ("STACK(重擬合)", ("STACK+BAL", "STACK+NOBAL"))] + ([("MIL5", ("BAL", "NOBAL"))] if "BAL" in S else [])
    for sn in S:
        for k in MT:
            lo, hi = M.ci(boot[sn][k])
            r = dict(part=part, metric=mid, metric_name=nm, score=sn, matching=k, n_pos=int(y.sum()), n_neg=int((y == 0).sum()),
                     n_pair=int(inpair.sum() // 2), auc=point[sn][k], lo=lo, hi=hi)
            for base, only in refs:
                if sn != base and (only is None or sn in only):
                    dl, dh = M.ci(boot[sn][k] - boot[base][k])
                    r[f"d_vs_{base}"] = point[sn][k] - point[base][k]; r[f"d_vs_{base}_lo"] = dl; r[f"d_vs_{base}_hi"] = dh
            if sn == "STACK+BAL" and "STACK+NOBAL" in S:
                pass
            rows.append(r)
    if "BAL" in S and "NOBAL" in S:
        for k in MT:
            dl, dh = M.ci(boot["BAL"][k] - boot["NOBAL"][k])
            rows.append(dict(part=part, metric=mid, metric_name=nm, score="BAL−NOBAL", matching=k, auc=point["BAL"][k] - point["NOBAL"][k], lo=dl, hi=dh))
    print(part, mid, {sn: round(point[sn]["AUROC"], 4) for sn in S}, "| age+lv", {sn: round(point[sn]["年齡＋肺容積配對"], 4) for sn in S}, flush=True)
    return rows


METRICS_D = {m[0]: (m[3], m[4]) for m in METRICS}


def evaluate(d, part, ref=None):
    S = {"STACK": scores3(d[["s0", "s1", "s2"]].values), "MIL5": scores3(d[["p0", "p1", "p2"]].values)}
    st = stacks(d, ref)
    S["STACK(重擬合)"] = scores3(st["STACK(重擬合)"])
    if part == "oof":
        dP = np.abs(st["STACK(重擬合)"] - d[["s0", "s1", "s2"]].values).max()
        mP = np.abs(st["STACK(重擬合)"] - d[["s0", "s1", "s2"]].values).mean()
        print("reproduction check: |refit 5-input stack - official stack_oof| max", dP, "mean", mP, flush=True)
        REPRO.update(max_abs_dP=float(dP), mean_abs_dP=float(mP))
        assert mP < 2e-3, mP
    for k in ("STACK+BAL", "STACK+NOBAL"):
        if k in st:
            S[k] = scores3(st[k])
    if BAL:
        S["BAL"] = d.bal.values
    if NOBAL:
        S["NOBAL"] = d.nobal.values
    W = M.boot_counts(d.patient_id.values, NB, seed=20261127)
    jobs = [(mid, nm, key, part, d, S, W) for mid, nm, key, *_ in METRICS]
    with Pool(len(jobs)) as pool:
        rows = sum(pool.map(one_metric, jobs), [])
    sp = lambda a, b: float(pd.Series(a).corr(pd.Series(b), method="spearman"))  # noqa: E731
    ex = dict(n_rows=len(d))
    for sn in [s for s in ("BAL", "NOBAL", "MIL5", "STACK") if s in S]:
        v = S[sn]["any"] if isinstance(S[sn], dict) else S[sn]
        ex[f"spearman_{sn}"] = dict(age=sp(v, d.age.values), lung_ml=sp(v, d.lung_ml_5mm.values),
                                    STACK_any=sp(v, S["STACK"]["any"]), MIL5_any=sp(v, S["MIL5"]["any"]))
        if part == "oof" and not isinstance(S[sn], dict):
            ex[f"per_fold_v6_auc_{sn}"] = {int(k): M.auroc(d.y_v6.values[d.fold.values == k], v[d.fold.values == k]) for k in range(5)}
    return pd.DataFrame(rows), ex, S, st


def main():
    os.makedirs(R + "/scores", exist_ok=True)
    out, ex = [], {}
    d = build("oof")
    o, e, S, st = evaluate(d, "oof"); out.append(o); ex["oof"] = e
    if WRITE:
        w = pd.DataFrame(dict(volume=d.index, split=d.split.values, fold=d.fold.values, y_v6=d.y_v6.values, fib3=d.fib3.values))
        for k in ("bal", "nobal"):
            if k in d:
                w[k + "_logit"] = d[k].values
        if "STACK+BAL" in st:
            w[["stackbal_p0", "stackbal_p1", "stackbal_p2"]] = st["STACK+BAL"]
        w.to_csv(f"{R}/scores/{TAG}_train_oof.csv", index=False)
    if DEV:
        dv = build("dev")
        o2, e2, S2, st2 = evaluate(dv, "dev", ref=d); out.append(o2); ex["dev"] = e2
        if WRITE:
            w = pd.DataFrame(dict(volume=dv.index, split=dv.split.values, y_v6=dv.y_v6.values, fib3=dv.fib3.values))
            for k in ("bal", "nobal"):
                if k in dv:
                    w[k + "_logit"] = dv[k].values
            if "STACK+BAL" in st2:
                w[["stackbal_p0", "stackbal_p1", "stackbal_p2"]] = st2["STACK+BAL"]
            w.to_csv(f"{R}/scores/{TAG}_dev.csv", index=False)
    T = pd.concat(out)
    T.to_csv(f"{R}/scores/metrics_{TAG}.csv", index=False)
    ex["config"] = dict(bal=BAL, nobal=NOBAL, nb=NB, z_stats=STATS, stack_reproduction=REPRO)
    json.dump(ex, open(f"{R}/scores/extra_{TAG}.json", "w"), indent=1, ensure_ascii=False)
    json.dump(C.opened_dirs(), open(f"{R}/scores/opened_dirs_eval_{TAG}.json", "w"), indent=1)
    print(json.dumps(ex, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
