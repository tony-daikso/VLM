#!/usr/bin/env python3
"""Attribute probe on frozen OWL unit tokens: hepatobiliary / vascular / spleen / kidney attributes (hbv_common.ATTRS).

rows     : cases positive for the disease (labels_disease14 yes / probably_yes) whose attribute is stated; train rows fit,
           val rows report. Test is never read (not in the cache, skipped in the label file).
features : the relevant units only (hbv_common.UNITS; kidney = improve/probe/kid.npy organ3 kidney_<side> x5 +
           ru_hydronephrosis x40 per side), tokens flattened; a missing token -> train column mean.
           StandardScaler + PCA (randomized, 256 comps) fitted on up to 6,000 TRAIN cases (all train, no labels).
model    : binary  L2 logistic (class_weight balanced), score = P(class 1), balanced accuracy at 0.5
           multi / ordinal  L2 multinomial logistic (unweighted), argmax class
           regression  ridge
           hyper-parameters (PCA dims {16, 64, 256} x C / alpha grid) by 5-fold CV on the train rows only.
baselines: (i) majority class / train mean; (ii) OWL disease probability (scores_trval_prob.csv: train OOF, val full-train
           model = the method-4 prompt cue), same model family on logit(p); (iii) aaa_diam / spl_len: the prompt image
           measurement (measure_calibration.json applied to measure_trval.csv), no refit; plus probe + measurement.
metrics  : val, 2,000 case bootstraps (stratified by class for classification), paired deltas probe - baseline.
writes   : OUT/results.json, OUT/results.md (aggregates only: no ids, no report text), OUT/logs/probe.log
usage    : nice -n 10 python hbv_probe.py [--threads 8]
"""
import argparse
import csv
import json
import sys
import time
import warnings

import numpy as np

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
from hbv_common import ATTRS, M4, OUT, UNITS, attr_target, read_labels  # noqa: E402

B = int(__import__("os").environ.get("HBV_B", 2000))
PCA_DIMS = [16, 64, 256]
CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
ALPHAS = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6]
PLAUSIBLE = {"bdd_cbd": (2.0, 30.0), "aaa_diam": (2.0, 15.0), "spl_len": (5.0, 35.0)}   # outside = extraction error
SEED = 7


def log(s):
    print(s, flush=True)
    with open(OUT / "logs/probe.log", "a") as f:
        f.write(s + "\n")


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


# ------------------------------------------------------------------------------------------------ metrics
def auc_bin(y, s):
    from scipy.stats import rankdata
    n1 = int(y.sum())
    if n1 == 0 or n1 == len(y):
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def macro_auc(y, P, K):
    v = [auc_bin((y == k).astype(int), P[:, k]) for k in range(K) if 0 < (y == k).sum() < len(y)]
    return float(np.mean(v)) if v else np.nan


def bal_acc(y, pred):
    return float(np.mean([(pred[y == k] == k).mean() for k in np.unique(y)]))


def metrics(kind, y, out, K=None, tol=None):
    """out: binary -> score [n]; multi / ord -> proba [n, K]; num -> prediction [n]."""
    if kind in ("bin", "bin2"):
        return {"auroc": auc_bin(y, out), "bal_acc": bal_acc(y, (out >= 0.5).astype(int))}
    if kind in ("multi", "ord"):
        pred = out.argmax(1)
        m = {"macro_auroc": macro_auc(y, out, K), "acc": float((pred == y).mean())}
        if kind == "ord":
            m["within1"] = float((np.abs(pred - y) <= 1).mean())
        return m
    from scipy.stats import spearmanr
    err = np.abs(out - y)
    sp = spearmanr(out, y).correlation if np.std(out) > 0 else np.nan
    return {"mae": float(err.mean()), "spearman": float(sp), "within_tol": float((err <= tol + 1e-9).mean())}


def bootstrap(kind, y, outs, K=None, tol=None, b=B):
    """outs {name: output} -> {name: {metric: [point, lo, hi]}}, plus paired deltas d[name - base]."""
    rng = np.random.default_rng(SEED)
    strat = kind != "num"
    cls = [np.where(y == k)[0] for k in np.unique(y)] if strat else [np.arange(len(y))]
    pt = {k: metrics(kind, y, o, K, tol) for k, o in outs.items()}
    reps = {k: {m: [] for m in pt[k]} for k in outs}
    for _ in range(b):
        i = np.concatenate([rng.choice(c, len(c)) for c in cls])
        for k, o in outs.items():
            for m, v in metrics(kind, y[i], o[i], K, tol).items():
                reps[k][m].append(v)
    res = {}
    for k in outs:
        res[k] = {m: [pt[k][m], float(np.nanpercentile(reps[k][m], 2.5)), float(np.nanpercentile(reps[k][m], 97.5))]
                  for m in pt[k]}
    res["_reps"] = reps
    return res


def paired(res, a, b_):
    """paired bootstrap delta a - b for every metric."""
    out = {}
    for m in res[a]:
        d = np.array(res["_reps"][a][m]) - np.array(res["_reps"][b_][m])
        out[m] = [res[a][m][0] - res[b_][m][0], float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]
    return out


# ------------------------------------------------------------------------------------------------ models
def make(kind, h):
    from sklearn.linear_model import LogisticRegression, Ridge
    if kind == "num":
        return Ridge(alpha=h)
    if kind in ("bin", "bin2"):
        return LogisticRegression(C=h, class_weight="balanced", max_iter=5000)
    return LogisticRegression(C=h, max_iter=5000)


def predict(kind, m, X):
    if kind == "num":
        return m.predict(X)
    p = m.predict_proba(X)
    return p[:, 1] if kind in ("bin", "bin2") else p


def cv_score(kind, y, out, K):
    if kind == "num":
        return -float(np.abs(out - y).mean())
    if kind in ("bin", "bin2"):
        return auc_bin(y, out)
    return macro_auc(y, out, K)


def folds(kind, y, k=5):
    from sklearn.model_selection import KFold, StratifiedKFold
    if kind == "num":
        return list(KFold(k, shuffle=True, random_state=SEED).split(y))
    mc = np.bincount(y.astype(int)).min()
    if mc >= k:
        return list(StratifiedKFold(k, shuffle=True, random_state=SEED).split(y, y))
    return list(KFold(k, shuffle=True, random_state=SEED).split(y))


def fit_select(kind, Xtr, ytr, K, dims=(None,), hs=None):
    """5-fold CV over (dims x hs) on train rows; refit best on all train rows. dims None = all columns."""
    hs = hs or (ALPHAS if kind == "num" else CS)
    F = folds(kind, ytr)
    best = (-np.inf, None, None)
    grid = []
    for d in dims:
        X = Xtr if d is None else Xtr[:, :d]
        for h in hs:
            oof = np.zeros((len(ytr), K)) if kind in ("multi", "ord") else np.zeros(len(ytr))
            ok = True
            for a, b in F:
                if kind != "num" and len(np.unique(ytr[a])) < (2 if kind in ("bin", "bin2") else K):
                    ok = False
                    break
                m = make(kind, h).fit(X[a], ytr[a])
                p = predict(kind, m, X[b])
                if kind in ("multi", "ord"):
                    q = np.zeros((len(b), K))
                    q[:, m.classes_.astype(int)] = p
                    p = q
                oof[b] = p
            s = cv_score(kind, ytr, oof, K) if ok else np.nan
            grid.append({"dims": d, "h": h, "cv": s})
            if s > best[0]:
                best = (s, d, h)
    _, d, h = best
    X = Xtr if d is None else Xtr[:, :d]
    m = make(kind, h).fit(X, ytr)
    return m, d, h, best[0], grid


def apply(kind, m, d, X, K):
    p = predict(kind, m, X if d is None else X[:, :d])
    if kind in ("multi", "ord"):
        q = np.zeros((len(X), K))
        q[:, m.classes_.astype(int)] = p
        p = q
    return p


# ------------------------------------------------------------------------------------------------ features
def pca_features(X, train_rows, rng):
    """X [N, D] float32 with nan for missing tokens -> Z [N, 256] (scaler + PCA fit on <= 6000 train rows)."""
    from sklearn.decomposition import PCA
    sub = train_rows if len(train_rows) <= 6000 else rng.choice(train_rows, 6000, replace=False)
    mu = np.nanmean(X[sub], 0)
    mu = np.where(np.isnan(mu), 0, mu)
    Xs = np.where(np.isnan(X[sub]), mu, X[sub])
    sd = Xs.std(0)
    sd = np.where(sd < 1e-6, 1, sd)
    pca = PCA(256, svd_solver="randomized", random_state=SEED).fit((Xs - mu) / sd)
    Z = np.empty((len(X), 256), np.float32)
    for i in range(0, len(X), 2000):
        x = X[i:i + 2000]
        x = np.where(np.isnan(x), mu, x)
        Z[i:i + 2000] = pca.transform((x - mu) / sd)
    return Z, float(pca.explained_variance_ratio_.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--attrs", default=",".join(ATTRS))
    a = ap.parse_args()
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(a.threads)
    except ImportError:
        pass
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    meta = np.load(OUT / "cache/meta.npz")
    ids, split = meta["ids"].astype(str), meta["split"].astype(str)
    assert set(split) <= {"train", "val"}
    N = len(ids)
    pos_of = {c: n for n, c in enumerate(ids)}
    TOK = np.load(OUT / "cache/tok.npy", mmap_mode="r")
    MASK, grp, unit = meta["mask"], meta["group"].astype(str), meta["unit"].astype(str)
    log(f"[{time.strftime('%m-%d %H:%M')}] hbv probe: {N} cases (train {(split == 'train').sum()}, val {(split == 'val').sum()})")

    L = read_labels(set(ids))
    # OWL disease probabilities (prompt cue) and measurements
    owl = {r["study_id"]: r for r in csv.DictReader(open(M4 / "inputs/scores_trval_prob.csv"))}
    mea = {r["study_id"]: r for r in csv.DictReader(open(M4 / "inputs/measure_trval.csv"))}
    cal = json.load(open(M4 / "inputs/measure_calibration.json"))

    def fnum(x):
        try:
            v = float(x)
            return v if np.isfinite(v) else np.nan
        except (TypeError, ValueError):
            return np.nan
    meas = {"aaa_diam": np.full(N, np.nan), "spl_len": np.full(N, np.nan)}
    for n, c in enumerate(ids):
        r = mea.get(c)
        if r is None:
            continue
        v = fnum(r.get(cal["aaa_cm"]["col"]))
        meas["aaa_diam"][n] = cal["aaa_cm"]["a"] * v / 10 + cal["aaa_cm"]["b"]
        v = fnum(r.get(cal["spleen_cm"]["col"]))
        meas["spl_len"][n] = cal["spleen_cm"]["a"] * v + cal["spleen_cm"]["b"]

    feats = {}

    def get_feats(us):
        if us in feats:
            return feats[us]
        t1 = time.time()
        if us == "kidney":
            km = np.load(M4 / "improve/probe/meta.npz")
            kid = np.load(M4 / "improve/probe/kid.npy", mmap_mode="r")
            kpos = {c: n for n, c in enumerate(km["ids"].astype(str))}
            idx = np.array([kpos.get(c, -1) for c in ids])
            X = np.full((N, 2 * 45 * 448), np.nan, np.float32)
            ok = np.where(idx >= 0)[0]
            for i in range(0, len(ok), 2000):
                rr = ok[i:i + 2000]
                x = np.asarray(kid[idx[rr]], np.float32)                # [b, 2, 45, 448]
                m = km["kid_mask"][idx[rr]]
                x[~m] = np.nan
                X[rr] = x.reshape(len(rr), -1)
            log(f"  kidney tokens: {len(ok)}/{N} cases in kid.npy")
        else:
            sel = np.where([any(g == gg and (u == "*" or un == u) for gg, u in UNITS[us]) for g, un in zip(grp, unit)])[0]
            X = np.empty((N, len(sel) * 448), np.float32)
            for i in range(0, N, 2000):
                x = np.asarray(TOK[i:i + 2000][:, sel], np.float32)
                x[~MASK[i:i + 2000][:, sel]] = np.nan
                X[i:i + 2000] = x.reshape(len(x), -1)
        Z, ev = pca_features(X, np.where(split == "train")[0], rng)
        del X
        feats[us] = (Z, ev)
        log(f"  features {us}: PCA 256 explains {ev:.3f}  ({time.time() - t1:.0f}s)")
        return feats[us]

    results = json.load(open(OUT / "results.json")) if (OUT / "results.json").exists() else {}   # merge reruns
    for key in a.attrs.split(","):
        d, field, kind, arg, zh, us = ATTRS[key]
        t1 = time.time()
        y = np.full(N, np.nan)
        for n, c in enumerate(ids):
            if c in L:
                v = attr_target(key, L[c][1])
                if v is not None:
                    y[n] = v
        excl = {}
        if key in PLAUSIBLE:
            lo, hi = PLAUSIBLE[key]
            bad = ~np.isnan(y) & ((y < lo) | (y > hi))
            excl = {sp: int((bad & (split == sp)).sum()) for sp in ("train", "val")}
            y[bad] = np.nan
        tr, va = (split == "train") & ~np.isnan(y), (split == "val") & ~np.isnan(y)
        npos = {sp: int(sum(1 for c in ids[split == sp] if c in L and L[c][1][d][0] in ("yes", "probably_yes")))
                for sp in ("train", "val")}
        K = len(arg) if kind in ("multi", "ord") else None
        tol = arg if kind == "num" else None
        if kind == "num":
            nstat = {sp: {"n": int(m.sum()), "mean": float(np.mean(y[m])), "sd": float(np.std(y[m]))}
                     for sp, m in (("train", tr), ("val", va))}
        else:
            names = ["mild", "moderate+"] if kind == "bin2" else arg
            nstat = {sp: {"n": int(m.sum()), **{names[k]: int((y[m] == k).sum()) for k in range(len(names))}}
                     for sp, m in (("train", tr), ("val", va))}
        log(f"[{key}] {zh}: disease positives {npos}; labelled {json.dumps(nstat)}; implausible excluded {excl}")
        Z, ev = get_feats(us)
        ytr, yva = y[tr].astype(int) if kind != "num" else y[tr], y[va].astype(int) if kind != "num" else y[va]
        outs, info = {}, {}
        # probe
        m, dd, h, cvs, grid = fit_select(kind, Z[tr], ytr, K, dims=PCA_DIMS)
        outs["probe"] = apply(kind, m, dd, Z[va], K)
        info["probe"] = {"pca_dims": dd, "C_or_alpha": h, "train_cv": cvs}
        # (i) majority / mean
        if kind == "num":
            outs["prior"] = np.full(va.sum(), ytr.mean())
        elif kind in ("bin", "bin2"):
            outs["prior"] = np.full(va.sum(), 0.5)          # constant score: AUROC .5, balanced acc .5
        else:
            pr = np.bincount(ytr, minlength=K) / len(ytr)
            outs["prior"] = np.tile(pr, (va.sum(), 1))
        # (ii) OWL disease probability
        p = np.array([fnum(owl.get(c, {}).get(d)) for c in ids])
        lp = logit(np.where(np.isnan(p), np.nanmedian(p[split == "train"]), p))[:, None]
        m2, _, h2, cv2, _ = fit_select(kind, lp[tr], ytr, K)
        outs["owl_prob"] = apply(kind, m2, None, lp[va], K)
        info["owl_prob"] = {"C_or_alpha": h2, "train_cv": cv2, "missing_prob_val": int(np.isnan(p[va]).sum())}
        # (iii) measurement
        if key in meas:
            mv = meas[key]
            has = ~np.isnan(mv)
            mfill = np.where(has, mv, np.nanmedian(mv[split == "train"]))
            outs["meas"] = mfill[va]
            # stack: OLS on [probe train-OOF prediction (chosen dims / alpha), measurement]; val uses the refit probe
            from sklearn.linear_model import LinearRegression
            oof = np.zeros(int(tr.sum()))
            for fa, fb in folds(kind, ytr):
                oof[fb] = make(kind, h).fit(Z[tr][fa, :dd], ytr[fa]).predict(Z[tr][fb, :dd])
            m3 = LinearRegression().fit(np.c_[oof, mfill[tr]], ytr)
            outs["probe+meas"] = m3.predict(np.c_[outs["probe"], mfill[va]])
            h3, cv3 = "stack_ols", [float(x) for x in m3.coef_]
            info["meas"] = {"val_with_measurement": int((has & va).sum()), "train_with_measurement": int((has & tr).sum())}
            info["probe+meas"] = {"model": h3, "coef_probe_meas": cv3}
        res = bootstrap(kind, yva, outs, K, tol)
        deltas = {f"probe-{b_}": paired(res, "probe", b_) for b_ in outs if b_ != "probe"}
        if "probe+meas" in outs:
            deltas["probe+meas-meas"] = paired(res, "probe+meas", "meas")
            # measured-only subset (the measurement baseline is imputed where missing)
            hv = ~np.isnan(meas[key][va])
            if hv.sum() >= 5:
                rs = bootstrap(kind, yva[hv], {k: v[hv] for k, v in outs.items()}, K, tol)
                info["measured_subset"] = {"n": int(hv.sum()), **{k: rs[k] for k in outs},
                                           "probe-meas": paired(rs, "probe", "meas")}
        res.pop("_reps")
        results[key] = {"zh": zh, "disease": d, "field": field, "kind": kind, "units": us, "pca_explained_256": ev,
                        "disease_positives": npos, "n": nstat, "implausible_excluded": excl, "val": res,
                        "deltas": deltas, "info": info, "sec": round(time.time() - t1, 1)}
        log(f"  val: " + "; ".join(f"{k} " + ", ".join(f"{m} {v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]" for m, v in r.items())
                                   for k, r in res.items()))
        log(f"  deltas: " + "; ".join(f"{k} " + ", ".join(f"{m} {v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]" for m, v in r.items())
                                      for k, r in deltas.items()))
        log(f"  chosen: {json.dumps(info.get('probe'))}  ({time.time() - t1:.0f}s)")
        (OUT / "results.json").write_text(json.dumps(results, indent=1, default=float))
    log(f"[{time.strftime('%m-%d %H:%M')}] done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
