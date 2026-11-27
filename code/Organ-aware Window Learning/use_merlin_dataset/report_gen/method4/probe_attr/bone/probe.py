#!/usr/bin/env python3
"""Bone attribute probe, step 3 (CT-rate CPU): do frozen OWL bone-unit tokens carry fracture attributes beyond
presence?  Fracture-positive cases only (reference labels, OWL binarisation).

Tasks (labels from labels_disease14 fracture.detail, see build_labels.py)
  sites   : multi-label rib / vertebra / pelvis (pelvis|sacrum) / other (hip_femur|other); one-vs-rest
  acute   : any acute (yes|mixed) vs old only (no); not_stated excluded
  acute3  : yes / mixed / no (multinomial)
  vc_vert : vertebral compression yes vs no among cases whose sites include vertebra (main definition)
  vc_all  : vertebral compression yes vs no among all fracture positives (= the evaluation-table field)
Features (all from the one-pass cache bone_tok.npz; missing tokens = 0, pooled over present units only)
  pool : per group (bone3, rib3, vert15, rib15, ru_pelvis_fx) masked mean & max over units per token type + lumbar_spine
  unit : every bone token concatenated (463 x 448)
  vert : vertebra-only units (vert15 + bone3 T8-L5 + lumbar_spine), vc tasks only
Model: StandardScaler -> PCA(whiten, fit on train folds only) -> L2 logistic (class_weight balanced).
       Feature set, PCA dim and C chosen by 5-fold stratified CV AUROC on TRAIN only; refit on all train; val once.
Baselines: prior (majority), OWL fracture probability (method-4 cue; LR on its logit), age+sex; and emb + cue prob.
Val metrics with 2000x case bootstrap 95% CI; paired bootstrap delta AUROC (emb - cue prob).
Writes <out>/results.json, results.md (aggregates only, no ids).
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SITES = ["rib", "vertebra", "pelvis", "other"]
VERT = ["T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5"]
CS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]
PCS = [16, 64, 256, 512]
NB = 2000

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=".")
ap.add_argument("--tasks", default="acute,acute3,vc_vert,vc_all,sites")
a = ap.parse_args()
D = Path(a.dir)
t_start = time.time()

z = np.load(D / "bone_tok.npz")
tok, msk, cid = z["tok"], z["mask"], list(z["case_id"])
meta = list(csv.DictReader(open(D / "tok_meta_bone.csv")))
lab = {r["case_id"]: r for r in csv.DictReader(open(D / "labels_bone.csv"))}
rows = [lab[c] for c in cid]
split = np.array([r["split"] for r in rows])
print("cache", tok.shape, "train", (split == "train").sum(), "val", (split == "val").sum(), flush=True)


def build_features():
    X = tok.astype(np.float32) * msk[..., None]
    feats = {"unit": X.reshape(len(X), -1)}
    pool = []
    for g in ("bone3", "rib3", "vert15", "rib15", "ru_pelvis_fx"):
        types = {}
        for j, r in enumerate(meta):
            if r["group"] == g:
                types.setdefault((r["region"], r["window"], r["pool"]), []).append(j)
        for _, js in sorted(types.items()):
            js = np.array(js)
            m = msk[:, js]
            v = X[:, js]
            cnt = np.maximum(m.sum(1, keepdims=True), 1)
            pool.append(v.sum(1) / cnt)
            vm = np.where(m[..., None], v, -np.inf).max(1)
            pool.append(np.where(np.isfinite(vm), vm, 0))
    lum = [j for j, r in enumerate(meta) if r["group"] == "organ3"]
    pool.append(X[:, lum].reshape(len(X), -1))
    feats["pool"] = np.concatenate(pool, 1)
    vj = [j for j, r in enumerate(meta) if r["group"] == "vert15" or (r["group"] == "bone3" and r["unit"] in VERT)
          or r["group"] == "organ3"]
    feats["vert"] = X[:, vj].reshape(len(X), -1)
    return feats


FE = build_features()
print({k: v.shape for k, v in FE.items()}, f"{time.time() - t_start:.0f}s", flush=True)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


fxp = np.array([float(r["fx_prob"]) if r["fx_prob"] else np.nan for r in rows])
fxp = np.where(np.isnan(fxp), np.nanmedian(fxp[split == "train"]), fxp)
age = np.array([float(r["age"]) if r["age"] else np.nan for r in rows])
age = np.where(np.isnan(age), np.nanmedian(age[split == "train"]), age)
CUE = logit(fxp)[:, None]
DEMO = np.stack([age, np.array([float(r["female"]) for r in rows])], 1)


def task_labels(t):
    """-> (sel bool[N], Y) Y int[n] (binary / multiclass) or int[n,4] (sites)."""
    if t == "sites":
        return np.ones(len(rows), bool), np.array([[int(r["site_" + s]) for s in SITES] for r in rows])
    if t in ("acute", "acute3"):
        sel = np.array([r["acute"] in ("yes", "mixed", "no") for r in rows])
        if t == "acute":
            return sel, np.array([int(r["acute"] in ("yes", "mixed")) for r in rows])[sel]
        return sel, np.array([{"no": 0, "yes": 1, "mixed": 2}[r["acute"]] for r in rows if r["acute"] in
                              ("yes", "mixed", "no")])
    sel = np.array([r["vc"] in ("yes", "no") for r in rows])
    if t == "vc_vert":
        sel &= np.array([r["site_vertebra"] == "1" for r in rows])
    return sel, np.array([int(r["vc"] == "yes") for r in rows])[sel]


def auc(y, s, multi):
    if multi == "sites":
        return float(np.mean([roc_auc_score(y[:, k], s[:, k]) for k in range(y.shape[1])]))
    if multi == "mc":
        return float(roc_auc_score(y, s, multi_class="ovr", average="macro", labels=np.arange(s.shape[1])))
    return float(roc_auc_score(y, s))


def lr_fit(X, y, C):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(X, y)


def lr_score(m, X, kind):
    p = m.predict_proba(X)
    return p[:, 1] if kind == "bin" else p


class Emb:
    """scaler -> PCA(whiten) -> LR (one LR per column for sites)."""

    def __init__(self, nc, C, kind, extra=None):
        self.nc, self.C, self.kind, self.extra = nc, C, kind, extra

    def fit(self, X, y, E=None, pre=None):
        if pre is None:
            self.sc = StandardScaler().fit(X)
            self.pca = PCA(n_components=self.nc, whiten=True, svd_solver="randomized", random_state=0).fit(
                self.sc.transform(X))
            Z = self.pca.transform(self.sc.transform(X))
        else:
            self.sc, self.pca, Z = pre
            Z = Z[:, :self.nc]
        Z = self._add(Z, E, fit=True)
        self.m = [lr_fit(Z, y[:, k], self.C) for k in range(y.shape[1])] if self.kind == "sites" else lr_fit(Z, y, self.C)
        return self

    def _add(self, Z, E, fit=False):
        if E is None:
            return Z
        if fit:
            self.esc = StandardScaler().fit(E)
        return np.concatenate([Z, self.esc.transform(E)], 1)

    def score(self, X, E=None):
        Z = self.pca.transform(self.sc.transform(X))[:, :self.nc] if self.pca.n_components_ >= self.nc else None
        Z = self._add(Z, E)
        if self.kind == "sites":
            return np.stack([m.predict_proba(Z)[:, 1] for m in self.m], 1)
        return lr_score(self.m, Z, self.kind)


def boot(y, s_list, metric, seed=0):
    """case bootstrap on val -> list of (lo, hi) per score + paired delta s_list[0]-s_list[1]."""
    rng = np.random.default_rng(seed)
    n = len(y)
    out = [[] for _ in s_list]
    delta = []
    for _ in range(NB):
        i = rng.integers(0, n, n)
        try:
            v = [metric(y[i], s[i]) for s in s_list]
        except ValueError:
            continue
        for k, x in enumerate(v):
            out[k].append(x)
        delta.append(v[0] - v[1])
    ci = [(float(np.percentile(o, 2.5)), float(np.percentile(o, 97.5))) for o in out]
    return ci, (float(np.percentile(delta, 2.5)), float(np.percentile(delta, 97.5)))


def run(t):
    sel, Y = task_labels(t)
    kind = "sites" if t == "sites" else ("mc" if t == "acute3" else "bin")
    tr, va = (split == "train")[sel], (split == "val")[sel]
    ytr, yva = Y[tr], Y[va]
    featsets = ["pool", "unit"] + (["vert"] if t.startswith("vc") else [])
    strat = ytr[:, 1] * 2 + ytr[:, 0] if kind == "sites" else ytr
    skf = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(ytr)), strat))
    cv = {}
    for fs in featsets:
        X = FE[fs][sel][tr]
        oof = {(nc, C): np.zeros((len(ytr),) + (() if kind == "bin" else (Y.shape[1] if kind == "sites" else 3,)))
               for nc in PCS for C in CS}
        for f_tr, f_va in skf:
            sc = StandardScaler().fit(X[f_tr])
            ncmax = min(max(PCS), len(f_tr) - 1)
            pca = PCA(n_components=ncmax, whiten=True, svd_solver="randomized", random_state=0).fit(sc.transform(X[f_tr]))
            Ztr, Zva = pca.transform(sc.transform(X[f_tr])), pca.transform(sc.transform(X[f_va]))
            for nc in PCS:
                for C in CS:
                    if kind == "sites":
                        oof[(nc, C)][f_va] = np.stack([lr_fit(Ztr[:, :nc], ytr[f_tr, k], C).predict_proba(
                            Zva[:, :nc])[:, 1] for k in range(Y.shape[1])], 1)
                    else:
                        oof[(nc, C)][f_va] = lr_score(lr_fit(Ztr[:, :nc], ytr[f_tr], C), Zva[:, :nc], kind)
        for k, s in oof.items():
            cv[(fs,) + k] = auc(ytr, s, kind)
        print(t, fs, "best cv", max((v, k) for k, v in cv.items() if k[0] == fs), f"{time.time() - t_start:.0f}s",
              flush=True)
    best = max(cv, key=cv.get)
    fs, nc, C = best
    Xtr, Xva = FE[fs][sel][tr], FE[fs][sel][va]
    emb = Emb(nc, C, kind).fit(Xtr, ytr)
    s_emb = emb.score(Xva)
    embp = Emb(nc, C, kind).fit(Xtr, ytr, E=CUE[sel][tr])
    s_embp = embp.score(Xva, E=CUE[sel][va])

    def base(E):
        Etr, Eva = E[sel][tr], E[sel][va]
        sc = StandardScaler().fit(Etr)
        if kind == "sites":
            return np.stack([lr_fit(sc.transform(Etr), ytr[:, k], 1.0).predict_proba(sc.transform(Eva))[:, 1]
                             for k in range(Y.shape[1])], 1)
        return lr_score(lr_fit(sc.transform(Etr), ytr, 1.0), sc.transform(Eva), kind)

    s_cue, s_demo = base(CUE), base(DEMO)
    mA = lambda y, s: auc(y, s, kind)
    if kind == "bin":
        mB = lambda y, s: balanced_accuracy_score(y, (s >= 0.5).astype(int))
        bname = "bal_acc"
    elif kind == "mc":
        mB = lambda y, s: float(np.mean(y == s.argmax(1)))
        bname = "acc"
    else:
        mB = lambda y, s: float(np.mean([balanced_accuracy_score(y[:, k], (s[:, k] >= 0.5).astype(int))
                                         for k in range(y.shape[1])]))
        bname = "mean_bal_acc"
    S = {"emb": s_emb, "cue_prob": s_cue, "emb+cue": s_embp, "age_sex": s_demo}
    res = {"task": t, "n_train": cnt(ytr, kind), "n_val": cnt(yva, kind), "chosen": {"feat": fs, "pca": nc, "C": C,
           "cv_auc_train": round(cv[best], 4)}, "metric_b": bname, "scores": {}}
    for nm, s in S.items():
        ciA, dA = boot(yva, [s, s_cue], mA)
        ciB, _ = boot(yva, [s, s_cue], mB)
        res["scores"][nm] = {"auc": round(mA(yva, s), 4), "auc_ci": [round(x, 4) for x in ciA[0]],
                             bname: round(mB(yva, s), 4), bname + "_ci": [round(x, 4) for x in ciB[0]],
                             "d_auc_vs_cue_ci": [round(x, 4) for x in dA]}
    # prior / majority
    if kind == "bin":
        res["scores"]["prior"] = {"auc": 0.5, bname: 0.5, "majority_acc": round(float(max(yva.mean(), 1 - yva.mean())), 4)}
    elif kind == "mc":
        maj = np.bincount(ytr).argmax()
        res["scores"]["prior"] = {"auc": 0.5, bname: round(float(np.mean(yva == maj)), 4)}
    else:
        res["scores"]["prior"] = {"auc": 0.5, bname: 0.5}
        res["per_site"] = {s: {nm: round(float(roc_auc_score(yva[:, k], S[nm][:, k])), 4) for nm in S}
                           for k, s in enumerate(SITES)}
        for k, s in enumerate(SITES):
            ci, d = boot(yva[:, k], [S["emb"][:, k], S["cue_prob"][:, k]], roc_auc_score)
            res["per_site"][s]["emb_ci"] = [round(x, 4) for x in ci[0]]
            res["per_site"][s]["d_vs_cue_ci"] = [round(x, 4) for x in d]
        # exact-match accuracy of the 4-site set
        maj = np.unique(ytr, axis=0, return_counts=True)
        mode = maj[0][maj[1].argmax()]
        res["exact_match"] = {nm: round(float(((S[nm] >= .5).astype(int) == yva).all(1).mean()), 4) for nm in S}
        res["exact_match"]["prior_mode"] = round(float((yva == mode).all(1).mean()), 4)
    print(json.dumps(res), flush=True)
    return res


def cnt(y, kind):
    if kind == "sites":
        return {s: int(y[:, k].sum()) for k, s in enumerate(SITES)} | {"n": int(len(y))}
    return {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}


out = []
for t in a.tasks.split(","):
    out.append(run(t))
    json.dump(out, open(D / "results.json", "w"), indent=1)
print(f"total {time.time() - t_start:.0f}s")
