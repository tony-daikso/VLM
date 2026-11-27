#!/usr/bin/env python3
"""probe_tokens / adapter_U_gt (2026-11-23): linear probes for hydronephrosis side and fracture vertebral level on the
U_gt adapter tokens written by extract_adapter.py. Train = 5-fold CV for C, val = report only, test never exists here.

reduce (GPU)  PCA fitted on TRAIN rows only (unsupervised), all rows transformed -> <out>/reduced.npz
   res_flat   32 x 3584 flattened (114,688) -> 1024 comps (streamed randomized PCA, 4 power iterations)
   res_mean   mean over the 32 latents (3584) -> 512 (exact covariance PCA)
   res_lat    each latent separately (3584) -> 256, [N, 32, 256] (exact covariance PCA per latent)
   pre_kid    pre-resampler kidney unit rows (45 x 1024 = 46,080) -> 512, [N, 2, 512] (randomized PCA)
   pre_vert   pre-resampler vertebra rows (12 x 1024 = 12,288) -> 512, [N, 10, 512] (randomized PCA)
fit (CPU)     StandardScaler + L2 LogisticRegression (lbfgs), C in CGRID by 5-fold CV on train (pooled unit OOF AUROC,
              the folds of improve/unit_probe.py: official hydronephrosis / fracture folds, crc32 % 5 fallback).
   case-level sets (res_flat, res_mean, res_lat_*): one model per unit (right / left kidney, T8..L5) on the case vector
   unit-level sets (pre_kid, pre_vert): one model per task shared over units + unit one-hot (as the raw probe)
   res_latbest: the latent with the best train-OOF AUROC per task (latent chosen on train only)
   pos-only extras (res_flat, res_mean, pre_*): models trained on positive cases only (3-class side among
              hydronephrosis-positive, per-level among fracture-positive) -> val side exact / top-1
Metrics = improve/unit_probe.py / labels/make_labels.py definitions, evaluated on the raw-probe sets (units with raw OWL
tokens): per-kidney AUROC over all val kidney units, side exact (t_f1 from train OOF, else argmax) on n=305, per-level
AUROC over all val vertebra units, top-1 level hit on n=304; + positive-case-only unit AUROCs. 95% CI = case bootstrap
(1000) on val. The old raw-probe probe_scores.csv is re-scored by the same code first (assert .939/.715/.929/.750).
Outputs hold no case ids and no report text.
usage: python fit_probe.py reduce --feat ../out ; python fit_probe.py fit --feat ../out [--sets ...] [--jobs 6]
"""
import argparse
import csv
import json
import os
import time
import zlib
from pathlib import Path

import numpy as np

M4 = Path("/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL/report_gen/m4")
MW = Path("/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL/mw_exp")
LAB = Path("/media/daikso/Tony/VLM/OWL/report_gen/m4/probe_tokens/labels")
LEVELS = ["T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5"]
CGRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
REF = {"kid_auroc": .9394, "side_exact": .7148, "vert_auroc": .9285, "top1": .750, "side_n": 305, "level_n": 304}


def log(s, f=None):
    s = f"[{time.strftime('%m-%d %H:%M:%S')}] {s}"
    print(s, flush=True)
    if f:
        with open(f, "a") as fh:
            fh.write(s + "\n")


# ============================================================================ reduce (GPU)
def pca_fit_transform(get_rows, fit_rows, all_rows, D, k, dev, chunk=1024, n_iter=4, over=64, seed=0):
    """PCA fitted on fit_rows, applied to all_rows. get_rows(rows) -> float32 tensor [len, D] on dev.
    D <= 4096: exact covariance eigh; else streamed randomized range finder (Halko) with power iterations."""
    import torch
    g = torch.Generator(device=dev).manual_seed(seed)
    chunks = [fit_rows[i:i + chunk] for i in range(0, len(fit_rows), chunk)]
    mu = torch.zeros(D, device=dev, dtype=torch.float64)
    for c in chunks:
        mu += get_rows(c).double().sum(0)
    mu = (mu / len(fit_rows)).float()
    if D <= 4096:
        C = torch.zeros(D, D, device=dev, dtype=torch.float64)
        for c in chunks:
            x = get_rows(c) - mu
            C += (x.T @ x).double()
        ev, V = torch.linalg.eigh(C / (len(fit_rows) - 1))
        comp = V[:, -k:].flip(1).float().T.contiguous()                    # [k, D]
        var = ev[-k:].flip(0).float()
        tot = torch.diagonal(C).sum().float() / (len(fit_rows) - 1)
    else:
        l = k + over
        Om = torch.randn(D, l, device=dev, generator=g)

        def XA(A):                                                         # (X - mu) @ A  -> [n_fit, l]
            return torch.cat([(get_rows(c) - mu) @ A for c in chunks])

        def XtB(Bm):                                                       # (X - mu)^T @ Bm -> [D, l]
            out, o = torch.zeros(D, Bm.shape[1], device=dev), 0
            for c in chunks:
                out += (get_rows(c) - mu).T @ Bm[o:o + len(c)]
                o += len(c)
            return out
        Q = torch.linalg.qr(XA(Om))[0]
        for _ in range(n_iter):
            Z = torch.linalg.qr(XtB(Q))[0]
            Q = torch.linalg.qr(XA(Z))[0]
        Bt = XtB(Q)                                                        # [D, l] = (Q^T Xc)^T
        ev, W = torch.linalg.eigh((Bt.T @ Bt).double())                    # B B^T = W diag(s^2) W^T
        ev, W = ev.flip(0)[:k].float().clamp_min(1e-12), W.flip(1)[:, :k].float()
        comp = ((Bt @ W) / ev.sqrt()[None]).T.contiguous()                 # [k, D] right singular vectors
        var = ev / (len(fit_rows) - 1)
        tot = torch.zeros((), device=dev, dtype=torch.float64)
        for c in chunks:
            tot += ((get_rows(c) - mu) ** 2).double().sum()
        tot = tot.float() / (len(fit_rows) - 1)
    out = np.zeros((len(all_rows), k), np.float32)
    for i in range(0, len(all_rows), chunk):
        out[i:i + chunk] = ((get_rows(all_rows[i:i + chunk]) - mu) @ comp.T).cpu().numpy()
    return out, float(var.sum() / tot)


def cmd_reduce(a):
    import torch
    torch.set_num_threads(4)
    feat = Path(a.feat)
    dev = torch.device("cuda")
    idx = np.load(feat / "index.npz")
    split, km, vm = idx["split"], idx["kid_mask"].any(-1), idx["vert_mask"].any(-1)
    tr = np.where(split == "train")[0]
    N = len(split)
    t_load = time.time()
    # whole arrays into RAM with one sequential read each (~13.4 GB): random memmap gathers on the HDD ran at ~1 MB/s
    RES = np.load(feat / "res.npy")
    PK = np.load(feat / "pre_kid.npy")
    PV = np.load(feat / "pre_vert.npy")
    log(f"loaded features into RAM ({time.time() - t_load:.0f}s)", feat / "reduce.log")
    logf = feat / "reduce.log"
    k_flat, k_mean, k_lat, k_pre = a.k_flat, 512, 256, 512
    if N < 200:                                                            # dry-run: tiny ranks
        k_flat = k_mean = k_lat = k_pre = 4
    out, ev = {}, {}
    t0 = time.time()

    def T(x):
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(dev)
    allr = np.arange(N)
    out["res_flat"], ev["res_flat"] = pca_fit_transform(lambda r: T(RES[r].reshape(len(r), -1)), tr, allr,
                                                        32 * 3584, k_flat, dev)
    log(f"res_flat PCA {k_flat}: explained {ev['res_flat']:.3f} ({time.time() - t0:.0f}s)", logf)
    out["res_mean"], ev["res_mean"] = pca_fit_transform(lambda r: T(RES[r].astype(np.float32).mean(1)), tr, allr,
                                                        3584, k_mean, dev)
    log(f"res_mean PCA {k_mean}: explained {ev['res_mean']:.3f} ({time.time() - t0:.0f}s)", logf)
    lat = np.zeros((N, 32, k_lat), np.float32)
    ev["res_lat"] = []
    for j in range(32):
        lat[:, j], e = pca_fit_transform(lambda r, j=j: T(RES[r, j]), tr, allr, 3584, k_lat, dev)
        ev["res_lat"].append(round(e, 4))
    out["res_lat"] = lat
    log(f"res_lat PCA {k_lat} x32: explained median {np.median(ev['res_lat']):.3f} ({time.time() - t0:.0f}s)", logf)
    for nm, P, M, nU, D in (("pre_kid", PK, km, 2, 45 * 1024), ("pre_vert", PV, vm, 10, 12 * 1024)):
        rows = np.argwhere(M)                                             # present units (raw-probe token mask)
        rtr = rows[split[rows[:, 0]] == "train"]
        if len(rtr) > a.pca_fit_max:
            rtr = rtr[np.random.default_rng(0).choice(len(rtr), a.pca_fit_max, replace=False)]
            rtr = rtr[np.lexsort((rtr[:, 1], rtr[:, 0]))]

        def get(r, P=P):
            return T(P[r[:, 0], r[:, 1]].reshape(len(r), -1))
        z, ev[nm] = pca_fit_transform(get, rtr, rows, D, k_pre, dev)
        full = np.full((N, nU, k_pre), np.nan, np.float32)
        full[rows[:, 0], rows[:, 1]] = z
        out[nm] = full
        log(f"{nm} PCA {k_pre} on {len(rtr)} train rows: explained {ev[nm]:.3f} ({time.time() - t0:.0f}s)", logf)
    np.savez(feat / "reduced.npz", **out)
    (feat / "reduce_info.json").write_text(json.dumps({"explained_var": ev, "seconds": round(time.time() - t0, 1),
                                                       "k": [k_flat, k_mean, k_lat, k_pre]}, indent=1))


# ============================================================================ labels / folds / metrics
def load_labels(ids):
    import pandas as pd
    hy = pd.read_parquet(LAB / "hydronephrosis_side.parquet").set_index("case_id").loc[ids]
    fx = pd.read_parquet(LAB / "fracture_level.parquet").set_index("case_id").loc[ids]
    assert hy["in_raw_probe"].all() and fx["in_raw_probe"].all()

    def f(s):
        return s.astype("float64").to_numpy()
    UK = np.stack([f(hy["kid_right"]), f(hy["kid_left"])], 1)
    UV = np.stack([f(fx[lv]) for lv in LEVELS], 1)
    yc = np.stack([f(hy["hy_case"]), f(fx["fx_case"])], 1)
    return UK, UV, yc, hy["side_eval"].to_numpy(bool), fx["level_eval"].to_numpy(bool)


def folds(ids, split):
    """= improve/unit_probe.py folds()"""
    f_hy, f_fx = {}, {}
    for r in csv.DictReader(open(MW / "outputs_final/region_units/hydronephrosis/out/oof_train.csv")):
        f_hy[r["study_id"]] = int(r["fold"])
    for r in csv.DictReader(open(MW / "outputs_fracture/spine_ft/in/labels.csv")):
        if r["split"] == "train":
            f_fx[r["study_id"]] = int(r["fold"])
    fh = np.array([f_hy.get(c, zlib.crc32(c.encode()) % 5) if s == "train" else -1 for c, s in zip(ids, split)])
    ff = np.array([f_fx.get(c, zlib.crc32(c.encode()) % 5) if s == "train" else -1 for c, s in zip(ids, split)])
    return fh, ff


def auroc(y, s):
    from scipy.stats import rankdata
    y, s = np.asarray(y, float), np.asarray(s, float)
    ok = ~np.isnan(y) & ~np.isnan(s)
    y, s = y[ok], s[ok]
    if len(y) == 0 or y.min() == y.max():
        return float("nan")
    r = rankdata(s)
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def f1_threshold(y, s):
    ok = ~np.isnan(y) & ~np.isnan(s)
    y, s = y[ok], s[ok]
    best = (0, 0.5)
    for t in np.unique(np.round(s, 2)):
        p = s >= t
        tp = (p & (y == 1)).sum()
        f1 = 2 * tp / max(p.sum() + (y == 1).sum(), 1)
        if f1 > best[0]:
            best = (f1, float(t))
    return best[1]


class Evaluator:
    """val metrics with the raw-probe definitions; sk / sv must be nan where the raw probe had no unit tokens."""

    def __init__(self, UK, UV, yc, level_eval, va, km, vm, n_boot=1000):
        self.UK, self.UV, self.yc, self.km, self.vm = UK, UV, yc, km, vm
        self.va = np.where(va)[0]
        self.side_idx = np.where(va & (yc[:, 0] == 1) & ~np.isnan(UK).any(1) & km.all(1))[0]
        self.lev_idx = np.where(va & level_eval & vm.any(1))[0]
        rng = np.random.default_rng(20261123)
        self.boot = [rng.integers(0, len(self.va), len(self.va)) for _ in range(n_boot)]

    def point(self, sk, sv, tk, side_pred=None, top1_pred=None, cases=None):
        """cases: val case indices (bootstrap resample, with repeats) -> dict of metrics."""
        c = self.va if cases is None else cases
        UK, UV = self.UK, self.UV
        skm, svm = np.where(self.km, sk, np.nan), np.where(self.vm, sv, np.nan)
        side_set = np.isin(c, self.side_idx)
        lev_set = np.isin(c, self.lev_idx)
        si, li = c[side_set], c[lev_set]
        m = {"kid_auroc": auroc(UK[c].ravel(), skm[c].ravel()), "vert_auroc": auroc(UV[c].ravel(), svm[c].ravel())}
        if side_pred is None:
            p = skm[si] >= tk
            arg = np.stack([skm[si, 0] >= skm[si, 1], skm[si, 1] > skm[si, 0]], 1)
            p = np.where(p.any(1, keepdims=True), p, arg)
        else:
            p = side_pred[si]
        m["side_exact"] = float(np.mean((p == (UK[si] == 1)).all(1))) if len(si) else float("nan")
        if top1_pred is None:
            t = np.nanargmax(np.where(np.isnan(svm[li]), -np.inf, svm[li]), 1)
        else:
            t = top1_pred[li]
        m["top1"] = float(np.mean(UV[li, t] == 1)) if len(li) else float("nan")
        m["kid_auroc_pos"] = auroc(UK[si].ravel(), skm[si].ravel())        # within hydronephrosis-positive cases
        # within fracture-positive cases: labelled negatives exist only in fracture-negative cases, so levels not named
        # positive in a positive case are taken as negative here (approximation; top-1 is the clean localisation metric)
        m["vert_auroc_pos"] = auroc(np.nan_to_num(UV[li], nan=0).ravel(), svm[li].ravel())
        m["side_n"], m["level_n"] = int(len(si)), int(len(li))
        return m

    def full(self, sk, sv, tk, side_pred=None, top1_pred=None):
        m = self.point(sk, sv, tk, side_pred, top1_pred)
        bs = [self.point(sk, sv, tk, side_pred, top1_pred, self.va[b]) for b in self.boot]
        out = {}
        for k, v in m.items():
            if k.endswith("_n"):
                out[k] = v
                continue
            arr = np.array([b[k] for b in bs], float)
            arr = arr[~np.isnan(arr)]
            out[k] = [round(v, 4), round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)] \
                if len(arr) else [round(v, 4), None, None]
        return out


# ============================================================================ fitting (CPU)
def _fit_pred(Xf, yf, Xp, C, multi=False):
    import warnings
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xf)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = LogisticRegression(C=C, max_iter=3000, tol=1e-4).fit(sc.transform(Xf), yf)
    p = m.predict_proba(sc.transform(Xp))
    return p if multi else p[:, 1]


def _rows_X(F, rows, nU, shared):
    if shared:
        return np.concatenate([F[rows[:, 0], rows[:, 1]], np.eye(nU, dtype=np.float32)[rows[:, 1]]], 1)
    return F[rows[:, 0]]


def _job(F, Y, P, fit_case, prd_case, C, u, shared):
    """one fit: train rows = present & labelled units of fit_case cases, predict present units of prd_case cases
    (u = unit index for case-level per-unit models, None = shared model). Module level so joblib memmaps F."""
    nU = Y.shape[1]
    fit = np.argwhere(P & ~np.isnan(Y) & fit_case[:, None])
    prd = np.argwhere(P & prd_case[:, None])
    if u is not None:
        fit, prd = fit[fit[:, 1] == u], prd[prd[:, 1] == u]
    yf = Y[fit[:, 0], fit[:, 1]]
    if len(prd) == 0 or len(np.unique(yf)) < 2:
        return C, prd, np.full(len(prd), np.nan)
    return C, prd, _fit_pred(_rows_X(F, fit, nU, shared), yf, _rows_X(F, prd, nU, shared), C)


def unit_task(F, Y, P, fold, tr, va, shared, jobs, Cs=CGRID):
    """F: [N, k] (case-level, one model per unit) or [N, nU, k] (shared + unit one-hot). Y [N, nU] (nan unknown);
    P [N, nU] present mask. -> (scores [N, nU]: train OOF at the best C / val refit on all train, best C, CV AUROC)."""
    from joblib import Parallel, delayed
    N, nU = Y.shape
    groups = [None] if shared else list(range(nU))
    jl = [(tr & (fold != k), tr & (fold == k), C, u) for C in Cs for k in range(5) for u in groups]
    res = Parallel(n_jobs=jobs)(delayed(_job)(F, Y, P, f, p, C, u, shared) for f, p, C, u in jl)
    oof = {C: np.full((N, nU), np.nan) for C in Cs}
    for C, prd, p in res:
        oof[C][prd[:, 0], prd[:, 1]] = p
    trm = tr[:, None] & P
    cv = {C: auroc(Y[trm], oof[C][trm]) for C in Cs}
    bestC = max(Cs, key=lambda C: -1 if np.isnan(cv[C]) else cv[C])
    sc = np.where(tr[:, None], oof[bestC], np.nan)
    for _, prd, p in Parallel(n_jobs=jobs)(delayed(_job)(F, Y, P, tr, va, bestC, u, shared) for u in groups):
        sc[prd[:, 0], prd[:, 1]] = p
    return sc, bestC, cv


def _side_job(X, cls, fit, prd, C):
    labs = np.array(sorted(set(cls[fit])))
    return labs[_fit_pred(X[fit], cls[fit], X[prd], C, multi=True).argmax(1)]


def pos_side(F, UK, yc, km, fh, tr, va, jobs):
    """3-class side (1 R, 2 L, 3 bilateral) on hydronephrosis-positive cases with both sides known and present.
    F [N, k] or [N, 2, k] (unit set: right | left concatenated). -> side_pred [N, 2] bool (val rows), info."""
    from joblib import Parallel, delayed
    N = len(UK)
    X = F.reshape(N, -1)
    sset = (yc[:, 0] == 1) & ~np.isnan(UK).any(1) & km.all(1)
    cls = np.where(np.isnan(UK).any(1), -1, (UK[:, 0] == 1) * 1 + (UK[:, 1] == 1) * 2).astype(int)
    jl = [(C, k) for C in CGRID for k in range(5)]
    out = Parallel(n_jobs=jobs)(delayed(_side_job)(X, cls, np.where(sset & tr & (fh != k))[0],
                                                   np.where(sset & tr & (fh == k))[0], C) for C, k in jl)
    acc = {C: [] for C in CGRID}
    for (C, k), pr in zip(jl, out):
        acc[C] += list(pr == cls[np.where(sset & tr & (fh == k))[0]])
    acc = {C: float(np.mean(v)) for C, v in acc.items()}
    bestC = max(CGRID, key=lambda C: acc[C])
    p = np.where(va & sset)[0]
    c = _side_job(X, cls, np.where(sset & tr)[0], p, bestC)
    sp = np.zeros((N, 2), bool)
    sp[p] = np.stack([(c & 1) > 0, (c & 2) > 0], 1)
    return sp, {"side_C": bestC, "side_cv_exact": acc}


def pos_level(F, UV, level_eval, vm, ff, tr, va, shared, jobs):
    """per-level models trained on fracture-positive cases with >=1 positive level only -> top-1 index [N], info."""
    lset = level_eval & vm.any(1)
    sv, C, cv = unit_task(F, np.where(lset[:, None], np.nan_to_num(UV, nan=0), np.nan),   # unnamed level = 0 vm & lset[:, None], ff, tr & lset, va & lset,
                          shared, jobs)
    return np.nanargmax(np.where(np.isnan(sv), -np.inf, sv), 1), {"level_C": C, "level_cv_auroc": cv}


def cmd_fit(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    feat = Path(a.feat)
    logf = feat / "fit.log"
    t0 = time.time()
    meta = np.load(M4 / "improve/probe/meta.npz")
    if a.ref_only:                                                         # metric-code check on the full case set
        sel, km, vm = np.arange(len(meta["ids"])), meta["kid_mask"].any(-1), meta["vert_mask"].any(-1)
    else:
        idx = np.load(feat / "index.npz")
        sel = idx["sel"]
        km, vm = idx["kid_mask"].any(-1), idx["vert_mask"].any(-1)
        assert len(sel) == len(meta["ids"]), "fit needs the full extraction (dry-runs: --ref-only)"
    ids, split = meta["ids"][sel], meta["split"][sel]
    assert set(split) <= {"train", "val"}
    UK, UV, yc, side_eval, level_eval = load_labels(ids)
    fh, ff = folds(ids, split)
    tr, va = split == "train", split == "val"
    ev = Evaluator(UK, UV, yc, level_eval, va, km, vm, n_boot=a.boot)
    log(f"fit: {tr.sum()} train / {va.sum()} val cases; val side n={len(ev.side_idx)}, level n={len(ev.lev_idx)}", logf)
    results = {}
    # ---- reference: the raw-OWL-unit probe scores re-scored with this code
    if True:
        import pandas as pd
        ps = pd.read_csv(M4 / "improve/probe/probe_scores.csv").set_index("case_id").loc[ids]
        sk, sv = ps[["kid_right", "kid_left"]].to_numpy(float), ps[LEVELS].to_numpy(float)
        tk = f1_threshold(UK[tr].ravel(), sk[tr].ravel())
        r = ev.full(sk, sv, tk)
        for key in ("kid_auroc", "side_exact", "vert_auroc", "top1"):
            assert abs(r[key][0] - REF[key]) < 6e-4, (key, r[key][0])
        assert r["side_n"] == REF["side_n"] and r["level_n"] == REF["level_n"]
        r.update(t_kidney=tk)
        results["raw_owl_ref"] = r
        log(f"raw_owl_ref re-scored OK: {json.dumps(r)}", logf)
    if a.ref_only:
        (feat / "ref_check.json").write_text(json.dumps(results, indent=1))
        return
    Z = np.load(feat / "reduced.npz")
    sets = a.sets.split(",")
    for nm in sets:
        if nm == "res_latbest":
            continue
        t1 = time.time()
        if nm.startswith("pre_"):
            Fk, Fv, shared = Z["pre_kid"], Z["pre_vert"], True
        else:
            Fk = Fv = Z[nm]
            shared = False
        sk, Ck, cvk = unit_task(Fk, UK, km, fh, tr, va, shared, a.jobs)
        sv, Cv, cvv = unit_task(Fv, UV, vm, ff, tr, va, shared, a.jobs)
        tk = f1_threshold(UK[tr].ravel(), sk[tr].ravel())
        r = ev.full(sk, sv, tk)
        r.update(C_kidney=Ck, C_vertebra=Cv, cv_kidney=cvk, cv_vertebra=cvv, t_kidney=tk)
        if nm in ("res_flat", "res_mean", "pre_kid") and not a.no_pos_only:
            sp, i1 = pos_side(Fk, UK, yc, km, fh, tr, va, a.jobs)
            t1p, i2 = pos_level(Fv, UV, level_eval, vm, ff, tr, va, shared, a.jobs)
            po = ev.full(sk, sv, tk, side_pred=sp, top1_pred=t1p)
            r["pos_only_models"] = {"side_exact": po["side_exact"], "top1": po["top1"], **i1, **i2}
        r["seconds"] = round(time.time() - t1, 1)
        results[nm if nm != "pre_kid" else "pre_unit"] = r
        log(f"{nm}: {json.dumps({k: r[k] for k in ('kid_auroc', 'side_exact', 'vert_auroc', 'top1', 'kid_auroc_pos', 'vert_auroc_pos')})} "
            f"C {Ck}/{Cv} ({r['seconds']}s)", logf)
        (feat / "probe_results.json").write_text(json.dumps(results, indent=1))
    if "res_latbest" in sets:
        t1 = time.time()
        L = Z["res_lat"]
        per = {"kidney": [], "vertebra": []}
        best = {}
        for task, Y, P, fold in (("kidney", UK, km, fh), ("vertebra", UV, vm, ff)):
            for j in range(L.shape[1]):
                s, C, cv = unit_task(L[:, j], Y, P, fold, tr, va, False, a.jobs)
                per[task].append(max(v for v in cv.values() if not np.isnan(v)))
                if task not in best or per[task][-1] > best[task][0]:
                    best[task] = (per[task][-1], j, s, C)
                log(f"  latent {j} {task}: train OOF AUROC {per[task][-1]:.4f}", logf)
        sk, sv = best["kidney"][2], best["vertebra"][2]
        tk = f1_threshold(UK[tr].ravel(), sk[tr].ravel())
        r = ev.full(sk, sv, tk)
        r.update(latent_kidney=best["kidney"][1], latent_vertebra=best["vertebra"][1], C_kidney=best["kidney"][3],
                 C_vertebra=best["vertebra"][3], t_kidney=tk, train_oof_auroc_per_latent=per,
                 seconds=round(time.time() - t1, 1))
        results["res_latbest"] = r
        log(f"res_latbest: latent {best['kidney'][1]}/{best['vertebra'][1]} "
            f"{json.dumps({k: r[k] for k in ('kid_auroc', 'side_exact', 'vert_auroc', 'top1')})}", logf)
    results["_info"] = {"seconds": round(time.time() - t0, 1), "boot": a.boot, "C_grid": CGRID,
                        "val_side_n": int(len(ev.side_idx)), "val_level_n": int(len(ev.lev_idx))}
    (feat / "probe_results.json").write_text(json.dumps(results, indent=1))
    log(f"done in {time.time() - t0:.0f}s", logf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["reduce", "fit"])
    ap.add_argument("--feat", required=True)
    ap.add_argument("--k-flat", type=int, default=1024)
    ap.add_argument("--pca-fit-max", type=int, default=40000)
    ap.add_argument("--sets", default="res_flat,res_mean,pre_kid,res_latbest")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--no-pos-only", action="store_true")
    ap.add_argument("--ref-only", action="store_true", help="only re-score the raw-probe reference (metric-code check)")
    a = ap.parse_args()
    {"reduce": cmd_reduce, "fit": cmd_fit}[a.cmd](a)


if __name__ == "__main__":
    main()
