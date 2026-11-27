#!/usr/bin/env python3
"""probe_tokens / P_gt: linear probes for hydronephrosis side and fracture level on one feature source.

Rows = (case, unit) with a known unit label (labels/*.parquet, same definitions as improve/unit_probe.py); one model per
task shared over units + unit one-hot (as the old raw-OWL probe). StandardScaler -> PCA(--pca) if D > --pca ->
LogisticRegression; C by 5-fold case-grouped CV on train (pooled OOF unit AUROC); refit on all train; val = report only.
Side rule (old probe): kidneys with score >= t_f1 (F1-optimal on train OOF unit scores), else argmax.
Level: top-1 = argmax over T8..L5 hits a labelled positive level.
Protocols: full = all train (in_raw_probe) / all val cases; sub = the step-(c) subset (positives + sampled negatives;
F1 threshold weights sampled negatives by 1 / sampling rate). Side exact on the 305 val cases of the old probe
(side_eval and both OWL kidney scores present), level top-1 on the 304 level_eval val cases. Bootstrap (cases) 95% CI.
The OWL raw-unit reference (improve/probe/probe_scores.csv) is re-scored on the same protocol rows.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

LEVELS = ["T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5"]
CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]


def auroc(y, s):
    ok = ~np.isnan(y) & ~np.isnan(s)
    y, s = y[ok], s[ok]
    n1 = y.sum()
    if n1 == 0 or n1 == len(y):
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def f1_threshold(y, s, w):
    ok = ~np.isnan(y) & ~np.isnan(s)
    y, s, w = y[ok], s[ok], w[ok]
    best = (0, 0.5)
    for t in np.unique(np.round(s, 2)):
        p = s >= t
        tp = (w * (p & (y == 1))).sum()
        f1 = 2 * tp / max((w * p).sum() + (w * (y == 1)).sum(), 1e-9)
        if f1 > best[0]:
            best = (f1, float(t))
    return best[1]


def labels(cases, lab_dir):
    hy = pd.read_parquet(Path(lab_dir) / "hydronephrosis_side.parquet").set_index("case_id")
    fx = pd.read_parquet(Path(lab_dir) / "fracture_level.parquet").set_index("case_id")
    ids = cases["ids"]
    hy, fx = hy.loc[ids], fx.loc[ids]
    UK = hy[["kid_right", "kid_left"]].astype("float64").to_numpy()
    UV = fx[LEVELS].astype("float64").to_numpy()
    return UK, UV, hy.side_eval.to_numpy(), fx.level_eval.to_numpy(), hy.hy_case.astype("float64").to_numpy()


def fit_task(F, Y, case_mask_tr, case_mask_va, w_case, pca_dim, seed, log, name):
    """F [N, nU, D]; Y [N, nU]. Returns val scores [N, nU] (nan outside val), t_f1, chosen C, CV AUROCs."""
    N, nU, D = F.shape
    eye = np.eye(nU, dtype=np.float32)
    tr_n, tr_u = np.where(case_mask_tr[:, None] & ~np.isnan(Y))
    X = np.concatenate([F[tr_n, tr_u].astype(np.float32), eye[tr_u]], 1)
    y = Y[tr_n, tr_u]
    w = w_case[tr_n]
    use_pca = pca_dim and D > pca_dim

    def prep(Xf, Xp_list):
        sc = StandardScaler().fit(Xf)
        Xf = sc.transform(Xf)
        Xp_list = [sc.transform(x) for x in Xp_list]
        if use_pca:
            p = PCA(pca_dim, svd_solver="randomized", random_state=seed).fit(Xf)
            Xf = p.transform(Xf)
            Xp_list = [p.transform(x) for x in Xp_list]
        return Xf, Xp_list

    gkf = GroupKFold(5, shuffle=True, random_state=seed)
    oof = {C: np.full(len(y), np.nan) for C in CS}
    for k, (a, b) in enumerate(gkf.split(X, y, tr_n)):
        Xa, (Xb,) = prep(X[a], [X[b]])
        for C in CS:
            m = LogisticRegression(C=C, max_iter=3000).fit(Xa, y[a])
            oof[C][b] = m.predict_proba(Xb)[:, 1]
        log(f"  {name} fold {k}: train rows {len(a)} ({int(y[a].sum())} pos)")
    cv = {C: auroc(y, oof[C]) for C in CS}
    Cb = max(CS, key=lambda c: cv[c])
    t = f1_threshold(y, oof[Cb], w)
    log(f"  {name} CV AUROC " + " ".join(f"C={C:g}:{v:.4f}" for C, v in cv.items()) + f" -> C={Cb:g}, t_f1={t:.2f}")
    va_n = np.where(case_mask_va)[0]
    Xv = np.concatenate([F[va_n].reshape(-1, D).astype(np.float32), np.tile(eye, (len(va_n), 1))], 1)
    Xa, (Xv,) = prep(X, [Xv])
    m = LogisticRegression(C=Cb, max_iter=3000).fit(Xa, y)
    S = np.full((N, nU), np.nan)
    S[va_n] = m.predict_proba(Xv)[:, 1].reshape(len(va_n), nU)
    return S, t, Cb, cv


def side_pred(s, t):
    return tuple(s >= t) if (s >= t).any() else (s[0] >= s[1], s[1] > s[0])


def metrics(SK, SV, tk, UK, UV, va_mask, side_mask, level_mask, n_boot, seed):
    rng = np.random.default_rng(seed)
    va = np.where(va_mask)[0]
    side_i = np.where(side_mask)[0]
    lev_i = np.where(level_mask)[0]
    side_hit = np.array([side_pred(SK[n], tk) == tuple(UK[n] == 1) for n in side_i], float)
    lev_hit = np.array([UV[n, np.nanargmax(SV[n])] == 1 for n in lev_i], float)
    res = {"kid_auroc": auroc(UK[va].ravel(), SK[va].ravel()), "side_exact": float(side_hit.mean()),
           "side_n": len(side_i), "vert_auroc": auroc(UV[va].ravel(), SV[va].ravel()),
           "level_top1": float(lev_hit.mean()), "level_n": len(lev_i),
           "n_val_kid_units": int((~np.isnan(UK[va])).sum()), "n_val_vert_units": int((~np.isnan(UV[va])).sum())}
    bk, bv, bs, bl = [], [], [], []
    for _ in range(n_boot):
        r = rng.choice(va, len(va))
        bk.append(auroc(UK[r].ravel(), SK[r].ravel()))
        bv.append(auroc(UV[r].ravel(), SV[r].ravel()))
        bs.append(side_hit[rng.integers(0, len(side_hit), len(side_hit))].mean())
        bl.append(lev_hit[rng.integers(0, len(lev_hit), len(lev_hit))].mean())
    for k, b in (("kid_auroc", bk), ("vert_auroc", bv), ("side_exact", bs), ("level_top1", bl)):
        res[k + "_ci"] = [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True, help="cases.npz from extract_ab.py")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--owl-scores", required=True, help="improve/probe/probe_scores.csv (OWL raw-unit reference)")
    ap.add_argument("--kid", required=True)
    ap.add_argument("--vert", required=True)
    ap.add_argument("--feat-ids", default="", help="ids.npy of the feature rows when they are not in cases.npz order")
    ap.add_argument("--layer", type=int, default=-1, help="features [N, nU, L, D]: take this layer index")
    ap.add_argument("--protocol", choices=["full", "sub"], required=True)
    ap.add_argument("--pca", type=int, default=256)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / f"{a.tag}_{a.protocol}.log", "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    cases = dict(np.load(a.cases, allow_pickle=True))
    ids, split = cases["ids"], cases["split"]
    UK, UV, side_eval, level_eval, hy_case = labels(cases, a.labels)
    K = np.load(a.kid, mmap_mode="r")
    V = np.load(a.vert, mmap_mode="r")
    if a.layer >= 0:
        K, V = K[:, :, a.layer], V[:, :, a.layer]
    in_feat = np.ones(len(ids), bool)
    if a.feat_ids:
        fid = np.load(a.feat_ids, allow_pickle=True)
        pos = {c: i for i, c in enumerate(fid)}
        rows = np.array([pos.get(c, -1) for c in ids])
        in_feat = rows >= 0
        K2 = np.zeros((len(ids),) + K.shape[1:], np.float16)
        V2 = np.zeros((len(ids),) + V.shape[1:], np.float16)
        K2[in_feat], V2[in_feat] = np.asarray(K)[rows[in_feat]], np.asarray(V)[rows[in_feat]]
        K, V = K2, V2
    else:
        K, V = np.asarray(K), np.asarray(V)
    scope = cases["subset"] if a.protocol == "sub" else np.ones(len(ids), bool)
    assert in_feat[scope].all(), "features missing for protocol cases"
    w_case = cases["negw"] if a.protocol == "sub" else np.ones(len(ids))
    tr, va = scope & (split == "train"), scope & (split == "val")
    # reference case sets
    ps = pd.read_csv(a.owl_scores).set_index("case_id")
    owl_k = ps.reindex(ids)[["kid_right", "kid_left"]].to_numpy(float)
    owl_v = ps.reindex(ids)[LEVELS].to_numpy(float)
    side_mask = va & side_eval & ~np.isnan(owl_k).any(1)
    level_mask = va & level_eval
    log(f"[{a.tag} / {a.protocol}] K {K.shape} V {V.shape}; train cases {tr.sum()}, val cases {va.sum()}, "
        f"side eval {side_mask.sum()}, level eval {level_mask.sum()}")
    SK, tk, ck, cvk = fit_task(K, UK, tr, va, w_case, a.pca, a.seed, log, "kidney")
    SV, tv, cv_, cvv = fit_task(V, UV, tr, va, w_case, a.pca, a.seed, log, "vertebra")
    res = metrics(SK, SV, tk, UK, UV, va, side_mask, level_mask, a.n_boot, a.seed)
    res.update(tag=a.tag, protocol=a.protocol, C_kid=ck, C_vert=cv_, t_kid=tk, cv_kid=max(cvk.values()),
               cv_vert=max(cvv.values()), n_train_cases=int(tr.sum()), n_val_cases=int(va.sum()),
               dim=int(K.shape[-1]), pca=a.pca if K.shape[-1] > a.pca else 0, seconds=round(time.time() - t0))
    # OWL raw-unit reference on the same protocol rows (val refit scores, its own train-OOF threshold 0.65)
    ref = metrics(owl_k, owl_v, 0.65, UK, UV, va, side_mask, level_mask & ~np.isnan(owl_v).all(1), a.n_boot, a.seed)
    res["owl_ref"] = ref
    json.dump(res, open(out / f"{a.tag}_{a.protocol}.json", "w"), indent=1)
    log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k != "owl_ref"}))
    log("owl_ref " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in ref.items()}))


if __name__ == "__main__":
    main()
