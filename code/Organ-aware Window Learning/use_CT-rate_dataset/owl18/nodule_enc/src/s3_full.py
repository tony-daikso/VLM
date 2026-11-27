#!/usr/bin/env python3
"""第 3 步：全量 train（21,484）5-fold OOF，目標「確定（≥5 mm）vs absent」≥ .90。輸入一律模擬 5 mm。

Rows: all train / dev of split.csv (n3_common.load_rows order) with cases_t5/<id>.npz; folds = split.csv fold.
Labels: nodule_enc/labels/labels_nodule_v2_train_dev.csv (ne_labels_v2.py).
  old  : head A y_any, head B y_def (v1: cls3 == 2 vs all others)
  v2   : head A y_any, head B y_def_v2 (mass-upgrade, 可能·未寫大小·其他 masked)
  dva  : dedicated 確定 vs absent (y_dva)
Evaluation (score of head B unless stated; uncertain excluded):
  main  確定(v2) vs absent | sec 確定 vs 明確否認結節 (D7b) | 確定 vs 全部陰性 | 頭A any vs 陰性 (score A) | 頭B 確定 vs 其他.
Steps (cumulative, chosen on train OOF only):
  a  pilot recipe on full data: S5 GBM + M5 LR (GPU) bases -> LR stack with R4 logits (old labels)
  b  + labels v2 (head B bases / stack trained on y_def_v2)
  c  + 17 other-finding cross logits (owl_probe stack_radar5_owl3 base8 means; F3 'cross') in the stack
  d  model variants: GBM / GPU-MLP on S5 + PCA(M5) + R4 + cross (+ size-sorted top-3 candidate tokens)
  e  dedicated 確定 vs absent heads (trained only on those two groups) vs head B
Every row: main metric OOF with patient-bootstrap CI and paired Δ vs step a; head A / head B; dev only for the final
pick (--dev).  Saves bases' OOF / dev preds (cache/), models, results.  test_locked never read.
usage: python s3_full.py --steps a,b,c,d,e [--dev NAME]
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ne_common as N  # noqa: E402
import s2_eval as S2  # noqa: E402

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/nodule3/src")
SMOKE = os.environ.get("NE_S3_SMOKE") == "1"     # code test on the cases present so far (pilot); separate dir, no dev
OUT = os.path.join(N.NE, "s3_smoke" if SMOKE else "s3")
CACHE = os.path.join(OUT, "cache")
LAB2 = os.path.join(N.NE, "labels", "labels_nodule_v2_train_dev.csv")
NB = 1000
t0 = time.time()


def say(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


# ------------------------------------------------------------------ data
def load():
    fp = os.path.join(CACHE, "data.npz")
    if os.path.exists(fp):
        z = np.load(fp, allow_pickle=True)
        return {k: z[k] for k in z.files}
    from joblib import Parallel, delayed
    D = N.C3.load_rows()
    ids = list(D.vol)
    have = np.array([os.path.exists(os.path.join(S2.CASES, i + ".npz")) for i in ids])
    assert SMOKE or have.all(), f"{(~have).sum()} cases missing"
    ids = [i for i, h in zip(ids, have) if h]
    R = Parallel(n_jobs=8, batch_size=64)(delayed(S2.load_case)(i) for i in ids)
    S5 = pd.DataFrame([r[1] for r in R], index=ids)
    lung = np.stack([r[2] for r in R]).astype(np.float32)
    tok = np.stack([r[3] for r in R]).astype(np.float32)
    valid = np.stack([r[4] for r in R])
    cn = np.array([r[5] for r in R])
    import n3_stack as NS
    bl = NS.bases(D, False, None)
    co, cd, cnm = bl["cross"]
    cross = np.zeros((len(D.vol), co.shape[1]), np.float32)
    cross[D.tr], cross[D.dv] = co, cd
    cross = cross[have]
    D.vol, D.S, D.fold, D.pid = D.vol[have], D.S[have], D.fold[have], D.pid[have]
    x = N.C3.read_scores(os.path.join(N.C3.O3, "stack", "R4"), D.vol, None)
    L = pd.read_csv(LAB2).set_index("volume").loc[D.vol]
    out = dict(vol=D.vol, S=D.S, fold=D.fold, pid=D.pid, S5=S5.values.astype(np.float32), scols=np.array(S5.columns), lung=lung, tok=tok,
               valid=valid, cn=cn, cross=cross, cross_names=np.array(cnm), R4A=x["A"].values, R4B=x["B"].values,
               cls3=L.cls3.values.astype(float), cls_v2=L.cls_v2.values.astype(float), status=L.status.values.astype(str),
               deny=L.absent_deny_nodule.values.astype(bool), y_any=L.y_any.values.astype(float), y_def_v2=L.y_def_v2.values.astype(float),
               y_dva=L.y_dva.values.astype(float))
    np.savez(fp, **out)
    return out


# ------------------------------------------------------------------ models
def gpu_lr(Xtr, ytr, Xte_list, C, iters=300):
    """L2 logistic regression = sklearn objective (0.5||w||^2 + C * sum log-loss), standardised on the fit rows; GPU LBFGS."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mu = np.nanmean(Xtr, 0)
    sd = np.nanstd(Xtr, 0) + 1e-6
    f = lambda X: torch.tensor(np.nan_to_num((X - mu) / sd), dtype=torch.float32, device=dev)
    X, y = f(Xtr), torch.tensor(ytr, dtype=torch.float32, device=dev)
    n = len(y)
    w = torch.zeros(X.shape[1], device=dev, requires_grad=True)
    b = torch.zeros(1, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-6)

    def clo():
        opt.zero_grad()
        lo = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, y) + (w @ w) / (2 * C * n)
        lo.backward()
        return lo
    opt.step(clo)
    with torch.no_grad():
        outs = [(f(Z) @ w + b).cpu().numpy() for Z in Xte_list]
    return outs, dict(mu=mu, sd=sd, w=w.detach().cpu().numpy(), b=float(b.item()), C=C)


def lr_oof(X, y, fold, tr, dv, Cs, gpu=True):
    """OOF over train rows tr (labels NaN masked from fitting, scored everywhere); C chosen by OOF AUROC on the labelled
    rows; refit on all labelled train rows for dev. returns oof (len tr), dev (len dv), info, model."""
    best = None
    for C in Cs:
        oof = np.zeros(len(tr))
        for k in np.unique(fold[tr]):
            fi = tr[(fold[tr] != k) & ~np.isnan(y[tr])]
            te = np.where(fold[tr] == k)[0]
            if gpu:
                oof[te] = gpu_lr(X[fi], y[fi], [X[tr[te]]], C)[0][0]
            else:
                from sklearn.linear_model import LogisticRegression
                from sklearn.pipeline import make_pipeline
                from sklearn.preprocessing import StandardScaler
                from sklearn.impute import SimpleImputer
                m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(X[fi], y[fi])
                oof[te] = m.decision_function(X[tr[te]])
        ok = ~np.isnan(y[tr])
        a = N.auroc(y[tr][ok], oof[ok])
        if best is None or a > best[0]:
            best = (a, C, oof)
    fi = tr[~np.isnan(y[tr])]
    if gpu:
        (d,), m = gpu_lr(X[fi], y[fi], [X[dv]], best[1])
    else:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.impute import SimpleImputer
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=best[1], max_iter=5000)).fit(X[fi], y[fi])
        d = m.decision_function(X[dv])
    return best[2], d, {"C": best[1], "oof_auc": best[0]}, m


GBM_GRID = [dict(max_depth=3, learning_rate=0.05, max_iter=300), dict(max_depth=4, learning_rate=0.03, max_iter=600),
            dict(max_depth=2, learning_rate=0.05, max_iter=400)]


def gbm_oof(X, y, fold, tr, dv, grid=GBM_GRID):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from joblib import Parallel, delayed
    mk = lambda g: HistGradientBoostingClassifier(min_samples_leaf=40, l2_regularization=1.0, random_state=0, **g)
    best = None
    ks = np.unique(fold[tr])

    def one(g, k):
        fi = tr[(fold[tr] != k) & ~np.isnan(y[tr])]
        te = np.where(fold[tr] == k)[0]
        return te, mk(g).fit(X[fi], y[fi]).decision_function(X[tr[te]])
    for g in grid:
        oof = np.zeros(len(tr))
        for te, p in Parallel(n_jobs=5)(delayed(one)(g, k) for k in ks):
            oof[te] = p
        ok = ~np.isnan(y[tr])
        a = N.auroc(y[tr][ok], oof[ok])
        if best is None or a > best[0]:
            best = (a, g, oof)
    fi = tr[~np.isnan(y[tr])]
    m = mk(best[1]).fit(X[fi], y[fi])
    return best[2], m.decision_function(X[dv]), {"grid": best[1], "oof_auc": best[0]}, m


def mlp_oof(X, y, fold, tr, dv, hs=(256,), drops=(0.3,), wds=(1e-3, 1e-2), epochs=(10, 25, 50), seeds=(0, 1, 2)):
    """small GPU MLP (standardised inputs), BCE; (wd, epochs) chosen on OOF AUROC; 3-seed mean."""
    import torch
    import torch.nn as nn
    dev = "cuda"

    def run(fi, te_list, wd, eps, seed, h, dr):
        torch.manual_seed(seed)
        mu, sd = np.nanmean(X[fi], 0), np.nanstd(X[fi], 0) + 1e-6
        f = lambda ix: torch.tensor(np.nan_to_num((X[ix] - mu) / sd), dtype=torch.float32, device=dev)
        Xt, yt = f(fi), torch.tensor(y[fi], dtype=torch.float32, device=dev)
        net = nn.Sequential(nn.Dropout(0.1), nn.Linear(X.shape[1], h), nn.GELU(), nn.Dropout(dr), nn.Linear(h, 1)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
        out = {}
        for ep in range(1, max(eps) + 1):
            net.train()
            perm = torch.randperm(len(fi), device=dev)
            for i in range(0, len(fi), 256):
                b = perm[i:i + 256]
                opt.zero_grad()
                nn.functional.binary_cross_entropy_with_logits(net(Xt[b])[:, 0], yt[b]).backward()
                opt.step()
            if ep in eps:
                net.eval()
                with torch.no_grad():
                    out[ep] = [net(f(ix))[:, 0].cpu().numpy() for ix in te_list]
        return out, net
    best = None
    for h in hs:
        for dr in drops:
            for wd in wds:
                oo = {e: np.zeros(len(tr)) for e in epochs}
                for k in np.unique(fold[tr]):
                    fi = tr[(fold[tr] != k) & ~np.isnan(y[tr])]
                    te = np.where(fold[tr] == k)[0]
                    for sd_ in seeds:
                        o, _ = run(fi, [tr[te]], wd, epochs, sd_, h, dr)
                        for e in epochs:
                            oo[e][te] += o[e][0] / len(seeds)
                ok = ~np.isnan(y[tr])
                for e in epochs:
                    a = N.auroc(y[tr][ok], oo[e][ok])
                    if best is None or a > best[0]:
                        best = (a, dict(h=h, dr=dr, wd=wd, ep=e), oo[e])
    a, hp, oof = best
    fi = tr[~np.isnan(y[tr])]
    d = np.zeros(len(dv))
    states = []
    for sd_ in seeds:
        o, net = run(fi, [dv], hp["wd"], (hp["ep"],), sd_, hp["h"], hp["dr"])
        d += o[hp["ep"]][0] / len(seeds)
        states.append({k: v.cpu() for k, v in net.state_dict().items()})
    return oof, d, {"hp": hp, "oof_auc": a}, states


# ------------------------------------------------------------------ evaluation
def tasks(Z, idx):
    c, st, dn = Z["cls_v2"][idx], Z["status"][idx], Z["deny"][idx]
    return [("主：確定 vs absent", (c == 2) | (st == "absent"), c == 2, "B"),
            ("確定 vs 明確否認結節", (c == 2) | dn, c == 2, "B"),
            ("確定 vs 全部陰性", (c == 2) | (c == 0), c == 2, "B"),
            ("頭A 任何 vs 陰性", ~np.isnan(c), c >= 1, "A"),
            ("頭B 確定 vs 其他", ~np.isnan(c), c == 2, "B")]


def evaluate(models, Z, idx, ref, seed):
    import torch
    Wb = N.C3.RM.boot_weights(Z["pid"][idx], NB, seed, torch.device("cpu"))
    rows = []
    for tn, sel, pos, key in tasks(Z, idx):
        r = np.where(sel & ~np.isnan(Z["cls_v2"][idx]))[0]
        y = pos[r].astype(float)
        W = Wb[:, torch.from_numpy(r)]
        bs = {}
        for mn, sc in models.items():
            p = np.asarray(sc[key], float)[r]
            bs[mn] = N.C3.RM.wauc_boot(y, p, W)
            lo, hi = np.nanpercentile(bs[mn], [2.5, 97.5])
            rows.append(dict(model=mn, task=tn, auroc=N.auroc(y, p), lo=lo, hi=hi, n_pos=int(y.sum()), n_neg=int(len(y) - y.sum())))
        if ref in bs:
            ra = [x for x in rows if x["task"] == tn and x["model"] == ref][0]["auroc"]
            for x in rows:
                if x["task"] == tn and x["model"] != ref:
                    d = bs[x["model"]] - bs[ref]
                    x["d"], (x["d_lo"], x["d_hi"]) = x["auroc"] - ra, np.nanpercentile(d, [2.5, 97.5])
    return pd.DataFrame(rows)


def oper(Z, tr, dv, sc_tr, sc_dv):
    """threshold = Youden on the OOF main subset; recall / specificity / PPV on the main subset (OOF and dev)."""
    from sklearn.metrics import roc_curve
    def sub(idx, s):
        c, st = Z["cls_v2"][idx], Z["status"][idx]
        k = (c == 2) | (st == "absent")
        return (c[k] == 2).astype(int), s[k]
    y, s = sub(tr, sc_tr)
    fpr, tpr, thr = roc_curve(y, s)
    t = thr[int(np.argmax(tpr - fpr))]
    out = {"thr": float(t)}
    for nm, (yy, ss) in (("OOF", (y, s)), ("dev", sub(dv, sc_dv) if sc_dv is not None else (None, None))):
        if yy is None:
            continue
        p = ss >= t
        out[nm] = dict(recall=float((p & (yy == 1)).sum() / max((yy == 1).sum(), 1)), spec=float((~p & (yy == 0)).sum() / max((yy == 0).sum(), 1)),
                       ppv=float((p & (yy == 1)).sum() / max(p.sum(), 1)))
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="a,b,c,d,e")
    ap.add_argument("--dev", default="", help="final config name to score on dev (once)")
    a = ap.parse_args()
    assert not (SMOKE and a.dev), "no dev in smoke mode"
    os.makedirs(CACHE, exist_ok=True)
    Z = load()
    say("data", Z["S5"].shape, Z["lung"].shape, Z["tok"].shape, Z["cross"].shape)
    tr, dv = np.where(Z["S"] == "train")[0], np.where(Z["S"] == "dev")[0]
    fold = Z["fold"]
    ok = np.ones(len(Z["vol"]), bool)
    Xs = S2.log1p_nonneg(Z["S5"].astype(float), ok)
    Xm = S2.m5_flat(Z["lung"], Z["tok"], Z["valid"], Z["cn"])
    XR = np.stack([N.logit(Z["R4A"]), N.logit(Z["R4B"])], 1)
    XC = Z["cross"].astype(float)
    y_old_B = np.where(np.isnan(Z["cls3"]), np.nan, (Z["cls3"] == 2).astype(float))
    Y = {"A": Z["y_any"], "B_old": y_old_B, "B_v2": Z["y_def_v2"], "dva": Z["y_dva"]}
    pf = os.path.join(CACHE, "bases.pkl")
    BS = pickle.load(open(pf, "rb")) if os.path.exists(pf) else {}

    def base(name, fn, X, ykey, **kw):
        k = f"{name}|{ykey}"
        if k not in BS:
            o, d, inf, m = fn(X, Y[ykey], fold, tr, dv, **kw)
            BS[k] = dict(oof=o, dev=d, info=inf)
            pickle.dump(m, open(os.path.join(CACHE, f"model_{k.replace('|', '__').replace(' ', '_')}.pkl"), "wb"))
            pickle.dump(BS, open(pf, "wb"))
            say("base", k, inf.get("C", inf.get("grid", inf.get("hp"))), round(inf["oof_auc"], 4))
        return BS[k]

    MCs = (1e-4, 3e-4, 1e-3, 3e-3)
    R = {}            # config -> dict(A=(oof, dev), B=(oof, dev), info)

    def stack(name, parts_A, parts_B, yA="A", yB="B_old", extra=None):
        """LR stack per head over logits of the listed bases (+ R4 logits + extra block)."""
        out = {"info": {}}
        for h, parts, yk in (("A", parts_A, yA), ("B", parts_B, yB)):
            Zs = [np.zeros((len(Z["vol"]), 0))]
            for p in parts:
                b = BS[p]
                col = np.zeros(len(Z["vol"]))
                col[tr], col[dv] = b["oof"], b["dev"]
                Zs.append(col[:, None])
            Zs.append(XR)
            if extra is not None:
                Zs.append(extra)
            X = np.concatenate(Zs, 1)
            o, d, inf, m = lr_oof(X, Y[yk], fold, tr, dv, (0.003, 0.01, 0.03, 0.1, 1.0), gpu=False)
            out[h] = (o, d)
            out["info"][h] = inf
            pickle.dump(m, open(os.path.join(CACHE, f"stack_{name}_{h}.pkl"), "wb"))
        R[name] = out
        say("stack", name, {h: round(v["oof_auc"], 4) for h, v in out["info"].items()})

    steps = a.steps.split(",")
    # pilot reference bases are always needed
    base("S5gbm", gbm_oof, Xs, "A"); base("S5gbm", gbm_oof, Xs, "B_old")
    base("M5lr", lr_oof, Xm, "A", Cs=MCs); base("M5lr", lr_oof, Xm, "B_old", Cs=MCs)
    stack("a 全量・pilot 配方", ["S5gbm|A", "S5gbm|B_old", "M5lr|A", "M5lr|B_old"], ["S5gbm|A", "S5gbm|B_old", "M5lr|A", "M5lr|B_old"])
    if any(s in steps for s in ("b", "c", "d", "e")):
        base("S5gbm", gbm_oof, Xs, "B_v2"); base("M5lr", lr_oof, Xm, "B_v2", Cs=MCs)
        stack("b +標籤v2", ["S5gbm|A", "S5gbm|B_old", "M5lr|A", "M5lr|B_old"], ["S5gbm|A", "S5gbm|B_v2", "M5lr|A", "M5lr|B_v2"], yB="B_v2")
    if any(s in steps for s in ("c", "d", "e")):
        stack("c +17類交叉分數", ["S5gbm|A", "S5gbm|B_old", "M5lr|A", "M5lr|B_old"], ["S5gbm|A", "S5gbm|B_v2", "M5lr|A", "M5lr|B_v2"],
              yB="B_v2", extra=XC)
    if "d" in steps:
        fp = os.path.join(CACHE, "pca_m5.npz")
        if os.path.exists(fp):
            P = np.load(fp)["P"]
        else:   # PCA fitted on train rows only (unsupervised; no labels) -> 64 comps
            from sklearn.decomposition import PCA
            mu, sd = Xm[tr].mean(0), Xm[tr].std(0) + 1e-6
            pca = PCA(64, random_state=0).fit((Xm[tr] - mu) / sd)
            P = pca.transform((Xm - mu) / sd).astype(np.float32)
            np.savez(fp, P=P, evr=pca.explained_variance_ratio_)
            pickle.dump(dict(pca=pca, mu=mu, sd=sd), open(os.path.join(CACHE, "pca_m5.pkl"), "wb"))
        # size-sorted top-3 candidates (geometry + decoder mean) concatenated
        g = Z["tok"][:, :, 768:]                                    # geo token (17)
        eq = np.where(Z["valid"], Z["tok"][:, :, 768 + 2], -1)      # eqd_mm
        order = np.argsort(-eq, 1)[:, :3]
        tk = np.take_along_axis(np.concatenate([Z["tok"][:, :, :32], g], 2), order[:, :, None], 1).reshape(len(eq), -1)
        XD = np.concatenate([Xs, P, tk, XR, XC], 1)
        base("D gbm[S5+PCA64+top3+R4+交叉]", gbm_oof, XD, "A"); base("D gbm[S5+PCA64+top3+R4+交叉]", gbm_oof, XD, "B_v2")
        R["d1 GBM[S5+PCA(M5)+top3大小排序+R4+交叉]"] = {h: (BS[f"D gbm[S5+PCA64+top3+R4+交叉]|{y}"]["oof"], BS[f"D gbm[S5+PCA64+top3+R4+交叉]|{y}"]["dev"])
                                                for h, y in (("A", "A"), ("B", "B_v2"))}
        XM = np.concatenate([Xs, Xm, XR, XC], 1)
        base("D mlp[S5+M5+R4+交叉]", mlp_oof, XM, "A"); base("D mlp[S5+M5+R4+交叉]", mlp_oof, XM, "B_v2")
        R["d2 MLP[S5+M5全部+R4+交叉]"] = {h: (BS[f"D mlp[S5+M5+R4+交叉]|{y}"]["oof"], BS[f"D mlp[S5+M5+R4+交叉]|{y}"]["dev"])
                                     for h, y in (("A", "A"), ("B", "B_v2"))}
        stack("d3 堆疊[c＋GBM＋MLP]", ["S5gbm|A", "S5gbm|B_old", "M5lr|A", "M5lr|B_old", "D gbm[S5+PCA64+top3+R4+交叉]|A", "D mlp[S5+M5+R4+交叉]|A"],
              ["S5gbm|A", "S5gbm|B_v2", "M5lr|A", "M5lr|B_v2", "D gbm[S5+PCA64+top3+R4+交叉]|B_v2", "D mlp[S5+M5+R4+交叉]|B_v2"], yB="B_v2", extra=XC)
    if "e" in steps:
        base("S5gbm", gbm_oof, Xs, "dva"); base("M5lr", lr_oof, Xm, "dva", Cs=MCs)
        stack("e1 專用頭（確定 vs absent）堆疊", ["S5gbm|A", "S5gbm|B_old", "M5lr|A", "M5lr|B_old"],
              ["S5gbm|dva", "M5lr|dva", "S5gbm|B_v2", "M5lr|B_v2"], yB="dva", extra=XC)
        if "d" in steps:
            base("D gbm[S5+PCA64+top3+R4+交叉]", gbm_oof, XD, "dva")
            stack("e2 專用頭＋d 模型 堆疊", ["S5gbm|A", "S5gbm|B_old", "M5lr|A", "M5lr|B_old", "D gbm[S5+PCA64+top3+R4+交叉]|A", "D mlp[S5+M5+R4+交叉]|A"],
                  ["S5gbm|dva", "M5lr|dva", "S5gbm|B_v2", "M5lr|B_v2", "D gbm[S5+PCA64+top3+R4+交叉]|dva", "D gbm[S5+PCA64+top3+R4+交叉]|B_v2",
                   "D mlp[S5+M5+R4+交叉]|B_v2"], yB="dva", extra=XC)
    ref = "a 全量・pilot 配方"
    models = {"RADAR R4": {"A": Z["R4A"][tr], "B": Z["R4B"][tr]}}
    models.update({k: {"A": v["A"][0], "B": v["B"][0]} for k, v in R.items()})
    Ro = evaluate(models, Z, tr, ref, 0)
    Ro["part"] = "OOF"
    Ro.to_csv(os.path.join(OUT, "results_oof.csv"), index=False)
    pred = pd.DataFrame({"volume": Z["vol"][tr], "cls_v2": Z["cls_v2"][tr], "status": Z["status"][tr]})
    for k, v in models.items():
        pred[f"{k}|A"], pred[f"{k}|B"] = v["A"], v["B"]
    pred.to_csv(os.path.join(OUT, "pred_oof.csv"), index=False)
    L = ["# 第 3 步：全量 train 5-fold OOF（模擬 5 mm）\n",
         f"- train {len(tr)}（評估時排除 uncertain）；fold＝split.csv；超參數只依 OOF；Δ＝相對 a 的配對差值（病人 bootstrap {NB} 次）。",
         "- 主指標：確定（v2）vs absent；次要：確定 vs 明確否認結節（D7b）、確定 vs 全部陰性。頭B 分數用於前三項與頭B；頭A 分數用於頭A。",
         "\n設定：" + "；".join(f"{k}: {json.dumps(v.get('info', {}), default=str, ensure_ascii=False)}" for k, v in R.items()),
         "\n基底：" + "；".join(f"{k}: {json.dumps(v['info'], default=str, ensure_ascii=False)}" for k, v in BS.items())]
    tl = [t[0] for t in tasks(Z, tr)]
    L += ["\n### train OOF\n", "| 設定 | " + " | ".join(tl) + " |", "|---" * (len(tl) + 1) + "|"]
    for mn in models:
        d = Ro[Ro.model == mn].set_index("task")
        cells = []
        for t in tl:
            x = d.loc[t]
            s = f"{N.fm(x.auroc)} [{N.fm(x.lo)},{N.fm(x.hi)}]"
            if "d" in d.columns and not pd.isna(x.get("d", np.nan)):
                s += f"<br>Δ{x.d:+.3f} [{x.d_lo:+.3f},{x.d_hi:+.3f}]"
            cells.append(s)
        L.append(f"| {mn} | " + " | ".join(cells) + " |")
    n = Ro.drop_duplicates("task").set_index("task")
    L.append("\n例數（陽性／陰性）：" + "；".join(f"{t} {n.loc[t, 'n_pos']}／{n.loc[t, 'n_neg']}" for t in tl))
    if a.dev:
        v = R[a.dev] if a.dev in R else None
        assert v is not None, a.dev
        dm = {"RADAR R4": {"A": Z["R4A"][dv], "B": Z["R4B"][dv]}, a.dev: {"A": v["A"][1], "B": v["B"][1]}}
        if ref in R and ref != a.dev:
            dm[ref] = {"A": R[ref]["A"][1], "B": R[ref]["B"][1]}
        Rd = evaluate(dm, Z, dv, ref if ref in dm else "RADAR R4", 1)
        Rd["part"] = "dev"
        Rd.to_csv(os.path.join(OUT, "results_dev_final.csv"), index=False)
        op = oper(Z, tr, dv, v["B"][0], v["B"][1])
        L += [f"\n### dev（只評一次；最終設定：{a.dev}；同時列 RADAR 與 a 作對照）\n", "| 設定 | " + " | ".join(tl) + " |", "|---" * (len(tl) + 1) + "|"]
        for mn in dm:
            d = Rd[Rd.model == mn].set_index("task")
            L.append(f"| {mn} | " + " | ".join(f"{N.fm(d.loc[t].auroc)} [{N.fm(d.loc[t].lo)},{N.fm(d.loc[t].hi)}]" + (f"<br>Δ{d.loc[t].d:+.3f} [{d.loc[t].d_lo:+.3f},{d.loc[t].d_hi:+.3f}]" if "d" in d.columns and not pd.isna(d.loc[t].get("d", np.nan)) else "") for t in tl) + " |")
        L.append(f"\n主指標子集、OOF Youden 閾值（{op['thr']:.3f}）：OOF recall {op['OOF']['recall']:.3f}／特異度 {op['OOF']['spec']:.3f}／PPV {op['OOF']['ppv']:.3f}；"
                 f"dev recall {op['dev']['recall']:.3f}／特異度 {op['dev']['spec']:.3f}／PPV {op['dev']['ppv']:.3f}")
        dpred = pd.DataFrame({"volume": Z["vol"][dv], "A": v["A"][1], "B": v["B"][1]})
        dpred.to_csv(os.path.join(OUT, "pred_dev_final.csv"), index=False)
    else:
        for mn in models:
            if mn in R:
                op = oper(Z, tr, dv, models[mn]["B"], None)
                L.append(f"- {mn}：OOF Youden 閾值 {op['thr']:.3f} → recall {op['OOF']['recall']:.3f}／特異度 {op['OOF']['spec']:.3f}／PPV {op['OOF']['ppv']:.3f}")
    fn = "results_s3_dev.md" if a.dev else "results_s3.md"
    open(os.path.join(OUT, fn), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    say("done")


if __name__ == "__main__":
    main()
