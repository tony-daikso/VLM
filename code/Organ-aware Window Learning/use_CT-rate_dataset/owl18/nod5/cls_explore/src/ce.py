#!/usr/bin/env python3
"""nod5 cls_explore (2026-11-25): lung-nodule comparison experiments on train OOF ONLY (no dev, no test_locked, 5 mm only).

Exp 1  (no R4):   f3b stack of the 3 cached bases (S5gbm / M5lr / MIL, 9 log-probs) WITHOUT the 2 R4-5mm logits,
                  for d913_c5 and det5v2_c5; stack = copy of n5_cls.lr_stack (same C grid, same C-selection on OOF main).
                  + each base alone.
Exp 2  (early fusion, d913_c5):
   A1  [log1p S5 (99) | M5 = m5_flat (3556) | logit R4A, R4B (2)] -> standardise + multinomial L2 LR (= M5lr's learner,
       s3_softmax.gpu_mlr, run on CPU), nested C selection.
   A2  same input -> HistGradientBoostingClassifier (3 classes), nested small grid (PCA fallback if a fit > 5 min).
   A3  A1 + the 3 cached MIL OOF log-probs (reference only).
Nested: outer folds = split fold (train); inside outer fold k the inner folds are the 4 remaining split folds
(patient-grouped, fixed); hyper-parameter picked on inner OOF main metric (確定 vs absent, P(確定)); refit on the whole
outer-train part; predict fold k.
Rows: rest_clean train (det5mm list) minus N5 EXCLUDE; labels v3; uncertain (NaN) excluded from fitting / scoring.
ONLY train rows are loaded: label rows with split != train are dropped at read time, R4 only from oof_scores.csv,
cached dev predictions are deleted right after unpickling, feature rows are subset to train volumes.
usage: python ce.py exp1|a1|a2|a3|bench_a2|eval
"""
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

ROOT = "/media/daikso/Tony/CT-rate/owl18"
NOD5 = os.path.join(ROOT, "nod5")
EXP = os.path.join(NOD5, "cls_explore")
OUT = os.path.join(EXP, "out")
os.environ["N5_EXTRA_ALLOW"] = EXP
os.environ["N5_DRYRUN"] = "0"
os.environ["N5_REF"] = "0"                      # the thin-contaminated all5mm reference predictions are refused by the guard
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.join(NOD5, "src"))
import n5_common as C  # noqa: E402

C.install_guard()
N, S2, F, M, MO = C.import_helpers()
import torch  # noqa: E402

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
T0 = time.time()
NB = 1000
CACHE = os.path.join(NOD5, "cls", "cache")
PKL = {"d913": os.path.join(CACHE, "f3b_main_v3_d913c5_1a923de9d223.pkl"),
       "det5v2": os.path.join(CACHE, "f3b_main_v3_det5v2c5_7fe9a338a608.pkl"),
       "both": os.path.join(CACHE, "f3b_main_v3_both_8bc4a55497f6.pkl")}
FEAT = {"d913": os.path.join(CACHE, "feat_d913_c5.npz"), "det5v2": os.path.join(CACHE, "feat_det5v2_c5.npz")}


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


# ------------------------------------------------------------------ train-only loading
def load_train():
    trv = set(C.ids("rest_clean_ids.txt")) - C.EXCLUDE
    L2 = pd.read_csv(C.LAB2, usecols=["volume", "patient_id", "split", "fold", "status", "cls_v2"])
    L2 = L2[(L2.split == "train") & L2.volume.isin(trv)].reset_index(drop=True)       # dev rows dropped at read time
    L3 = pd.read_csv(C.LAB3, usecols=["volume", "split", "cls_v2", "cls_v3"])
    L3 = L3[L3.split == "train"].set_index("volume").loc[L2.volume]
    assert len(L2) == len(trv) and L2.volume.is_unique
    assert np.array_equal(np.nan_to_num(L3.cls_v2.values.astype(float), nan=-1), np.nan_to_num(L2.cls_v2.values.astype(float), nan=-1))
    Z = dict(vol=L2.volume.values.astype(str), fold=L2.fold.values.astype(int), pid=L2.patient_id.values.astype(str),
             status=L2.status.values.astype(str), cls_v2=L3.cls_v3.values.astype(float))     # cls_v2 key := v3 (as n5_final)
    r4 = pd.read_csv(os.path.join(C.R4DIR, "oof_scores.csv"), usecols=["volume", "fold", "A", "B"]).drop_duplicates("volume").set_index("volume").reindex(Z["vol"])
    assert r4[["A", "B"]].notna().all().all(), "R4-5mm OOF missing train rows"
    assert (r4.fold.values.astype(int) == Z["fold"]).all(), "R4 fold != label fold"
    Z["R4A"], Z["R4B"] = r4.A.values.astype(float), r4.B.values.astype(float)
    return Z


def load_pkl(tag, Z):
    r = pickle.load(open(PKL[tag], "rb"))
    r.pop("dev", None)
    r.pop("vol_dv", None)
    for b in r.get("bases", {}).values():
        b.pop("dev", None)
    assert np.array_equal(np.asarray(r["vol_tr"]).astype(str), Z["vol"]), f"{tag}: cached train rows != label train rows"
    return r


def load_feat(tag, Z):
    z = np.load(FEAT[tag], allow_pickle=True)
    pos = pd.Series(np.arange(len(z["vol"])), index=z["vol"].astype(str))
    ix = pos.loc[Z["vol"]].values
    out = {k: z[k][ix] for k in ("S5", "lung", "tok", "valid", "cn")}
    out["scols"] = z["scols"]
    del z
    return out


def inputs_A(Z, tag):
    f = load_feat(tag, Z)
    ok = np.ones(len(Z["vol"]), bool)
    Xs = S2.log1p_nonneg(f["S5"].astype(float), ok)
    Xm = S2.m5_flat(f["lung"], f["tok"], f["valid"], f["cn"])
    XR = np.stack([N.logit(Z["R4A"]), N.logit(Z["R4B"])], 1)
    say(f"{tag}: S5 {Xs.shape} (NaN {np.isnan(Xs).sum()})  M5 {Xm.shape} (NaN {np.isnan(Xm).sum()})  R4 {XR.shape}")
    say(f"M5 parts: lung {f['lung'].shape[1]} + tok[:,0] {f['tok'].shape[2]} + max-over-valid-cands {f['tok'].shape[2]} + log1p(cn) 1 + has_cand 1")
    return Xs, Xm, XR


def main_metric(Z, idx, p2):
    return M.main_metric(Z, idx, p2)


# ------------------------------------------------------------------ Exp 1: copy of n5_cls.lr_stack (train only)
def lr_stack(Z, X, tr, y, fold, Cs=(0.003, 0.01, 0.03, 0.1, 1.0)):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    mk = lambda C_: make_pipeline(StandardScaler(), LogisticRegression(C=C_, max_iter=5000))
    best, grid = None, {}
    for C_ in Cs:
        oof = np.zeros((len(tr), 3))
        for k in np.unique(fold[tr]):
            fi = tr[(fold[tr] != k) & ~np.isnan(y[tr])]
            te = np.where(fold[tr] == k)[0]
            oof[te] = mk(C_).fit(X[fi], y[fi].astype(int)).predict_log_proba(X[tr[te]])
        sc = main_metric(Z, tr, oof[:, 2])
        grid[C_] = sc
        say(f"  stack C={C_} OOF main {sc:.4f}")
        if best is None or sc > best[0]:
            best = (sc, C_, oof)
    return best, grid


def exp1():
    Z = load_train()
    tr, y, fold = np.arange(len(Z["vol"])), Z["cls_v2"], Z["fold"]
    XR = np.stack([N.logit(Z["R4A"]), N.logit(Z["R4B"])], 1)
    res = {}
    for tag in ("d913", "det5v2"):
        r = load_pkl(tag, Z)
        B = r["bases"]
        cols = [B[k]["oof"] for k in ("S5gbm", "M5lr", "MIL")]
        # sanity: re-run the cached f3b stack (with R4) -> must reproduce the cached OOF
        say(tag, "reproduce cached f3b (+R4):")
        bR, _ = lr_stack(Z, np.concatenate(cols + [XR], 1), tr, y, fold)
        rep = dict(C=bR[1], main=bR[0], cached_C=r["info"]["C"], cached_main=r["info"]["oof_main"], max_abs_diff=float(np.abs(bR[2] - r["oof"]).max()))
        say(tag, "reproduction", rep)
        say(tag, "no-R4 stack (9 base log-probs only):")
        b0, g0 = lr_stack(Z, np.concatenate(cols, 1), tr, y, fold)
        res[tag] = dict(noR4_oof=b0[2], noR4_C=b0[1], noR4_main=b0[0], noR4_grid=g0, reproduce=rep,
                        base_info=r["info"]["bases"], bases={k: B[k]["oof"] for k in ("S5gbm", "M5lr", "MIL")}, withR4_oof=r["oof"])
    pickle.dump(res, open(os.path.join(OUT, "exp1.pkl"), "wb"))
    say("exp1 done", {t: (v["noR4_C"], round(v["noR4_main"], 4)) for t, v in res.items()})


# ------------------------------------------------------------------ Exp 2: nested OOF
def nested(Z, X, fit_pred, grid, name):
    """fit_pred(fit_idx, pred_idx, hp) -> (len(pred_idx), 3) log-probs.  inner folds = remaining split folds."""
    y, fold = Z["cls_v2"], Z["fold"]
    n = len(y)
    oof = np.zeros((n, 3))
    picks = {}
    for k in np.unique(fold):
        otr, ote = np.where(fold != k)[0], np.where(fold == k)[0]
        scores = {}
        for gi, hp in enumerate(grid):
            ioof = np.zeros((len(otr), 3))
            for j in np.unique(fold[otr]):
                fi = otr[(fold[otr] != j) & ~np.isnan(y[otr])]
                te = np.where(fold[otr] == j)[0]
                t1 = time.time()
                ioof[te] = fit_pred(fi, otr[te], hp)
                say(f"  {name} outer {k} hp {hp} inner {j}: {time.time() - t1:.0f}s")
            scores[gi] = main_metric(Z, otr, ioof[:, 2])
            say(f" {name} outer {k} hp {hp}: inner OOF main {scores[gi]:.4f}")
        gb = max(scores, key=scores.get)
        fi = otr[~np.isnan(y[otr])]
        oof[ote] = fit_pred(fi, ote, grid[gb])
        picks[int(k)] = dict(hp=grid[gb], inner=scores[gb], all={str(grid[g]): s for g, s in scores.items()})
        say(f"{name} outer {k}: picked {grid[gb]} (inner {scores[gb]:.4f}); outer-fold main so far")
        np.savez(os.path.join(OUT, f"partial_{name}.npz"), oof=oof, done=np.array(sorted(picks)))
    return oof, picks


def flat(Z, X, fit_pred, grid, name):
    """non-nested (same selection as f3b's stack: pick hp on the outer OOF itself) - reference only."""
    y, fold = Z["cls_v2"], Z["fold"]
    out = {}
    for hp in grid:
        oof = np.zeros((len(y), 3))
        for k in np.unique(fold):
            fi = np.where((fold != k) & ~np.isnan(y))[0]
            te = np.where(fold == k)[0]
            oof[te] = fit_pred(fi, te, hp)
        out[str(hp)] = (main_metric(Z, np.arange(len(y)), oof[:, 2]), oof)
        say(f" {name} flat hp {hp}: OOF main {out[str(hp)][0]:.4f}")
    return out


LR_GRID = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]


def lr_fp(X, y):
    def f(fi, te, C_):
        return M.gpu_mlr(X[fi], y[fi], [X[te]], C_)[0][0]
    return f


def run_lr(name, extra_mil=False):
    Z = load_train()
    Xs, Xm, XR = inputs_A(Z, "d913")
    parts = [Xs, Xm, XR]
    if extra_mil:
        parts.append(load_pkl("d913", Z)["bases"]["MIL"]["oof"])
    X = np.concatenate(parts, 1).astype(np.float64)
    say(name, "X", X.shape)
    fp = lr_fp(X, Z["cls_v2"])
    oof, picks = nested(Z, X, fp, LR_GRID, name)
    fl = flat(Z, X, fp, LR_GRID, name)
    main = main_metric(Z, np.arange(len(Z["vol"])), oof[:, 2])
    say(name, "nested OOF main", round(main, 4))
    pickle.dump(dict(oof=oof, picks=picks, main=main, dim=X.shape[1], flat={k: v[0] for k, v in fl.items()},
                     flat_best=max(fl.items(), key=lambda kv: kv[1][0])), open(os.path.join(OUT, f"{name}.pkl"), "wb"))


GBM_GRID = [dict(max_depth=d, learning_rate=lr, max_iter=300) for d in (3, 5) for lr in (0.05, 0.1)]


def gbm_fp(Xfull_fn, y):
    from sklearn.ensemble import HistGradientBoostingClassifier

    def f(fi, te, hp):
        Xa, Xb = Xfull_fn(fi, te)
        m = HistGradientBoostingClassifier(min_samples_leaf=40, l2_regularization=1.0, random_state=0, early_stopping=False, **hp)
        return np.log(np.clip(m.fit(Xa, y[fi].astype(int)).predict_proba(Xb), 1e-7, 1))
    return f


def a2_inputs(mode):
    Z = load_train()
    Xs, Xm, XR = inputs_A(Z, "d913")
    if mode == "full":
        X = np.concatenate([Xs, Xm, XR], 1).astype(np.float32)
        return Z, (lambda fi, te: (X[fi], X[te])), X.shape[1]

    def pca_fn(fi, te):           # PCA(64) on standardised M5, fitted on the fitting rows only
        from sklearn.decomposition import PCA
        mu, sd = Xm[fi].mean(0), Xm[fi].std(0) + 1e-6
        p = PCA(64, random_state=0).fit((Xm[fi] - mu) / sd)
        g = lambda ix: np.concatenate([Xs[ix], p.transform((Xm[ix] - mu) / sd), XR[ix]], 1).astype(np.float32)
        return g(fi), g(te)
    return Z, pca_fn, Xs.shape[1] + 64 + 2


def bench_a2():
    Z, xf, d = a2_inputs("full")
    y, fold = Z["cls_v2"], Z["fold"]
    fi = np.where((fold != 0) & (fold != 1) & ~np.isnan(y))[0]     # inner-size fit (3 of 5 folds)
    te = np.where(fold == 1)[0]
    for hp in (GBM_GRID[0], GBM_GRID[3]):
        t1 = time.time()
        gbm_fp(xf, y)(fi, te, hp)
        say(f"bench A2 full dim {d}, n_fit {len(fi)}, hp {hp}: {time.time() - t1:.0f}s")


def run_a2(mode):
    Z, xf, d = a2_inputs(mode)
    name = "A2" if mode == "full" else "A2pca"
    say(name, "dim", d)
    oof, picks = nested(Z, None, gbm_fp(xf, Z["cls_v2"]), GBM_GRID, name)
    main = main_metric(Z, np.arange(len(Z["vol"])), oof[:, 2])
    say(name, "nested OOF main", round(main, 4))
    pickle.dump(dict(oof=oof, picks=picks, main=main, dim=d, mode=mode), open(os.path.join(OUT, f"{name}.pkl"), "wb"))


# ------------------------------------------------------------------ evaluation (= n5_final.tasks / evaluate, OOF seed 0)
def tasks(Z, idx):
    c, st = Z["cls_v2"][idx], Z["status"][idx]
    return [("主：確定 vs 明確否認（absent）", (c == 2) | (st == "absent"), c == 2, "B"),
            ("確定 vs 陰性（含沒提到）", (c == 2) | (c == 0), c == 2, "B"),
            ("確定 vs 可能", (c == 2) | (c == 1), c == 2, "B"),
            ("可能 vs 陰性", (c == 1) | (c == 0), c == 1, "A")]


def evaluate(models, Z, idx, pairs, seed):
    RM = N.C3.RM
    Wb = RM.boot_weights(Z["pid"][idx], NB, seed, torch.device("cpu"))
    rows, drows = [], []
    for tn, sel, pos, key in tasks(Z, idx):
        r = np.where(sel & ~np.isnan(Z["cls_v2"][idx]))[0]
        yy = pos[r].astype(float)
        W = Wb[:, torch.from_numpy(r)]
        bs, pt = {}, {}
        for mn, sc in models.items():
            p = np.asarray(sc[key], float)[r]
            bs[mn] = RM.wauc_boot(yy, p, W)
            pt[mn] = N.auroc(yy, p)
            lo, hi = np.nanpercentile(bs[mn], [2.5, 97.5])
            rows.append(dict(model=mn, task=tn, auroc=pt[mn], lo=lo, hi=hi, n_pos=int(yy.sum()), n_neg=int(len(yy) - yy.sum())))
        for m, rf in pairs:
            if m in bs and rf in bs:
                d = bs[m] - bs[rf]
                drows.append(dict(task=tn, model=m, ref=rf, d=pt[m] - pt[rf], d_lo=np.nanpercentile(d, 2.5), d_hi=np.nanpercentile(d, 97.5)))
    return pd.DataFrame(rows), pd.DataFrame(drows)


def do_eval():
    Z = load_train()
    idx = np.arange(len(Z["vol"]))
    sc = lambda lp: {"A": 1 - np.exp(lp[:, 0]), "B": np.exp(lp[:, 2])}
    E1 = pickle.load(open(os.path.join(OUT, "exp1.pkl"), "rb"))
    nm = {"d913": "D913-C5", "det5v2": "det5v2-C5"}
    R4F = "R4-5mm 單獨"
    models, pairs = {}, []
    FIN = "參考：nod5 最終（兩偵測器 6 基底＋R4-5mm）"
    models[FIN] = sc(load_pkl("both", Z)["oof"])
    models[R4F] = {"A": Z["R4A"], "B": Z["R4B"]}
    for t in ("d913", "det5v2"):
        e = E1[t]
        w, o = f"f3b・{nm[t]}（＋R4-5mm）", f"實驗1 f3b・{nm[t]}（無 R4）"
        models[w], models[o] = sc(e["withR4_oof"]), sc(e["noR4_oof"])
        for b in ("S5gbm", "M5lr", "MIL"):
            models[f"實驗1 {nm[t]} 基底 {b} 單獨"] = sc(e["bases"][b])
        pairs += [(o, w), (o, R4F)]
    ref = "f3b・D913-C5（＋R4-5mm）"
    for n_, lab in (("A1", "實驗2 A1 early fusion LR [S5+M5+R4]"), ("A2", "實驗2 A2 early fusion GBM [S5+M5+R4]"),
                    ("A2pca", "實驗2 A2 early fusion GBM [S5+PCA64(M5)+R4]"), ("A3", "實驗2 A3 early fusion LR [S5+M5+R4]＋MIL OOF（參考）")):
        p = os.path.join(OUT, f"{n_}.pkl")
        if os.path.exists(p):
            models[lab] = sc(pickle.load(open(p, "rb"))["oof"])
            pairs.append((lab, ref))
    R, D = evaluate(models, Z, idx, pairs, 0)
    R["part"] = D["part"] = "train OOF"
    R.to_csv(os.path.join(OUT, "results_oof.csv"), index=False)
    D.to_csv(os.path.join(OUT, "delta_oof.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 70):
        print(R.round(4))
        print(D.round(4))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    st = sys.argv[1]
    say("stage", st, "threads", torch.get_num_threads(), "CUDA_VISIBLE_DEVICES", repr(os.environ.get("CUDA_VISIBLE_DEVICES")))
    {"exp1": exp1, "a1": lambda: run_lr("A1"), "a3": lambda: run_lr("A3", extra_mil=True), "bench_a2": bench_a2,
     "a2": lambda: run_a2("full"), "a2pca": lambda: run_a2("pca"), "eval": do_eval}[st]()
    say("done", st)
