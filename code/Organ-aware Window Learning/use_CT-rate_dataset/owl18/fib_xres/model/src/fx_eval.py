#!/usr/bin/env python3
"""fib_xres / model — evaluation of the 6-cell MIL train x test resolution matrix (CT-rate CPU, train OOF only, no dev).

Cells: 1 thin/thin, 2 thin/5mm, 3 5mm/thin, 4 5mm/5mm, 5 mix/thin, 6 mix/5mm  (train-res / test-res).
MIL OOF sources (missing file -> cell reported as pending):
  1,2 runs/thin_c1/oof_{thin,5mm}.csv  (fx_train.py --res thin, nano5b)
  3   runs/xinfer_5mm_c1/oof_thin.csv  (fib5 full_c1_5mm fold<k>.pt on thin patches; 3080 or nano5b)
  4   fib5/runs/full_c1_5mm/oof.csv    (existing; xinfer_5mm_c1/oof_5mm.csv = reproduction check)
  5,6 runs/mix_c1/oof_{thin,5mm}.csv   (fx_train.py --res mix, nano5b)
Models scored per cell:
  MIL      【主】 MIL alone (scores3 of the 3-class probs, = fib5_stack).
  STACK_Q  MIL + quant: fib5 stack recipe (StandardScaler + multinomial LR C=1 balanced) on [MIL ov, MIL mild, Qhead ov,
           Qhead mild]; Qhead = multinomial LR C=0.01 balanced on Qn (r3x block_Q 'qn': train-row 0.5/99.5 clip is not used for
           qn; train-row median impute + QuantileTransformer normal + missing flag) of the quant features.
  STACK_QP MIL + quant + base probes: STACK_Q inputs + logit RADAR lin_gate + logit OWL E0 fibrosis probability from
           fib_xres/probe (same cell).  (The real fib5 final stack uses r3x R3/R2 = 28 base inputs + Xm + Qn, which cannot be
           made cross-resolution without re-running all 8 base heads; STACK_QP is the closest feasible analogue.)
Cross-resolution rule for every learned part (Qn transform, Qhead, probe, stacker): fitted on TRAIN-resolution rows of the
other folds (mix = thin rows + 5 mm rows of the same cases), applied to fold k at TEST resolution. Stacker training inputs for
the MIL / Qhead are their train-resolution OOF (Qhead: nested inner OOF), like fib5_stack.
Rows: cohort_full train ∩ lists/ids_pair_ok.txt ∩ every source the model needs (the same rows for all 6 cells of a model).
Metrics = fib5_stack.METRICS (M1 明顯 vs 陰性【主】, M1abs, M2, M3), AUROC + patient bootstrap 2,000 (seed 0) 95% CI; paired Δ
(same bootstrap draws) for 2-1, 3-4, 5-1, 6-4, 4-1, 6-5.  Outputs: tables/xres_model_auroc.csv, tables/xres_model_delta.csv.
usage: python fx_eval.py [--models MIL,STACK_Q,STACK_QP] [--B 2000]"""
import argparse
import glob
import json
import os
import sys

FORBID = ("test_locked", "valid_fixed", "cohort_dev", "dev.csv", "dev_probs", "dev_scores")


def _audit(ev, args):
    if ev == "open" and args and isinstance(args[0], str):
        for f in FORBID:
            if f in os.path.basename(args[0]) or f in args[0]:
                raise PermissionError(f"fib_xres guard: forbidden path opened: {args[0]}")


sys.addaudithook(_audit)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import QuantileTransformer, StandardScaler  # noqa: E402

O = "/media/daikso/Tony/CT-rate/owl18"
M = O + "/fib_xres/model"
PR = O + "/fib_xres/probe/out"
F = "pulmonary_fibrotic_sequela"
CELLS = {1: ("thin", "thin"), 2: ("thin", "5mm"), 3: ("5mm", "thin"), 4: ("5mm", "5mm"), 5: ("mix", "thin"), 6: ("mix", "5mm")}
MIL_SRC = {("thin", "thin"): M + "/runs/thin_c1/oof_thin.csv", ("thin", "5mm"): M + "/runs/thin_c1/oof_5mm.csv",
           ("5mm", "thin"): M + "/runs/xinfer_5mm_c1/oof_thin.csv", ("5mm", "5mm"): O + "/fib5/runs/full_c1_5mm/oof.csv",
           ("mix", "thin"): M + "/runs/mix_c1/oof_thin.csv", ("mix", "5mm"): M + "/runs/mix_c1/oof_5mm.csv"}
METRICS = [("M1", "明顯纖維化 vs 陰性【主】", "ov", lambda C: C.fib3 == 2, lambda C: C.fib3 == 0),
           ("M1abs", "明顯纖維化 vs 明確否認（absent）陰性", "ov", lambda C: C.fib3 == 2, lambda C: (C.fib3 == 0) & (C.status_v6 == "absent")),
           ("M2", "輕微疤痕或條帶 vs 陰性", "mild", lambda C: C.fib3 == 1, lambda C: C.fib3 == 0),
           ("M3", "任一陽性 vs 陰性", "any", lambda C: C.fib3.isin([1, 2]), lambda C: C.fib3 == 0)]
DELTAS = [(2, 1), (3, 4), (5, 1), (6, 4), (4, 1), (6, 5)]
MNAME = {"MIL": "MIL 單獨【主】", "STACK_Q": "堆疊：MIL＋quant", "STACK_QP": "堆疊：MIL＋quant＋base probe（RADAR／OWL）"}


def scores3(P):
    lp = np.log(np.clip(P, 1e-12, 1.0))
    return {"ov": lp[:, 2] - lp[:, 0], "mild": lp[:, 1] - lp[:, 0], "any": np.log(np.clip(1 - P[:, 0], 1e-12, 1.0)) - lp[:, 0]}


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def boot_counts(pid, B, seed):
    u, inv = np.unique(pid, return_inverse=True)
    rng = np.random.default_rng(seed)
    W = np.zeros((B, len(pid)), np.float32)
    for b in range(B):
        W[b] = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv]
    return W


def res_list(r):
    return ["thin", "5mm"] if r == "mix" else [r]


# ------------------------------------------------------------------ sources
def read_mil(tr, te):
    p = MIL_SRC[(tr, te)]
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p).set_index("volume")
    return d[["p0", "p1", "p2"]]


def read_quant(res):
    if res == "5mm":
        parts = [pd.read_csv(O + f"/fib5/r3x/quant/{f}") for f in ("quant_spark.csv", "quant_ct.csv")
                 if os.path.exists(O + f"/fib5/r3x/quant/{f}")]
        Q = pd.concat(parts).drop_duplicates("volume", keep="last").set_index("volume")
    else:
        p = M + "/tables/quant_thin.csv"
        if not os.path.exists(p):
            rows = [json.load(open(f)) for f in sorted(glob.glob(M + "/work/quant_thin/*.json"))]
            if not rows:
                return None
            pd.DataFrame(rows).to_csv(p, index=False)
        Q = pd.read_csv(p).set_index("volume")
    return Q


def read_probe(kind, tr, te):
    p = f"{PR}/{kind}/train_{tr}/oof_test_{te}.csv"
    return pd.read_csv(p).set_index("volume")[F] if os.path.exists(p) else None


# ------------------------------------------------------------------ learned parts
def lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def qn_fit(X):
    ok = ~np.isnan(X).all(1)
    med = np.nanmedian(X, 0)
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=10 ** 6, random_state=0)
    qt.fit(np.where(np.isnan(X[ok]), med, X[ok]))
    return med, qt


def qn_apply(T, X):
    med, qt = T
    miss = np.isnan(X).all(1)
    return np.c_[qt.transform(np.where(np.isnan(X), med, X)), miss.astype(float)]


def qhead_fit_predict(Xtr_list, ytr, Xte):
    """Xtr_list: train-res feature matrices (1 or 2 for mix) of the fitting rows; fit Qn + LR, predict Xte -> P[n,3]."""
    Xtr = np.concatenate(Xtr_list); yy = np.concatenate([ytr] * len(Xtr_list))
    T = qn_fit(Xtr)
    m = lr(0.01).fit(qn_apply(T, Xtr), yy)
    return m.predict_proba(qn_apply(T, Xte))


def stack_cell(C, fold, y, tr, te, mil, qx, probes):
    """Generic nested stack for one cell. mil[(tr,r)] DataFrame-aligned arrays [n,3]; qx[r] quant matrix [n,f] or None;
    probes[(kind,tr,r)] arrays [n] or None. Returns P [n,3] OOF at test res."""
    n = len(C); P = np.full((n, 3), np.nan)
    lab = y >= 0
    trr = res_list(tr)
    for k in range(5):
        tek = fold == k
        fit_rows = lab & ~tek
        # --- Qhead nested inner OOF at train res (for stacker training) + outer prediction at test res
        if qx is not None:
            Qin = {r: np.full((n, 3), np.nan) for r in trr}
            for j in range(5):
                if j == k:
                    continue
                inner = lab & ~tek & (fold != j)
                for r in trr:
                    Qin[r][fold == j] = qhead_fit_predict([qx[r2][inner] for r2 in trr], y[inner], qx[r][fold == j])
            Qte = qhead_fit_predict([qx[r2][fit_rows] for r2 in trr], y[fit_rows], qx[te][tek])

        def design(r, rows, train_side):
            cols = []
            s = scores3(mil[(tr, r)][rows]); cols += [s["ov"], s["mild"]]
            if qx is not None:
                s = scores3(Qin[r][rows] if train_side else Qte); cols += [s["ov"], s["mild"]]
            for kind in ("radar", "owl"):
                if probes is not None:
                    cols.append(logit(probes[(kind, tr, r)][rows]))
            return np.column_stack(cols)
        Xs = np.concatenate([design(r, fit_rows, True) for r in trr])
        ys = np.concatenate([y[fit_rows]] * len(trr))
        st = lr(1.0).fit(Xs, ys)
        P[tek] = st.predict_proba(design(te, tek, False))
    return P


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="MIL,STACK_Q,STACK_QP")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--exclude", default="")          # id list to drop (sensitivity), e.g. lists/ids_dz_gt1p5.txt
    ap.add_argument("--tag", default="")              # output suffix
    a = ap.parse_args()
    C0 = pd.read_csv(M + "/lists/cohort_full.csv")
    assert set(C0.split) == {"train"} and C0.volume.str.startswith("train_").all()
    C0 = C0.set_index("volume")
    pair = M + "/lists/ids_pair_ok.txt"
    if os.path.exists(pair):
        C0 = C0.loc[C0.index.isin({l.strip() for l in open(pair) if l.strip()})]
    if a.exclude:
        ex = {l.strip() for l in open(a.exclude) if l.strip()}
        C0 = C0.loc[~C0.index.isin(ex)]
        print("excluded", len(ex), "ids ->", len(C0), "rows", flush=True)
    mil = {k: read_mil(*k) for k in MIL_SRC}
    avail = {c: mil[CELLS[c]] is not None for c in CELLS}
    print("MIL cells available:", {c: avail[c] for c in CELLS}, flush=True)
    rows_out, drows = [], []
    for mname in a.models.split(","):
        need_q = mname in ("STACK_Q", "STACK_QP"); need_p = mname == "STACK_QP"
        Qs = {r: read_quant(r) for r in ("thin", "5mm")} if need_q else {}
        prb = {}
        if need_p:
            for kind in ("radar", "owl"):
                for (tr, te) in MIL_SRC:
                    prb[(kind, tr, te)] = read_probe(kind, tr, te)
        cells = []
        for c, (tr, te) in CELLS.items():
            needed = [(tr, te)] + ([(tr, r) for r in res_list(tr)] if mname != "MIL" else [])
            ok = all(mil[k] is not None for k in needed)
            if need_q:
                ok &= all(Qs[r] is not None for r in set(res_list(tr) + [te]))
            if need_p:
                ok &= all(prb[(kd, *k)] is not None for kd in ("radar", "owl") for k in needed)
            if ok:
                cells.append(c)
        if not cells:
            print(mname, "no cell computable yet", flush=True); continue
        idx = C0.index
        for c in cells:
            tr, te = CELLS[c]
            for k in [(tr, te)] + ([(tr, r) for r in res_list(tr)] if mname != "MIL" else []):
                idx = idx.intersection(mil[k].index)
            if need_q:
                for r in set(res_list(tr) + [te]):
                    idx = idx.intersection(Qs[r].index[Qs[r].status == "ok"])
            if need_p:
                for kd in ("radar", "owl"):
                    for k in [(tr, te)] + [(tr, r) for r in res_list(tr)]:
                        idx = idx.intersection(prb[(kd, *k)].index)
        C = C0.loc[idx]
        y = np.nan_to_num(C.fib3.values, nan=-1).astype(int); fold = C.fold.values.astype(int)
        age = C.age.values.astype(float)
        print(mname, "cells", cells, "rows", len(C), flush=True)
        S = {}
        for c in cells:
            tr, te = CELLS[c]
            if mname == "MIL":
                P = mil[(tr, te)].reindex(C.index).values
            else:
                milA = {k: v.reindex(C.index).values for k, v in mil.items() if v is not None}
                qcols = [q for q in Qs["5mm"].columns if q.startswith("q_") and q in (Qs["thin"].columns if Qs.get("thin") is not None else [])]
                qx = {r: Qs[r].reindex(C.index)[qcols].values.astype(float) for r in ("thin", "5mm") if Qs.get(r) is not None}
                pr = {k: v.reindex(C.index).values for k, v in prb.items() if v is not None} if need_p else None
                P = stack_cell(C, fold, y, tr, te, milA, qx, pr)
                np.savez(M + f"/tables/oof_{mname}_cell{c}{a.tag}.npz", vol=C.index.values, P=P)
            S[c] = scores3(P)
        W = boot_counts(C.patient_id.values, a.B, 0)
        for mid, nm, key, pf, nf in METRICS:
            Pm, Nm = (pf(C).values & ~np.isnan(age)), (nf(C).values & ~np.isnan(age))
            WP, WN = W[:, Pm], W[:, Nm]
            bs = {}
            for c in cells:
                s = S[c][key]
                d = s[Pm][:, None] - s[Nm][None]
                G = ((d > 0) + 0.5 * (d == 0)).astype(np.float32)
                b = ((WP @ G) * WN).sum(1) / (WP.sum(1) * WN.sum(1))
                near = (np.abs(age[Pm][:, None] - age[Nm][None]) <= 2.0).astype(np.float32)
                bm = ((WP @ (G * near)) * WN).sum(1) / ((WP @ near) * WN).sum(1)
                am = float((G * near).sum() / near.sum())
                bs[c] = (float(G.mean()), b, am, bm)
                tr, te = CELLS[c]
                rows_out.append(dict(model=mname, 模型=MNAME[mname], cell=f"格{c}", train=tr, test=te, 指標=mid, 指標名稱=nm,
                                     n_pos=int(Pm.sum()), n_neg=int(Nm.sum()), AUROC=bs[c][0],
                                     CI_lo=float(np.percentile(b, 2.5)), CI_hi=float(np.percentile(b, 97.5)),
                                     AUROC_age2=am, age2_CI_lo=float(np.percentile(bm, 2.5)), age2_CI_hi=float(np.percentile(bm, 97.5))))
            for c1, c2 in DELTAS:
                if c1 in bs and c2 in bs:
                    db = bs[c1][1] - bs[c2][1]
                    dm = bs[c1][3] - bs[c2][3]
                    drows.append(dict(model=mname, 模型=MNAME[mname], 比較=f"格{c1}−格{c2}", 指標=mid, delta=bs[c1][0] - bs[c2][0],
                                      CI_lo=float(np.percentile(db, 2.5)), CI_hi=float(np.percentile(db, 97.5)),
                                      p_boot_le0=float((db <= 0).mean()), delta_age2=bs[c1][2] - bs[c2][2],
                                      age2_CI_lo=float(np.percentile(dm, 2.5)), age2_CI_hi=float(np.percentile(dm, 97.5))))
            print(mname, mid, {c: round(bs[c][0], 4) for c in cells}, flush=True)
    os.makedirs(M + "/tables", exist_ok=True)
    pd.DataFrame(rows_out).to_csv(M + f"/tables/xres_model_auroc{a.tag}.csv", index=False)
    pd.DataFrame(drows).to_csv(M + f"/tables/xres_model_delta{a.tag}.csv", index=False)
    print("written tables/xres_model_auroc.csv, xres_model_delta.csv")


if __name__ == "__main__":
    main()
