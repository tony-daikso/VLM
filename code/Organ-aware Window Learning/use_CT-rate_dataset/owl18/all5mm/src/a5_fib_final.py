#!/usr/bin/env python3
"""all5mm — 纖維化後遺症 final stack with all-5 mm base heads (CT-rate CPU).

Final stack (fibrosis_mil full_c1, fm_eval.py): multinomial LR (StandardScaler, class_weight balanced, C=1) on
[MIL ov, MIL mild, R3 ov, R3 mild, logit R2], 3 classes (陰性 / 輕微 / 明顯), grey zone + v6 uncertain masked,
"沒提到" counted as negative; OOF nested by split.csv fold on the full-train cohort (21,166), dev = refit on all train.
MIL full_c1 is already 5 mm-sim (unchanged).  Here R3 / R2 (thin OWL + RADAR bases) -> R3-5mm / R2-5mm (U6 outputs).
stages: oof -> tables/fibrosis_oof.csv ; dev (once, refuses twice) -> tables/fibrosis_dev.csv
Metrics: M1 明顯 vs 陰性 (main), M1abs 明顯 vs 明確否認 (absent) negatives only, M2 輕微 vs 陰性, M3 任一陽性 vs 陰性.
AUROC + patient bootstrap 1000 CI; age-matched = within 5-y age bins, AUROC weighted by min(n_pos, n_neg) of the bin
(bootstrap: weights re-computed from the resampled counts); ±2 y matched AUROC (fm_eval definition) also reported;
paired Δ on the same bootstrap draws (all-5 mm stack vs current mixed stack; R3-5mm vs R3; R2-5mm vs R2).
test_locked / official valid never read."""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

os.environ.setdefault("FM_COHORT", "cohort_full.csv")
O = "/media/daikso/Tony/CT-rate/owl18"
A5 = O + "/all5mm"
U6 = os.environ.get("A5_U6", A5 + "/heads/U6_stacks/out5mm")
U6T = os.environ.get("A5_U6_THIN", A5 + "/heads/U6_stacks/out_thinhw")      # same-hardware thin rebuild of R3 / R2
OUT = os.environ.get("A5_FIB_OUT", A5 + "/heads/fibrosis_stack")
TB = os.environ.get("A5_TB", A5 + "/tables")
sys.path.insert(0, O + "/fibrosis_mil/src")
import fm_eval as FE  # noqa: E402
from fa_common import auroc, boot_counts, logit  # noqa: E402

CFG = "full_c1"
NB = 1000
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def add_from(C, split, root, pre, r2col):
    z = np.load(f"{root}/R3/{'oof' if split == 'train' else 'dev'}_probs.npz", allow_pickle=True)
    r3 = pd.DataFrame(z["P"], index=z["vol"], columns=[f"{pre}0", f"{pre}1", f"{pre}2"])
    o = pd.read_csv(f"{root}/R2/oof_scores.csv").drop(columns=["fold"], errors="ignore")
    d = pd.read_csv(f"{root}/R2/dev_scores.csv")
    r2 = pd.concat([o, d]).drop_duplicates("volume").set_index("volume")["pulmonary_fibrotic_sequela"]
    C = C.join(r3)
    C[r2col] = r2.reindex(C.index).values
    assert C[[f"{pre}0", r2col]].notna().all().all(), f"missing R3 / R2 rows from {root}"
    return C


def add_5mm(C, split):
    return add_from(add_from(C, split, U6, "q", "s_r2_5"), split, U6T, "t", "s_r2_t")


def feats5(C, pre="q", r2col="s_r2_5"):
    a = FE.scores3(C[["p0", "p1", "p2"]].values); r = FE.scores3(C[[f"{pre}0", f"{pre}1", f"{pre}2"]].values)
    return np.c_[a["ov"], a["mild"], r["ov"], r["mild"], logit(C[r2col].values)]


def stack_oof(X, C):
    y = C.fib3.values; f = C.fold.values.astype(int)
    P = np.full((len(C), 3), np.nan)
    for k in sorted(set(f)):
        tr = (f != k) & ~np.isnan(y)
        P[f == k] = FE.fit_stack(X[tr], y[tr].astype(int)).predict_proba(X[f == k])
    return P


METRICS = [("M1", "明顯纖維化 vs 陰性【主】", "ov", lambda C: C.fib3 == 2, lambda C: C.fib3 == 0),
           ("M1abs", "明顯纖維化 vs 明確否認（absent）陰性", "ov", lambda C: C.fib3 == 2, lambda C: (C.fib3 == 0) & (C.status_v6 == "absent")),
           ("M2", "輕微疤痕或條帶 vs 陰性", "mild", lambda C: C.fib3 == 1, lambda C: C.fib3 == 0),
           ("M3", "任一陽性 vs 陰性", "any", lambda C: C.fib3.isin([1, 2]), lambda C: C.fib3 == 0)]
PAIRS = [("STACK5", "STACK_T"), ("STACK5", "STACK"), ("STACK_T", "STACK"), ("R3_5", "R3_T"), ("R3_5", "R3"), ("R3_T", "R3"),
         ("R2_5", "R2_T"), ("R2_5", "R2"), ("R2_T", "R2")]
NAMES = {"STACK": "現行正式堆疊（MIL 5mm＋R3／R2 薄切・A6000）", "STACK_T": "同硬體薄切堆疊（MIL＋R3／R2 薄切・重建）",
         "STACK5": "全 5 mm 堆疊（MIL＋R3-5mm＋R2-5mm）", "MIL": "MIL 單獨（5 mm，未變）",
         "R3": "R3 單獨・薄切正式", "R3_T": "R3 單獨・同硬體薄切", "R3_5": "R3 單獨・5 mm",
         "R2": "R2 單獨・薄切正式", "R2_T": "R2 單獨・同硬體薄切", "R2_5": "R2 單獨・5 mm"}


def all_scores(C, Pst, PstT, Pst5):
    r2, r2t, r25 = logit(C.s_r2.values), logit(C.s_r2_t.values), logit(C.s_r2_5.values)
    return {"STACK": FE.scores3(Pst), "STACK_T": FE.scores3(PstT), "STACK5": FE.scores3(Pst5), "MIL": FE.scores3(C[["p0", "p1", "p2"]].values),
            "R3": FE.scores3(C[["r0", "r1", "r2"]].values), "R3_T": FE.scores3(C[["t0", "t1", "t2"]].values),
            "R3_5": FE.scores3(C[["q0", "q1", "q2"]].values),
            "R2": {k: r2 for k in ("ov", "mild", "any")}, "R2_T": {k: r2t for k in ("ov", "mild", "any")}, "R2_5": {k: r25 for k in ("ov", "mild", "any")}}


def bin_auc_boot(G, binP, binN, WP, WN):
    """5-y-bin AUROC weighted by min(n_pos, n_neg) per bin; point (WP/WN = ones) or bootstrap rows."""
    num = np.zeros(WP.shape[0]); den = np.zeros(WP.shape[0])
    for b in np.intersect1d(np.unique(binP), np.unique(binN)):
        ip, iN = binP == b, binN == b
        wp, wn = WP[:, ip], WN[:, iN]
        sp, sn = wp.sum(1), wn.sum(1)
        ok = (sp > 0) & (sn > 0)
        a = np.zeros(WP.shape[0])
        a[ok] = ((wp @ G[np.ix_(ip, iN)]) * wn).sum(1)[ok] / (sp[ok] * sn[ok])
        w = np.where(ok, np.minimum(sp, sn), 0.0)
        num += a * w; den += w
    return num / np.where(den > 0, den, np.nan)


def evaluate(C, S, tag, seed):
    W = boot_counts(C.patient_id.values, NB, seed).astype(np.float32)
    age = C.age.values.astype(float)
    rows, drows = [], []
    for mid, nm, key, pf, nf in METRICS:
        P_, N_ = pf(C).values & ~np.isnan(age), nf(C).values & ~np.isnan(age)
        WP, WN = W[:, P_], W[:, N_]
        bP, bN = np.floor(age[P_] / 5), np.floor(age[N_] / 5)
        res = {}
        for mk in NAMES:
            s = S[mk][key]
            G, near = FE.pair_mats(s[P_], s[N_], age[P_], age[N_])
            b_auc, b_m = FE.boot_auc(G, near, WP, WN)
            b_bin = bin_auc_boot(G, bP, bN, WP, WN)
            p_bin = bin_auc_boot(G, bP, bN, np.ones((1, P_.sum()), np.float32), np.ones((1, N_.sum()), np.float32))[0]
            res[mk] = (G.mean(), b_auc, p_bin, b_bin, (G * near).sum() / near.sum(), b_m)
            del G, near
        for mk in NAMES:
            pa, ba, pb, bb, pm, bm = res[mk]
            rows.append({"資料": tag, "指標": mid, "指標名稱": nm, "n 陽": int(P_.sum()), "n 陰": int(N_.sum()), "模型": NAMES[mk], "key": mk,
                         "AUROC": pa, "CI 低": np.percentile(ba, 2.5), "CI 高": np.percentile(ba, 97.5),
                         "年齡配對(5歲層,min加權)": pb, "年齡配對 CI 低": np.nanpercentile(bb, 2.5), "年齡配對 CI 高": np.nanpercentile(bb, 97.5),
                         "±2歲配對": pm, "±2歲配對 CI 低": np.percentile(bm, 2.5), "±2歲配對 CI 高": np.percentile(bm, 97.5)})
        for mk, rf in PAIRS:
            q, r_ = res[rf], res[mk]
            drows.append({"資料": tag, "指標": mid, "模型": NAMES[mk], "對照": NAMES[rf], "Δ AUROC": r_[0] - q[0],
                          "Δ CI 低": np.percentile(r_[1] - q[1], 2.5), "Δ CI 高": np.percentile(r_[1] - q[1], 97.5),
                          "Δ 年齡配對": r_[2] - q[2], "Δ 年齡配對 CI 低": np.nanpercentile(r_[3] - q[3], 2.5),
                          "Δ 年齡配對 CI 高": np.nanpercentile(r_[3] - q[3], 97.5)})
        say(tag, mid, {k: round(float(res[k][0]), 4) for k in NAMES})
    return pd.DataFrame(rows), pd.DataFrame(drows)


def main():
    st = sys.argv[1]
    os.makedirs(OUT, exist_ok=True); os.makedirs(TB, exist_ok=True)
    Ct = add_5mm(FE.load_frame("train", CFG), "train")
    say("train rows", len(Ct))
    P_cur = stack_oof(FE.feats(Ct), Ct)
    ref = np.load(f"{FE.FM}/runs/{CFG}/stack_oof.npz", allow_pickle=True)
    pos = pd.Series(np.arange(len(ref["vol"])), index=ref["vol"]).reindex(Ct.index).values
    assert np.nanmax(np.abs(ref["P"][pos] - P_cur)) < 1e-6, "current mixed stack not reproduced"
    P_5 = stack_oof(feats5(Ct), Ct)
    P_T = stack_oof(feats5(Ct, "t", "s_r2_t"), Ct)
    if st == "oof":
        R, D = evaluate(Ct, all_scores(Ct, P_cur, P_T, P_5), "train OOF", 0)
        R.to_csv(f"{TB}/fibrosis_oof.csv", index=False); D.to_csv(f"{TB}/fibrosis_oof_delta.csv", index=False)
        np.savez(f"{OUT}/stack5_oof.npz", vol=np.array(Ct.index), P=P_5)
        np.savez(f"{OUT}/stack_thinhw_oof.npz", vol=np.array(Ct.index), P=P_T)
    elif st == "dev":
        done = f"{OUT}/dev.done"
        assert not os.path.exists(done), "dev already evaluated"
        Cd = add_5mm(FE.load_frame("dev", CFG), "dev")
        ok = ~np.isnan(Ct.fib3.values)
        m_cur = FE.fit_stack(FE.feats(Ct)[ok], Ct.fib3.values[ok].astype(int))
        m_5 = FE.fit_stack(feats5(Ct)[ok], Ct.fib3.values[ok].astype(int))
        m_T = FE.fit_stack(feats5(Ct, "t", "s_r2_t")[ok], Ct.fib3.values[ok].astype(int))
        Pd_cur, Pd_5 = m_cur.predict_proba(FE.feats(Cd)), m_5.predict_proba(feats5(Cd))
        Pd_T = m_T.predict_proba(feats5(Cd, "t", "s_r2_t"))
        refd = np.load(f"{FE.FM}/runs/{CFG}/stack_dev.npz", allow_pickle=True)
        posd = pd.Series(np.arange(len(refd["vol"])), index=refd["vol"]).reindex(Cd.index).values
        assert np.nanmax(np.abs(refd["P"][posd] - Pd_cur)) < 1e-6, "current mixed dev stack not reproduced"
        import pickle
        pickle.dump(dict(stack=m_5, features="MIL ov, MIL mild, R3-5mm ov, R3-5mm mild, logit R2-5mm"), open(f"{OUT}/model_stack5.pkl", "wb"))
        pickle.dump(dict(stack=m_T, features="MIL ov, MIL mild, R3-thinhw ov, mild, logit R2-thinhw"), open(f"{OUT}/model_stack_thinhw.pkl", "wb"))
        np.savez(f"{OUT}/stack5_dev.npz", vol=np.array(Cd.index), P=Pd_5)
        np.savez(f"{OUT}/stack_thinhw_dev.npz", vol=np.array(Cd.index), P=Pd_T)
        R, D = evaluate(Cd, all_scores(Cd, Pd_cur, Pd_T, Pd_5), "dev", 1)
        R.to_csv(f"{TB}/fibrosis_dev.csv", index=False); D.to_csv(f"{TB}/fibrosis_dev_delta.csv", index=False)
        open(done, "w").write(pd.Timestamp.now().isoformat())
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(R[["指標", "模型", "n 陽", "n 陰", "AUROC", "CI 低", "CI 高", "年齡配對(5歲層,min加權)"]]); print(D)


if __name__ == "__main__":
    main()
