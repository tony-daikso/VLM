#!/usr/bin/env python3
"""fib5 — step 3 (CPU): evaluation of the 5 mm-compliant MIL (fib5_train.py) and of the 5-input stack built on it.

MIL alone            : 3-class probs (0 陰性 / 1 輕微 / 2 明顯), OOF by split.csv fold (cohort_full), dev = final.pt once.
5-input stack (info) : multinomial LR (StandardScaler, class_weight balanced, C=1) on [MIL ov, MIL mild, R3-5mm ov, R3-5mm mild,
                       logit R2-5mm] (the all5mm a5_fib_final recipe with the MIL swapped); OOF nested by fold, dev = refit on all
                       labelled train.  R3-5mm / R2-5mm = all5mm/heads/U6_stacks/out5mm (judged compliant; re-audited elsewhere).
Metrics (same as a5_fib_final): M1 明顯 vs 陰性【主】(ov), M1abs 明顯 vs 明確否認陰性 (ov), M2 輕微 vs 陰性 (mild), M3 任一陽性 vs 陰性 (any);
AUROC + patient bootstrap 1000 CI; age-matched = 5-y bins weighted by min(n_pos, n_neg); ±2 y matched.
The old (thin-mask) MIL is NOT read: the guard forbids every path under fibrosis_mil*/.
stages: oof | dev (once; refuses twice).  test_locked / official valid never read."""
import json
import os
import pickle
import sys
import time

FORBID = ("/CTDATA", "/owl18/masks/", "ft_cache", "crop_int16", "/fibrosis_mil", "valid_fixed", "test_locked", "/masks_thin")


def _audit(ev, args):
    if ev == "open" and args and isinstance(args[0], str):
        for f in FORBID:
            if f in args[0]:
                raise PermissionError(f"fib5 guard: forbidden path opened: {args[0]}")


sys.addaudithook(_audit)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

O = "/media/daikso/Tony/CT-rate/owl18"
F5 = O + "/fib5"
CFG = sys.argv[2] if len(sys.argv) > 2 else "full_c1_5mm"
RUN = f"{F5}/runs/{CFG}"
U6 = O + "/all5mm/heads/U6_stacks/out5mm"
TB = F5 + "/tables"
sys.path.insert(0, O + "/fibrosis_analysis/src")
from fa_common import boot_counts, logit  # noqa: E402

NB = 1000
AGE_TOL = 2.0
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def scores3(P):
    lp = np.log(np.clip(P, 1e-12, 1.0))
    return {"ov": lp[:, 2] - lp[:, 0], "mild": lp[:, 1] - lp[:, 0], "any": np.log(np.clip(1 - P[:, 0], 1e-12, 1.0)) - lp[:, 0]}


def fit_stack(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)).fit(X, y)


def load_frame(split):
    C = pd.read_csv(f"{F5}/work/{'cohort_full.csv' if split == 'train' else 'cohort_dev.csv'}").set_index("volume")
    assert set(C.split) == {split}
    mil = pd.read_csv(f"{RUN}/{'oof' if split == 'train' else 'dev'}.csv").set_index("volume")
    C = C.join(mil[["p0", "p1", "p2"]], how="inner")
    z = np.load(f"{U6}/R3/{'oof' if split == 'train' else 'dev'}_probs.npz", allow_pickle=True)
    C = C.join(pd.DataFrame(z["P"], index=z["vol"], columns=["q0", "q1", "q2"]))
    o = pd.read_csv(f"{U6}/R2/oof_scores.csv").drop(columns=["fold"], errors="ignore")
    d = pd.read_csv(f"{U6}/R2/dev_scores.csv")
    r2 = pd.concat([o, d]).drop_duplicates("volume").set_index("volume")["pulmonary_fibrotic_sequela"]
    C["s_r2_5"] = r2.reindex(C.index).values
    assert C[["p0", "q0", "s_r2_5"]].notna().all().all(), "missing MIL / R3-5mm / R2-5mm rows"
    return C


def feats(C):
    a = scores3(C[["p0", "p1", "p2"]].values); r = scores3(C[["q0", "q1", "q2"]].values)
    return np.c_[a["ov"], a["mild"], r["ov"], r["mild"], logit(C.s_r2_5.values)]


def stack_oof(C):
    X = feats(C); y = C.fib3.values; f = C.fold.values.astype(int)
    P = np.full((len(C), 3), np.nan)
    for k in sorted(set(f)):
        tr = (f != k) & ~np.isnan(y)
        P[f == k] = fit_stack(X[tr], y[tr].astype(int)).predict_proba(X[f == k])
    return P


METRICS = [("M1", "明顯纖維化 vs 陰性【主】", "ov", lambda C: C.fib3 == 2, lambda C: C.fib3 == 0),
           ("M1abs", "明顯纖維化 vs 明確否認（absent）陰性", "ov", lambda C: C.fib3 == 2, lambda C: (C.fib3 == 0) & (C.status_v6 == "absent")),
           ("M2", "輕微疤痕或條帶 vs 陰性", "mild", lambda C: C.fib3 == 1, lambda C: C.fib3 == 0),
           ("M3", "任一陽性 vs 陰性", "any", lambda C: C.fib3.isin([1, 2]), lambda C: C.fib3 == 0)]
NAMES = {"MIL5": "新 MIL 單獨（5 mm 合規）", "STACK5": "5 輸入堆疊（新 MIL＋R3-5mm＋R2-5mm）",
         "R3_5": "R3-5mm 單獨", "R2_5": "R2-5mm 單獨"}
PAIRS = [("STACK5", "R3_5"), ("MIL5", "R3_5"), ("STACK5", "MIL5")]


def all_scores(C, Pst):
    r25 = logit(C.s_r2_5.values)
    return {"MIL5": scores3(C[["p0", "p1", "p2"]].values), "STACK5": scores3(Pst), "R3_5": scores3(C[["q0", "q1", "q2"]].values),
            "R2_5": {k: r25 for k in ("ov", "mild", "any")}}


def pair_mats(sp, sn, ap, an):
    d = sp[:, None] - sn[None]
    G = ((d > 0) + 0.5 * (d == 0)).astype(np.float32)
    near = (np.abs(ap[:, None] - an[None]) <= AGE_TOL).astype(np.float32)
    return G, near


def boot_auc(G, near, WP, WN):
    t = WP @ G
    num = (t * WN).sum(1); den = WP.sum(1) * WN.sum(1)
    tm = WP @ (G * near); dm = (WP @ near * WN).sum(1)
    return num / den, (tm * WN).sum(1) / dm


def bin_auc_boot(G, binP, binN, WP, WN):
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
            G, near = pair_mats(s[P_], s[N_], age[P_], age[N_])
            b_auc, b_m = boot_auc(G, near, WP, WN)
            b_bin = bin_auc_boot(G, bP, bN, WP, WN)
            p_bin = bin_auc_boot(G, bP, bN, np.ones((1, P_.sum()), np.float32), np.ones((1, N_.sum()), np.float32))[0]
            res[mk] = (G.mean(), b_auc, p_bin, b_bin, (G * near).sum() / near.sum(), b_m)
            del G, near
        for mk in NAMES:
            pa, ba, pb, bb, pm, bm = res[mk]
            rows.append({"資料": tag, "指標": mid, "指標名稱": nm, "分數": key, "n 陽": int(P_.sum()), "n 陰": int(N_.sum()), "模型": NAMES[mk],
                         "key": mk, "AUROC": pa, "CI 低": np.percentile(ba, 2.5), "CI 高": np.percentile(ba, 97.5),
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
    os.makedirs(TB, exist_ok=True)
    Ct = load_frame("train")
    say("train rows", len(Ct), "labelled", int(Ct.fib3.notna().sum()))
    P_st = stack_oof(Ct)
    if st == "oof":
        R, D = evaluate(Ct, all_scores(Ct, P_st), "train OOF", 0)
        R.to_csv(f"{TB}/metrics_oof_{CFG}.csv", index=False); D.to_csv(f"{TB}/delta_oof_{CFG}.csv", index=False)
        np.savez(f"{RUN}/stack5_oof.npz", vol=np.array(Ct.index), P=P_st)
        rows = []
        S = scores3(Ct[["p0", "p1", "p2"]].values)["ov"]
        from fa_common import auroc
        for k in range(5):
            m = (Ct.fold.values == k) & Ct.fib3.isin([0, 2]).values
            rows.append({"fold": k, "n 明顯": int(((Ct.fold.values == k) & (Ct.fib3.values == 2)).sum()),
                         "n 陰性": int(((Ct.fold.values == k) & (Ct.fib3.values == 0)).sum()), "新 MIL M1": auroc(Ct.fib3.values[m] == 2, S[m])})
        pd.DataFrame(rows).to_csv(f"{TB}/per_fold_m1_{CFG}.csv", index=False); print(pd.DataFrame(rows))
    elif st == "dev":
        done = f"{RUN}/eval_dev.done"
        assert not os.path.exists(done), "dev already evaluated"
        Cd = load_frame("dev")
        ok = ~np.isnan(Ct.fib3.values)
        m = fit_stack(feats(Ct)[ok], Ct.fib3.values[ok].astype(int))
        Pd = m.predict_proba(feats(Cd))
        pickle.dump(dict(stack=m, features="MIL5 ov, MIL5 mild, R3-5mm ov, R3-5mm mild, logit R2-5mm", mil_cfg=CFG),
                    open(f"{RUN}/model_stack5.pkl", "wb"))
        np.savez(f"{RUN}/stack5_dev.npz", vol=np.array(Cd.index), P=Pd)
        R, D = evaluate(Cd, all_scores(Cd, Pd), "dev", 1)
        R.to_csv(f"{TB}/metrics_dev_{CFG}.csv", index=False); D.to_csv(f"{TB}/delta_dev_{CFG}.csv", index=False)
        open(done, "w").write(pd.Timestamp.now().isoformat())
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(R[["指標", "模型", "n 陽", "n 陰", "AUROC", "CI 低", "CI 高", "年齡配對(5歲層,min加權)", "±2歲配對"]].round(4).to_string())
        print(D.round(4).to_string())


if __name__ == "__main__":
    main()
