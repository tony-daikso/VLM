#!/usr/bin/env python3
"""fibrosis_greyzone_exp — decide the 纖維化後遺症 grey zone (negatives whose report mentions ONLY linear / plate / subsegmental /
band atelectasis, grey_atel == True, train n = 2,136) by training.

variants (only the TRAINING label of grey cases changes; same folds, same configs):
  A : grey masked            (existing: fibrosis_3class/work/oof_probs.npz, fibrosis_mil/runs/full_c1, stack_oof.npz)
  B : grey = 陰性 (class 0)
  C : grey = 輕微疤痕或條帶 (class 1)
pipeline per variant: R3 (multinomial LR, arm A 28 opt6 v6 features, C = 0.1, fold-nested) -> MIL c1 5-fold CV (nano5) ->
stack (MIL ov/mild + R3 ov/mild + logit R2, multinomial LR, fold-nested on OOF) — identical to fibrosis_mil/src/fm_eval.py.

stages
  r3 <V>     : R3 OOF probs for variant V (A is re-run only as a reproduction check against the stored file)
  stack <V>  : stack OOF for variant V (needs runs/<V>/mil_oof.csv); A reproduction check vs stored stack_oof.npz
  eval       : fixed non-grey subsets M1 / M1a / M2 / M3 (+ D0 continuity), raw + age-matched (5-y bins, #pos-weighted) AUROC,
               patient bootstrap 1000, paired Δ vs A; grey-zone scoring table.  train OOF only.
  final <V>  : ONE dev evaluation for the chosen variant (refit R3 + stack on all train; MIL dev preds from nano5 final job).
test_locked / official valid never read."""
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

O = "/media/daikso/Tony/CT-rate/owl18"
sys.path.insert(0, O + "/fibrosis_analysis/src")
sys.path.insert(0, O + "/fibrosis_3class/src")
sys.path.insert(0, O + "/fibrosis_mil/src")
from fa_common import auroc, boot_counts, fmt, logit, md_table, strat_auc  # noqa: E402

GZ = O + "/fibrosis_greyzone_exp"
RUNS, TB, WK = GZ + "/runs", GZ + "/tables", GZ + "/work"
FM = O + "/fibrosis_mil"
LABF = O + "/fibrosis_3class/labels_fib3_v1.csv"
GREY_LABEL = {"A": np.nan, "B": 0.0, "C": 1.0}
VNAME = {"A": "A 灰區遮罩", "B": "B 灰區＝陰性", "C": "C 灰區＝輕微疤痕或條帶"}
CLS = ["陰性", "輕微疤痕或條帶", "明顯纖維化"]
R3_C = 0.1
NB = 1000
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def labels():
    L = pd.read_csv(LABF).set_index("volume")
    return L


def train_label(L, V):
    y = L.fib3.values.astype(float).copy()
    g = L.grey_atel.values.astype(bool)
    y[g] = GREY_LABEL[V]
    return y


def scores3(P):
    lp = np.log(np.clip(P, 1e-12, 1.0))
    return {"ov": lp[:, 2] - lp[:, 0], "mild": lp[:, 1] - lp[:, 0],
            "any": np.log(np.clip(1 - P[:, 0], 1e-12, 1.0)) - lp[:, 0], "ov_vs_mild": lp[:, 2] - lp[:, 1]}


# ------------------------------------------------------------------------------------------------ R3
def stage_r3(V):
    import fib3
    L = labels()
    trm = (L.split == "train").values
    fold = L.fold.values.astype(float)
    y = np.where(trm, train_label(L, V), np.nan)              # dev labels never used here
    X, names = fib3.features("A", L.index, trm)
    assert X.shape[1] == 28, X.shape
    P = fib3.oof_probs(X, y, trm, fold, R3_C, n_jobs=5)
    os.makedirs(f"{RUNS}/{V}", exist_ok=True)
    if V == "A":
        z = np.load(O + "/fibrosis_3class/work/oof_probs.npz", allow_pickle=True)
        assert (z["vol"] == np.array(L.index[trm])).all()
        log("A reproduction max |ΔP| vs stored R3 OOF:", float(np.abs(z["P"] - P[trm]).max()))
        return
    np.savez(f"{RUNS}/{V}/r3_oof.npz", vol=np.array(L.index[trm]), P=P[trm])
    # fold models (weights) for reuse
    lab = trm & ~np.isnan(y)
    ms = {k: fib3.fit_mn(X[lab & (fold != k)], y[lab & (fold != k)].astype(int), R3_C) for k in range(5)}
    joblib.dump({"fold_models": ms, "features": names, "C": R3_C, "grey_label": GREY_LABEL[V]}, f"{RUNS}/{V}/r3_fold_models.joblib")
    log(V, "R3 OOF saved; train label counts", pd.Series(y[trm]).value_counts(dropna=False).to_dict())


def r3_oof(V):
    f = O + "/fibrosis_3class/work/oof_probs.npz" if V == "A" else f"{RUNS}/{V}/r3_oof.npz"
    z = np.load(f, allow_pickle=True)
    return pd.DataFrame(z["P"], index=z["vol"], columns=["r0", "r1", "r2"])


def mil_oof(V):
    f = FM + "/runs/full_c1/oof.csv" if V == "A" else f"{RUNS}/{V}/mil_oof.csv"
    return pd.read_csv(f).set_index("volume")[["p0", "p1", "p2"]]


# ------------------------------------------------------------------------------------------------ stack (= fm_eval.py)
def frame(V):
    L = labels()
    C = L[L.split == "train"].copy()
    M = pd.read_pickle(O + "/fibrosis_analysis/work/master.pkl")
    C["s_r2"] = M.s.reindex(C.index).values
    C = C.join(r3_oof(V)).join(mil_oof(V), how="inner")
    assert C[["s_r2", "r0", "p0"]].notna().all().all(), "missing scores"
    C["y_tr"] = train_label(C, V)
    return C


def feats(C):
    a = scores3(C[["p0", "p1", "p2"]].values); r = scores3(C[["r0", "r1", "r2"]].values)
    return np.c_[a["ov"], a["mild"], r["ov"], r["mild"], logit(C.s_r2.values)]


def fit_stack(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)).fit(X, y)


def stage_stack(V):
    C = frame(V)
    X = feats(C); y = C.y_tr.values; f = C.fold.values.astype(int)
    P = np.full((len(C), 3), np.nan); ms = {}
    for k in range(5):
        tr = (f != k) & ~np.isnan(y)
        ms[k] = fit_stack(X[tr], y[tr].astype(int)); P[f == k] = ms[k].predict_proba(X[f == k])
    if V == "A":
        z = np.load(FM + "/runs/full_c1/stack_oof.npz", allow_pickle=True)
        S = pd.DataFrame(z["P"], index=z["vol"]).reindex(C.index).values
        log("A reproduction max |ΔP| vs stored stack OOF:", float(np.abs(S - P).max()), "n", len(C))
        return
    np.savez(f"{RUNS}/{V}/stack_oof.npz", vol=np.array(C.index), P=P)
    joblib.dump({"fold_models": ms, "features": ["MIL ov", "MIL mild", "R3 ov", "R3 mild", "logit R2"]},
                f"{RUNS}/{V}/stack_fold_models.joblib")
    log(V, "stack OOF saved", len(C), pd.Series(y).value_counts(dropna=False).to_dict())


def stack_oof(V):
    f = FM + "/runs/full_c1/stack_oof.npz" if V == "A" else f"{RUNS}/{V}/stack_oof.npz"
    z = np.load(f, allow_pickle=True)
    return pd.DataFrame(z["P"], index=z["vol"], columns=["q0", "q1", "q2"])


# ------------------------------------------------------------------------------------------------ evaluation
# metric id, name, score key, positive rule, negative rule  (all rules on the ORIGINAL label file; grey never in M1–M3)
NONGREY_NEG = lambda L: (L.fib3 == 0) & ~L.grey_atel.astype(bool)
ABSENT = lambda L: NONGREY_NEG(L) & L.neg_type.isin(["absent_整體正常句", "absent_明確否認"])
METRICS = [
    ("M1", "明顯纖維化 對 全部非灰區陰性【選擇用】", "ov", lambda L: L.fib3 == 2, NONGREY_NEG),
    ("M1a", "明顯纖維化 對 明確無異常陰性（absent）", "ov", lambda L: L.fib3 == 2, ABSENT),
    ("M2", "輕微疤痕或條帶 對 非灰區陰性【選擇用】", "mild", lambda L: L.fib3 == 1, NONGREY_NEG),
    ("M3", "明顯纖維化 對 輕微疤痕或條帶", "ov_vs_mild", lambda L: L.fib3 == 2, lambda L: L.fib3 == 1),
    ("D0", "任一陽性 對 全部陰性（含灰區，僅供延續）", "any", lambda L: L.fib3.isin([1, 2]),
     lambda L: (L.fib3 == 0) | L.grey_atel.astype(bool)),
]


class BootAUC:
    """weighted AUROC for many bootstrap weight vectors at once, for a fixed (y, s); plus 5-y-bin #pos-weighted strat AUROC."""

    def __init__(self, y, s, age, W):
        self.y, self.s, self.age, self.W = y.astype(float), s.astype(float), age.astype(float), W

    @staticmethod
    def _auc(y, s, W):                       # W [B, n] -> [B]
        if y.min() == y.max():
            return None
        _, inv = np.unique(s, return_inverse=True)
        G = sparse.csr_matrix((np.ones(len(s)), (np.arange(len(s)), inv)), shape=(len(s), inv.max() + 1))
        GT = G.T.tocsr()
        NW = np.asarray(GT @ (W * (1 - y)).T).T; PW = np.asarray(GT @ (W * y).T).T
        below = np.cumsum(NW, 1) - 0.5 * NW
        num = (PW * below).sum(1); den = PW.sum(1) * NW.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den, PW.sum(1)

    def raw(self):
        return self._auc(self.y, self.s, self.W)[0]

    def strat(self):
        b = np.floor(self.age / 5)
        num = np.zeros(self.W.shape[0]); den = np.zeros(self.W.shape[0])
        for v in np.unique(b[~np.isnan(b)]):
            m = b == v
            r = self._auc(self.y[m], self.s[m], self.W[:, m])
            if r is None:
                continue
            a, npos = r
            ok = np.isfinite(a) & (npos > 0) & np.isfinite(npos)
            num[ok] += a[ok] * npos[ok]; den[ok] += npos[ok]
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den


def point_metrics(y, s, age):
    return auroc(y, s), strat_auc(y, s, age)


def stage_eval():
    L = labels(); L = L[L.split == "train"]
    F = {}
    for V in "ABC":
        if V != "A" and not os.path.exists(f"{RUNS}/{V}/stack_oof.npz"):
            log("skip variant", V, "(not ready)"); continue
        x = r3_oof(V).join(mil_oof(V), how="inner").join(stack_oof(V), how="inner")
        F[V] = x
    common = sorted(set.intersection(*[set(x.index) for x in F.values()]))
    L = L.loc[common]
    log("evaluation cohort", len(L), "variants", list(F))
    W = boot_counts(L.patient_id.values, NB, 0)
    age = L.age.values.astype(float)
    MODELS = {"STACK": ("堆疊（MIL＋R3＋R2）", ["q0", "q1", "q2"]), "MIL": ("MIL 單獨", ["p0", "p1", "p2"]),
              "R3": ("R3 三類頭", ["r0", "r1", "r2"])}
    rows = []
    for mid, nm, key, pf, nf in METRICS:
        P_, N_ = pf(L).values, nf(L).values
        m = (P_ | N_) & ~np.isnan(age)
        y = P_[m].astype(float)
        for mk, (mname, cols) in MODELS.items():
            res = {}
            for V, x in F.items():
                s = scores3(x.loc[common, cols].values)[key][m]
                ba = BootAUC(y, s, age[m], W[:, m])
                res[V] = (point_metrics(y, s, age[m]), ba.raw(), ba.strat())
            for V in F:
                (pa, ps), br, bs = res[V]
                r = {"指標": mid, "定義": nm, "模型": mname, "variant": VNAME[V], "n 陽": int(P_[m].sum()), "n 陰": int(N_[m].sum()),
                     "AUROC": pa, "AUROC CI 低": np.nanpercentile(br, 2.5), "AUROC CI 高": np.nanpercentile(br, 97.5),
                     "年齡配對（5 歲層加權）": ps, "年齡配對 CI 低": np.nanpercentile(bs, 2.5), "年齡配對 CI 高": np.nanpercentile(bs, 97.5)}
                if V != "A":
                    (qa, qs), qbr, qbs = res["A"]
                    r["Δ AUROC vs A"] = pa - qa
                    r["Δ AUROC CI 低"], r["Δ AUROC CI 高"] = np.nanpercentile(br - qbr, [2.5, 97.5])
                    r["Δ 年齡配對 vs A"] = ps - qs
                    r["Δ 年齡配對 CI 低"], r["Δ 年齡配對 CI 高"] = np.nanpercentile(bs - qbs, [2.5, 97.5])
                rows.append(r)
            log(mid, mk, {V: (round(res[V][0][0], 4), round(res[V][0][1], 4)) for V in F})
    R = pd.DataFrame(rows)
    R.to_csv(TB + "/metrics_oof_variants.csv", index=False)
    # grey-zone scoring (OOF; grey never in any fold's training set for A, in other folds' training sets for B/C)
    g = L.grey_atel.values.astype(bool)
    grows = []
    for V, x in F.items():
        for mk, (mname, cols) in MODELS.items():
            P = x.loc[common, cols].values[g]
            am = P.argmax(1)
            r = {"variant": VNAME[V], "模型": mname, "n 灰區": int(g.sum())}
            for k in range(3):
                r[f"argmax {CLS[k]} %"] = 100 * (am == k).mean()
            for k in range(3):
                r[f"p({CLS[k]}) 中位數"] = float(np.median(P[:, k]))
            # where grey sits relative to non-grey negatives / 輕微 on the M2 score (median rank percentile)
            s_all = scores3(x.loc[common, cols].values)["mild"]
            neg = NONGREY_NEG(L).values; mild = (L.fib3 == 1).values
            r["灰區 輕微分數 在非灰區陰性中的百分位（中位數）"] = float(np.median([(s_all[neg] < v).mean() * 100 for v in s_all[g]]))
            r["灰區 輕微分數 在輕微中的百分位（中位數）"] = float(np.median([(s_all[mild] < v).mean() * 100 for v in s_all[g]]))
            grows.append(r)
    G = pd.DataFrame(grows)
    G.to_csv(TB + "/greyzone_scoring_oof.csv", index=False)
    # per-fold stack M1 / M2 for stability
    frows = []
    for V, x in F.items():
        for k in range(5):
            fk = (L.fold.values == k)
            for mid, key, pf, nf in [("M1", "ov", METRICS[0][3], METRICS[0][4]), ("M2", "mild", METRICS[2][3], METRICS[2][4])]:
                P_, N_ = pf(L).values & fk, nf(L).values & fk
                m = P_ | N_
                s = scores3(x.loc[common, ["q0", "q1", "q2"]].values)[key]
                frows.append({"variant": VNAME[V], "fold": k, "指標": mid, "堆疊 AUROC": auroc(P_[m].astype(float), s[m]),
                              "堆疊 年齡配對": strat_auc(P_[m].astype(float), s[m], age[m])})
    pd.DataFrame(frows).to_csv(TB + "/per_fold_stack_oof.csv", index=False)
    show = ["指標", "模型", "variant", "n 陽", "n 陰", "AUROC", "年齡配對（5 歲層加權）", "Δ AUROC vs A", "Δ AUROC CI 低", "Δ AUROC CI 高",
            "Δ 年齡配對 vs A", "Δ 年齡配對 CI 低", "Δ 年齡配對 CI 高"]
    print(md_table(R[R["模型"].str.startswith("堆疊")][[c for c in show if c in R.columns]]))
    print(md_table(G))
    log("eval done")


# ------------------------------------------------------------------------------------------------ dev (chosen variant only)
def stage_final(V):
    assert V in ("B", "C"), "A's dev numbers already exist (fibrosis_mil/tables/metrics_dev_full_c1.csv)"
    done = WK + "/final.done"
    assert not os.path.exists(done), "dev already evaluated once"
    import fib3
    L = labels()
    trm = (L.split == "train").values; dvm = (L.split == "dev").values
    X, _ = fib3.features("A", L.index, trm)
    y = np.where(trm, train_label(L, V), np.nan)
    lab = trm & ~np.isnan(y)
    m3 = fib3.fit_mn(X[lab], y[lab].astype(int), R3_C)
    Pr3d = m3.predict_proba(X[dvm])
    joblib.dump(m3, f"{RUNS}/{V}/r3_final.joblib")
    np.savez(f"{RUNS}/{V}/r3_dev.npz", vol=np.array(L.index[dvm]), P=Pr3d)
    M = pd.read_pickle(O + "/fibrosis_analysis/work/master.pkl")
    Ct = frame(V)
    Cd = L[dvm].copy(); Cd["s_r2"] = M.s.reindex(Cd.index).values
    Cd = Cd.join(pd.DataFrame(Pr3d, index=L.index[dvm], columns=["r0", "r1", "r2"]))
    Cd = Cd.join(pd.read_csv(f"{RUNS}/{V}/mil_dev.csv").set_index("volume")[["p0", "p1", "p2"]], how="inner")
    yt = Ct.y_tr.values; ok = ~np.isnan(yt)
    ms = fit_stack(feats(Ct)[ok], yt[ok].astype(int))
    joblib.dump(ms, f"{RUNS}/{V}/stack_final.joblib")
    Pst = ms.predict_proba(feats(Cd))
    np.savez(f"{RUNS}/{V}/stack_dev.npz", vol=np.array(Cd.index), P=Pst)
    # A's dev predictions (existing) on the same dev cases
    za = np.load(FM + "/runs/full_c1/stack_dev.npz", allow_pickle=True)
    Pa = pd.DataFrame(za["P"], index=za["vol"]).reindex(Cd.index).values
    assert np.isfinite(Pa).all()
    W = boot_counts(Cd.patient_id.values, NB, 1)
    age = Cd.age.values.astype(float)
    rows = []
    for mid, nm, key, pf, nf in METRICS:
        P_, N_ = pf(Cd).values, nf(Cd).values
        m = (P_ | N_) & ~np.isnan(age); y = P_[m].astype(float)
        res = {}
        for tag, P in (("A", Pa), (V, Pst)):
            s = scores3(P)[key][m]; ba = BootAUC(y, s, age[m], W[:, m])
            res[tag] = (point_metrics(y, s, age[m]), ba.raw(), ba.strat())
        for tag in ("A", V):
            (pa, ps), br, bs = res[tag]
            r = {"資料": "dev", "指標": mid, "定義": nm, "variant": VNAME[tag], "n 陽": int(P_[m].sum()), "n 陰": int(N_[m].sum()),
                 "AUROC": pa, "AUROC CI 低": np.nanpercentile(br, 2.5), "AUROC CI 高": np.nanpercentile(br, 97.5),
                 "年齡配對（5 歲層加權）": ps, "年齡配對 CI 低": np.nanpercentile(bs, 2.5), "年齡配對 CI 高": np.nanpercentile(bs, 97.5)}
            if tag != "A":
                (qa, qs), qbr, qbs = res["A"]
                r["Δ AUROC vs A"] = pa - qa; r["Δ AUROC CI 低"], r["Δ AUROC CI 高"] = np.nanpercentile(br - qbr, [2.5, 97.5])
                r["Δ 年齡配對 vs A"] = ps - qs; r["Δ 年齡配對 CI 低"], r["Δ 年齡配對 CI 高"] = np.nanpercentile(bs - qbs, [2.5, 97.5])
            rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(TB + f"/metrics_dev_{V}.csv", index=False)
    open(done, "w").write(time.strftime("%F %T") + f" variant={V}\n")
    print(md_table(R))


if __name__ == "__main__":
    os.makedirs(TB, exist_ok=True); os.makedirs(WK, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
    st = sys.argv[1]
    {"r3": lambda: stage_r3(sys.argv[2]), "stack": lambda: stage_stack(sys.argv[2]), "eval": stage_eval,
     "final": lambda: stage_final(sys.argv[2])}[st]()
