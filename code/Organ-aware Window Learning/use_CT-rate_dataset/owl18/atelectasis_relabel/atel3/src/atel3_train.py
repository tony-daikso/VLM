#!/usr/bin/env python3
"""atel3: three-class atelectasis head (0 陰性 / 1 不嚴重 / 2 嚴重), recipe = fibrosis R3 (fibrosis_3class /
fibrosis_greyzone_exp): ONE multinomial logistic regression (StandardScaler, class_weight balanced, C = 0.1) on the
current atelectasis stacker inputs (27 d: 8 stack_radar5_owl3 base logits + ens5_mt6_w0 + at_max_w0 + cross17), nested
by split.csv fold (train 5-fold, patient-grouped); dev = full-train refit.
  features  v7 (main): the phase-1 bases / heads retrained on the v7_atel labels (root_v7atel)
            v6 (sensitivity): the original v6 bases / heads (A6000 backup)
  grey-zone rows (unmentioned, linear / band density wording, no atelectasis word; label 0):
            (a) trained as class 0   (b) masked (no loss).  Choice = max train-OOF S1 age-matched AUROC (v7 features).
            In EVERY evaluation the grey rows are negatives (user definition).
Scores: severe = P(2); any positive = P(1) + P(2).  References: old binary (opt6 final v6 calibrated) and the phase-1
binary model (opt6 final v7_atel calibrated).  OOF main; dev direction only.  Patient bootstrap 1000; age-matched = +-2 y.
test_locked / official valid never opened.  usage: atel3_train.py run"""
import json
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/src")
from at_common import FINDINGS, auroc, matched_auc, boot_counts, fmt, logit  # noqa: E402

A = "/media/daikso/Tony/CT-rate/owl18/atelectasis_relabel"
B = A + "/atel3"
R7 = A + "/root_v7atel"
BK = "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18"
A6 = "/home/advantech/Desktop/Tony/VLM/ctrate_owl18"
F, PE = "atelectasis", "pleural_effusion"
FI = FINDINGS.index(F)
EXTRAS = ["ens5_mt6_w0", "at_max_w0"]           # opt6 choice_v1 for atelectasis (+ cross17)
C_R3 = 0.1
NB = 1000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ data
L = pd.read_csv(B + "/labels_atel3_v1.csv", index_col="volume")
Mst = pd.read_pickle("/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/work/master.pkl").reindex(L.index)
L["status"] = Mst.status.values; L["pe"] = Mst["y_" + PE].values; L["s_old"] = Mst.s.values
S7 = pd.concat([pd.read_csv(R7 + "/opt6/final/v7_atel/calibrated/scores_train_oof_prob.csv", index_col="volume"),
                pd.read_csv(R7 + "/opt6/final/v7_atel/calibrated/scores_dev_prob.csv", index_col="volume")]).reindex(L.index)
L["s_v7"] = S7[F].values
assert L[["s_old", "s_v7"]].notna().all().all()
trm = (L.split == "train").values; dvm = (L.split == "dev").values
fold = L.fold.values.astype(float)


def load_feats(root, vols):
    meta = json.load(open(root + "/owl_probe/full/runs/stack_radar5_owl3/meta.json"))
    dirs = [d.replace(A6, BK) for d in meta["base_dirs"]]

    def rd(od, cols):   # owl_probe.read_any: OOF rows (train) + dev rows (full refit); nothing else is read
        o = pd.read_csv(os.path.join(od, "oof_scores.csv")).drop(columns=["fold"], errors="ignore")
        d = pd.read_csv(os.path.join(od, "dev_scores.csv"))
        return pd.concat([o, d]).drop_duplicates("volume").set_index("volume").reindex(vols)[cols].values.astype(np.float64)
    Z = np.stack([logit(rd(od, FINDINGS)) for od in dirs], 1)
    ex = np.stack([logit(rd(root + "/opt6/runs/" + e, [F])[:, 0]) for e in EXTRAS], 1)
    X = np.c_[Z[:, :, FI], ex, np.delete(Z.mean(1), FI, 1)]
    assert np.isfinite(X).all() and X.shape[1] == 27
    names = list(meta["bases"]) + EXTRAS + ["cross17:" + f for f in FINDINGS if f != F]
    return X, names, dirs


def fit_mn(X, y, C=C_R3):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000)).fit(X, y)


def train_variant(X, grey_mode):
    """returns OOF probs (train rows), dev probs (full refit), fold models, full model."""
    y = L.atel3.values.astype(float).copy()
    lab = trm & ~np.isnan(y)
    if grey_mode == "b":
        lab &= ~(L.grey.values == 1)
    folds = sorted(set(fold[trm].astype(int)))
    ms = Parallel(n_jobs=5)(delayed(fit_mn)(X[lab & (fold != k)], y[lab & (fold != k)].astype(int)) for k in folds)
    P = np.full((len(L), 3), np.nan)
    for k, m in zip(folds, ms):
        sel = trm & (fold == k); P[sel] = m.predict_proba(X[sel])
    full = fit_mn(X[lab], y[lab].astype(int))
    P[dvm] = full.predict_proba(X[dvm])
    return P, dict(zip(folds, ms)), full, int(lab.sum())


# ------------------------------------------------------------------ metrics
class AgeM:
    """exact +-tol matched AUROC (radar_probe.matched_auc) for many bootstrap weight vectors (integer ages)."""

    def __init__(self, y, s, age, tol=2):
        ok = ~np.isnan(y) & ~np.isnan(s) & ~np.isnan(age)
        self.idx = np.where(ok)[0]
        y, s, age = y[ok], s[ok], age[ok].astype(int)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        self.g = []
        for a in np.unique(age[pos]):
            p = pos[age[pos] == a]; n = neg[np.abs(age[neg] - a) <= tol]
            if len(n):
                n = n[np.argsort(s[n], kind="mergesort")]; sn = s[n]
                self.g.append((p, n, np.searchsorted(sn, s[p], "left"), np.searchsorted(sn, s[p], "right")))

    def __call__(self, w=None):
        w = np.ones(len(self.idx)) if w is None else np.asarray(w, float)[self.idx]
        num = den = 0.0
        for p, n, lo, hi in self.g:
            cw = np.r_[0.0, np.cumsum(w[n])]; wp = w[p]
            num += (wp * (cw[lo] + .5 * (cw[hi] - cw[lo]))).sum(); den += wp.sum() * cw[-1]
        return num / den if den else np.nan


def metric_defs(d):
    a3 = d.atel3.values
    nope = d.pe.values != 1
    return [
        ("S1", "嚴重 對 陰性【主指標】", "sev", np.where(a3 == 2, 1, np.where(a3 == 0, 0, np.nan))),
        ("S1a", "嚴重 對 明確正常（absent）", "sev", np.where(a3 == 2, 1, np.where((a3 == 0) & (d.status.values == "absent"), 0, np.nan))),
        ("S1b", "嚴重 對 陰性，排除所有有肋膜積液者", "sev", np.where((a3 == 2) & nope, 1, np.where((a3 == 0) & nope, 0, np.nan))),
        ("S2", "不嚴重 對 陰性", "any", np.where(a3 == 1, 1, np.where(a3 == 0, 0, np.nan))),
        ("S3", "嚴重 對 不嚴重", "sev", np.where(a3 == 2, 1, np.where(a3 == 1, 0, np.nan))),
        ("B6", "延續：舊 v6 二元定義", "any", d.y6.values.astype(float)),
        ("B7", "延續：第一階段新二元定義（v7）", "any", d.y7.values.astype(float)),
    ]


def evaluate(d, P, W=None, models=("old", "v7", "new")):
    sc = {"old": {"sev": d.s_old.values, "any": d.s_old.values}, "v7": {"sev": d.s_v7.values, "any": d.s_v7.values},
          "new": {"sev": P[:, 2], "any": P[:, 1] + P[:, 2]}}
    age = d.age.values.astype(float)
    rows = []
    for mid, nm, key, y in metric_defs(d):
        r = {"指標": mid, "名稱": nm, "陽性": int(np.nansum(y == 1)), "陰性": int(np.nansum(y == 0))}
        boots = {}
        for m in models:
            s = sc[m][key]; am = AgeM(y, s, age)
            r[f"{m}"] = auroc(y, s); r[f"{m}_am"] = am()
            if W is not None:
                boots[m] = (np.array([auroc(y, s, w) for w in W]), np.array([am(w) for w in W]))
                r[f"{m}_ci"] = tuple(np.nanpercentile(boots[m][0], [2.5, 97.5]))
                r[f"{m}_am_ci"] = tuple(np.nanpercentile(boots[m][1], [2.5, 97.5]))
        if W is not None:
            for ref in ("old", "v7"):
                r[f"d_{ref}"] = r["new"] - r[ref]; r[f"d_{ref}_ci"] = tuple(np.nanpercentile(boots["new"][0] - boots[ref][0], [2.5, 97.5]))
                r[f"d_{ref}_am"] = r["new_am"] - r[f"{ref}_am"]
                r[f"d_{ref}_am_ci"] = tuple(np.nanpercentile(boots["new"][1] - boots[ref][1], [2.5, 97.5]))
        rows.append(r)
    return rows


def main():
    os.makedirs(B + "/models", exist_ok=True); os.makedirs(B + "/work", exist_ok=True); os.makedirs(B + "/tables", exist_ok=True)
    feats = {"v7": load_feats(R7, L.index), "v6": load_feats(BK, L.index)}
    Lt, Ld = L[trm], L[dvm]
    cand, res = [], {}
    for fs in ("v7", "v6"):
        X, names, dirs = feats[fs]
        for g in ("a", "b"):
            P, fm, full, nfit = train_variant(X, g)
            res[(fs, g)] = (P, fm, full, nfit)
            ro = evaluate(Lt, P[trm], None, models=("new",))
            r = {"特徵": fs, "灰區訓練": {"a": "(a) 當陰性", "b": "(b) 遮罩"}[g], "訓練例數": nfit}
            for x in ro:
                r[x["指標"] + " AUROC"] = x["new"]; r[x["指標"] + " 年齡配對"] = x["new_am"]
            cand.append(r); log(fs, g, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)})
    Cd = pd.DataFrame(cand); Cd.to_csv(B + "/tables/candidates_oof.csv", index=False)
    c7 = Cd[Cd["特徵"] == "v7"].set_index("灰區訓練")
    g_sel = "a" if c7.loc["(a) 當陰性", "S1 年齡配對"] >= c7.loc["(b) 遮罩", "S1 年齡配對"] else "b"
    sel = {"features": "v7", "grey": g_sel, "C": C_R3, "rule": "max train-OOF S1 (嚴重 vs 陰性) age-matched AUROC, v7 features",
           "S1_am_a": float(c7.loc["(a) 當陰性", "S1 年齡配對"]), "S1_am_b": float(c7.loc["(b) 遮罩", "S1 年齡配對"])}
    log("selection", sel)
    # save every variant's models (fold + full refit) and probs
    for (fs, g), (P, fm, full, nfit) in res.items():
        tag = f"{fs}_grey{g}"
        pickle.dump({"fold_models": fm, "full_model": full, "feature_names": feats[fs][1], "base_dirs": feats[fs][2],
                     "extras_dir": (R7 if fs == "v7" else BK) + "/opt6/runs", "classes": {0: "陰性", 1: "不嚴重", 2: "嚴重"},
                     "config": {"model": "StandardScaler + LogisticRegression(multinomial, lbfgs)", "C": C_R3, "class_weight": "balanced",
                                "max_iter": 5000, "grey": g, "folds": "split.csv fold (train 5-fold, patient-grouped)", "n_fit_full": nfit,
                                "labels": B + "/labels_atel3_v1.csv"}},
                    open(B + f"/models/atel3_{tag}.pkl", "wb"))
        pd.DataFrame(P, index=L.index, columns=["p0_neg", "p1_mild", "p2_severe"]).assign(split=L.split.values).loc[trm | dvm] \
            .to_csv(B + f"/work/probs_{tag}.csv", float_format="%.6f")
    # final metrics with CI for the selected variant and the other grey variant (v7 features), + v6-feature sensitivity
    Wo = boot_counts(Lt.patient_id.values, NB, 0); Wd = boot_counts(Ld.patient_id.values, NB, 1)
    allrows = []
    for (fs, g) in [("v7", g_sel), ("v7", "b" if g_sel == "a" else "a"), ("v6", g_sel)]:
        P = res[(fs, g)][0]
        for split, d, Pm, W in (("OOF", Lt, P[trm], Wo), ("dev", Ld, P[dvm], Wd)):
            for r in evaluate(d, Pm, W):
                allrows.append({"變體": f"{fs} 特徵＋灰區({g})" + ("【選定】" if (fs, g) == ("v7", g_sel) else ""), "split": split, **r})
            log("metrics", fs, g, split)
    Mx = pd.DataFrame(allrows); Mx.to_pickle(B + "/work/metrics_full.pkl")

    def c(x):
        return f"[{fmt(x[0])}, {fmt(x[1])}]"

    def dc(x):
        return f"[{x[0]:+.3f}, {x[1]:+.3f}]".replace("0.", ".")
    out = []
    for _, r in Mx.iterrows():
        out.append({"變體": r["變體"], "split": r.split, "指標": r["指標"], "名稱": r["名稱"], "陽性": r["陽性"], "陰性": r["陰性"],
                    "三類頭 AUROC": f"{fmt(r.new)} {c(r.new_ci)}", "三類頭 年齡配對": f"{fmt(r.new_am)} {c(r.new_am_ci)}",
                    "舊二元(v6) AUROC": f"{fmt(r.old)} {c(r.old_ci)}", "舊二元 年齡配對": f"{fmt(r.old_am)} {c(r.old_am_ci)}",
                    "第一階段二元(v7) AUROC": f"{fmt(r.v7)} {c(r.v7_ci)}", "v7 二元 年齡配對": f"{fmt(r.v7_am)} {c(r.v7_am_ci)}",
                    "Δ 對舊二元": f"{r.d_old:+.3f} {dc(r.d_old_ci)}".replace("0.", "."), "Δ 對 v7 二元": f"{r.d_v7:+.3f} {dc(r.d_v7_ci)}".replace("0.", "."),
                    "Δ年齡配對 對 v7 二元": f"{r.d_v7_am:+.3f} {dc(r.d_v7_am_ci)}".replace("0.", ".")})
    pd.DataFrame(out).to_csv(B + "/tables/metrics.csv", index=False)
    json.dump({"selection": sel, "n_boot": NB}, open(B + "/work/selection.json", "w"), ensure_ascii=False, indent=1)
    # confusion (argmax) for the selected variant
    P = res[("v7", g_sel)][0]; cm = []
    for split, msk in (("OOF", trm), ("dev", dvm)):
        d = L[msk]; ok = d.atel3.notna().values
        ct = pd.crosstab(d.atel3.values[ok].astype(int), P[msk][ok].argmax(1), rownames=["真實"], colnames=["預測"])
        for t in ct.index:
            cm.append({"split": split, "真實": int(t), **{f"預測{int(k)}": int(ct.loc[t, k]) for k in ct.columns}})
    pd.DataFrame(cm).to_csv(B + "/tables/confusion_argmax.csv", index=False)
    print(pd.DataFrame(out).to_string()); print(pd.DataFrame(cm).to_string())
    log("done")


if __name__ == "__main__":
    main()
