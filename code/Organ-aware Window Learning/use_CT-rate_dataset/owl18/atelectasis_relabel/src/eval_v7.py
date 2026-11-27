#!/usr/bin/env python3
"""Evaluate the atelectasis relabel (v7_atel): old model (opt6 final v6 calibrated, master.pkl column s) vs new model
(opt6 final v7_atel calibrated, retrained on the v7_atel labels) under three scoring definitions:
  D1 v6      : original v6 labels
  D2 v7      : main — 154 (train) / 14 (dev) unmentioned + moderate/large pleural effusion -> positive, 761 / 102 -> excluded
  D3 v7-154  : v7 but the newly positive rows also excluded (gain must not come from detecting effusion)
train 5-fold OOF is the main evidence, dev only for direction. Patient-level bootstrap (1000) for AUROC CI, age-matched
AUROC CI and paired new-old delta CI. Age-matched AUROC = radar_probe.matched_auc (+-2 y), computed exactly via a
weighted per-age-window rank count (ages are integers), identical to at_common.matched_auc at unit weights.
Also: subgroups (pure atelectasis without other lung disease; positives without pleural effusion) and the other 17
findings old vs new. test_locked / official valid never opened. Writes tables/*.csv and work/eval_out.json."""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/src")
from at_common import FINDINGS, ZH, LUNG10, auroc, matched_auc, boot_counts, fmt  # noqa: E402

A = "/media/daikso/Tony/CT-rate/owl18/atelectasis_relabel"
R = A + "/root_v7atel"
F, PE, FIB = "atelectasis", "pleural_effusion", "pulmonary_fibrotic_sequela"
NB = 1000
T = A + "/tables/"

M = pd.read_pickle("/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/work/master.pkl")
lab7 = pd.read_csv(A + "/labels/labels_disease18_v7_atel.csv", index_col="volume").reindex(M.index)
ch = pd.read_csv(A + "/labels/changes_v7_atel.csv", index_col="volume")
import os
fd = R + "/opt6/final/v7_atel/calibrated/"
if os.environ.get("DRYRUN"):          # code test only: "new" = old scores
    NB = 50; T = A + "/tables/_dryrun_"
    S7 = M[["s_" + f for f in FINDINGS]].rename(columns=lambda c: c[2:])
else:
    S7 = pd.concat([pd.read_csv(fd + "scores_train_oof_prob.csv", index_col="volume"),
                    pd.read_csv(fd + "scores_dev_prob.csv", index_col="volume")]).reindex(M.index)
assert S7[FINDINGS].notna().all().all()
M = pd.concat([M, S7[FINDINGS].add_prefix("n_")], axis=1)
for f in FINDINGS:
    assert np.array_equal(M["y_" + f].fillna(-1).values, lab7[f].fillna(-1).values) or f == F
M["y6"] = M["y"]
M["y7"] = lab7[F]
newpos = M.index.isin(ch.index[ch.y_v7 == 1])
M["y7x"] = M["y7"].where(~newpos)
assert newpos[(M.split == "train").values].sum() == 154 and newpos[(M.split == "dev").values].sum() == 14

OTHER_LUNG = [f for f in LUNG10 + [FIB] if f != F]
M["iso"] = M[["y_" + f for f in OTHER_LUNG]].fillna(0).sum(1) == 0


# ------------------------------------------------------------------ weighted exact age-matched AUROC
class AgeM:
    """matched AUROC (each positive vs negatives within +-tol years) for many weight vectors on fixed (y, s, age)."""

    def __init__(self, y, s, age, tol=2):
        ok = ~np.isnan(y) & ~np.isnan(s) & ~np.isnan(age)
        self.idx = np.where(ok)[0]
        y, s, age = y[ok], s[ok], age[ok].astype(int)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        self.groups = []
        for a in np.unique(age[pos]):
            p = pos[age[pos] == a]
            n = neg[np.abs(age[neg] - a) <= tol]
            if len(n) == 0:
                continue
            o = np.argsort(s[n], kind="mergesort"); n = n[o]; sn = s[n]
            lo = np.searchsorted(sn, s[p], "left"); hi = np.searchsorted(sn, s[p], "right")
            self.groups.append((p, n, lo, hi))

    def __call__(self, w=None):
        w = np.ones(len(self.idx)) if w is None else np.asarray(w, float)[self.idx]
        num = den = 0.0
        for p, n, lo, hi in self.groups:
            cw = np.concatenate([[0.0], np.cumsum(w[n])])
            wp = w[p]
            num += (wp * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum()
            den += wp.sum() * cw[-1]
        return num / den if den else np.nan


pct = lambda v: np.nanpercentile(v, [2.5, 97.5])
BW = {}
for sp_, seed in (("train", 0), ("dev", 1)):
    d = M[M.split == sp_]
    BW[sp_] = boot_counts(d.patient_id.values, NB, seed)


def evalpair(d, W, ycol, s_old, s_new, mask=None):
    """AUROC / age-matched for old & new with patient-bootstrap CIs and paired delta CIs."""
    y = d[ycol].values.astype(float).copy()
    if mask is not None:
        y[~mask] = np.nan
    age = d.age.values.astype(float)
    out = {"n_pos": int(np.nansum(y == 1)), "n_neg": int(np.nansum(y == 0))}
    bo, bn, mo, mn = [], [], [], []
    so, sn = d[s_old].values, d[s_new].values
    Am_o, Am_n = AgeM(y, so, age), AgeM(y, sn, age)
    for w in W:
        bo.append(auroc(y, so, w)); bn.append(auroc(y, sn, w)); mo.append(Am_o(w)); mn.append(Am_n(w))
    bo, bn, mo, mn = map(np.array, (bo, bn, mo, mn))
    out.update(old=auroc(y, so), new=auroc(y, sn), old_ci=pct(bo), new_ci=pct(bn), d=auroc(y, sn) - auroc(y, so), d_ci=pct(bn - bo),
               old_am=Am_o(), new_am=Am_n(), old_am_ci=pct(mo), new_am_ci=pct(mn), d_am=Am_n() - Am_o(), d_am_ci=pct(mn - mo))
    # sanity: exact equality with at_common.matched_auc at unit weights
    if mask is None and ycol == "y6":
        ref = matched_auc(y, so, age)
        assert abs(ref - out["old_am"]) < 1e-9, (ref, out["old_am"])
    return out


DEFS = [("D1 舊定義（v6）", "y6"), ("D2 新定義（主指標）", "y7"), ("D3 新定義但排除 154 例新陽性", "y7x")]
rows = []
for nm, yc in DEFS:
    for sp_ in ("train", "dev"):
        d = M[M.split == sp_]
        r = evalpair(d, BW[sp_], yc, "s", "n_" + F)
        rows.append({"定義": nm, "split": "OOF" if sp_ == "train" else "dev", **r})
        print(nm, sp_, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not k.endswith("ci")}, flush=True)
Q1 = pd.DataFrame(rows)

# ------------------------------------------------------------------ subgroups (positives subset vs all negatives of the definition)
srows = []
for gnm, gmask in (("單純肺塌陷（無其他肺部病變）", lambda d: d.iso.values), ("無肋膜積液的陽性", lambda d: (d["y_" + PE] == 0).values)):
    for nm, yc in DEFS[:2]:
        for sp_ in ("train", "dev"):
            d = M[M.split == sp_]
            y = d[yc].values
            keep = (y == 0) | ((y == 1) & gmask(d))
            r = evalpair(d, BW[sp_], yc, "s", "n_" + F, mask=keep)
            srows.append({"子群": gnm, "負例定義": nm, "split": "OOF" if sp_ == "train" else "dev", **r})
            print(gnm, nm, sp_, round(r["old"], 4), round(r["new"], 4), r["n_pos"], flush=True)
Q2 = pd.DataFrame(srows)

# ------------------------------------------------------------------ other 17 findings (labels identical), old vs new
orows = []
for f in FINDINGS:
    for sp_ in ("train", "dev"):
        d = M[M.split == sp_]
        y = d["y_" + f].values.astype(float)
        so, sn = d["s_" + f].values, d["n_" + f].values
        W = BW[sp_]
        bo = np.array([auroc(y, so, w) for w in W]); bn = np.array([auroc(y, sn, w) for w in W])
        orows.append({"finding": f, "疾病": ZH[f], "split": "OOF" if sp_ == "train" else "dev", "old": auroc(y, so), "new": auroc(y, sn),
                      "d": auroc(y, sn) - auroc(y, so), "d_ci": pct(bn - bo),
                      "old_am": matched_auc(y, so, d.age.values), "new_am": matched_auc(y, sn, d.age.values),
                      "max_abs_score_diff": float(np.nanmax(np.abs(sn - so)))})
Q3 = pd.DataFrame(orows)

# macro (17 other findings; 18 with atelectasis under v6 / v7)
mac = {}
for sp_ in ("OOF", "dev"):
    q = Q3[(Q3.split == sp_) & (Q3.finding != F)]
    a = Q1[Q1.split == sp_].set_index("定義")
    mac[sp_] = {"17_old": q.old.mean(), "17_new": q.new.mean(),
                "18_v6labels_old": (q.old.sum() + a.loc[DEFS[0][0], "old"]) / 18, "18_v6labels_new": (q.new.sum() + a.loc[DEFS[0][0], "new"]) / 18,
                "18_v7labels_old": (q.old.sum() + a.loc[DEFS[1][0], "old"]) / 18, "18_v7labels_new": (q.new.sum() + a.loc[DEFS[1][0], "new"]) / 18}


def ci(c):
    return f"[{fmt(c[0])}, {fmt(c[1])}]"


def sci(c):
    return f"[{c[0]:+.3f}, {c[1]:+.3f}]".replace("0.", ".")


def tab(Q, keys):
    out = []
    for _, r in Q.iterrows():
        out.append({**{k: r[k] for k in keys}, "陽性": r.n_pos, "陰性": r.n_neg,
                    "舊模型 AUROC": f"{fmt(r.old)} {ci(r.old_ci)}", "新模型 AUROC": f"{fmt(r.new)} {ci(r.new_ci)}", "Δ": f"{r.d:+.3f} {sci(r.d_ci)}".replace("0.", "."),
                    "舊 年齡配對": f"{fmt(r.old_am)} {ci(r.old_am_ci)}", "新 年齡配對": f"{fmt(r.new_am)} {ci(r.new_am_ci)}",
                    "Δ 年齡配對": f"{r.d_am:+.3f} {sci(r.d_am_ci)}".replace("0.", ".")})
    return pd.DataFrame(out)


T1 = tab(Q1, ["定義", "split"]); T1.to_csv(T + "t1_three_definitions.csv", index=False)
T2 = tab(Q2, ["子群", "負例定義", "split"]); T2.to_csv(T + "t2_subgroups.csv", index=False)
T3 = Q3.assign(d_ci=Q3.d_ci.map(sci)); T3.to_csv(T + "t3_other17_old_vs_new.csv", index=False)
json.dump({"macro": mac, "n_boot": NB}, open(T + "t4_macro.json", "w"), indent=1, default=float)
print(T1.to_string()); print(T2.to_string()); print(T3[["疾病", "split", "old", "new", "d", "d_ci", "old_am", "new_am"]].to_string())
print(json.dumps(mac, indent=1, default=float))
