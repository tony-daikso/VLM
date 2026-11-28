"""Per-source fracture thresholds (user decision 11-27): for EXTERNAL sources, t_neg / t_pos / t_f1 are fitted on CG 10k
phase-1 DEV only, with exactly the Merlin method-1 rules (report_gen/method1/m1_thresholds.pick):
  t_neg = sensitivity >= 0.95 cut, t_pos = specificity >= 0.95 cut, t_f1 = F1-optimal single cut,
applied to the externally calibrated prob (external_platt.json; fit_frac_source_calib.py). Merlin keeps its thresholds.
Label = CG definition B (pos yes/probably_yes, neg no/probably_no; others excluded) = the external Platt fit label.
Honest estimate: 5-fold PID-grouped CV inside dev (Platt + thresholds refit on 4 folds, sens/spec/F1 on the held fold,
pooled). Output: OUT/thresholds_external.json, OUT/manifest_thresholds.json (n, sens/spec per threshold, CV).
usage: python fit_frac_source_thresholds.py --scores cg_main_scores.csv --split split.csv --labels labels.csv --out OUT
"""
import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

SENS, SPEC = 0.95, 0.95


def pick(s, y):                                   # verbatim rule of m1_thresholds.pick
    pos = np.sort(s[y == 1]); neg = np.sort(s[y == 0])[::-1]
    t_neg = float(pos[int(np.floor((1 - SENS) * len(pos)))])
    t_pos = float(neg[int(np.floor((1 - SPEC) * len(neg)))])
    o = np.argsort(-s); ys = y[o]; tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    f1 = 2 * tp / (tp + fp + ys.sum()); k = int(np.argmax(f1))
    return t_neg, t_pos, float(s[o][k]), float(f1[k])


def at(p, y, t, rule):
    pos = p >= t if rule == "ge" else p > t
    tp = int((pos & (y == 1)).sum()); fn = int((~pos & (y == 1)).sum())
    tn = int((~pos & (y == 0)).sum()); fp = int((pos & (y == 0)).sum())
    return dict(sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1), ppv=tp / max(tp + fp, 1),
                f1=2 * tp / max(2 * tp + fp + fn, 1), frac_called_pos=float(pos.mean()))


ap = argparse.ArgumentParser()
for k in ("scores", "split", "labels", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
out = Path(a.out)
ext = json.load(open(out / "external_platt.json"))
sc = pd.read_csv(a.scores, usecols=["study_id", "fracture"]).rename(columns={"study_id": "EXAMID", "fracture": "raw"})
sp = pd.read_csv(a.split)
lb = pd.read_csv(a.labels)[["EXAMID", "fracture_cat"]]
df = sc.merge(sp[["EXAMID", "PID", "split"]], on="EXAMID").merge(lb, on="EXAMID", how="left")
cat = df.fracture_cat.astype(str)
df["y"] = np.where(cat.isin(["yes", "probably_yes"]), 1, np.where(cat.isin(["no", "probably_no"]), 0, -1))
dev = df[(df.split == "dev") & (df.y >= 0) & df.raw.notna()].reset_index(drop=True)
fit_ids = set(open(out / "fit_ids.txt").read().split())
assert set(dev.EXAMID) == fit_ids, "dev rows differ from the external Platt fit rows"
x, y, g = dev.raw.values, dev.y.values.astype(int), dev.PID.values
sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
p = sig(ext["a"] * x + ext["b"])
t_neg, t_pos, t_f1, f1 = pick(p, y)
insample = {"t_neg": at(p, y, t_neg, "ge"), "t_f1": at(p, y, t_f1, "ge"), "t_pos": at(p, y, t_pos, "gt")}
# 5-fold PID-grouped CV: Platt + thresholds on 4 folds, decisions on the held fold (pooled)
dec = {k: np.zeros(len(y), bool) for k in ("t_neg", "t_f1", "t_pos")}
fold_thr = []
for tr, te in GroupKFold(5).split(x, y, g):
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(x[tr][:, None], y[tr])
    ptr, pte = lr.predict_proba(x[tr][:, None])[:, 1], lr.predict_proba(x[te][:, None])[:, 1]
    tn_, tp_, tf_, _ = pick(ptr, y[tr])
    fold_thr.append(dict(t_neg=tn_, t_pos=tp_, t_f1=tf_))
    dec["t_neg"][te], dec["t_f1"][te], dec["t_pos"][te] = pte >= tn_, pte >= tf_, pte > tp_
cv = {}
for k, d in dec.items():
    tp = int((d & (y == 1)).sum()); fn = int((~d & (y == 1)).sum()); tn = int((~d & (y == 0)).sum()); fp = int((d & (y == 0)).sum())
    cv[k] = dict(sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1), ppv=tp / max(tp + fp, 1), f1=2 * tp / max(2 * tp + fp + fn, 1))
merlin = pd.read_csv(out.parent / "thresholds.csv").set_index("disease").loc["fracture"]
mer = {k: float(merlin[k]) for k in ("t_neg", "t_pos", "t_f1")}
merlin_on_ext = {"t_neg": at(p, y, mer["t_neg"], "ge"), "t_f1": at(p, y, mer["t_f1"], "ge"), "t_pos": at(p, y, mer["t_pos"], "gt")}
thr = dict(t_neg=t_neg, t_pos=t_pos, t_f1=t_f1, dev_f1_at_tf1=f1, scale="external-calibrated prob (external_platt.json)",
           label="CG definition B", n=int(len(y)), n_pos=int(y.sum()), threshold_set="external_cg_dev")
json.dump(thr, open(out / "thresholds_external.json", "w"), indent=1)
man = dict(model="fracture per-source thresholds (external sources)", created=datetime.datetime.now().isoformat(timespec="seconds"),
           rule="report_gen/method1/m1_thresholds.pick (t_neg sens>=.95, t_pos spec>=.95, t_f1 F1-optimal), same as Merlin",
           fit_data=dict(rows="CG 10k phase-1 DEV (PID-level split) = external Platt fit rows (fit_ids.txt)", n=int(len(y)),
                         n_pos=int(y.sum()), label="definition B", test_rows_used=0),
           thresholds=thr, insample=insample, cv5_pid=dict(pooled=cv, fold_thresholds=fold_thr),
           merlin_thresholds=mer, merlin_thresholds_on_external_prob=merlin_on_ext,
           status_rule="positive prob >= t_f1; suspicious t_neg <= prob < t_f1; negative < t_neg; spec95_flag prob > t_pos",
           script="live_inference/fit_frac_source_thresholds.py")
json.dump(man, open(out / "manifest_thresholds.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(dict(thresholds=thr, insample=insample, cv5=cv, merlin_on_ext=merlin_on_ext), indent=1))
