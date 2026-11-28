"""Fit the EXTERNAL-source fracture Platt recalibration on CG 10k phase-1 DEV only (definition B), save to disk.

Raw input  : CG production fracture score = a6x10w2_tv7 `selected` (= max site logit; integ/cg_main_scores.csv col
             'fracture'), i.e. the same scale the live driver produces (work/scores/fracture_raw.json raw_score).
Labels     : disease14_qwen.csv fracture_cat, definition B: positive = yes/probably_yes, negative = no/probably_no,
             not_mentioned/unclear excluded.
Fit rows   : CG report_gen/split.csv split == 'dev' (PID-level 30 % split, phase 1) ∩ scored ∩ labelled B. Test rows are
             never used for fitting (they are not even loaded into the fit; only counted).
Model      : prob = sigmoid(a * raw + b), LogisticRegression(C=1e6) (= report_gen/oof/calibrate.py recipe).
Metrics    : on dev: AUROC, ECE (10 equal-width bins), Brier, mean prob vs prevalence, status distribution under the
             Merlin method-1 thresholds, sens/spec at t_f1 and t_neg -- before (Merlin Platt) vs after
             (5-fold PID-grouped CV within dev = honest; and in-sample).
Output     : OUT/external_platt.json (a, b, fit_desc), OUT/manifest.json, OUT/MANIFEST.md, OUT/fit_ids.txt, OUT/metrics.csv
usage: python fit_frac_source_calib.py --scores cg_main_scores.csv --split split.csv --labels cg_fracture_labels.csv \
          --calib calib.json --thresholds thresholds.csv --out MODELS/_shared/fracture_source_calib
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ap = argparse.ArgumentParser()
for k in ("scores", "split", "labels", "calib", "thresholds", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

sc = pd.read_csv(a.scores, usecols=["study_id", "fracture"]).rename(columns={"study_id": "EXAMID", "fracture": "raw"})
sp = pd.read_csv(a.split)
lb = pd.read_csv(a.labels)[["EXAMID", "fracture_cat"]]
cal = json.load(open(a.calib))["fracture"]
th = pd.read_csv(a.thresholds).set_index("disease").loc["fracture"]
t_neg, t_f1, t_pos = float(th.t_neg), float(th.t_f1), float(th.t_pos)

df = sc.merge(sp[["EXAMID", "PID", "split"]], on="EXAMID", how="inner").merge(lb, on="EXAMID", how="left")
cat = df.fracture_cat.astype(str)
df["y"] = np.where(cat.isin(["yes", "probably_yes"]), 1, np.where(cat.isin(["no", "probably_no"]), 0, -1))
counts = {s: dict(scored=int((df.split == s).sum()), labelled_B=int(((df.split == s) & (df.y >= 0)).sum()))
          for s in ("dev", "test")}
dev = df[(df.split == "dev") & (df.y >= 0) & df.raw.notna()].reset_index(drop=True)
x, y, g = dev.raw.values, dev.y.values.astype(int), dev.PID.values
sig = lambda z: 1 / (1 + np.exp(-z))


def ece(p, y, nb=10):
    b = np.minimum((p * nb).astype(int), nb - 1)
    return float(sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).sum() for k in range(nb) if (b == k).any()) / len(p))


def metr(p, name):
    st = np.where(p >= t_f1, "positive", np.where(p >= t_neg, "suspicious", "negative"))
    r = dict(variant=name, n=len(p), pos=int(y.sum()), auroc=roc_auc_score(y, p), ece10=ece(p, y),
             brier=float(np.mean((p - y) ** 2)), mean_p=float(p.mean()), prevalence=float(y.mean()))
    for s in ("positive", "suspicious", "negative"):
        r[f"frac_{s}"] = float((st == s).mean())
        r[f"ppv_{s}"] = float(y[st == s].mean()) if (st == s).any() else None
    r["sens_at_tf1"] = float((p[y == 1] >= t_f1).mean()); r["spec_at_tf1"] = float((p[y == 0] < t_f1).mean())
    r["sens_at_tneg"] = float((p[y == 1] >= t_neg).mean()); r["spec_at_tneg"] = float((p[y == 0] < t_neg).mean())
    r["spec95_flag_rate"] = float((p > t_pos).mean())
    return r


fit = lambda xx, yy: LogisticRegression(C=1e6, max_iter=1000).fit(xx[:, None], yy)
p_before = sig(cal["a"] * x + cal["b"])
p_cv = np.zeros(len(x))
for tr, te in GroupKFold(5).split(x, y, g):
    p_cv[te] = fit(x[tr], y[tr]).predict_proba(x[te][:, None])[:, 1]
lr = fit(x, y)
A, B = float(lr.coef_[0, 0]), float(lr.intercept_[0])
p_in = sig(A * x + B)
rows = [metr(p_before, "before_merlin_platt"), metr(p_cv, "after_external_platt_cv5_pid"), metr(p_in, "after_external_platt_insample")]
M = pd.DataFrame(rows)
M.to_csv(out / "metrics.csv", index=False)

ids_txt = "\n".join(dev.EXAMID) + "\n"
(out / "fit_ids.txt").write_text(ids_txt)
h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
desc = "Platt on raw a6x10w2_tv7 selected logit; CG10k phase-1 DEV (PID-level split), definition B, n=%d pos=%d" % (len(y), y.sum())
json.dump(dict(a=A, b=B, form="prob = sigmoid(a*raw + b)", fit_desc=desc,
               merlin_platt=dict(a=cal["a"], b=cal["b"])), open(out / "external_platt.json", "w"), indent=1)
man = dict(model="fracture external-source Platt recalibration", created=datetime.datetime.now().isoformat(timespec="seconds"),
           applies_to="fracture a6x10w2_tv7 `selected` raw score, source != merlin (source_calib.detect_source)",
           params=dict(a=A, b=B), merlin_platt=dict(a=cal["a"], b=cal["b"]),
           fit_data=dict(dataset="CG 10k main C+ (6,970 scored)", split="report_gen/split.csv split==dev (PID-level, phase 1)",
                         label="disease14_qwen fracture_cat, definition B (pos yes/probably_yes; neg no/probably_no; others excluded)",
                         n=int(len(y)), n_pos=int(y.sum()), fit_ids_file="fit_ids.txt", fit_ids_sha256=hashlib.sha256(ids_txt.encode()).hexdigest(),
                         counts_by_split=counts, test_rows_used_for_fit=0),
           inputs={k: dict(path=str(getattr(a, k)), sha256=h(getattr(a, k))) for k in ("scores", "split", "labels", "calib", "thresholds")},
           thresholds=dict(t_neg=t_neg, t_pos=t_pos, t_f1=t_f1, note="Merlin method-1 thresholds kept unchanged"),
           metrics=rows, script="live_inference/fit_frac_source_calib.py")
json.dump(man, open(out / "manifest.json", "w"), indent=1, ensure_ascii=False)
fmt = lambda v: "" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))
cols = ["variant", "n", "pos", "auroc", "ece10", "brier", "mean_p", "prevalence", "frac_positive", "frac_suspicious",
        "frac_negative", "ppv_positive", "sens_at_tf1", "spec_at_tf1", "sens_at_tneg", "spec_at_tneg"]
md = [f"# fracture external-source calibration ({man['created'][:10]})", "", desc, "",
      f"prob = sigmoid({A:.5f} * raw + {B:.5f})   (Merlin Platt: a={cal['a']:.5f}, b={cal['b']:.5f})", "",
      "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
md += ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in rows]
md += ["", "Thresholds unchanged (Merlin method-1): t_neg %.5f, t_f1 %.5f, t_pos %.5f." % (t_neg, t_f1, t_pos),
       "Test split rows (CG phase-1 test) were not used for fitting. Inputs + sha256 in manifest.json."]
(out / "MANIFEST.md").write_text("\n".join(md) + "\n")
print(M.to_string())
print("a,b", A, B)
