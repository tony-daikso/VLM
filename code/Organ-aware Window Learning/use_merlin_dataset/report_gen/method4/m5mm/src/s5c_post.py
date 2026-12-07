#!/usr/bin/env python3
"""S5c (CPU, seconds): scores_trval.csv -> Platt probabilities, thresholds, measurement calibration, cue_gt.  Train labels only for fitting;
val labels are used only for the printed/saved report metrics.  Mirrors old oof/calibrate.py, method1/m1_thresholds.py,
m1_assemble.calib_measure and method4/build_cue_gt.py (same file formats; thresholds.csv column set identical).
Outputs:
  <oof>/scores_trval_prob.csv, calib.json
  <m1>/thresholds.csv, train_decision_metrics.csv, measure_calibration.json
  <cue>/cue_gt.json          (labels_train, thresholds[t_f1 by default], pools, meta)  -- train only, no val/test labels
switches: --threshold-col (t_f1|t_neg|t_pos), --pool-round 2, --cue-out, --no-measure-calib
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s5_common import D14, M5, OWL_NEG, OWL_POS, ZH, md5  # noqa: E402

SENS, SPEC = 0.95, 0.95


def pick(s, y):
    pos = np.sort(s[y == 1]); neg = np.sort(s[y == 0])[::-1]
    t_neg = float(pos[int(np.floor((1 - SENS) * len(pos)))]); t_pos = float(neg[int(np.floor((1 - SPEC) * len(neg)))])
    o = np.argsort(-s); ys = y[o]; tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    f1 = 2 * tp / (tp + fp + ys.sum()); k = int(np.argmax(f1))
    return t_neg, t_pos, float(s[o][k]), float(f1[k])


def dec_metrics(dec, y):
    k = ~np.isnan(y); dec, y = dec[k], y[k]
    pos = np.isin(dec, ["pos", "verify"])
    tp = int((pos & (y == 1)).sum()); fn = int((~pos & (y == 1)).sum()); tn = int((~pos & (y == 0)).sum()); fp = int((pos & (y == 0)).sum())
    return dict(N=int(len(y)), n_pos=int((y == 1).sum()), sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1), ppv=tp / max(tp + fp, 1),
                f1=2 * tp / max(2 * tp + fp + fn, 1), crit_err=int(((dec == "neg") & (y == 1)).sum()),
                crit_rate=float(((dec == "neg") & (y == 1)).sum() / max((y == 1).sum(), 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(M5)); ap.add_argument("--oof", default=None); ap.add_argument("--m1", default=None); ap.add_argument("--cue-out", default=None)
    ap.add_argument("--labels", default=str(M5 / "token_route/data_Z/labels_d14_trval.jsonl"))
    ap.add_argument("--threshold-col", default="t_f1"); ap.add_argument("--pool-round", type=int, default=2)
    ap.add_argument("--no-measure-calib", action="store_true")
    a = ap.parse_args()
    root = Path(a.root); oof = Path(a.oof or root / "oof5"); m1 = Path(a.m1 or root / "method1_5"); cue = Path(a.cue_out or m1 / "cue")
    for p in (m1, cue):
        p.mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(oof / "scores_trval.csv"); assert set(S.split) <= {"train", "val"}
    ids = set(S.study_id)
    lab, det = {}, {}
    for line in open(a.labels):
        sp = line[line.index('"split": "') + 10:].split('"', 1)[0]
        if sp not in ("train", "val"):
            continue
        r = json.loads(line)
        if r["study_id"] not in ids:
            continue
        ans = r["answer"] if isinstance(r["answer"], dict) else json.loads(r["answer"])
        lab[r["study_id"]] = {d: (1.0 if ans[d]["category"] in OWL_POS else 0.0 if ans[d]["category"] in OWL_NEG else np.nan) for d in D14}
        det[r["study_id"]] = (sp, ans["abdominal_aortic_aneurysm"].get("detail"), ans["splenomegaly"].get("detail"))
    L = pd.DataFrame.from_dict(lab, orient="index").reindex(S.study_id)
    # ---- Platt (train OOF only)
    P = S[["study_id", "split"]].copy(); cal = {}
    for d in D14:
        s = S[d].values; y = L[d].values; ok = ~np.isnan(s)
        m = (S.split == "train").values & ok & ~np.isnan(y)
        if m.sum() < 10 or np.nansum(y[m]) < 2:
            P[d] = np.nan; continue
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(s[m, None], y[m].astype(int))
        p = np.full(len(S), np.nan); p[ok] = lr.predict_proba(s[ok, None])[:, 1]; P[d] = p
        cal[d] = dict(a=float(lr.coef_[0, 0]), b=float(lr.intercept_[0]), prev_train=float(y[m].mean()))
        for sp in ("train", "val"):
            k = (S.split == sp).values & ok & ~np.isnan(y)
            cal[d].update({f"brier_{sp}": float(np.mean((p[k] - y[k]) ** 2)), f"mean_p_{sp}": float(p[k].mean()), f"prev_{sp}": float(y[k].mean())})
    P.to_csv(oof / "scores_trval_prob.csv", index=False, float_format="%.5f"); json.dump(cal, open(oof / "calib.json", "w"), indent=1)
    # ---- thresholds (train OOF only)
    rows, mrows = [], []
    tr = (S.split == "train").values
    for d in D14:
        p = P[d].values; y = L[d].values; k = tr & ~np.isnan(p) & ~np.isnan(y)
        if k.sum() == 0:
            continue
        t_neg, t_pos, t_f1, f1 = pick(p[k], y[k])
        rows.append(dict(disease=d, 疾病=ZH[d], t_neg=t_neg, t_pos=t_pos, t_f1=t_f1, train_f1_at_tf1=f1, train_n_pos=int((y[k] == 1).sum()),
                         train_n_neg_defA=int((y[k] == 0).sum()), train_n_unclear=int((tr & np.isnan(y)).sum())))
        for sp in ("train", "val"):
            kk = (S.split == sp).values & ~np.isnan(p)
            dec = np.where(p[kk] >= t_f1, "pos", "neg")
            mrows.append(dict(disease=d, 疾病=ZH[d], split=sp, variant="B_f1", **dec_metrics(dec, y[kk])))
            dec = np.where(p[kk] > t_pos, "pos", np.where(p[kk] >= t_neg, "verify", "neg"))
            mrows.append(dict(disease=d, 疾病=ZH[d], split=sp, variant="A_two_thr", **dec_metrics(dec, y[kk])))
    th = pd.DataFrame(rows); th.to_csv(m1 / "thresholds.csv", index=False); pd.DataFrame(mrows).to_csv(m1 / "train_decision_metrics.csv", index=False)
    thr = {r["disease"]: float(r[a.threshold_col]) for r in rows}
    # ---- measurement calibration (train rows with a stated value in the report)
    mc = {}
    if not a.no_measure_calib:
        M = pd.read_csv(root / "feat5/measure_trval.csv").drop_duplicates("study_id").set_index("study_id")
        S2 = pd.read_csv(root / "feat5/sp_geom.csv").drop_duplicates("study_id").set_index("study_id")
        def num(dct, key):
            try:
                v = (json.loads(dct) if isinstance(dct, str) else (dct or {})).get(key); return float(v) if v not in (None, "") else np.nan
            except Exception:
                return np.nan
        for name, col, key, which, scale in (("aaa_cm", "abd_eq_rmax", "diameter_cm", 1, 10.0), ("spleen_cm", "sp_cc_main_cm", "length_cm", 2, 1.0)):
            ref = pd.Series({i: num(v[which], key) for i, v in det.items() if v[0] == "train"})
            src = M if col in M.columns else S2
            df = pd.DataFrame({"ref": ref}).join(src[[col]]).dropna(); df = df[df.ref > 0]
            if len(df) < 10:
                mc[name] = dict(col=col, n=int(len(df)), note="too few train rows with a stated value"); continue
            x = df[col].values / scale; yv = df.ref.values.astype(float); aa, bb = np.polyfit(x, yv, 1)
            mc[name] = dict(col=col, a=float(aa), b=float(bb), n=int(len(df)), mae_train=float(np.mean(np.abs(aa * x + bb - yv))))
        json.dump(mc, open(m1 / "measure_calibration.json", "w"), indent=1)
    # ---- cue_gt (train only)
    labels_train = {i: [None if np.isnan(L.loc[i, d]) else int(L.loc[i, d]) for d in D14] for i in S.study_id[tr]}
    pools = {d: {"pos": [], "neg": []} for d in D14}
    for d in D14:
        if d not in thr:
            continue
        p = P[d].values; y = L[d].values
        for i in np.where(tr & ~np.isnan(p) & ~np.isnan(y))[0]:
            v = round(float(p[i]), a.pool_round)
            if y[i] == 1 and v >= thr[d]:
                pools[d]["pos"].append(v)
            elif y[i] == 0 and v < thr[d]:
                pools[d]["neg"].append(v)
        for sgn in ("pos", "neg"):
            pools[d][sgn].sort()
    empty = [(d, s) for d in D14 for s in ("pos", "neg") if not pools[d][s]]
    if empty:
        print("WARNING empty pools:", empty)
    meta = {"labels_md5": md5(a.labels), "scores_md5": md5(oof / "scores_trval_prob.csv"), "thresholds_md5": md5(m1 / "thresholds.csv"),
            "threshold_col": a.threshold_col, "n_train_labels": len(labels_train), "pool_sizes": {d: {s: len(pools[d][s]) for s in ("pos", "neg")} for d in D14},
            "head": "T1 unified (5 mm); not the old per-disease stack", "empty_pools": empty}
    (cue / "cue_gt.json").write_text(json.dumps({"labels_train": labels_train, "thresholds": thr, "pools": pools, "meta": meta}))
    # ---- report (aggregates only)
    print(th.round(3).drop(columns=["疾病"]).to_string(index=False))
    print(json.dumps(mc, indent=1)); print("pool sizes:", json.dumps(meta["pool_sizes"]))


if __name__ == "__main__":
    main()
