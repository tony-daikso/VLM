#!/usr/bin/env python3
"""U6 validation gate: U6 rerun (out_repro or another out dir) vs the ORIGINAL R4 / R3 / R2 outputs (train OOF + dev only)."""
import argparse
import os

import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
BK = "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18"
F = "pulmonary_fibrotic_sequela"


def mad(a, b):
    return float(np.nanmax(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", default=O + "/all5mm/heads/U6_stacks/out_repro")
    ap.add_argument("--r4", default=None, help="rerun R4 dir (default <rep>/nodule3_stack/R4)")
    a = ap.parse_args()
    rows = []
    # R4
    r4 = a.r4 or os.path.join(a.rep, "R4")
    for nm in ("oof_scores.csv", "dev_scores.csv"):
        x = pd.read_csv(os.path.join(O, "nodule3/stack/R4", nm)).set_index("volume")
        y = pd.read_csv(os.path.join(r4, nm)).set_index("volume").loc[x.index]
        rows.append({"item": f"R4 {nm}", "max|Δ| A": mad(x.A, y.A), "max|Δ| B": mad(x.B, y.B),
                     "max|Δ| all prob cols": mad(x.drop(columns=["fold"], errors="ignore").values, y.drop(columns=["fold"], errors="ignore").values)})
    # R3
    for nm in ("oof_probs.npz", "dev_probs.npz"):
        x = np.load(os.path.join(O, "fibrosis_3class/work", nm), allow_pickle=True)
        y = np.load(os.path.join(a.rep, "R3", nm), allow_pickle=True)
        assert (x["vol"] == y["vol"]).all()
        rows.append({"item": f"R3 {nm}", "max|Δ| P": mad(x["P"], y["P"])})
    # R2
    for nm in ("scores_train_oof_prob.csv", "scores_dev_prob.csv"):
        x = pd.read_csv(os.path.join(BK, "opt6/final/v6/calibrated", nm), usecols=["volume", F]).set_index("volume")
        y = pd.read_csv(os.path.join(a.rep, "R2", {"scores_train_oof_prob.csv": "oof_scores.csv", "scores_dev_prob.csv": "dev_scores.csv"}[nm])).set_index("volume").reindex(x.index)
        rows.append({"item": f"R2 calibrated {nm}", "n": int(y[F].notna().sum()), "max|Δ| P": mad(x[F], y[F])})
    print(pd.DataFrame(rows).to_string())
    # fib metrics: original fibrosis_3class tables/metrics.csv vs rerun
    m0 = pd.read_csv(os.path.join(O, "fibrosis_3class/tables/metrics.csv"))
    m1 = pd.read_csv(os.path.join(a.rep, "R3/tables/metrics.csv"))
    k = ["資料", "指標"]
    c = ["new AUROC", "ref AUROC", "new 年齡配對", "ref 年齡配對"]
    M = m0[k + c].merge(m1[k + c], on=k, suffixes=(" 原", " 重跑"))
    pd.set_option("display.width", 250)
    print(M.round(4).to_string())


if __name__ == "__main__":
    main()
