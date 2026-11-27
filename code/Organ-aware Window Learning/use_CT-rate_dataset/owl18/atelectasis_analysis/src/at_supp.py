"""Supplement: combined label-structure scenarios (what the current score would get if specific report-silence / wording
grey zones were excluded) + manual audit summary.  train OOF main, dev direction.  Labels are never changed (scenarios only
drop rows for evaluation).  Writes tables/q7b_combined_scenarios.csv"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/atelectasis_analysis/src")
from at_common import *
T = FA + "/tables/"
PE = "pleural_effusion"; FIB = "pulmonary_fibrotic_sequela"
M = pd.read_pickle(FA + "/work/master.pkl")


def sc(d):
    p = d.y == 1; n = d.y == 0; un = d.neg_type == "unmentioned"
    pe_neg = n & un & (d["y_" + PE] == 1)
    fib_neg = n & un & (d["y_" + FIB] == 1)
    fpos = p & (d.grp == "fibroatel")
    small = p & d.grp.isin(["linear", "subseg", "plate"])
    return {
        "S0 目前（D0）": (p, n),
        "S1 排除 unmentioned＋有肋膜積液的陰性": (p, n & ~pe_neg),
        "S2 S1＋排除纖維性塌陷陽性": (p & ~fpos, n & ~pe_neg),
        "S3 S2＋排除 unmentioned＋有纖維化的陰性（線狀帶狀用字灰區整組拿掉）": (p & ~fpos, n & ~pe_neg & ~fib_neg),
        "S4 S3＋排除線狀／亞節段／盤狀陽性（只剩較大範圍塌陷）": (p & ~fpos & ~small, n & ~pe_neg & ~fib_neg),
        "S5 只看線狀／亞節段／盤狀陽性 對 S3 陰性": (small, n & ~pe_neg & ~fib_neg),
    }


rows = []
tr = M[M.split == "train"]; dv = M[M.split == "dev"]
St, Sd = sc(tr), sc(dv)
for k in St:
    out = {"情境": k}
    for nm, d, S in (("OOF", tr, St), ("dev", dv, Sd)):
        pm, nm_ = S[k]; sel = pm | nm_; y = pm[sel].astype(int).values
        out[f"{nm} n（陽／陰）"] = f"{int(pm.sum())}／{int(nm_.sum())}"
        out[nm] = auroc(y, d.loc[sel, "s"].values)
        out[nm + "年齡配對"] = matched_auc(y, d.loc[sel, "s"].values, d.loc[sel, "age"].values)
    rows.append(out)
R = pd.DataFrame(rows); R.to_csv(T + "q7b_combined_scenarios.csv", index=False); print(R.to_string())
