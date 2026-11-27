#!/usr/bin/env python3
"""fibrosis_overt_opt supplementary (train OOF only): native-resolution TS lung_vessels airway features (nodule_feats, GPU-made,
7,402-case subset; NOT available on 5 mm data) — do airway signs carry 明顯 vs 陰性 signal beyond the 5 mm features / current stack?
Single-feature AUROC + age-matched; small nested stack on the overlap.  -> tables/supp_native_airway.csv"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fo_common import TB, WK, Booter, auroc, bin_auc, frame  # noqa: E402
from fo_model import gbm, oof_fit, stack_oof  # noqa: E402

Q = pd.read_pickle("/media/daikso/Tony/CT-rate/owl18/fibrosis_analysis/work/quant_raw.pkl")
A = Q[[c for c in Q.columns if c.startswith("a_")]].copy()
for l in ["LUL", "LLL", "RUL", "RML", "RLL"]:
    A[f"a_aw_{l}_frac"] = A[f"a_aw_{l}_ml"] / A[f"a_lobe_{l}_ml"]
A["a_aw_lower_frac"] = (A.a_aw_LLL_ml + A.a_aw_RLL_ml) / (A.a_lobe_LLL_ml + A.a_lobe_RLL_ml)
A["a_aw_shell20_frac"] = A.a_aw_shell20_ml / A.a_shell20_ml
A["a_end_shell20_per_l"] = A.a_aw_end_shell20_n / A.a_shell20_ml * 1000
C, F = frame("train")
ov = C.index.intersection(A.index)
C = C.loc[ov]; A = A.loc[ov]
y = C.y.values; age = C.age.values.astype(float); fold = C.fold.values.astype(int)
print("overlap", len(C), "明顯", y.sum())
rows = []
for c in A.columns:
    v = A[c].values.astype(float)
    if np.isnan(v).mean() > .2:
        continue
    a = auroc(y, v); sg = 1 if a >= .5 else -1
    rows.append({"特徵": c, "方向": "高→明顯" if sg > 0 else "低→明顯", "AUROC": max(a, 1 - a), "年齡配對(5歲層,min權重)": bin_auc(y, sg * v, age),
                 "n 明顯／陰性": f"{int(y.sum())}／{int((1 - y).sum())}"})
R = pd.DataFrame(rows).sort_values("年齡配對(5歲層,min權重)", ascending=False)
sc = pd.read_csv(f"{WK}/oof_scores_full.csv", index_col=0).loc[ov]
st = C.stack_ov.values
S = {"現行堆疊": st, "堆疊＋Q GBM（5 mm，全 train OOF）": sc["堆疊＋Q GBM"].values}
S["原解析度氣道 GBM"] = oof_fit(A.values.astype(np.float32), y, fold, gbm)
S["堆疊＋原解析度氣道 GBM"] = stack_oof(np.c_[st, S["原解析度氣道 GBM"]], y, fold)
S["堆疊＋Q GBM＋原解析度氣道 GBM"] = stack_oof(np.c_[st, sc["Q GBM（無年齡）"].values, S["原解析度氣道 GBM"]], y, fold)
B = Booter(C, seed=2)
M = []
for k, s in S.items():
    r = {"模型": k}; r.update(B.summary(s, None if k == "現行堆疊" else st)); M.append(r)
M = pd.DataFrame(M)
R.to_csv(f"{TB}/supp_native_airway_single.csv", index=False); M.to_csv(f"{TB}/supp_native_airway_models.csv", index=False)
print(R.head(15).round(3).to_string()); print(M.round(3).to_string())
