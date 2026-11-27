#!/usr/bin/env python3
"""fibrosis_overt_opt — step 2b (train OOF only): follow-ups after the main grid showed no increment of the 5 mm quant model
over the current stack.  All nested by split.csv fold; selection on OOF only.
  X1  stack + other 17 classes' opt6 v6 OOF logits (comorbidity control)                       [LR]
  X2  stack + other 17 + quant GBM                                                              [LR]
  X3  quant + other-17 GBM (quant read "given the comorbidities"), then stacked                [GBM -> LR]
  X4  quant GBM trained on ILD/扭曲 positives only (vs 陰性), stacked                             [GBM -> LR]
  X5  compact shallow GBM: stack score + age + 24 a-priori ILD features                          [GBM]
  X6  age-residualised quant (z within 5-y bins, fitted on training-fold negatives) -> GBM, stacked
-> tables/extra_oof_<tag>.csv, work/extra_scores_<tag>.csv"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fo_common import TB, WK, Booter, frame, logit_safe  # noqa: E402
from fo_model import gbm, oof_fit, stack_oof  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else "full"
C, F = frame("train")
y = C.y.values; fold = C.fold.values.astype(int); age = C.age.values.astype(float)
M = pd.read_pickle("/media/daikso/Tony/CT-rate/owl18/fibrosis_analysis/work/master.pkl").reindex(C.index)
other = [c for c in M.columns if c.startswith("s_") and c != "s_ref" and c != "s_pulmonary_fibrotic_sequela"]
Oth = np.column_stack([logit_safe(M[c].values) for c in other])
print("other classes", len(other), flush=True)
sc = pd.read_csv(f"{WK}/oof_scores_{tag}.csv", index_col=0).loc[C.index]
st = C.stack_ov.values; q = sc["Q GBM（無年齡）"].values
X = F.values.astype(np.float32)
S = {"現行堆疊（MIL＋R3）": st, "堆疊＋Q GBM（主網格）": sc["堆疊＋Q GBM"].values}
S["X1 堆疊＋其他 17 類"] = stack_oof(np.c_[st, Oth], y, fold)
S["X2 堆疊＋其他 17 類＋Q GBM"] = stack_oof(np.c_[st, Oth, q], y, fold)
g3 = oof_fit(np.c_[X, Oth], y, fold, gbm)
S["X3 GBM（定量＋其他 17 類）單獨"] = g3
S["X3 堆疊＋GBM（定量＋其他 17 類）"] = stack_oof(np.c_[st, g3], y, fold)
# X4: ILD-specific training target
ild = (C.overt_ild | C.overt_distort).values.astype(bool)
s4 = np.full(len(y), np.nan)
for k in range(5):
    tr = (fold != k) & ((y == 0) | ild); te = fold == k
    m = gbm().fit(X[tr], ild[tr].astype(int)); p = m.predict_proba(X[te])[:, 1]
    s4[te] = logit_safe(p)
S["X4 ILD 專用 Q GBM 單獨"] = s4
S["X4 堆疊＋ILD 專用 Q GBM"] = stack_oof(np.c_[st, s4], y, fold)
# X5: compact a-priori set
AP = ["d_LLband_haa", "d_basband_haa", "d_LLband_p75", "d_LLband_p90", "d_basband_nd_haa", "d_LLband_laa950", "d_lung_laa950",
      "x_bas_api_haa_ratio", "x_LLUL_band_haa_diff", "x_lowband_haa_LRmin", "x_lowband_haa_LRsym", "x_LLband_core_haa_diff",
      "x_nd_dep_haa_ratio", "t_LLband_retic", "t_LLband_grad", "t_LLband_glcm1_contrast", "t_LLband_glcm1_homog",
      "c_hc600_LL_per100ml", "c_hc400_LL_per100ml", "c_aw700_LL_per100ml", "vol_lung", "vol_lower_upper_ratio",
      "vol_lung_per_body3", "geo_height_mm"]


def small():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.03, max_depth=3, min_samples_leaf=80,
                                          l2_regularization=2.0, class_weight="balanced", random_state=0)


S["X5 淺層 GBM：堆疊＋年齡＋24 個先驗特徵"] = oof_fit(np.c_[st, age, F[AP].values], y, fold, small)
# X6: age-residualised quant
bins = np.clip(np.floor(age / 5), 3, 17)
s6 = np.full(len(y), np.nan)
for k in range(5):
    tr, te = fold != k, fold == k
    Z = np.empty_like(X)
    for b in np.unique(bins):
        ref = tr & (y == 0) & (bins == b)
        if ref.sum() < 30:
            ref = tr & (y == 0) & (np.abs(bins - b) <= 1)
        mu = np.nanmean(X[ref], 0); sd = np.nanstd(X[ref], 0) + 1e-6
        Z[bins == b] = (X[bins == b] - mu) / sd
    m = gbm().fit(Z[tr], y[tr]); s6[te] = logit_safe(m.predict_proba(Z[te])[:, 1])
S["X6 年齡殘差化 Q GBM 單獨"] = s6
S["X6 堆疊＋年齡殘差化 Q GBM"] = stack_oof(np.c_[st, s6], y, fold)
pd.DataFrame(S, index=C.index).to_csv(f"{WK}/extra_scores_{tag}.csv")
B = Booter(C, seed=0)
rows = []
for k, s in S.items():
    r = {"模型": k}; r.update(B.summary(s, None if k.startswith("現行") else st)); rows.append(r)
R = pd.DataFrame(rows); R.insert(1, "n 明顯／陰性", f"{int(y.sum())}／{int((1 - y).sum())}")
R.to_csv(f"{TB}/extra_oof_{tag}.csv", index=False)
pd.set_option("display.width", 250)
print(R[["模型", "AUROC", "年齡配對(5歲層,min權重)", "±2歲配對", "ΔAUROC", "ΔAUROC CI", "Δ年齡配對", "Δ年齡配對 CI"]].round(3).to_string())
print("done")
