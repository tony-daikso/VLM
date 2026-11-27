"""Part C step 4: paired delta of each probe vs s5 (no retrain), train OOF patient bootstrap 1000. Writes tables/c2_probe_vs_s5.csv"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/emphysema_5mm/C_owl/src")
from c5_common import *
M = pd.read_pickle(C5 + "/work/master5.pkl"); S = pd.read_pickle(C5 + "/work/probe_scores.pkl")
tr = (M.split == "train").values; y = M.y.values; sev = M.sev.values.astype(str)
NEG = sev == "陰性"
EV = {"D0": ~np.isnan(y), "嚴重 vs 陰性": NEG | (sev == "嚴重"), "輕微 vs 陰性": NEG | (sev == "輕微"), "未寫程度 vs 陰性": NEG | (sev == "未寫程度")}
W = boot_counts(M.patient_id.values[tr], 1000, seed=0)
base = S.columns[0]; rows = []
for col in S.columns[1:]:
    for en, em in EV.items():
        yy = np.where(em[tr], y[tr], np.nan)
        fa = FastAUC(yy, S[col].values[tr]); fb = FastAUC(yy, S[base].values[tr])
        bd = np.array([fa(w) - fb(w) for w in W])
        rows.append({"訓練標籤處理": col, "定義": en, "OOF": fa(), "s5": fb(), "Δ vs s5": fa() - fb(),
                     "CI": f"[{np.percentile(bd, 2.5):+.3f}, {np.percentile(bd, 97.5):+.3f}]"})
R = pd.DataFrame(rows); R.to_csv(C5 + "/tables/c2_probe_vs_s5.csv", index=False); print(md_table(R))
F = pd.read_csv(C5 + "/tables/c2_label_probes_full.csv")
print(F[["訓練標籤處理", "OOF D0 CI", "OOF D0 Δ CI", "OOF 嚴重 vs 陰性 CI", "OOF 嚴重 vs 陰性 Δ CI", "OOF 輕微 vs 陰性 Δ CI", "OOF 未寫程度 vs 陰性 Δ CI"]].to_string())
