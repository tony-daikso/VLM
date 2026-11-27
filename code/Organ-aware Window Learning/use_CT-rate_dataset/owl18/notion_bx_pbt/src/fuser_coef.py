#!/usr/bin/env python3
"""notion_bx_pbt: describe the frozen d117_5mm_full fusers (no selection).  Refit = exactly the dev fuser of f_eval.py
(LogisticRegression(C=1, max_iter=2000) on all train OOF logits of the combo inputs); check it reproduces the stored dev
scores, then report raw coef, coef x SD(input) and input correlations.  test_locked never read."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
O = "/media/daikso/Tony/CT-rate/owl18"; DF = O + "/d117_5mm_full/results/"; OUT = O + "/notion_bx_pbt/results/"
COMBOS = {"A＋MIL": ["B", "M"], "A＋D117": ["B", "q", "e"], "A＋MIL＋D117（主要）": ["B", "M", "q", "e"]}
NM = {"B": "5 mm 基準 s0", "M": "MIL（支擴輸出）", "q": "D117 定量（GBM）", "e": "D117 嵌入（PCA＋LR）"}
rows, cors = [], []
for f, zh in {"bronchiectasis": "支氣管擴張", "peribronchial_thickening": "支氣管周圍增厚"}.items():
    o = pd.read_csv(DF + f"oof_pred_{f}.csv").set_index("volume"); d = pd.read_csv(DF + f"dev_pred_{f}.csv").set_index("volume")
    for combo, cols in COMBOS.items():
        m = LogisticRegression(C=1.0, max_iter=2000).fit(o[cols].values, o.y.values.astype(int))
        err = float(np.abs(m.decision_function(d[cols].values) - d[combo].values).max())
        sd = o[cols].std().values
        for c, w, s in zip(cols, m.coef_[0], sd):
            rows.append({"疾病": zh, "組合": combo, "輸入": NM[c], "係數": w, "輸入SD": s, "係數×SD": w * s, "dev 重現 max|Δ|": err})
    C = o[["B", "M", "q", "e"]].corr(method="spearman")
    C.index = C.columns = [NM[c] for c in C.columns]
    C.insert(0, "疾病", zh); cors.append(C)
pd.DataFrame(rows).to_csv(OUT + "fuser_coef.csv", index=False)
pd.concat(cors).to_csv(OUT + "fuser_input_spearman.csv")
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(3).to_string()); print(pd.concat(cors).round(2).to_string())
