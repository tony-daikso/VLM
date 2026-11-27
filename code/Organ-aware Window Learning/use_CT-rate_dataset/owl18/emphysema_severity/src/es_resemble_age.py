"""age-matched (±2 y) pairwise comparison of severity groups on current score and LAA950 kernel percentile (train+dev positives)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/emphysema_analysis/src")
from em_common import matched_auc, auroc, O, FA
M = pd.read_pickle(FA + "/work/master.pkl")
L = pd.read_csv(O + "/emphysema_severity/emphysema_severity_labels.csv", index_col=0)
M = M.join(L[["severity", "severity_intensity_only"]])
Q = pd.read_pickle(O + "/fibrosis_analysis/work/quant_raw.pkl"); Q = Q[Q.index.isin(M.index)]
W = M.loc[Q.index]; kg = W.kernel.where(W.kernel.map(W.kernel.value_counts()) >= 100, "其他")
M["kn"] = Q.d_lung_laa950.groupby(kg).rank(pct=True).reindex(M.index)
rows = []
for col in ["severity", "severity_intensity_only"]:
    for sp in ["train", "dev"]:
        D = M[M.split == sp]
        for a, b in [("未寫程度", "輕微"), ("嚴重", "未寫程度"), ("嚴重", "輕微")]:
            x = D[D[col].isin([a, b])]
            y = (x[col] == a).astype(float).values
            r = {"定義": col, "資料": sp, "比較": f"{a} 對 {b}"}
            r["分數 AUROC"] = auroc(y, x.s.values); r["分數 年齡配對"] = matched_auc(y, x.s.values, x.age.values)
            xq = x[x.kn.notna()]; yq = (xq[col] == a).astype(float).values
            if min(yq.sum(), (1 - yq).sum()) >= 10:
                r["LAA百分位 AUROC"] = auroc(yq, xq.kn.values); r["LAA百分位 年齡配對"] = matched_auc(yq, xq.kn.values, xq.age.values)
            rows.append(r)
R = pd.DataFrame(rows); R.to_csv(O + "/emphysema_severity/tables/unstated_resemblance_agematched.csv", index=False)
print(R.round(3).to_string())
