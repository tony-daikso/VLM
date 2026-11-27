import pandas as pd, numpy as np
M = pd.read_pickle("work/master.pkl")
print(M.shape); print(list(M.columns))
print(M.split.value_counts(dropna=False))
for c in ["neg_type","sev","kernel"]:
    if c in M: print(M[c].value_counts(dropna=False).head(20))
Q = pd.read_pickle("../fibrosis_analysis/work/quant_raw.pkl")
print(Q.shape); print([c for c in Q.columns])
print(Q.index[:3].tolist(), M.index[:3].tolist())
S = pd.read_pickle("work/quant_scores.pkl"); print(S.shape, S.head())
