"""C 組：表格特徵集的單一特徵 AUROC（train OOF 列、標籤非空；方向：AUROC<.5 表示「值越低越像陽性」）＋年齡配對、肺容積配對。
沒有 bootstrap（描述用）。另外列出各特徵與 s5 的 Spearman，看是不是 s5 已經有的資訊。"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c_common import *

install_guard()
M = pd.read_pickle(W + "/master.pkl")
y = M.y.values; tr = (M.split == "train").values; r = tr & ~np.isnan(y)
age = M.age.values
lv = pd.read_pickle(W + "/F_dens.pkl")["lung_raw_ml"].values
rows = []
for n in ["dens", "lobe5", "disp", "d117q", "mil", "s17"]:
    F = pd.read_pickle(f"{W}/F_{n}.pkl")
    for c in F.columns:
        x = F[c].values.astype(float)
        ok = r & ~np.isnan(x)
        if ok.sum() < 1000 or np.nanstd(x[ok]) == 0:
            continue
        a = wauc(y[ok], x[ok])
        sgn = 1 if a >= 0.5 else -1
        rows.append(dict(set=n, feature=c, n=int(ok.sum()), auc=a, auc_oriented=max(a, 1 - a),
                         age=matched_wauc(y[ok], sgn * x[ok], age[ok], 2), vol=matched_wauc(y[ok], sgn * x[ok], np.round(lv[ok] / 10), 15),
                         rho_s5=spearmanr(x[ok], M.s5.values[ok]).correlation))
U = pd.DataFrame(rows).sort_values("auc_oriented", ascending=False)
U.to_csv(T + "/univariate_tabular.csv", index=False, float_format="%.4f")
print(U.groupby("set").head(8).to_string())
