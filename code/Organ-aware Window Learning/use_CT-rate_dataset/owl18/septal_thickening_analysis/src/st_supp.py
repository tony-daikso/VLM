"""Supplement: (1) grey-zone negatives (unmentioned septal thickening but diffuse/confluent lung opacity, or edema/congestion words
in the report) masked as a definition sensitivity check; (2) gap arithmetic: AUROC(pos vs unmentioned-with-opacity negatives)
needed for D0 = .90.  Labels never changed.  Writes tables/q9_greyzone.csv"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/septal_thickening_analysis/src")
from st_common import *
M = pd.read_pickle(FA + "/work/master.pkl")
rows = []
for nm, d in (("OOF", M[(M.split == "train") & M.y.notna()]), ("dev", M[(M.split == "dev") & M.y.notna()])):
    t = (d.findings + " " + d.impression).str.lower()
    diffuse = t.str.contains(r"diffuse|confluen|merg|coalesc|widespread|common|all lobes|all segments|multilobar")
    for lab, grey in (("D0 不遮罩", pd.Series(False, index=d.index)),
                      ("遮罩：有肺浸潤且報告寫瀰漫／融合", (d.y == 0) & (d.y_lung_opacity == 1) & diffuse),
                      ("遮罩：報告提水腫／鬱血", (d.y == 0) & d.ctx_edema),
                      ("遮罩：兩者（灰區）", (d.y == 0) & (((d.y_lung_opacity == 1) & diffuse) | d.ctx_edema))):
        k = ~grey
        rows.append({"集合": nm, "定義": lab, "遮罩陰性數": int(grey.sum()), "佔陰性": grey.sum() / (d.y == 0).sum(),
                     "AUROC": auroc(d.y[k], d.s[k]), "年齡配對": matched_auc(d.y[k].values, d.s[k].values, d.age[k].values)})
R = pd.DataFrame(rows); R.to_csv(FA + "/tables/q9_greyzone.csv", index=False); print(R.to_string())
tr = M[(M.split == "train") & M.y.notna()]; pos = tr[tr.y == 1]; neg = tr[tr.y == 0]
g = (neg.neg_type == "unmentioned") & (neg.y_lung_opacity == 1); w = g.mean(); d0 = auroc(tr.y, tr.s)
a = auroc(np.r_[np.ones(len(pos)), np.zeros(g.sum())], np.r_[pos.s, neg.s[g]])
print("weight", round(w, 3), "AUROC pos vs unm-opacity", round(a, 4), "needed for .90:", round(a + (0.90 - d0) / w, 4))
