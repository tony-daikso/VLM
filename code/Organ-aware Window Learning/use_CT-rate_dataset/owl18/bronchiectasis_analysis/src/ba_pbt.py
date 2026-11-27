"""Companion (compact) analysis for 支氣管周圍增厚 (peribronchial_thickening), tied with 支氣管擴張 for third place on dev.
Same master.pkl; train OOF main, dev direction only.  Writes tables/p*_*.csv"""
import sys, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/bronchiectasis_analysis/src")
from ba_common import *

T = FA + "/tables/"
P = "peribronchial_thickening"
M = pd.read_pickle(FA + "/work/master.pkl")
M["yp"] = M["y_" + P]; M["sp"] = M["s_" + P]
tr = M[M.split == "train"]; dv = M[M.split == "dev"]
OTH = [f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != P]
q = M.p_quotes.str.lower()
M["pgrp"] = np.select([M.yp != 1, q.str.contains("cuff"), q.str.contains("peribronchovascular|bronchovascular"),
                       q.str.contains("peribronch") & ~q.str.contains("wall"), q.str.contains("wall")],
                      ["", "cuffing", "peribronchovascular", "peribronchial thickening 字眼", "bronchial wall thickening 字眼"], "其他")
M["pmild"] = q.str.contains(r"\b(?:minimal|mild|mildly|slight|slightly|minor|focal|subtle|limited)\b")
M["pdiffuse"] = q.str.contains(r"\b(?:diffuse|diffusely|widespread|bilateral|both|extensive|marked|prominent)\b")
M["pneg_type"] = np.select([(M["st_" + P] == "absent") & q.str.contains("bronch"), M["st_" + P] == "absent", M["st_" + P] == "unmentioned"],
                           ["absent_明確否認", "absent_整體正常句", "unmentioned"], "")
tr = M[M.split == "train"]; dv = M[M.split == "dev"]
pos = tr[tr.yp == 1]; neg = tr[tr.yp == 0]; dpos = dv[dv.yp == 1]; dneg = dv[dv.yp == 0]


def sa(p, n, s="sp"):
    d = pd.concat([p, n]); return auroc(d.yp.values, d[s].values)


def sm(p, n, s="sp"):
    d = pd.concat([p, n]); return matched_auc(d.yp.values, d[s].values, d.age.values)


rows = []
for g, gg in pos.groupby("pgrp"):
    dg = dpos[dpos.pgrp == g]
    rows.append({"子群": g, "n": len(gg), "佔陽性": len(gg) / len(pos), "年齡中位數": gg.age.median(), "輕度字眼": gg.pmild.mean(),
                 "瀰漫／雙側字眼": gg.pdiffuse.mean(), "合併支擴": gg.y_bronchiectasis.mean(), "合併肺浸潤": gg.y_lung_opacity.mean(),
                 "合併肺氣腫": gg.y_emphysema.mean(), "AUROC_對全部陰性": sa(gg, neg), "年齡配對": sm(gg, neg), "dev_n": len(dg),
                 "dev_AUROC": sa(dg, dneg) if len(dg) >= 20 else np.nan})
for nm, m, dm in (("輕度字眼", pos.pmild, dpos.pmild), ("瀰漫／雙側字眼", pos.pdiffuse, dpos.pdiffuse),
                  ("合併支擴", pos.y_bronchiectasis == 1, dpos.y_bronchiectasis == 1), ("無支擴", pos.y_bronchiectasis == 0, dpos.y_bronchiectasis == 0),
                  ("<40 歲", pos.age < 40, dpos.age < 40), ("單純（無其他肺病）", pos[["y_" + f for f in OTH]].fillna(0).sum(1) == 0, dpos[["y_" + f for f in OTH]].fillna(0).sum(1) == 0)):
    gg = pos[m]; dg = dpos[dm]
    rows.append({"子群": "▸ " + nm, "n": len(gg), "佔陽性": len(gg) / len(pos), "年齡中位數": gg.age.median(), "AUROC_對全部陰性": sa(gg, neg),
                 "年齡配對": sm(gg, neg), "dev_n": len(dg), "dev_AUROC": sa(dg, dneg) if len(dg) >= 20 else np.nan})
rows.append({"子群": "全部陽性", "n": len(pos), "佔陽性": 1, "年齡中位數": pos.age.median(), "輕度字眼": pos.pmild.mean(), "瀰漫／雙側字眼": pos.pdiffuse.mean(),
             "合併支擴": pos.y_bronchiectasis.mean(), "合併肺浸潤": pos.y_lung_opacity.mean(), "合併肺氣腫": pos.y_emphysema.mean(),
             "AUROC_對全部陰性": sa(pos, neg), "年齡配對": sm(pos, neg), "dev_n": len(dpos), "dev_AUROC": sa(dpos, dneg)})
P1 = pd.DataFrame(rows); P1.to_csv(T + "p1_pbt_positive_groups.csv", index=False); print(P1.to_string(), flush=True)

rows = []
for nm, g in neg.groupby("pneg_type"):
    rows.append({"陰性組": nm, "n": len(g), "年齡中位數": g.age.median(), "對全部陽性AUROC": sa(pos, g), "年齡配對": sm(pos, g),
                 "合併支擴": g.y_bronchiectasis.mean(), "合併肺浸潤": g.y_lung_opacity.mean()})
for nm, g in (("陰性合併支擴", neg[neg.y_bronchiectasis == 1]), ("陰性合併肺浸潤", neg[neg.y_lung_opacity == 1]),
              ("陰性合併肺氣腫", neg[neg.y_emphysema == 1]), ("陰性無其他肺病", neg[neg[["y_" + f for f in OTH]].fillna(0).sum(1) == 0])):
    rows.append({"陰性組": nm, "n": len(g), "年齡中位數": g.age.median(), "對全部陽性AUROC": sa(pos, g), "年齡配對": sm(pos, g)})
P2 = pd.DataFrame(rows); P2.to_csv(T + "p2_pbt_negative_groups.csv", index=False); print(P2.to_string(), flush=True)

# proxy models: other 17 TRUE labels -> pbt ; current pbt score
trm = tr[tr.yp.notna()]; dvm = dv[dv.yp.notna()]
oth = [f for f in FINDINGS if f != P]
y = trm.yp.values.astype(int); fo = trm.fold.values
def cv_lr(X, Xd):
    oof = np.full(len(y), np.nan)
    for k in sorted(np.unique(fo)):
        m = fo == k; oof[m] = LogisticRegression(max_iter=2000).fit(X[~m], y[~m]).predict_proba(X[m])[:, 1]
    return oof, LogisticRegression(max_iter=2000).fit(X, y).predict_proba(Xd)[:, 1]
rows = []
def rec(nm, o, od):
    rows.append({"模型": nm, "OOF": auroc(y, o), "OOF年齡配對": matched_auc(y, o, trm.age.values),
                 "dev": auroc(dvm.yp.values, od), "dev年齡配對": matched_auc(dvm.yp.values, od, dvm.age.values)})
o, od = cv_lr(trm[["y_" + f for f in oth]].fillna(0).values, dvm[["y_" + f for f in oth]].fillna(0).values); rec("其他 17 類真實標籤（無影像）", o, od)
o, od = cv_lr(logit(trm[["s_" + f for f in oth]].values), logit(dvm[["s_" + f for f in oth]].values)); rec("其他 17 類模型分數", o, od)
rec("現行最佳（支氣管周圍增厚分數）", trm.sp.values, dvm.sp.values)
rows.append({"模型": "只用年齡", "OOF": auroc(y, trm.age.fillna(50).values)})
P3 = pd.DataFrame(rows); P3.to_csv(T + "p3_pbt_proxy_models.csv", index=False); print(P3.to_string(), flush=True)
# age strata + kernel
rows = []
for lo, hi, lab_ in zip(AGE_BINS[:-1], AGE_BINS[1:], AGE_LAB):
    g = trm[(trm.age >= lo) & (trm.age < hi)]; gd = dvm[(dvm.age >= lo) & (dvm.age < hi)]
    rows.append({"年齡層": lab_, "n": len(g), "陽性率": g.yp.mean(), "AUROC": auroc(g.yp.values, g.sp.values), "dev_AUROC": auroc(gd.yp.values, gd.sp.values)})
pd.DataFrame(rows).to_csv(T + "p4_pbt_age_strata.csv", index=False); print(pd.DataFrame(rows).to_string())
iso = lambda d: d[["y_" + f for f in OTH]].fillna(0).sum(1) == 0
print("pbt isolated pos n", int(iso(pos).sum()), "AUROC vs isolated neg", sa(pos[iso(pos)], neg[iso(neg)]))
