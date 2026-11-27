"""Supplement: (1) mosaic prevalence and current-score AUROC by lung-volume decile (sex-specific deciles; 7,402 quant subset);
(2) false-negative profile (positives below t_f1 vs above); (3) sex: within-sex AUROC, age+sex matched AUROC;
(4) audit pools printed for manual reading: negatives with mosaic / air-trapping wording, uncertain air-trapping cases,
young (<40) positives.  train OOF main; dev direction.  Writes tables/q7_*.csv, work/audit_*.csv"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/mosaic_attenuation_analysis/src")
from ma_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
LUNGO = [f for f in LUNG10 if f != F]
M["n_other_lung"] = sum((M["y_" + f] == 1).astype(int) for f in LUNGO)
M["gg"] = (M.y_lung_opacity == 1) & M.op_pattern.isin(["ground_glass", "mixed"])
X = pd.read_pickle(FA + "/work/quant.pkl")["X"]
M["lung_ml"] = X.q_lung_ml.reindex(M.index); M["laa856"] = X.q_laa856.reindex(M.index)
tr = M[(M.split == "train") & M.y.notna()]; dv = M[(M.split == "dev") & M.y.notna()]
TF1 = 0.214016

# (1) prevalence / AUROC by sex-specific lung-volume decile
t = tr[tr.lung_ml.notna() & tr.sex.isin(["F", "M"])].copy()
t["dec"] = t.groupby("sex").lung_ml.transform(lambda v: pd.qcut(v, 10, labels=False)) + 1
rows = []
for k, g in t.groupby("dec"):
    rows.append({"肺容積十分位（依性別，1=最小）": int(k), "n": len(g), "肺容積中位數 mL": g.lung_ml.median(), "LAA-856 中位數": g.laa856.median(),
                 "年齡中位數": g.age.median(), "馬賽克陽性率%": 100 * g.y.mean(), "毛玻璃／混合浸潤%": 100 * g.gg.mean(),
                 "現行分數平均": g.s.mean(), "層內 AUROC": auroc(g.y, g.s), "層內年齡配對": matched_auc(g.y.values, g.s.values, g.age.values)})
pd.DataFrame(rows).to_csv(T + "q7_by_lung_volume_decile.csv", index=False); print(pd.DataFrame(rows).to_string(), flush=True)
low = t.dec <= 2
print("positives in bottom-2 sex-specific deciles:", (t[t.y == 1].dec <= 2).mean(), "negatives:", (t[t.y == 0].dec <= 2).mean())

# (2) FN profile
P = tr[tr.y == 1].copy(); P["hit"] = P.s >= TF1
rows = []
for nm, g in [("偵測到（≥t_f1）", P[P.hit]), ("漏掉（<t_f1）", P[~P.hit]), ("全部陰性", tr[tr.y == 0])]:
    rows.append({"組": nm, "n": len(g), "年齡中位數": g.age.median(), "<40 歲%": 100 * (g.age < 40).mean(), "女性%": 100 * (g.sex == "F").mean(),
                 "肺容積中位數 mL（子集）": g.lung_ml.median(), "LAA-856 中位數（子集）": g.laa856.median(), "子集 n": int(g.lung_ml.notna().sum()),
                 "輕度／局部字眼%": 100 * (g.sev == "輕度／局部字眼").mean() if "sev" in g else np.nan,
                 "只寫下葉%": 100 * (g.loc_lower & ~g.loc_upper & ~g.loc_middle).mean(),
                 "無其他肺部病變%": 100 * (g.n_other_lung == 0).mean(), "毛玻璃／混合浸潤%": 100 * g.gg.mean(),
                 "報告提到 COVID%": 100 * g.rep_covid.mean(), "小氣道字眼（報告）%": 100 * g.rep_smallairway.mean()})
pd.DataFrame(rows).to_csv(T + "q7_false_negative_profile.csv", index=False); print(pd.DataFrame(rows).to_string(), flush=True)

# (3) sex
rows = []
for nm, D in [("OOF", tr), ("dev", dv)]:
    for sx in ["F", "M"]:
        g = D[D.sex == sx]
        rows.append({"資料": nm, "性別": sx, "n": len(g), "陽性": int(g.y.sum()), "陽性率%": 100 * g.y.mean(), "AUROC": auroc(g.y, g.s),
                     "年齡配對": matched_auc(g.y.values, g.s.values, g.age.values)})
    g = D[D.sex.isin(["F", "M"])]
    # age (±2) AND same-sex matched
    num = den = 0.
    for sx in ["F", "M"]:
        h = g[g.sex == sx]; yv, sv, av = h.y.values, h.s.values, h.age.values
        pos, neg = np.where(yv == 1)[0], np.where(yv == 0)[0]
        near = np.abs(av[pos][:, None] - av[neg][None]) <= 2; dd = sv[pos][:, None] - sv[neg][None]
        num += (((dd > 0) + .5 * (dd == 0)) * near).sum(); den += near.sum()
    rows.append({"資料": nm, "性別": "年齡±2 且同性別配對", "n": len(g), "AUROC": num / den})
    rows.append({"資料": nm, "性別": "性別缺失", "n": int(D.sex.isna().sum())})
pd.DataFrame(rows).to_csv(T + "q7_sex.csv", index=False); print(pd.DataFrame(rows).to_string(), flush=True)

# (4) audit pools
U = pd.read_csv(FA + "/work/neg_kw_sentences.csv", index_col=0)
U[U.kwcat.str.startswith("可能漏標") | U.kwcat.str.startswith("肺實質異質")].to_csv(FA + "/work/audit_neg_mosaic_words.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 230)
print("\n=== negatives with mosaic/air-trapping words"); print(U[U.kwcat.str.startswith("可能漏標")][["status", "s", "rep_kw"]].to_string())
print("\n=== parenchymal heterogeneity words (sample 25)"); print(U[U.kwcat.str.startswith("肺實質異質")].sample(25, random_state=0)[["s", "rep_kw"]].to_string())
Y = tr[(tr.y == 1) & (tr.age < 40)]
print("\n=== young positives n", len(Y), "score mean", Y.s.mean(), "hit", (Y.s >= TF1).mean(), "lung_ml median", Y.lung_ml.median())
print(Y.sample(25, random_state=0)[["age", "sex", "s", "quotes"]].to_string())
Y[["age", "sex", "s", "lung_ml", "quotes", "impression"]].to_csv(FA + "/work/audit_young_positives.csv")
print("\n=== young positives other lung findings %"); print({ZH[f]: round(100 * (Y["y_" + f] == 1).mean(), 1) for f in LUNGO})
print("COVID mention", Y.rep_covid.mean(), "gg", Y.gg.mean())
