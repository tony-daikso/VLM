"""Supplement 2 (CPU, text + existing scores only, labels never changed):
(a) report structure of negatives: lung parenchyma not described / comparison-only follow-up reports / short findings -> FP rate and
    AUROC of all positives against each group (train OOF; dev direction);
(b) age-cell gap decomposition (young positives vs all negatives, old negatives vs all positives);
(c) dose (CTDIvol) strata;
(d) per-positive-group AUROC against the hardest negative groups (effusion / atelectasis / septal / unmentioned >=60).
Writes tables/q10_*.csv"""
import sys, re
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/lung_opacity_analysis/src")
from lo_common import *

T = FA + "/tables/"
M = pd.read_pickle(FA + "/work/master.pkl")
fl = M.findings.str.lower()
LUNGSENT = r"lung|parenchym|aeration|ventilation|pulmonary (?:nodule|parench)"
M["no_lung_desc"] = ~fl.str.contains(LUNGSENT, regex=True)
M["comparison"] = (M.findings + " " + M.impression).str.lower().str.contains(r"previous|compar|prior exam|in the current exam|regress|progress|no significant (?:change|difference)", regex=True)
M["follow_scan"] = ~M.index.str.contains(r"_a_\d+$", regex=True)
M["flen"] = M.findings.str.len()
M["short_find"] = M.flen < M.flen.quantile(.10)
tr = M[(M.split == "train") & M.y.notna()]; dv = M[(M.split == "dev") & M.y.notna()]
tf1 = 0.3792
pos = tr[tr.y == 1]; neg = tr[tr.y == 0]; dpos = dv[dv.y == 1]; dneg = dv[dv.y == 0]


def pa(p, n):
    d = pd.concat([p, n]); return auroc(d.y.values, d.s.values)


def pam(p, n):
    d = pd.concat([p, n]); return matched_auc(d.y.values, d.s.values, d.age.values)


rows = []
groups = {"陰性 全部": lambda d: d.y == 0,
          "陰性 報告完全沒有描述肺實質": lambda d: (d.y == 0) & d.no_lung_desc,
          "陰性 有描述肺實質": lambda d: (d.y == 0) & ~d.no_lung_desc,
          "陰性 比較型報告（previous／regress／progress…）": lambda d: (d.y == 0) & d.comparison,
          "陰性 追蹤掃描（非 _a_）": lambda d: (d.y == 0) & d.follow_scan,
          "陰性 findings 最短 10%": lambda d: (d.y == 0) & d.short_find,
          "unmentioned 報告沒有描述肺實質": lambda d: (d.status == "unmentioned") & d.no_lung_desc,
          "unmentioned 比較型報告": lambda d: (d.status == "unmentioned") & d.comparison,
          "unmentioned 其餘": lambda d: (d.status == "unmentioned") & ~d.no_lung_desc & ~d.comparison}
for k, f in groups.items():
    g = tr[f(tr)]; gd = dv[f(dv)]
    rows.append({"組": k, "n": len(g), "年齡中位數": g.age.median(), "unmentioned比例": (g.status == "unmentioned").mean(),
                 "平均分數": g.s.mean(), "誤判率FP@t_f1": (g.s >= tf1).mean(), "全部陽性對此組AUROC": pa(pos, g),
                 "年齡配對": pam(pos, g) if len(g) > 50 else np.nan, "dev_n": len(gd), "dev_AUROC": pa(dpos, gd) if len(gd) >= 20 else np.nan})
for k, m in {"陽性 比較型報告": pos.comparison, "陽性 追蹤掃描": pos.follow_scan, "陽性 非追蹤": ~pos.follow_scan}.items():
    g = pos[m]
    rows.append({"組": k, "n": len(g), "年齡中位數": g.age.median(), "平均分數": g.s.mean(), "漏判率FN@t_f1": (g.s < tf1).mean(),
                 "此組對全部陰性AUROC": pa(g, neg), "年齡配對": pam(g, neg)})
Q = pd.DataFrame(rows); Q.to_csv(T + "q10_report_structure.csv", index=False); print(Q.to_string(), flush=True)

# (b) age-cell decomposition
auc0 = auroc(tr.y.values, tr.s.values)
rows = []
for lab_, m in (("<40", pos.age < 40), ("40–59", (pos.age >= 40) & (pos.age < 60)), ("60–74", (pos.age >= 60) & (pos.age < 75)), ("≥75", pos.age >= 75)):
    g = pos[m]; a = pa(g, neg); w = len(g) / len(pos)
    rows.append({"切法": "陽性年齡層 對 全部陰性", "組": lab_, "n": len(g), "AUROC": a, "佔缺口": w * (1 - a) / (1 - auc0)})
for lab_, m in (("<40", neg.age < 40), ("40–59", (neg.age >= 40) & (neg.age < 60)), ("60–74", (neg.age >= 60) & (neg.age < 75)), ("≥75", neg.age >= 75)):
    g = neg[m]; a = pa(pos, g); w = len(g) / len(neg)
    rows.append({"切法": "全部陽性 對 陰性年齡層", "組": lab_, "n": len(g), "AUROC": a, "佔缺口": w * (1 - a) / (1 - auc0)})
Q = pd.DataFrame(rows); Q.to_csv(T + "q10_age_cells.csv", index=False); print(Q.to_string(), flush=True)

# (c) dose
rows = []
tr2 = tr.assign(cb=pd.qcut(tr.ctdi, 4));
for k, g in tr2.groupby("cb", observed=True):
    rows.append({"CTDIvol 四分位": str(k), "n": len(g), "陽性率": g.y.mean(), "AUROC": auroc(g.y.values, g.s.values),
                 "年齡配對": matched_auc(g.y.values, g.s.values, g.age.values), "年齡中位數": g.age.median()})
Q = pd.DataFrame(rows); Q.to_csv(T + "q10_dose.csv", index=False); print(Q.to_string(), flush=True)

# (d) positive groups vs hard negative groups
HN = {"全部陰性": neg, "absent": neg[neg.status == "absent"], "unmentioned": neg[neg.status == "unmentioned"],
      "陰性有肋膜積液": neg[neg.y_pleural_effusion == 1], "陰性有肺塌陷": neg[neg.y_atelectasis == 1],
      "陰性有小葉間隔增厚": neg[neg.y_interlobular_septal_thickening == 1], "陰性有心臟肥大": neg[neg.y_cardiomegaly == 1],
      "陰性 ≥60 歲": neg[neg.age >= 60], "陰性無其他肺病": neg[neg[["y_" + f for f in LUNG10 + ["pulmonary_fibrotic_sequela"] if f != F]].fillna(0).sum(1) == 0]}
PG = {"全部陽性": pos, "GGO 型": pos[pos.pattern == "ground_glass"], "含實質化型": pos[pos.pattern.isin(["mixed", "consolidation"])],
      "輕度字眼": pos[pos.mild & ~pos.severe], "單側／1 葉": pos[(pos.nlobes == 1) | pos.side.isin(["left", "right"])], "<40 歲陽性": pos[pos.age < 40]}
rows = []
for pk, p in PG.items():
    r = {"陽性組": pk, "n": len(p)}
    for nk, n in HN.items():
        r[nk] = pa(p, n)
    rows.append(r)
Q = pd.DataFrame(rows); Q.to_csv(T + "q10_pos_vs_hard_neg.csv", index=False); print(Q.to_string(), flush=True)
print({k: int(len(v)) for k, v in HN.items()})
