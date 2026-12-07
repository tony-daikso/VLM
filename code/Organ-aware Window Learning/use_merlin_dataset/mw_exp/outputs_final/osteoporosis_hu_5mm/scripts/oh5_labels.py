"""影像骨質疏鬆 5 mm 版標籤 (規則同舊 oh_labels.py, 規格 LABEL_DECISIONS_PENDING.md #6; 差異見 label_rules_5mm.md).
輸入: roi_levels.csv (oh5_roi.py 合併), report_flags_trval.csv (oh5_report_flags.py), split_trval.csv. 只含 train/val.
差異:  骨折旗標 = 只用報告文字 (舊版另用 1.5 mm geom15 中段高度, 5 mm 無此量測, 不使用)
       硬化   = 只用 ROI 的 HU 規則 (focal f600>=5%, 中位數>400, 較鄰節均值高>=100 HU); 報告硬化字樣只記錄(L?_scl_rep), 不進規則
       骨水泥 = 報告旗標 OR (L1/L2 本體 HU>1500 voxel >= CEM_N1500)
usage: python oh5_labels.py WORK_DIR OUT_CSV"""
import sys, numpy as np, pandas as pd

W, OUT = sys.argv[1].rstrip("/") + "/", sys.argv[2]
SCL_F600, SCL_ABS, SCL_REL, CEM_N1500 = 0.05, 400.0, 100.0, 3
T_POS, T_SCREEN = 110.0, 160.0
LV = ["T12", "L1", "L2", "L3"]

spl = pd.read_csv(W + "split_trval.csv").set_index("study_id")["split"]
spl = spl[spl.isin(["train", "val"])]
ids = list(spl.index)
roi = pd.read_csv(W + "roi_levels.csv"); roi = roi[roi.id.isin(spl.index)]
rep = pd.read_csv(W + "report_flags_trval.csv").set_index("study_id")
R = {c: roi.pivot(index="id", columns="level", values=c).reindex(index=ids, columns=LV)
     for c in ("status", "med", "f600", "body_n1500", "n_roi", "erosion")}
valid = (R["status"] == "ok").values
med = np.where(valid, R["med"].values, np.nan)

df = pd.DataFrame(index=pd.Index(ids, name="study_id")); df["split"] = spl
li = {l: i for i, l in enumerate(LV)}
for L in ("L1", "L2"):
    i = li[L]
    with np.errstate(all="ignore"):
        nb = np.nanmean(np.c_[med[:, i - 1], med[:, i + 1]], axis=1)
    df[f"{L}_status"] = R["status"][L].values
    df[f"{L}_valid"] = valid[:, i]
    df[f"{L}_hu"] = med[:, i]
    df[f"{L}_n_roi"] = R["n_roi"][L].values
    df[f"{L}_frac"] = rep[f"{L}_frac"].reindex(ids).fillna(0).astype(int).values
    df[f"{L}_scl_focal"] = (R["f600"][L].fillna(0).values >= SCL_F600).astype(int)
    df[f"{L}_scl_abs"] = (med[:, i] > SCL_ABS).astype(int)
    df[f"{L}_scl_rel"] = ((med[:, i] - nb) >= SCL_REL).astype(int)
    df[f"{L}_scl"] = df[[f"{L}_scl_focal", f"{L}_scl_abs", f"{L}_scl_rel"]].max(axis=1)
    df[f"{L}_scl_rep_info"] = rep[f"{L}_scl"].reindex(ids).fillna(0).astype(int).values
    df[f"{L}_cem_hu"] = (R["body_n1500"][L].fillna(0).values >= CEM_N1500).astype(int)
df["cement_rep"] = rep["cement"].reindex(ids).fillna(0).astype(int).values
df["cement_hu"] = (df.L1_cem_hu | df.L2_cem_hu).astype(int)
df["cement"] = (df.cement_rep | df.cement_hu).astype(int)

ok1 = df.L1_valid & (df.L1_frac == 0) & (df.L1_scl == 0)
ok2 = df.L2_valid & (df.L2_frac == 0) & (df.L2_scl == 0)
df["level_used"] = np.where(df.cement == 1, "", np.where(ok1, "L1", np.where(ok2, "L2", "")))
df["fallback_reason"] = ""
fb = df.level_used == "L2"
df.loc[fb & ~df.L1_valid, "fallback_reason"] = "L1_invalid"
df.loc[fb & df.L1_valid & (df.L1_frac == 1), "fallback_reason"] = "L1_fracture"
df.loc[fb & df.L1_valid & (df.L1_frac == 0) & (df.L1_scl == 1), "fallback_reason"] = "L1_sclerosis"
df["status5"] = np.select([df.cement == 1, df.level_used == "L1", df.level_used == "L2"], ["骨水泥排除", "L1", "L2"], "無可用椎體")
df["hu"] = np.where(df.level_used == "L1", df.L1_hu, np.where(df.level_used == "L2", df.L2_hu, np.nan))
df["y110"] = np.where(df.hu.notna(), (df.hu <= T_POS).astype(float), np.nan)
df["y160"] = np.where(df.hu.notna(), (df.hu <= T_SCREEN).astype(float), np.nan)
df["cat3"] = np.select([df.hu <= T_POS, df.hu <= T_SCREEN, df.hu > T_SCREEN], ["骨質疏鬆", "骨量減少", "正常"], "")
df.to_csv(OUT)
g = df.groupby("split")
print(g.agg(n=("hu", "size"), labelled=("hu", "count"), y110=("y110", "sum"), y160=("y160", "sum")))
print(pd.crosstab(df.split, df.status5)); print(pd.crosstab(df.split, df.fallback_reason))
