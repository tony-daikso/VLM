#!/usr/bin/env python3
"""H_trunk: summary numbers for infer_report.txt (timings, GPU util, failures, label presence, full-run estimate)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
H = Path.home() / "Desktop/Tony/hiatal_hernia_5mm/H_trunk"
N_FULL = 23868
t = pd.read_csv(H / "logs/infer_times.csv")
t1 = t.iloc[1:]   # first row = single-case test (cold start)
print("n_done", len(t), "cold first case total", t.t_total_s.iloc[0])
for c in ["t_load_s", "t_ts_s", "t_save_s", "t_total_s"]:
    x = t1[c]; print(f"{c}: median {x.median():.1f} p90 {x.quantile(.9):.1f} mean {x.mean():.1f} min {x.min():.1f} max {x.max():.1f}")
nz = t1["shape"].str.split("x").str[2].astype(int)
print("slices median", nz.median(), "range", nz.min(), nz.max(), "corr(t_ts, n_slices)", round(np.corrcoef(nz, t1.t_ts_s)[0, 1], 3))
start = pd.to_datetime(t.finished.iloc[1]) - pd.to_timedelta(t.t_total_s.iloc[1], unit="s")
wall = (pd.to_datetime(t.finished.iloc[-1]) - start).total_seconds()
print(f"wall (bg run) {wall/3600:.2f} h for {len(t1)} cases -> {wall/len(t1):.1f} s/case")
miss = t[t.labels != "0;1;2;3;4"]; print("cases missing a label:", len(miss), miss[["case_id", "labels"]].to_dict("records"))
for k, n in zip(range(1, 5), ["abdominal_cavity", "thoracic_cavity", "pericardium", "mediastinum"]):
    print(f"label {k} {n}: present {(t[f'vox_{k}'] > 0).sum()}/{len(t)}")
g = pd.read_csv(H / "logs/gpu_monitor.csv", skipinitialspace=True)
g.columns = [c.strip() for c in g.columns]
u = pd.to_numeric(g.iloc[:, 1].astype(str).str.replace("%", "").str.strip(), errors="coerce").dropna()
pw = pd.to_numeric(g.iloc[:, 2].astype(str).str.replace("W", "").str.strip(), errors="coerce").dropna()
print(f"GPU util samples {len(u)} (5 s): mean {u.mean():.1f}% median {u.median():.0f}% >=70% {100*(u >= 70).mean():.0f}% of samples, ==0 {100*(u == 0).mean():.0f}%; power mean {pw.mean():.1f} W max {pw.max():.1f} W")
f = H / "logs/failed.jsonl"
print("failed:", [json.loads(l)["case_id"] + " " + json.loads(l)["err"][:120] for l in open(f)] if f.exists() else [])
per = wall / len(t1)
print(f"FULL {N_FULL} stock (wall/case {per:.1f}s): {N_FULL*per/3600:.0f} h = {N_FULL*per/86400:.1f} d; by median total {N_FULL*t1.t_total_s.median()/3600:.0f} h")
lb = H / "lean_bench/times.csv"
if lb.exists():
    l = pd.read_csv(lb).iloc[1:]   # first = predictor build
    m = t.set_index("case_id").loc[l.case_id]
    print(f"lean bench n={len(l)}: t_ts median {l.t_ts_s.median():.1f}s (stock same cases {m.t_ts_s.median():.1f}s), total median {l.t_total_s.median():.1f}s mean {l.t_total_s.mean():.1f}s")
    print(f"  voxel agreement min {l.voxel_agree.min():.6f}; dice min per label", [round(l[f'dice_{k}'].min(), 4) for k in range(1, 5)])
    print(f"  FULL {N_FULL} lean (mean total {l.t_total_s.mean():.1f}s): {N_FULL*l.t_total_s.mean()/3600:.0f} h = {N_FULL*l.t_total_s.mean()/86400:.1f} d")
