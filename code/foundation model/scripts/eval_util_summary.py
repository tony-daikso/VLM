#!/usr/bin/env python
"""nvidia-smi 取樣 csv（timestamp, util%, mem MiB）-> 平均／中位使用率。--skip-frac 略過前段暖機（預設前 10%）。
GPU 小時 = Slurm elapsed x GPU 數（另以 --elapsed-s 傳入時一併算出）。"""
import argparse
import csv
import json
import statistics as st

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--skip-frac", type=float, default=0.1)
ap.add_argument("--elapsed-s", type=float, default=0)
ap.add_argument("--ngpu", type=int, default=1)
a = ap.parse_args()
u = []
for r in csv.reader(open(a.csv)):
    try:
        u.append(float(r[1].replace("%", "").strip()))
    except (ValueError, IndexError):
        pass
k = int(len(u) * a.skip_frac)
v = u[k:] or u
out = {"samples": len(u), "util_mean": round(st.mean(v), 1) if v else None, "util_median": st.median(v) if v else None,
       "util_p90": sorted(v)[int(0.9 * (len(v) - 1))] if v else None}
if a.elapsed_s:
    out["gpu_hours"] = round(a.elapsed_s * a.ngpu / 3600, 3)
print(json.dumps(out))
