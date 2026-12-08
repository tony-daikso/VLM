#!/usr/bin/env python
"""彙整 slurm/tune_8gpu.sbatch 的一個 run 目錄：穩態（step >= --from-step）全域樣本/秒、各卡 GPU 使用率分位、
節點 CPU user/sys/iowait、各 rank data_wait min/mean/max、worker 執行緒數。
用法：python scripts/analyze_tune.py /mnt/shared/p01/Tony/foundation_model/_runs/tune_A [--from-step 150]"""
import argparse
import csv
import json
import os
import sys
from datetime import datetime

import numpy as np


def jl(p):
    if not os.path.exists(p):
        return []
    out = []
    for ln in open(p):
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass
    return out


def q(a, qs=(5, 25, 50, 75, 95)):
    a = np.asarray(a, float)
    return {f"p{x}": round(float(np.percentile(a, x)), 1) for x in qs} if len(a) else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--from-step", type=int, default=150)
    a = ap.parse_args()
    L = [r for r in jl(f"{a.run}/log.jsonl") if "step" in r and "samples_per_s" in r]
    ss = [r for r in L if r["step"] > a.from_step]
    res = {"run": os.path.basename(a.run)}
    if not ss:
        print(json.dumps({**res, "error": "no steady records", "n_records": len(L)}))
        return
    t0 = L[[r["step"] for r in L].index(ss[0]["step"]) - 1]["t"] if len(L) > len(ss) else ss[0]["t"] - 5
    t1 = ss[-1]["t"]
    steps = ss[-1]["step"] - a.from_step
    res["steady_samples_per_s_timeweighted"] = round(steps * 512 / max(1e-9, t1 - t0), 1)
    res["steady_samples_per_s_window"] = {"mean": round(float(np.mean([r["samples_per_s"] for r in ss])), 1),
                                          **q([r["samples_per_s"] for r in ss])}
    res["step_ms_mean"] = round(float(np.mean([r["step_ms"] for r in ss])), 1)
    res["first_20_to_150"] = [r["samples_per_s"] for r in L if r["step"] <= a.from_step]
    for k in ("wait_ms_min", "wait_ms_mean", "wait_ms_max"):
        if k in ss[0]:
            res[k] = round(float(np.mean([r[k] for r in ss])), 1)
    if "wait_ms_argmax" in ss[0]:
        res["argmax_rank_counts"] = {str(k): int(v) for k, v in zip(*np.unique([r["wait_ms_argmax"] for r in ss], return_counts=True))}
    # GPU（nvidia_smi_all.csv：每 5 秒、每卡一列）
    p = f"{a.run}/nvidia_smi_all.csv"
    if os.path.exists(p):
        rows = list(csv.reader(open(p)))[1:]
        per_t = {}
        pergpu = {}
        for r in rows:
            try:
                t = datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
                u = float(r[2].strip().split()[0])
            except (ValueError, IndexError):
                continue
            if t0 <= t <= t1:
                per_t.setdefault(round(t / 5), []).append(u)
                pergpu.setdefault(r[1].strip(), []).append(u)
        mean_over_gpus = [np.mean(v) for v in per_t.values()]
        allv = [x for v in per_t.values() for x in v]
        res["gpu_util_node_mean"] = round(float(np.mean(allv)), 1) if allv else None
        res["gpu_util_pct_quantiles_all_samples"] = q(allv)
        res["gpu_util_per_gpu_mean"] = {k: round(float(np.mean(v)), 1) for k, v in sorted(pergpu.items())}
        res["gpu_util_zero_frac"] = round(float(np.mean(np.asarray(allv) == 0)), 3) if allv else None
    nm = [r for r in jl(f"{a.run}/node_monitor.jsonl") if t0 <= r["t"] <= t1]
    if nm:
        keys = ["cpu_user", "cpu_sys", "cpu_iowait", "cpu_idle", "cores_main", "cores_worker", "n_worker", "threads_worker",
                "threads_main", "read_mb_s", "cg_mem_gb", "mem_cache_gb", "allocstall_normal", "pgscan_direct", "loadavg1"]
        res["node"] = {k: round(float(np.mean([r[k] for r in nm if r.get(k) is not None])), 2) for k in keys if any(r.get(k) is not None for r in nm)}
        res["node"]["n_samples"] = len(nm)
        if res["node"].get("n_worker"):
            res["node"]["threads_per_worker"] = round(res["node"]["threads_worker"] / res["node"]["n_worker"], 2)
        if res["steady_samples_per_s_timeweighted"] and "cores_worker" in res["node"]:
            tot = res["node"]["cores_worker"] + res["node"].get("cores_main", 0)
            res["node"]["cpu_ms_per_crop_workers"] = round(res["node"]["cores_worker"] / res["steady_samples_per_s_timeweighted"] * 1000, 1)
            res["node"]["cpu_ms_per_crop_workers_plus_main"] = round(tot / res["steady_samples_per_s_timeweighted"] * 1000, 1)
    wt = f"{a.run}/worker_threads.txt"
    if os.path.exists(wt):
        res["worker_threads_sample"] = open(wt).read().splitlines()[:3]
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()


def prof_summary(run):
    """worker_prof.jsonl（FM_PROF_LOG）：每個 worker 的最後一行 -> 每 rank 的牆鐘組成（fraction of wall）。"""
    rs = jl(f"{run}/worker_prof.jsonl")
    last = {}
    for r in rs:
        last[(r["rank"], r["sid"])] = r
    out = {}
    for rank in sorted({k[0] for k in last}):
        ws = [v for k, v in last.items() if k[0] == rank]
        wall = sum(w["wall_s"] for w in ws)
        n = sum(w["n"] for w in ws)
        f = lambda k: round(sum(w.get(k, 0) for w in ws) / wall, 3)  # noqa: E731
        out[rank] = {"workers": len(ws), "frac_make": f("make_s"), "frac_open": f("open_s"), "frac_pread": f("pread_s"),
                     "frac_decomp": f("decomp_s"), "ms_per_sample_wall": round(1000 * wall / max(1, n), 1),
                     "ms_pread_per_crop": round(1000 * sum(w.get("pread_s", 0) for w in ws) / max(1, sum(w.get("n_read_crop", 0) for w in ws)), 1),
                     "ms_pread_per_call": round(1000 * sum(w.get("pread_s", 0) for w in ws) / max(1, sum(w.get("n_pread", 0) for w in ws)), 2),
                     "MB_per_crop": round(sum(w.get("nbytes", 0) for w in ws) / 1e6 / max(1, sum(w.get("n_read_crop", 0) for w in ws)), 2)}
    return out


if __name__ == "__main__" and len(sys.argv) > 1:
    print(json.dumps({"worker_prof_by_rank": prof_summary(sys.argv[1])}, ensure_ascii=False, indent=1))
