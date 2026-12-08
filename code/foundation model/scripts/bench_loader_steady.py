"""dataloader 純吞吐（穩態）：複用 train_mae 的 load_pools／make_train_loader，丟掉前 warm 批後統計。
同時以 /proc 取樣行程樹（主程序＋worker）CPU 使用率（核數）。
用法： python scripts/bench_loader_steady.py --workers 16 --batches 700 --warm 100 --out x.json [--fast]
--fast 改用 fm.data.ssl_dataset_fast 的 FastCTCropDataset（若存在）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import train_mae as T  # noqa: E402


def _tree_pids(root):
    kids = {}
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                with open(f"/proc/{p}/stat") as f:
                    s = f.read()
                ppid = int(s[s.rindex(")") + 2:].split()[1])
                kids.setdefault(ppid, []).append(int(p))
            except Exception:  # noqa: BLE001
                pass
    out, st = [], [root]
    while st:
        x = st.pop()
        out.append(x)
        st += kids.get(x, [])
    return out


def _cpu_ticks(pids):
    tot = 0
    for p in pids:
        try:
            with open(f"/proc/{p}/stat") as f:
                s = f.read()
            f_ = s[s.rindex(")") + 2:].split()
            tot += int(f_[11]) + int(f_[12])
        except Exception:  # noqa: BLE001
            pass
    return tot


class CpuMon(threading.Thread):
    def __init__(self, interval=2.0):
        super().__init__(daemon=True)
        self.interval, self.samples, self._halt = interval, [], False
        self.hz = os.sysconf("SC_CLK_TCK")

    def run(self):
        last_t, last = time.time(), _cpu_ticks(_tree_pids(os.getpid()))
        while not self._halt:
            time.sleep(self.interval)
            now, cur = time.time(), _cpu_ticks(_tree_pids(os.getpid()))
            self.samples.append((now, (cur - last) / self.hz / (now - last_t)))
            last_t, last = now, cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/train/mae_vit_b.yaml"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--batches", type=int, default=700)
    ap.add_argument("--warm", type=int, default=100)
    ap.add_argument("--max-seconds", type=float, default=300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--set", nargs="+", action="extend", default=[])
    a = ap.parse_args()
    cfg = T.load_config(a.config, a.set + [f"data.num_workers={a.workers}"])
    bs = int(cfg["train"]["batch_size_per_gpu"])
    t0 = time.time()
    train_df, val_df, maps, info = T.load_pools(cfg)
    t_pool = time.time() - t0
    print(json.dumps({"pool": {k: v for k, v in info.items() if not k.endswith("by_dataset")}, "pool_seconds": round(t_pool, 1)}), flush=True)
    if a.fast:
        from fm.data import ssl_dataset_fast as F
        F.install()
    ds, loader = T.make_train_loader(cfg, train_df, maps, (a.batches + 20) * bs, 0, 1)
    ds.set_epoch(0)
    mon = CpuMon()
    mon.start()
    t_start = time.time()
    it = iter(loader)
    next(it)
    t_first = time.time() - t_start
    stamps, waits = [], []
    cnt = {}
    tprev = time.perf_counter()
    t_begin = time.time()
    for i in range(a.batches):
        tw = time.perf_counter()
        b = next(it)
        now = time.perf_counter()
        waits.append(now - tw)
        stamps.append(now)
        for d in b["dataset"]:
            cnt[d] = cnt.get(d, 0) + 1
        if time.time() - t_begin > a.max_seconds:
            break
    mon._halt = True
    n = len(stamps)
    w = min(a.warm, n // 3)
    steady_s = stamps[-1] - stamps[w - 1]
    steady_batches = n - w
    allcnt = sum(cnt.values())
    probs = ds.dataset_probs()
    res = {"workers": a.workers, "bs": bs, "batches_total": n, "warm_dropped": w, "first_batch_s": round(t_first, 1),
           "steady_crops_per_s": round(steady_batches * bs / steady_s, 1),
           "overall_crops_per_s": round(n * bs / (stamps[-1] - (stamps[0] - waits[0])), 1),
           "wait_ms_mean": round(1000 * float(np.mean(waits[w:])), 1),
           "wait_ms_p50": round(1000 * float(np.percentile(waits[w:], 50)), 1),
           "wait_ms_p95": round(1000 * float(np.percentile(waits[w:], 95)), 1),
           "wait_ms_p99": round(1000 * float(np.percentile(waits[w:], 99)), 1),
           "runtime_skipped": int(ds.runtime_skipped.value),
           "empirical_share": {k: round(v / allcnt, 4) for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])},
           "target_share": {k: round(v, 4) for k, v in sorted(probs.items(), key=lambda kv: -kv[1])},
           "counts_in_pool": {d: int(c) for d, c in zip(ds.datasets, ds.counts)}}
    cs = [c for tt, c in mon.samples if tt > t_begin + steady_s * 0.2]
    if cs:
        res["cpu_cores_mean"] = round(float(np.mean(cs)), 1)
        res["cpu_cores_p95"] = round(float(np.percentile(cs, 95)), 1)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("empirical_share", "target_share", "counts_in_pool")}), flush=True)
    os._exit(0)  # 不等 worker 收尾


if __name__ == "__main__":
    main()
