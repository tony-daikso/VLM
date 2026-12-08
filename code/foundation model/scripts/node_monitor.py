#!/usr/bin/env python
"""節點監控（純 /proc，無額外相依）：每 interval 秒寫一行 JSON 到 --out。

欄位
  cpu_user/sys/iowait/idle/irq/steal : /proc/stat 全節點 CPU 時間比例（%，相對全部邏輯核）
  cores_main / cores_worker / cores_other : 以行程樹分組的 CPU 核數（utime+stime 差值 / 時間差）。
        main = torchrun 的直接子行程（各 rank 的訓練主程序）；worker = main 的子行程（dataloader worker）
  n_main / n_worker / threads_main / threads_worker : 行程數與執行緒總數（H1 超訂證據：worker 每個應只有 1–2 條）
  read_mb_s : worker 的 /proc/pid/io rchar 差值（pread 的位元組；含 page cache 命中）
  rbytes_mb_s : worker 的 read_bytes 差值（真正打到儲存／網路檔案系統的部分，Lustre 通常記不到，僅供參考）
  mem_cache_gb / cg_mem_gb / cg_max_gb : 頁面快取、cgroup memory.current／memory.max
  allocstall / pgscan_direct : /proc/vmstat 差值（direct reclaim：記憶體壓力導致行程自己回收，會吃 sys CPU）
  loadavg1
用法：python scripts/node_monitor.py --out run/node_monitor.jsonl --interval 5 [--root-name torchrun]
以背景行程執行，收到 SIGTERM 即結束。
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import time

HZ = os.sysconf("SC_CLK_TCK")


def read_stat():
    with open("/proc/stat") as f:
        p = f.readline().split()
    v = [int(x) for x in p[1:9]]  # user nice system idle iowait irq softirq steal
    return v


def proc_table():
    """{pid: (ppid, cpu_ticks, threads, rchar, read_bytes, comm_cmd)}"""
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                s = f.read()
            rp = s.rindex(")")
            comm = s[s.index("(") + 1:rp]
            r = s[rp + 2:].split()
            ppid, ut, st, nthr = int(r[1]), int(r[11]), int(r[12]), int(r[17])
            rchar = rb = 0
            try:
                with open(f"/proc/{d}/io") as f:
                    for ln in f:
                        if ln.startswith("rchar:"):
                            rchar = int(ln.split()[1])
                        elif ln.startswith("read_bytes:"):
                            rb = int(ln.split()[1])
            except OSError:
                pass
            out[int(d)] = (ppid, ut + st, nthr, rchar, rb, comm)
        except (OSError, ValueError, IndexError):
            continue
    return out


def find_root(tab, name):
    for pid in tab:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                c = f.read().replace(b"\0", b" ").decode(errors="ignore")
        except OSError:
            continue
        if name in c and "node_monitor" not in c and "bash" not in c.split()[0:1]:
            return pid
    return None


def vmstat():
    d = {}
    try:
        with open("/proc/vmstat") as f:
            for ln in f:
                k, v = ln.split()
                if k in ("allocstall_normal", "allocstall_movable", "pgscan_direct", "pgscan_kswapd"):
                    d[k] = int(v)
    except OSError:
        pass
    return d


def cg_paths():
    try:
        rel = open("/proc/self/cgroup").read().strip().split(":")[-1]
        return "/sys/fs/cgroup" + rel
    except OSError:
        return None


def readint(p):
    try:
        s = open(p).read().strip()
        return None if s == "max" else int(s)
    except (OSError, ValueError):
        return None


def meminfo_cached():
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("Cached:"):
                return int(ln.split()[1]) / 1048576
    except OSError:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--root-name", default="torchrun")
    a = ap.parse_args()
    stop = {"f": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(f=True))
    cg = cg_paths()
    prev_stat, prev_tab, prev_t, prev_vm = read_stat(), proc_table(), time.time(), vmstat()
    root = None
    with open(a.out, "a", buffering=1) as fo:
        while not stop["f"]:
            time.sleep(a.interval)
            now = time.time()
            st, tab, vm = read_stat(), proc_table(), vmstat()
            dt = now - prev_t
            d = [b - c for b, c in zip(st, prev_stat)]
            tot = max(1, sum(d))
            user, sys_, idle, iow, irq, steal = (d[0] + d[1]) / tot, (d[2]) / tot, d[3] / tot, d[4] / tot, (d[5] + d[6]) / tot, d[7] / tot
            if root is None or root not in tab:
                root = find_root(tab, a.root_name)
            mains = {p for p, v in tab.items() if v[0] == root} if root else set()
            workers = {p for p, v in tab.items() if v[0] in mains}
            def agg(group):
                cpu = sum(tab[p][1] - prev_tab.get(p, (0, tab[p][1]))[1] for p in group if p in tab) / HZ / dt
                thr = sum(tab[p][2] for p in group)
                return cpu, thr
            cm, tm = agg(mains)
            cw, tw = agg(workers)
            ncpu = os.cpu_count() or 1
            rec_ = sum(tab[p][3] - prev_tab.get(p, (0, 0, 0, tab[p][3]))[3] for p in workers if p in tab) / dt / 1e6
            rb_ = sum(tab[p][4] - prev_tab.get(p, (0, 0, 0, 0, tab[p][4]))[4] for p in workers if p in tab) / dt / 1e6
            rec = {"t": round(now, 1), "cpu_user": round(100 * user, 1), "cpu_sys": round(100 * sys_, 1),
                   "cpu_iowait": round(100 * iow, 1), "cpu_idle": round(100 * idle, 1), "cpu_irq": round(100 * irq, 1),
                   "cpu_steal": round(100 * steal, 2), "ncpu": ncpu,
                   "cores_main": round(cm, 1), "cores_worker": round(cw, 1),
                   "n_main": len(mains), "n_worker": len(workers), "threads_main": tm, "threads_worker": tw,
                   "read_mb_s": round(rec_, 0), "rbytes_mb_s": round(rb_, 0),
                   "mem_cache_gb": None if meminfo_cached() is None else round(meminfo_cached(), 1),
                   "loadavg1": float(open("/proc/loadavg").read().split()[0])}
            if cg:
                cur, mx = readint(cg + "/memory.current"), readint(cg + "/memory.max")
                rec["cg_mem_gb"] = None if cur is None else round(cur / 2**30, 1)
                rec["cg_max_gb"] = None if mx is None else round(mx / 2**30, 1)
            for k in vm:
                rec[k] = vm[k] - prev_vm.get(k, vm[k])
            fo.write(json.dumps(rec) + "\n")
            prev_stat, prev_tab, prev_t, prev_vm = st, tab, now, vm


if __name__ == "__main__":
    main()
