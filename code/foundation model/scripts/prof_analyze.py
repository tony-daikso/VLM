#!/usr/bin/env python
"""分析 prof_mae.py 輸出的 chrome trace：每步時間拆解、GPU 忙碌／閒置、NCCL 暴露時間、kernel 分類。
用法：python scripts/prof_analyze.py _runs/prof8/syn_prof/trace_rank0.json [...]"""
import json
import re
import sys
from collections import defaultdict


def union(iv):
    iv = sorted(iv)
    out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def total(u):
    return sum(e - s for s, e in u)


def subtract(a, b):  # a 中未被 b 覆蓋的總長
    b = union(b)
    tot = 0.0
    j = 0
    for s, e in union(a):
        cur = s
        while j < len(b) and b[j][1] <= cur:
            j += 1
        k = j
        while k < len(b) and b[k][0] < e:
            if b[k][0] > cur:
                tot += b[k][0] - cur
            cur = max(cur, b[k][1])
            k += 1
        if cur < e:
            tot += e - cur
    return tot


def cat_of(name):
    n = name.lower()
    if "nccl" in n:
        return "nccl"
    if "flash" in n or "fmha" in n or "sdpa" in n or "attention" in n:
        return "attention"
    if "gemm" in n or "cutlass" in n or "cublas" in n or "sm90" in n or "sm80" in n or "xmma" in n or "nvjet" in n:
        return "gemm/conv"
    if "conv" in n or "cudnn" in n:
        return "gemm/conv"
    if "layer_norm" in n or "layernorm" in n:
        return "layernorm"
    if "adam" in n or "multi_tensor" in n or "foreach" in n:
        return "optimizer/foreach"
    if "sort" in n or "radix" in n or "gather" in n or "scatter" in n or "cub::" in n:
        return "sort/gather(mask)"
    if "memcpy" in n or "memset" in n:
        return "memcpy/memset"
    if "elementwise" in n or "vectorized" in n or "reduce" in n or "index" in n or "cat" in n or "copy" in n:
        return "elementwise/reduce/copy"
    return "other"


def analyze(path):
    ev = json.load(open(path))["traceEvents"]
    ker, ann_gpu, ann_cpu = [], defaultdict(list), defaultdict(list)
    names = defaultdict(lambda: [0.0, 0])
    for e in ev:
        if e.get("ph") != "X":
            continue
        c = e.get("cat", "")
        if c in ("kernel", "gpu_memcpy", "gpu_memset"):
            ker.append((e["ts"], e["ts"] + e["dur"], e["name"]))
        elif c == "gpu_user_annotation" and e["name"] in ("data_next", "h2d", "fwd", "bwd", "clip", "opt"):
            ann_gpu[e["name"]].append((e["ts"], e["ts"] + e["dur"]))
        elif c == "user_annotation" and e["name"] in ("data_next", "h2d", "fwd", "bwd", "clip", "opt"):
            ann_cpu[e["name"]].append(e["dur"])
    if not ker:
        print(path, "無 kernel")
        return
    nstep = len(ann_cpu["opt"]) or 1
    t0 = min(s for s, _, _ in ker)
    # 以 CPU annotation 的步數界定窗口：第一個 data_next 起、最後一個 opt 結束止（GPU 端）
    w0 = min(s for s, _, _ in ker)
    w1 = max(e for _, e, _ in ker)
    allu = union([(s, e) for s, e, _ in ker])
    nccl = [(s, e) for s, e, n in ker if "nccl" in n.lower()]
    comp = [(s, e) for s, e, n in ker if "nccl" not in n.lower()]
    bus = total(allu)
    wall = w1 - w0
    print(f"== {path}")
    print(f"步數 {nstep}；GPU 窗口 {wall/1e3:.1f} ms（{wall/nstep/1e3:.1f} ms/步）；GPU 忙碌(union) {bus/1e3:.1f} ms = {100*bus/wall:.1f}% ；"
          f"閒置 {100*(1-bus/wall):.1f}%")
    print(f"NCCL kernel 總時間 {total(union(nccl))/nstep/1e3:.2f} ms/步；未與計算重疊（暴露）{subtract(nccl, comp)/nstep/1e3:.2f} ms/步")
    print(f"計算 kernel union {total(union(comp))/nstep/1e3:.1f} ms/步；kernel 數 {len(ker)/nstep:.0f}/步；平均 kernel {sum(e-s for s,e,_ in ker)/len(ker):.1f} us")
    cats = defaultdict(float)
    cnt = defaultdict(int)
    for s, e, n in ker:
        cats[cat_of(n)] += e - s
        cnt[cat_of(n)] += 1
    print("kernel 分類（ms/步；kernel 數/步）：")
    for k, v in sorted(cats.items(), key=lambda kv: -kv[1]):
        print(f"   {k:28s} {v/nstep/1e3:8.2f}  {cnt[k]/nstep:7.0f}")
    print("CPU 端 annotation（ms/步，主執行緒 launch 時間；含阻塞）：",
          {k: round(sum(v) / nstep / 1e3, 2) for k, v in ann_cpu.items()})
    print("GPU 端 annotation（ms/步，首個 kernel 起至末個 kernel 止）：",
          {k: round(sum(e - s for s, e in v) / nstep / 1e3, 2) for k, v in ann_gpu.items()})
    # 閒置間隙
    u = allu
    gaps = []
    for i in range(1, len(u)):
        g = u[i][0] - u[i - 1][1]
        if g > 500:
            gaps.append((g, u[i - 1][1]))
    gaps.sort(reverse=True)
    print(f"大於 0.5 ms 的 GPU 閒置間隙 {len(gaps)} 個，總長 {sum(g for g, _ in gaps)/nstep/1e3:.2f} ms/步；最大 5 個：", [round(g / 1e3, 1) for g, _ in gaps[:5]])
    small = sum(max(0, u[i][0] - u[i - 1][1]) for i in range(1, len(u)))
    print(f"全部間隙總和 {small/nstep/1e3:.2f} ms/步")
    # 間隙落在哪個 annotation 後面
    where = defaultdict(float)
    for g, t in gaps:
        lab = "?"
        for name, iv in ann_gpu.items():
            for s, e in iv:
                if s <= t <= e + 1:
                    lab = name
                    break
        where[lab] += g
    print("大間隙所屬階段（ms/步）：", {k: round(v / nstep / 1e3, 2) for k, v in where.items()})


if __name__ == "__main__":
    for p in sys.argv[1:]:
        analyze(p)
