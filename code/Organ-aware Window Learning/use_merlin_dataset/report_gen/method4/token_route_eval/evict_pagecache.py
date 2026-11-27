# GB10 unified memory: CUDA sees only MemFree, not reclaimable page cache. No sudo for drop_caches, so touch anonymous
# memory in 2 GB chunks until MemFree >= target (kernel reclaims clean page cache), then exit and release it.
# Guard: stop when MemAvailable < 12 GB or 100 GB allocated.
import numpy as np, sys, time
target = float(sys.argv[1]) if len(sys.argv) > 1 else 92
def mi():
    d = {l.split(":")[0]: int(l.split()[1]) / 2**20 for l in open("/proc/meminfo")}
    return d["MemFree"], d["MemAvailable"]
held = []
while True:
    free, avail = mi()
    if free >= target or avail < 12 or len(held) >= 50:
        break
    held.append(np.ones(2 << 30, np.uint8))
print(f"allocated {2*len(held)} GB; MemFree {free:.1f} GB, MemAvailable {avail:.1f} GB", flush=True)
