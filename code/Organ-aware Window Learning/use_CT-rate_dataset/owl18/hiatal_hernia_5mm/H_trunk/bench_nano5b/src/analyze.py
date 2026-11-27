# H_trunk bench: summarise per-case seconds, GPU util and CPU use per phase -> stdout (pasted into bench_report.txt)
import csv, glob, statistics as st
from datetime import datetime
from pathlib import Path
B = Path("/work/u3254574/Tony/hiatal_hernia_5mm/H_trunk/bench")
import sys
J2s = sys.argv[1:]   # job ids of part 2, 3
ph, gpu, cpu = {}, [], []
for f in ["phases.txt"] + [f"phases_{j}.txt" for j in J2s]:
    ph.update({k: int(v) for k, v in (l.split() for l in open(B / f) if l.strip())})
for l in list(open(B / "gpu.csv")) + sum((list(open(B / f"gpu_{j}.csv")) for j in J2s), []):
    p = [x.strip() for x in l.split(",")]
    if len(p) == 3:
        gpu.append((datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").timestamp(), float(p[1]), float(p[2])))
for l in list(open(B / "cpu_top.txt")) + sum((list(open(B / f"cpu_top_{j}.txt")) for j in J2s), []):
    p = l.split()
    if len(p) == 2:
        cpu.append((p[0], float(p[1])))
# top prints HH:MM:SS local time; convert with the date of the gpu log
day = datetime.fromtimestamp(gpu[0][0]).strftime("%Y-%m-%d")
cpu = [(datetime.strptime(f"{day} {t}", "%Y-%m-%d %H:%M:%S").timestamp(), v) for t, v in cpu]


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]


def win(series, a, b, skip=0):
    x = [r[1] for r in series if a + skip <= r[0] <= b]
    return (sum(x) / len(x), len(x)) if x else (float("nan"), 0)


for tag, P in [("cli", "A"), ("api1", "B"), ("pred1", "C"), ("pred3", "D"), ("pred6", "E"), ("pred10", "F")]:
    rows = []
    for f in sorted(glob.glob(str(B / f"times_{tag}_s*.csv"))):
        rows += list(csv.DictReader(open(f)))
    if not rows:
        continue
    a, b = ph.get(f"{P}_start"), ph.get(f"{P}_end")
    wall = [float(r["wall_s"]) for r in rows]
    cores = [float(r["cores_used"]) for r in rows]
    def col(c):
        return [float(r[c]) for r in rows if r[c]]
    thr = (b - a) / len(rows) if a and b else float("nan")
    gu, gn = win(gpu, a, b, 10)
    gm = max((r[2] for r in gpu if a <= r[0] <= b), default=0)
    cu, cn = win(cpu, a, b, 10)
    print(f"[{P} {tag}] n={len(rows)}  per-case wall s: median {st.median(wall):.1f}  p90 {q(wall, .9):.1f}  max {max(wall):.1f}"
          f"  | phase wall {b - a} s -> throughput {thr:.1f} s/case on 1 GPU")
    if col("predict_s"):
        print(f"   TS stages median s: resample-in {st.median(col('resamp_in_s')):.1f}  predict {st.median(col('predict_s')):.1f}"
              f"  resample-out {st.median(col('resamp_out_s')) if col('resamp_out_s') else float('nan'):.1f}")
    print(f"   per-process CPU cores used (cpu_s/wall) median {st.median(cores):.2f}")
    print(f"   GPU util mean {gu:.1f}% ({gn} samples, first 10 s skipped)  GPU mem max {gm:.0f} MiB"
          f"  | node CPU (user procs) mean {cu / 100:.2f} cores of 12 ({cn} samples)")

