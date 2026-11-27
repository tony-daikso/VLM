#!/usr/bin/env python3
"""md5 of every CT-rate all5mm 5 mm TS mask (train+dev 23,868, read in chunks of 200 under owl18/hdd.lock) -> work/mask_md5_all5mm_ct.csv.
d_stack.py uses it to prove every mask read (CT-rate original, Spark nod5/masks5 copy, B_hetero byte copies) is the all5mm mask."""
import fcntl, hashlib, os
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = "/media/daikso/Tony/CT-rate/owl18/all5mm/features/masks"
ids = [l.strip() for l in open("/media/daikso/Tony/CT-rate/owl18/all5mm/lists/ids_all.txt") if l.strip()]
out = []
with open("/media/daikso/Tony/CT-rate/owl18/hdd.lock", "a") as lk:
    for i in range(0, len(ids), 200):
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            for v in ids[i:i + 200]:
                p = f"{M}/{v}.nii.gz"
                out.append((v, hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else ""))
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
with open(D + "/work/mask_md5_all5mm_ct.csv", "w") as f:
    f.write("volume,md5\n" + "".join(f"{v},{m}\n" for v, m in out))
print(len(out), sum(1 for _, m in out if m))
