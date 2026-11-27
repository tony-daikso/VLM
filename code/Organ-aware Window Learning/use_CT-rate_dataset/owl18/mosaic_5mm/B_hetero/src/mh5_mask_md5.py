#!/usr/bin/env python3
"""md5 of the CT-rate all5mm 5 mm TS masks for every subset id (read under owl18/hdd.lock) -> work/mask_md5_ct.csv.
Used by mh5_analyze.py to prove that masks read on Spark (nod5/masks5 copy) are byte-identical to all5mm/features/masks."""
import csv, fcntl, hashlib, os
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = "/media/daikso/Tony/CT-rate/owl18/all5mm/features/masks"
ids = [r["volume_name"] for r in csv.DictReader(open(B + "/../shared/subset_cases.csv"))]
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
with open(B + "/work/mask_md5_ct.csv", "w") as f:
    f.write("volume,md5\n" + "".join(f"{v},{m}\n" for v, m in out))
print(len(out), sum(1 for _, m in out if m))
