#!/usr/bin/env python3
"""fib_xres/model: lists/ids_pair_ok.txt = train cohort cases with BOTH fib5 5 mm patches and a thin twin whose 5 mm rebuild
check passed (meta_thin status ok). Also tables/thin_extract_summary.json (native z spacing distribution, check stats)."""
import json, os, collections
import numpy as np
M = "/media/daikso/Tony/CT-rate/owl18/fib_xres/model"
F5 = "/media/daikso/Tony/CT-rate/owl18/fib5/work"
ids = [l.strip() for l in open(M + "/lists/ids_train_thin.txt") if l.strip()]
ok, bad, miss, dz = [], [], [], collections.Counter()
for v in ids:
    fm = f"{M}/work/meta_thin/{v}.npz"
    if not (os.path.exists(fm) and os.path.exists(f"{M}/work/patches_thin/{v}.npy") and os.path.exists(f"{F5}/patches/{v}.npy")):
        miss.append(v); continue
    m = np.load(fm)
    dz[round(float(m["native_zooms"][2]), 3)] += 1
    (ok if str(m["status"]) == "ok" else bad).append(v)
open(M + "/lists/ids_pair_ok.txt", "w").write("\n".join(ok) + "\n")
os.makedirs(M + "/tables", exist_ok=True)
J = dict(n_ids=len(ids), n_pair_ok=len(ok), n_check_fail=len(bad), check_fail=bad[:50], n_missing=len(miss), missing=miss[:50],
         native_dz_counts={str(k): v for k, v in sorted(dz.items())}, n_dz_gt_1p5=int(sum(v for k, v in dz.items() if k > 1.5)))
json.dump(J, open(M + "/tables/thin_extract_summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in J.items() if k not in ("check_fail", "missing")}))
