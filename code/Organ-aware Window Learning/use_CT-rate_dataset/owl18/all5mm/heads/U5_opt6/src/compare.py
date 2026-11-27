#!/usr/bin/env python3
"""reproduction check: new run dirs vs the original opt6 runs (oof_scores.csv / dev_scores.csv / meta.json)."""
import json
import os
import sys

import numpy as np
import pandas as pd

orig, new = sys.argv[1], sys.argv[2]
names = sys.argv[3].split(",")
rows = []
for n in names:
    r = {"run": n}
    for f in ("oof_scores.csv", "dev_scores.csv"):
        a = pd.read_csv(os.path.join(orig, n, f)).set_index("volume")
        b = pd.read_csv(os.path.join(new, n, f)).set_index("volume").loc[a.index]
        cols = [c for c in a.columns if c != "fold"]
        if "fold" in a.columns:
            assert (a["fold"].values == b["fold"].values).all()
        d = np.abs(a[cols].values - b[cols].values)
        k = f.split("_")[0]
        r[k + "_maxabs"] = float(d.max()); r[k + "_meanabs"] = float(d.mean())
        r[k + "_ok3"] = bool(d.max() < 5e-4)
    mo, mn = json.load(open(os.path.join(orig, n, "meta.json"))), json.load(open(os.path.join(new, n, "meta.json")))
    for k in ("wd", "epochs", "lam"):
        if k in mo:
            r[k] = f"{mo[k]}->{mn.get(k)}"
    r["oof_auroc"] = "; ".join(f"{t[:6]} {mo['oof_auroc'][t]:.4f}->{mn['oof_auroc'][t]:.4f}" for t in mo["oof_auroc"])
    r["sec"] = mn.get("sec")
    rows.append(r)
R = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 200)
print(R.to_string(index=False))
if len(sys.argv) > 4:
    R.to_csv(sys.argv[4], index=False)
