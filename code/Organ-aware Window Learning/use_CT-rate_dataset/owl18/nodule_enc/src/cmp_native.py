"""compare detector outputs of nenc_extract runs (cases_<tag>/) with the native-input nodule_feats/cases (same ids).
usage: python cmp_native.py tag1 [tag2 ...]  -> per case n comps (argmax), n >=3 mm, n >=5 mm, max eqd, top pmax"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NE = Path("/media/daikso/Tony/CT-rate/owl18/nodule_enc")
NF = Path("/media/daikso/Tony/CT-rate/owl18/nodule_feats/cases")


def summ(z):
    c = z["comps"].reshape(-1, 12)
    eq = c[:, 2]
    ex = json.loads(str(z["extra"]))
    return dict(n=len(c), n3=int((eq >= 3).sum()), n5=int((eq >= 5).sum()), maxd=float(eq.max()) if len(c) else 0.0,
                pmax=round(ex["pmax_lung"], 3))


rows = []
tags = sys.argv[1:]
ids = sorted(set.intersection(*[set(p.stem for p in (NE / f"cases_{t}").glob("*.npz")) for t in tags]))
for i in ids:
    r = {"id": i}
    for k, v in summ(np.load(NF / f"{i}.npz")).items():
        r["nat_" + k] = v
    for t in tags:
        z = np.load(NE / f"cases_{t}" / f"{i}.npz")
        for k, v in summ(z).items():
            r[f"{t}_{k}"] = v
        r[f"{t}_candn"] = int(z["cand_n"])
    rows.append(r)
D = pd.DataFrame(rows).set_index("id")
pd.set_option("display.width", 250)
print(D.round(2).to_string())
for t in tags:
    print(t, "mean |Δn|", np.abs(D[f"{t}_n"] - D.nat_n).mean().round(2), "mean |Δmaxd| mm", np.abs(D[f"{t}_maxd"] - D.nat_maxd).mean().round(2),
          "corr maxd", np.corrcoef(D[f"{t}_maxd"], D.nat_maxd)[0, 1].round(3) if len(D) > 2 else "")
D.to_csv(NE / "logs" / f"cmp_native_{'_'.join(tags)}.csv")
