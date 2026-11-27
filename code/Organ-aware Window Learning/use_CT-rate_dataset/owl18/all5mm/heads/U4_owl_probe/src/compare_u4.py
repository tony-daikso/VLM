#!/usr/bin/env python3
"""compare U4 runs with reference runs: per run max |diff| of OOF / dev scores, macro AUROC, chosen HP.
usage: compare_u4.py <new runs dir> <ref runs dir> <labels.csv> <split.csv> [out.csv]
labels: train / dev rows only (rows of split.csv with split in train/dev; other rows skipped before parsing)."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_labels_split import FINDINGS
from radar_probe import auroc
new, ref, lp, sp = sys.argv[1:5]
spl = pd.read_csv(sp); keep = set(spl.loc[spl.split.isin(["train", "dev"]), "volume"])
vcol = pd.read_csv(lp, usecols=["volume"])["volume"]
lab = pd.read_csv(lp, skiprows=[i + 1 for i, v in enumerate(vcol) if v not in keep]).set_index("volume")
rows = []
for r in ["E0__mean__stdunit", "E0__max__stdunit", "E0__sel__stdunit", "E2__mean__stdunit", "E2__max__stdunit", "E2__sel__stdunit",
          "E3_late__mean__stdunit", "E3_late__max__stdunit", "E3_late__sel__stdunit"]:
    if not os.path.exists(os.path.join(new, r, "meta.json")):
        continue
    x = {"run": r}
    for f in ("oof", "dev"):
        a = pd.read_csv(os.path.join(new, r, f + "_scores.csv")); b = pd.read_csv(os.path.join(ref, r, f + "_scores.csv"))
        com = a.volume[a.volume.isin(set(b.volume))].values      # 5 mm runs may miss volumes: compare on the common rows
        x[f"{f}_n_new"], x[f"{f}_n_common"] = len(a), len(com)
        a = a.set_index("volume").loc[com].reset_index(); b = b.set_index("volume").loc[com].reset_index()
        Y = lab.loc[a.volume, FINDINGS].values
        ma = np.nanmean([auroc(Y[:, i], a[c].values) for i, c in enumerate(FINDINGS)])
        mb = np.nanmean([auroc(Y[:, i], b[c].values) for i, c in enumerate(FINDINGS)])
        pa = np.array([auroc(Y[:, i], a[c].values) for i, c in enumerate(FINDINGS)])
        pb = np.array([auroc(Y[:, i], b[c].values) for i, c in enumerate(FINDINGS)])
        x.update({f"{f}_macro_ref": round(mb, 4), f"{f}_macro_new": round(ma, 4), f"{f}_max_abs_score_diff": float(np.abs(a[FINDINGS].values - b[FINDINGS].values).max()),
                  f"{f}_max_abs_auroc_diff": float(np.nanmax(np.abs(pa - pb)))})
    ma_, mb_ = json.load(open(os.path.join(new, r, "meta.json"))), json.load(open(os.path.join(ref, r, "meta.json")))
    x["chosen_same"] = ma_["chosen"] == mb_["chosen"]
    x["chosen_new"] = json.dumps(ma_["chosen"]) if "__sel" not in r else ""
    rows.append(x)
D = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(D.drop(columns=["chosen_new"]).to_string(index=False))
if len(sys.argv) > 5:
    D.to_csv(sys.argv[5], index=False)
