"""D3b clean lung-nodule subset labels for ALL train/dev rows (definition and code copied from nodule_analysis/src/na_build.py +
na_analyze.py defs(): status from v6_train_compact.jsonl (fallback labels_disease18_status.csv for texts not in the compact file),
rep_mm = v6 detail largest_mm.  D3b: positive = status present & rep_mm >= 5; negative = status absent; others excluded.
Only train/dev rows (ft_labels_full.csv); test_locked / official valid files never opened."""
import json, sys
from pathlib import Path
import pandas as pd
O = Path("/media/daikso/Tony/CT-rate/owl18")
lab = pd.read_csv(O / "finetune_plan/ft_labels_full.csv", usecols=["volume", "split", "fold", "patient_id"]).set_index("volume")
assert set(lab.split) <= {"train", "dev"}
sp = pd.read_csv(O / "split.csv", usecols=["volume", "text_id", "split"]).set_index("volume").loc[lab.index]
assert set(sp.split) <= {"train", "dev"}
need = set(sp.text_id); v6 = {}
for line in open(O / "error_analysis/v6_train_compact.jsonl"):
    r = json.loads(line)
    if r["text_id"] in need:
        a = r["ans"]["lung_nodule"]; v6[r["text_id"]] = dict(st=a["s"], d=a["d"])
stc = pd.read_csv(O / "labels_disease18_status.csv", usecols=["volume", "lung_nodule"]).set_index("volume").lung_nodule
M = lab.copy(); M["text_id"] = sp.text_id
M["v6_missing"] = M.text_id.map(lambda t: t not in v6 or v6[t]["st"] is None)
M["status"] = [(v6[t]["st"] if t in v6 and v6[t]["st"] else stc.loc[i]) for i, t in zip(M.index, M.text_id)]
M["rep_mm"] = M.text_id.map(lambda t: (v6.get(t, {}).get("d") or {}).get("largest_mm")).astype(float)
pres = M.status == "present"
M["d3b_keep"] = (pres & (M.rep_mm >= 5)) | (M.status == "absent")
M["d3b_y"] = pres.astype(int)
M.to_csv(sys.argv[1])
for s in ("train", "dev"):
    d = M[M.split == s]; k = d[d.d3b_keep]
    print(s, len(d), "D3b n", len(k), "pos", int(k.d3b_y.sum()), "v6_missing", int(d.v6_missing.sum()), d.status.value_counts().to_dict())
