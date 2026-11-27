"""det5mm step 4a (nano5): nnU-Net bookkeeping for Dataset951_CTRATE5mmNod.
 - PRE/nnUNetResEncUNetLPlans.json : Dataset913 plans moved to 951 (nnunetv2 move_plans_between_datasets, done on Spark
   11-16; configurations identical to ts913 plans.json - re-checked here)
 - PRE/dataset.json : 913 label set + ignore (3)
 - PRE/splits_final.json : single split (fold 0 of the trainer): val = batch1_5k fold-0 patients (1,000 volumes x {_s5,_rT}),
   train = the other 4,000 (x 2). Both inputs of a volume are always in the same split (patient-disjoint).
usage: python s4_setup.py   (run inside the job before training; idempotent)"""
import json
import os
import shutil
from pathlib import Path

import pandas as pd

D = Path(os.environ["DET5"])
PRE = Path(os.environ["nnUNet_preprocessed"]) / "Dataset951_CTRATE5mmNod"
PRE.mkdir(parents=True, exist_ok=True)
ts = json.load(open(Path(os.environ["NE_TASK"]) / "plans.json"))
pl = json.load(open(D / "src" / "nnUNetResEncUNetLPlans.json"))
assert ts["configurations"] == pl["configurations"] and pl["dataset_name"] == "Dataset951_CTRATE5mmNod"
shutil.copy(D / "src" / "nnUNetResEncUNetLPlans.json", PRE / "nnUNetResEncUNetLPlans.json")
shutil.copy(D / "src" / "dataset951.json", PRE / "dataset.json")
shutil.copy(Path(os.environ["NE_TASK"]) / "dataset_fingerprint.json", PRE / "dataset_fingerprint.json")   # trainer copies it
sel = pd.read_csv(D / "lists" / "batch1_5k.csv")
assert sel.patient_id.is_unique and len(sel) == 5000
tags = ("s5", "rT")
PP = PRE / "nnUNetPlans_3d_fullres"
ok = lambda v: all((PP / f"{v}_{t}{suf}").exists() for t in tags for suf in (".pkl", ".b2nd", "_seg.b2nd"))
have = [v for v in sel.volume if ok(v)]
excl = sorted(set(sel.volume) - set(have))
(D / "logs" / "excluded_from_training.txt").write_text("".join(f"{v}\n" for v in excl))
print(f"preprocessed pairs present: {len(have)}/{len(sel)}; excluded (missing / failed build): {excl}")
assert len(have) >= int(os.environ.get("D5_MIN_CASES", "4990")), "too few preprocessed cases - abort"
sel = sel[sel.volume.isin(set(have))]
val = sorted(f"{v}_{t}" for v in sel.volume[sel.fold == 0] for t in tags)
tr = sorted(f"{v}_{t}" for v in sel.volume[sel.fold != 0] for t in tags)
assert not ({k.rsplit("_", 1)[0] for k in val} & {k.rsplit("_", 1)[0] for k in tr})
json.dump([dict(train=tr, val=val)], open(PRE / "splits_final.json", "w"), indent=1)
print(f"plans + dataset.json in place; splits: train {len(tr)} val {len(val)}")
