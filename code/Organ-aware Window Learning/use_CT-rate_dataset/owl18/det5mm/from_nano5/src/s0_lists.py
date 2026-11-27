"""det5mm step 0 (lists): evaluation / extraction id lists. Only train / dev rows exist in the inputs
(train_split.csv = train rows of split_owl18; split_traindev_min.csv = volume,split for train+dev). test_locked / official
valid never listed.
  eval1k_ids.txt   : 1,000 train volumes for detection-level evaluation, drawn from patients NOT in batch1_5k (one volume
                     per patient, seed 20261117) -> no patient overlap with the detector's training data
  dev_ids.txt      : all dev volumes (detection metrics only; classification only for the final config, once)
  rest_train_ids.txt: train volumes not in batch1_5k (classification OOF set, ~16.5k; includes other volumes of
                     batch1_5k patients -> flagged in rest_train.csv as same_patient_as_det_train)
  thin_ids_all.txt : batch1_5k + eval1k + dev  (thin-slice answers job)
  extract_ids.txt  : rest_train + dev (new-detector 5 mm feature extraction): eval1k, dev, other patient-disjoint rest,
                     and last the 1,063 volumes of batch1_5k patients (supplementary analysis only; coordinator 11-17)
  rest_clean_ids.txt: rest train of patients not in batch1_5k (~15.4k; MAIN classification set)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

R = Path(sys.argv[1])
t = pd.read_csv(R / "train_split.csv")
b = pd.read_csv(R / "batch1_5k.csv")
s = pd.read_csv(R / "split_traindev_min.csv")
assert set(s.split) <= {"train", "dev"}
assert set(t.volume) == set(s.volume[s.split == "train"]), "train lists disagree"
dev = sorted(s.volume[s.split == "dev"])
bp = set(b.patient_id)
rest = t[~t.volume.isin(set(b.volume))].copy()
rest["same_patient_as_det_train"] = rest.patient_id.isin(bp)
cand = rest[~rest.same_patient_as_det_train]
rng = np.random.default_rng(20261117)
pats = np.array(sorted(cand.patient_id.unique()), dtype=object)
rng.shuffle(pats)
ev = []
for p in pats[:1000]:
    v = sorted(cand.volume[cand.patient_id == p])
    ev.append(v[rng.integers(len(v))])
rest["in_eval1k"] = rest.volume.isin(set(ev))
rest.to_csv(R / "rest_train.csv", index=False)
w = lambda n, ids: (R / n).write_text("\n".join(ids) + "\n")
w("eval1k_ids.txt", ev)
w("dev_ids.txt", dev)
w("rest_train_ids.txt", sorted(rest.volume))
w("thin_ids_all.txt", list(b.volume) + ev + dev)
clean = sorted(rest.volume[~rest.same_patient_as_det_train])
same = sorted(rest.volume[rest.same_patient_as_det_train])
w("rest_clean_ids.txt", clean)
w("extract_ids.txt", ev + dev + sorted(set(clean) - set(ev)) + same)
print(dict(train=len(t), batch1=len(b), rest=len(rest), rest_same_patient=int(rest.same_patient_as_det_train.sum()),
           rest_clean=int((~rest.same_patient_as_det_train).sum()), eval1k=len(ev), dev=len(dev),
           thin=len(b) + len(ev) + len(dev), extract=len(rest) + len(dev), eval_folds=rest[rest.in_eval1k].fold.value_counts().sort_index().to_dict()))
