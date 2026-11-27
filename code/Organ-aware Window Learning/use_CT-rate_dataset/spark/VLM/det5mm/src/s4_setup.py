"""det5mm step 4-5a: nnU-Net v2 bookkeeping for Dataset951_CTRATE5mmNod (re-runnable; run again after s3 finishes).
 - nnUNet_raw/<DS>/dataset.json (Dataset913 label set + NibabelIOWithReorient, numTraining = cases with image+label)
 - Dataset913 plans: ts913 plans.json -> nnUNet_preprocessed/Dataset913_lung_nodules/nnUNetResEncUNetLPlans.json (source
   stub), then nnunetv2 move_plans_between_datasets(913 -> 951, same plans identifier) = nnUNetv2_move_plans_between_datasets
 - nnUNet_preprocessed/<DS>/dataset.json (copy; DefaultPreprocessor reads it from there)
 - nnUNet_preprocessed/<DS>/splits_final.json: 5 folds = split.csv fold (patient-disjoint by construction), present cases
usage: python s4_setup.py lists/batch1_5k.csv
"""
import json
import os
import shutil
import sys
from pathlib import Path

D = Path(os.environ.get("DET5", str(Path.home() / "Desktop/Tony/VLM/det5mm")))
os.environ.update(nnUNet_raw=str(D / "nnUNet_raw"), nnUNet_preprocessed=str(D / "nnUNet_preprocessed"), nnUNet_results=str(D / "nnUNet_results"))
import pandas as pd  # noqa: E402

DS = "Dataset951_CTRATE5mmNod"
PL = "nnUNetResEncUNetLPlans"
TS = D / "ts913/Dataset913_lung_nodules/nnUNetTrainer_MOSAIC_1k_QuarterLR_NoMirroring__nnUNetPlans__3d_fullres"
RAW, PRE = D / "nnUNet_raw" / DS, D / "nnUNet_preprocessed" / DS

sel = pd.read_csv(sys.argv[1])
assert sel.volume.str.startswith("train_").all() and sel.patient_id.is_unique
present = [v for v in sel.volume if (RAW / "labelsTr" / f"{v}.nii.gz").exists() and (RAW / "imagesTr" / f"{v}_0000.nii.gz").exists()]
src_dj = json.load(open(TS / "dataset.json"))
dj = dict(channel_names=src_dj["channel_names"], labels=src_dj["labels"], numTraining=len(present), file_ending=".nii.gz",
          overwrite_image_reader_writer=src_dj["overwrite_image_reader_writer"], name=DS,
          description="CT-RATE train, TS lung crop (ft_cache C, 1.5 mm iso). image = simulated 5 mm (z boxcar 5 mm slabs, "
                      "back to 1.5 mm); label = Dataset913 on the thin 1.5 mm crop: 1 lung (argmax bg/lung), 2 lung_nodule (P>.5)",
          reference="det5mm on Spark; labels by TotalSegmentator 2.18.0 lung_nodules (Dataset913), no TTA", release="0.1")
RAW.mkdir(parents=True, exist_ok=True)
json.dump(dj, open(RAW / "dataset.json", "w"), indent=1)

# plans (move_plans needs at least one raw case to pick the reader/writer)
src_pre = D / "nnUNet_preprocessed" / "Dataset913_lung_nodules"
src_pre.mkdir(parents=True, exist_ok=True)
shutil.copy(TS / "plans.json", src_pre / f"{PL}.json")
PRE.mkdir(parents=True, exist_ok=True)
if present:
    from nnunetv2.experiment_planning.plans_for_pretraining.move_plans_between_datasets import move_plans_between_datasets
    move_plans_between_datasets(913, 951, PL, PL)
    a, b = json.load(open(TS / "plans.json")), json.load(open(PRE / f"{PL}.json"))
    diff = {k for k in a if a[k] != b.get(k)}
    assert diff <= {"dataset_name", "image_reader_writer", "plans_name"}, diff
    assert a["configurations"] == b["configurations"]
    print("plans moved; differing top-level keys:", sorted(diff), "| reader:", b["image_reader_writer"])
shutil.copy(RAW / "dataset.json", PRE / "dataset.json")

ps = set(present)
splits = []
for f in range(5):
    splits.append(dict(train=sorted(v for v, g in zip(sel.volume, sel.fold) if g != f and v in ps),
                       val=sorted(v for v, g in zip(sel.volume, sel.fold) if g == f and v in ps)))
pf = dict(zip(sel.volume, sel.patient_id))
for s in splits:
    assert not ({pf[v] for v in s["train"]} & {pf[v] for v in s["val"]})
json.dump(splits, open(PRE / "splits_final.json", "w"), indent=1)
print(f"dataset.json numTraining={len(present)}; splits val sizes {[len(s['val']) for s in splits]}")
