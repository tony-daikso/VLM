"""d117_5mm_ft: package the fine-tuned weights as a TotalSegmentator-style Dataset117 model folder so that ae5_extract.py
(nnUNetPredictor + totalsegmentator.nnunet trainer registry) runs it unchanged with AE_TASK=<this folder>.
  out = $D/model_ft/Dataset117_ft5mm/nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres/{plans.json, dataset.json,
        dataset_fingerprint.json, fold_0/checkpoint_final.pth}
plans / dataset.json = the ORIGINAL Dataset117 files (identical architecture, 5 output channels, no ignore channel);
checkpoint = network weights of the chosen fine-tuned checkpoint (default checkpoint_final; --which best), trainer_name set to
nnUNetTrainerSkeletonRecall (architecture is built from the plans; the trainer class only matters for the registry).
The full fine-tune results folder (checkpoints, logs, progress png) is kept as is (user rule: save weights)."""
import argparse
import json
import os
import shutil
from pathlib import Path

import torch

D = Path(os.environ.get("D1N", "/work/u3254574/Tony/d117_5mm_ft"))
TASK = Path(os.environ["TASK117"])
FT = Path(os.environ["nnUNet_results"]) / "Dataset952_CTRATE5mmAirway" / "nnUNetTrainer_D117FT__nnUNetPlans__3d_fullres" / "fold_0"
ap = argparse.ArgumentParser()
ap.add_argument("--which", default="final", choices=["final", "best", "latest"])
a = ap.parse_args()
out = D / "model_ft" / "Dataset117_ft5mm" / "nnUNetTrainerSkeletonRecall__nnUNetPlans__3d_fullres"
(out / "fold_0").mkdir(parents=True, exist_ok=True)
for f in ("plans.json", "dataset.json", "dataset_fingerprint.json"):
    shutil.copy(TASK / f, out / f)
ck = torch.load(FT / f"checkpoint_{a.which}.pth", map_location="cpu", weights_only=False)
orig = torch.load(TASK / "fold_0" / "checkpoint_final.pth", map_location="cpu", weights_only=False)
sd = {k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k: v for k, v in ck["network_weights"].items()}
assert set(sd) == set(orig["network_weights"]), "state dict keys differ from Dataset117"
new = dict(orig)
new["network_weights"] = sd
new["trainer_name"] = "nnUNetTrainerSkeletonRecall"
new["d117_ft"] = dict(source=str(FT / f"checkpoint_{a.which}.pth"), epoch=ck.get("current_epoch"), ft_trainer=ck.get("trainer_name"))
for k in ("optimizer_state", "grad_scaler_state"):
    new.pop(k, None)
torch.save(new, out / "fold_0" / "checkpoint_final.pth")
diff = sum(float((sd[k].float() - orig["network_weights"][k].float()).abs().sum()) for k in sd if sd[k].is_floating_point())
json.dump(dict(which=a.which, epoch=ck.get("current_epoch"), l1_change=diff), open(out / "export.json", "w"), indent=1)
print("exported", out, "epoch", ck.get("current_epoch"), "sum|dW|", diff)
