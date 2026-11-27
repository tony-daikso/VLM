# H_trunk nano5b benchmark: pick 30 train cases (seed 1) present in Spark vol5 (5 mm only), write NIfTI via a5_prep.load_vol5
import os, sys, random, csv
from pathlib import Path
A = Path(os.path.expanduser("~/Desktop/Tony/all5mm"))
os.environ["A5_ROOT"] = str(A)
sys.path.insert(0, str(A / "src"))
import a5_prep, nibabel as nib, numpy as np
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader(open(A / "lists/split_traindev.csv")))
train = sorted(r["volume"] for r in rows if r["split"] == "train")
present = [v for v in train if (A / "vol5" / f"{v}.npz").exists() or (A / "vol5" / f"{v}.nii.gz").exists()]
random.seed(1)
pick = sorted(random.sample(present, 30))
print(f"train {len(train)} present in Spark vol5 {len(present)} picked {len(pick)}")
with open(out.parent / "bench_ids.txt", "w") as f:
    f.write("\n".join(pick) + "\n")
for v in pick:
    p = A / "vol5" / (f"{v}.npz" if (A / "vol5" / f"{v}.npz").exists() else f"{v}.nii.gz")
    img = a5_prep.load_vol5(p)
    nib.save(img, out / f"{v}.nii.gz")
    print(v, p.suffix, img.shape, np.round(img.header.get_zooms(), 3), flush=True)
