"""Full-data fold-0 prep (A6000, CPU): labels + cache placement lists.  No GPU, no test_locked labels.
- ft_labels_full.csv: v6 labels (data/labels_disease18.csv) for split.csv train / dev rows only (rows are filtered by split
  while streaming; test_locked / exclude rows are skipped without parsing their label fields), fold from split.csv.
- ids_fold0_fit.txt  : fold-0 training rows minus the inner holdout (read every epoch -> nvme)
- ids_fold0_other.txt: inner holdout + fold-0 OOF rows + dev rows (read once per epoch / once at the end -> Passport)
The inner holdout is computed with exactly the code of ft_train.py (rng(5 + k) over the unique patients, 12 %)."""
import csv, os, numpy as np, pandas as pd
ROOT = os.environ.get("FT_ROOT", os.path.expanduser("~/Desktop/Tony/VLM/ctrate_owl18"))
LAB = os.environ.get("FT_LABELS", f"{ROOT}/data/labels_disease18.csv"); SPL = os.environ.get("FT_SPLIT", f"{ROOT}/data/split.csv")
FINDINGS = ["medical_material", "arterial_wall_calcification", "cardiomegaly", "pericardial_effusion", "coronary_artery_wall_calcification",
            "hiatal_hernia", "lymphadenopathy", "emphysema", "atelectasis", "lung_nodule", "lung_opacity", "pulmonary_fibrotic_sequela",
            "pleural_effusion", "mosaic_attenuation_pattern", "peribronchial_thickening", "consolidation", "bronchiectasis",
            "interlobular_septal_thickening"]
sp = {}
for r in csv.DictReader(open(SPL)):
    if r["split"] in ("train", "dev"): sp[r["volume"]] = (r["split"], r["fold"])
rows = []
for r in csv.DictReader(open(LAB)):
    if r["volume"] not in sp: continue          # test_locked / exclude rows skipped
    s, f = sp[r["volume"]]
    rows.append([r["volume"], r["patient_id"], s, int(f) if f != "" else -1] + [float(r[c]) if r[c] != "" else np.nan for c in FINDINGS])
lab = pd.DataFrame(rows, columns=["volume", "patient_id", "split", "fold"] + FINDINGS)
assert set(lab.split) == {"train", "dev"}
lab.to_csv("ft_labels_full.csv", index=False)
tr = lab[lab.split == "train"].reset_index(drop=True); dv = lab[lab.split == "dev"]
fold = tr.fold.values.astype(int); k = 0
ti = np.where(fold != k)[0]; oi = np.where(fold == k)[0]
pats = tr.patient_id.values[ti]; up = np.unique(pats)
hold_p = set(np.random.default_rng(5 + k).permutation(up)[:max(1, int(round(.12 * len(up))))])
hm = np.array([p in hold_p for p in pats])
fit = tr.volume.values[ti[~hm]]; other = list(tr.volume.values[ti[hm]]) + list(tr.volume.values[oi]) + list(dv.volume.values)
open("ids_fold0_fit.txt", "w").write("\n".join(fit) + "\n"); open("ids_fold0_other.txt", "w").write("\n".join(other) + "\n")
print(f"labels train {len(tr)} dev {len(dv)}; fold0: fit {len(fit)} holdout {hm.sum()} oof {len(oi)} dev {len(dv)}; other {len(other)}")
