# CT-RATE dev, simulated 5 mm, for zero-shot HoloCT-8B (built 2026-11-23)

Built on CT-rate `/media/daikso/Tony/CT-rate/owl18/holoct_eval/` (code in `src/`, logs in `logs/`).
Only the dev split was used (2,384 volumes, all from the CT-RATE official train). test_locked and the official valid were not read.

## Images: `<case_id>.nii.gz`
- int16 HU, whole volume with no crop. The affine is the canonical RAS affine (qform = sform, code 1) with z spacing = 5.0 mm.
- Each image is the project all5mm `vol5` file, re-saved as NIfTI with `a5_prep.load_vol5` (`owl18/all5mm/src/a5_prep.py`). No new processing was added.
  - Simulation: det5mm `thick_slab` 5.0 mm boxcar along canonical Z, slab spacing = thickness = 5 mm.
  - In-plane: native pixels, with a 2x2 box average when the pixel is < 0.6 mm (part of the all5mm standard).
- Sources: 1,019 files from CT-rate `owl18/all5mm/vol5`, and 1,365 from Spark `~/Desktop/Tony/all5mm/vol5` (copied to `holoct_eval/vol5_src`).
- Per-case check (`src/convert.py`) against the original CT-RATE header: the output shape and affine must equal what a5_prep's arithmetic gives for the full raw grid. This proves there is no crop and that the orientation and spacing are right.
- `logs/convert_qc.csv`: per-case QC with shape, spacing, HU min/max, lung-range HU mode and raw header info.
- `logs/spot_check_*.log`: bit-exact regeneration from the raw file, plus a world-coordinate check against the raw NIfTI.

## `manifest.csv`
Columns: case_id, nifti_path_on_nano5, z_spacing, n_slices.

## `dev_labels.csv` (one row per case_id; written by `src/build_labels.py`)

| columns | source file (CT-rate `owl18/`) |
|---|---|
| case_id, patient_id, age, sex | `split.csv` (volume, patient_id, age, sex) |
| nod_status_v6 | `det5mm/labels/labels_nodule_v3_train_dev.csv` `status` (v6 LLM lung-nodule status) |
| nod_cls_v3 (2/1/0/NaN), nod_cls_v3_zh (確定/可能/陰性/uncertain) | same file, `cls_v3` (lung-nodule labels v3, report-based, rules in `det5mm/src/ne_labels_v3.py`; md5 identical to `nodule_enc/labels/` copy; the file `det5mm/src/s7_cls.py` trains on) |
| nod_neg_type | derived: for 陰性 only, `absent` = report explicitly denies (v6 status absent), `unmentioned` = not mentioned |
| nod_absent_deny_nodule | same file, `absent_deny_nodule` (stricter D7b: absent AND quote explicitly denies "nodul") |
| nod_y_dva_v3 | same file, `y_dva_v3` (main task 確定 vs absent: 1 = 確定, 0 = absent, NaN = other) |
| nod_y_def_v3, nod_y_any, nod_subtype_v3, nod_largest_mm | same file (`y_def_v3`, `y_any`, `subtype_v3`, `largest_mm`) |
| 18 v6 binary columns (medical_material … interlobular_septal_thickening; 1/0/empty = uncertain, masked) | `all5mm/heads/U5_opt6/data/labels_traindev.csv` (what the opt6 heads read), checked equal to `labels_disease18.csv` (v6) on all dev rows |
| status_<finding> (present/probable/absent/unmentioned/uncertain) | `labels_disease18_status.csv` (v6) |

Dev nodule counts: 確定 355 / 可能 865 / 陰性 1,117 (absent 697 + unmentioned 420) / uncertain 47. Of the absent cases, 363 are D7b.
