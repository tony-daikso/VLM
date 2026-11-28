# OWL live models — loader API (`/media/daikso/Tony/owl_live/models/`)

Every production classification component that used to exist only as OOF/val scores was refit on **Merlin train** with
its ORIGINAL script (same seeds, folds, inner early-stopping split, hyper-parameters; val only predicted; test never
read), saved here, then **reloaded from disk** and checked against the stored Merlin val scores
(`report_gen/oof/out/scores_trval.csv` + the component's own val file). Per-disease details and diffs:
`<disease>/manifest.json` (`val_reproduction`). Refit code: `/media/daikso/Tony/owl_live/code/refit/`
(Mac master: `VLM/code/Organ-aware Window Learning/use_merlin_dataset/live_inference/refit/`).

## API

```python
import sys; sys.path.insert(0, "/media/daikso/Tony/owl_live/models")
import live_loader as L                       # env: ~/miniconda3/envs/radar (torch 2.7.1, sklearn 1.9.1, pandas 3.x)
r = L.score(disease, features)                # one study
# -> {"prob": calibrated P (calib.json Platt: 1/(1+exp(-(a*raw+b)))), "raw": stack score (scale used by calib/assemble),
#     "heads": {head column: logit}}
R = L.score_batch(disease, F)                 # same keys with a leading batch dim; F["feat"] = DataFrame (row-aligned)
```

`disease` ∈ hepatic_steatosis, surgically_absent_gallbladder, splenomegaly, abdominal_aortic_aneurysm, bowel_obstruction,
hydronephrosis, atherosclerosis, ascites, free_air, appendicitis, biliary_ductal_dilation, osteopenia, plus
`gallstones_N_U` (component of the gs15_ft gallstones model, owned by the gallstones agent; no Platt → prob NaN).
Fracture is NOT in this loader: use `A6000 backup .../outputs_final/models/fracture_a6x10w2_tv7` (`manifest.json`
`scoring_order`) — calib.json["fracture"] applies to its `selected` score.

## `features` dict (one study; arrays without batch dim)

| key | content | producer (same code as training) | used by |
|---|---|---|---|
| `units` | `dict(E=[29,5,448] float16, P=[29] bool, units=[29 names])` = one row of the OWL unit matrix: 12 main units from `emb/<window>/<id>.npz` (windows baseline, soft_tissue_L40_W400, liver_L60_W150, narrow_abd_L40_W250, bone_L400_W1800) + 17 bone units from `emb_bones` (probe.py bone-window fallback), order `live_loader.UNITS29` | `cg10k_run.py` (TS297 fast + extract + extract_bones) | all |
| `feat` | `dict{column: float}` — union of the handcrafted feature-script columns (raw names as in the CSVs; derived ib columns are rebuilt by the loader) | see per-disease table | all except osteopenia |
| `crop` | `dict{code: dict(emb=[K,R,W,896] f16, present=[K] bool, region_vox=[K,R])}`, code ∈ hn, fa, asc, ath, gs | `ru_crop.py`/`nu_crop.py` → `ru_extract.py`/`nu_extract.py` (fa `--extra air:-700:1000`, ath `--extra calc:300:800`, gs `--extra stone:60:250 calc:300:800`, GS6 centring for GB<100 vox) | hydronephrosis, free_air, ascites, atherosclerosis, gallstones_N_U |
| `rlq` | `dict(emb=[4,W,896] f16, present=bool, region_vox=[4])` | `rlq_crop.py` → `rlq_extract.py` | appendicitis |
| `porta` | `dict(emb=[4,W,896] f16, present=bool, region_vox=[4])` | `bd5_crop.py` → `bd5_extract.py` | biliary_ductal_dilation |
| `gs5` | `dict(emb=[3,5,896] f16, present=bool, region_vox=[3])` | `gs5_crop.py` → `gs5_extract.py` | gallstones_N_U |
| `v15` | `dict(E=[4,3,448] f16, P=[4] bool)` = L1..L4 of the Dataset292 vert15 1.5 mm embedding (mean pool), windows baseline/soft/bone | `vert15_full.py` + `ov_build.py` slicing | osteopenia |

Absent crops: pass `emb` zeros of the right shape with `present=False` (crop files without an `emb` key = absent crop).
Missing inputs: a missing feature column → NaN → the stack's own train-median fill (exactly as training);
a missing crop → `present=False` (all zeros), as the training scripts did for studies without a crop file.

### `feat` columns per disease
(see `<disease>/manifest.json` → `inputs.feat_columns_used`; feature scripts under
`mw_exp/outputs_final/integrated_best/scripts/analysis_code/<analysis>/`)

| disease | feature scripts |
|---|---|
| hepatic_steatosis | `steatosis/hs_hu.py` (liver_p50, spleen_med, aorta_med, portal_med, …) |
| surgically_absent_gallbladder | `absent_gb/ag_feat.py` |
| splenomegaly | `splenomegaly/sp_geom.py` |
| abdominal_aortic_aneurysm | `aaa/aaa_geom.py` |
| bowel_obstruction | `bowel_obstruction/sbo_feat.py` |
| hydronephrosis | `hydronephrosis` hn HU (l_*/r_* pairs; max/min/ad_ derived by loader) |
| atherosclerosis | `atherosclerosis/ath_hu.py` + `region_units/scripts/nu_hufeat.py` (12 cols; *_n300/_n130 log1p in loader) |
| ascites | `ascites/asc_hu.py` |
| free_air | `integrated_best/scripts/fa_air.py` |
| appendicitis | `appendicitis/ap_hu.py` (dlr_*, dglob_*, rlq_r15/r30_*, rlq_wall_*) |
| biliary_ductal_dilation | `biliary/bd_hu.py` (hu_all) + `biliary/bd3_feat.py` (tube_*, hdl_*, duct_lp_*, phd_fl_*) |
| gallstones_N_U | `gallstones/gs_hu.py` + `absent_gb/ag_feat.py` prefixed `ag_` (drop its gb_vox) + `gallstones_improve/gs1_feat.py` (g1_*) |

## Files
- `live_loader.py` — the loader (copy of code/refit/live_loader.py); `lib/` verbatim `probe.py`, `common.py`, `ib_core.py`, `gs_feats.py`.
- `calib.json` — Platt (a, b) per disease (train OOF; `report_gen/oof/calibrate.py`).
- `<disease>/heads/*.pt` — `dict(ctor, states[per seed], seeds, stats (standardisation mu/sd, tagged), script, argv)`.
- `<disease>/stack*.joblib`, `manifest.json`.
- `report_cues/` — method-4 A+ Pillar cue LRs (`report_cues_loader.py`, own manifest).

## Val reproduction (Merlin val, reloaded from disk on CT-rate x86)

| disease | components saved | stack / final score max\|d\| vs stored val | status |
|---|---|---|---|
| hepatic_steatosis | 2 heads + original GBM stack | 0.0 (heads ≤1.4e-6) | pass |
| surgically_absent_gallbladder | 1 head + original GBM stack | 0.50 on 44/5039 rows (heads 8e-7; AUROC .98448 vs .98447) | pass_with_note — GBM split ties (f50_n300) |
| splenomegaly | 1 head + original GBM stack | 0.0 | pass |
| abdominal_aortic_aneurysm | 1 head + original GBM stack | 0.87 on 28/5052 rows (AUROC identical) | pass_with_note — ties (thor_eq_med, all_eq_med) |
| bowel_obstruction | 2 heads + original GBM stack | 0.16 on 21/4960 rows (AUROC Δ 7e-6) | pass_with_note — ties (unl_gasnearfluid_ml …) |
| hydronephrosis | 2 unit-matrix + 3 region heads + stack (refit) | 4.2e-5 | pass |
| atherosclerosis | 1 + 3 region heads + stack (refit) | 0.0 | pass |
| ascites | 2 + 1 region head + stack (refit) | 1.1e-6 | pass |
| free_air | 1 + 2 region heads + stack (refit, head set U+U_org as selected) | 1.4e-5 | pass |
| appendicitis | 3 rlq heads + LR stack (cg10k_best) | 1.1e-6 | pass |
| biliary_ductal_dilation | 3 + 2 porta heads + BD5 GBM (bd_stack patched to save) | 0.0 | pass |
| osteopenia | 6 heads + v15 LR + 5win+v15 LR | 0.0053 (all rows; AUROC .8899 vs .8900) | known deviation — lbfgs LR not bit-reproducible off the A6000 build (Spark ARM fit saved) |
| gallstones_N_U | 7 heads + original stack_N_U | 0.045 on 7/4989 rows (heads ≤2.4e-6) | pass_with_note — GBM ties |
| report_cues (method-4 A+) | kidney, vertebra, hs/asc/ath grade | ≤6.6e-6 except asc_amount 4.0e-4, ath_grade 4.8e-4 | see report_cues/manifest.json |

"GBM split ties": the row's feature value lies within 1e-9 (relative) of a split threshold learned on the original
aarch64 build (e.g. log1p(13) one ulp apart), so the x86 split goes the other way; the model and the feature version are
unchanged. Expect the same ~0.5–0.9 % of live studies to be affected in those 4 stacks.

