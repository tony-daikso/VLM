#!/bin/bash
# One-time setup on taipei1 (login node is fine: no GPU, light).  Run AFTER the code snapshot is in $M5/code:
#   $M5/code/mw_exp/{src/*.py, *.yaml, outputs_final/{region_units,analysis_aaa,analysis_splenomegaly,analysis_biliary,appendicitis_rlq_unit}/scripts}
#   $M5/code/all5mm_src/a5_prep.py   $M5/code/m5mm/{src,sbatch,config}   (= this folder)
#   $M5/ts_home/nnunet/results/Dataset297_TotalSegmentator_total_3mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres
# What it does: directories, the owl5 -> ts5 symlinks (BEFORE any load_cfg), renders config, lists (from SPLIT_CSV), token_meta.csv.
# usage: SPLIT_CSV=/path/split.csv  VENV_ACTIVATE="source ..."  bash 00_setup.sh
set -euo pipefail
M5=${M5:-/mnt/home/tony.tu/Tony/merlin_m4}
mkdir -p $M5/{code,envs,ts_home,lists,config,vol5,ts5/{masks,prep,patches},owl5/{emb,emb_bones,emb_ribs},units5,feat5/{main,parts},oof5,method1_5,m4_5mm/inputs,token_route,logs/{ids,slurm}}
for s in masks prep patches; do [ -e $M5/owl5/$s ] || ln -s ../ts5/$s $M5/owl5/$s; done
[ -e $M5/m4_5mm/features ] || ln -s ../feat5 $M5/m4_5mm/features
for g in hydronephrosis ascites atherosclerosis free_air gallstones bile_duct_r2 bowel_obstruction_r2 fracture_pelvis_r2 rlq; do
  mkdir -p $M5/units5/$g/emb
done
TS=$M5/ts_home/nnunet/results/Dataset297_TotalSegmentator_total_3mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres
[ -f $TS/plans.json ] || echo "WARN: TS model folder not found: $TS (S1 will fail until the Dataset297 weights are there)"
sed "s#@M5@#$M5#g; s#@TS_MODEL_DIR@#$TS#g" $M5/code/m5mm/config/config_5mm_merlin.yaml.tmpl > $M5/config/config_5mm_merlin.yaml
echo "rendered $M5/config/config_5mm_merlin.yaml"
source $(dirname "$0")/env5.sh
if [ -n "${SPLIT_CSV:-}" ]; then
  $PY $SRC5/make_lists.py --split-csv $SPLIT_CSV --out-dir $LISTS --expect 20364 --expect-train 15309 --expect-val 5055
fi
$PY $SRC5/pack_features5.py --root $M5 --mw-dir $CODE/mw_exp --meta-only
$PY $SRC5/gen_unit_layout.py --meta $M5/feat5/token_meta.csv --out $M5/token_route --check-only
bash $SRC5/install_overrides.sh $M5 || true
echo SETUP_DONE
