#!/bin/bash
# Main HoloCT vs RADAR/opt6 eval on CT-RATE dev (simulated 5 mm). CPU only, nice 10, OMP 2.
set -u
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
PY=/home/daikso/miniconda3/envs/radar/bin/python
H=/media/daikso/Tony/CT-rate/owl18/holoct_eval
O=$H/results_main
EV=$H/ref_radar_probe/src/holoct_eval.py
COLMAP={\"nodule_cls\":\"nod_cls_v3\",\"nodule_status\":\"nod_status_v6\",\"nodule_deny\":\"nod_absent_deny_nodule\"}
REFCOLS={\"RADAR-5mm\":{\"nodule_def\":\"R4_B\",\"nodule_any\":\"R4_A\"}}
REFS=(--ref RADAR_LR=$H/ref_radar_probe/out/lr_full/dev_scores.csv
      --ref RADAR_MLP=$H/ref_radar_probe/out/mlp_full/dev_scores.csv
      --ref RADAR-5mm=$H/ref_radar5mm/ref_scores.csv
      --ref opt6-final-5mm=$H/ref_radar5mm/ref_opt6_final_5mm.csv
      --ref_cols "$REFCOLS"
      --ref_note "RADAR_LR=RADAR+ frozen 5 mm features (radar5.h5, 9508-d), per-class L2-LR, CV on train 21,484 only, refit full train"
      --ref_note "RADAR_MLP=same features, 1-hidden MLP (h256, wd0.01, 16 ep), train only"
      --ref_note "RADAR-5mm=stack_radar5 (5 U3 RADAR base heads, nested LR stacker) 17 classes + R4-5mm lung nodule (A=P(any), B=P(definite))"
      --ref_note "opt6-final-5mm=redo5mm/atelectasis/opt6_5mm/final (RADAR+OWL full system, calibrated), all 5 mm")
run () { # name, score_col, labels...
  local name=$1 col=$2; shift 2
  nice -n 10 $PY $EV --scores $H/holoct_scores/scores_all.csv --labels "$@" --colmap "$COLMAP" \
     "${REFS[@]}" --score_col $col --nboot 1000 --nboot_age 200 --out_dir $O/$name > $O/logs/$name.log 2>&1
  echo "$name exit $?" >> $O/logs/status.txt
}
run v61_score score $H/../labels_disease18_v6_1.csv $H/data_dev5mm/dev_labels.csv &
run v61_strict score_strict $H/../labels_disease18_v6_1.csv $H/data_dev5mm/dev_labels.csv &
run v6_score score $H/data_dev5mm/dev_labels.csv &
wait
echo ALLDONE >> $O/logs/status.txt
