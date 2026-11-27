#!/bin/bash
# nodule3: RADAR 5 bases (existing code, 2 cumulative heads) + RADAR stack, CT-rate 3080
set -e
N3=/media/daikso/Tony/CT-rate/owl18/nodule3; R=$N3/root; PY=/home/daikso/miniconda3/envs/radar/bin/python
export N3_ROOT=$R
cd $R/src
$PY radar_probe.py --dir $R/data --h5 $R/data/ctrate_radar.h5 --out $R/radar_probe --variants organ_gate
mkdir -p $R/radar_models/lin_gate
for f in oof_scores.csv dev_scores.csv hp_grid.csv model_full.pt model_folds.pt report.md; do cp $R/radar_probe/organ_gate/$f $R/radar_models/lin_gate/; done
echo "volume,nod_any,nod_def" > $R/radar_models/lin_gate/test_locked_scores.csv   # empty: test_locked not loaded
$PY -c "import json,torch;m=torch.load(\"$R/radar_models/lin_gate/model_full.pt\",weights_only=False,map_location=\"cpu\")[\"meta\"];json.dump({\"exp\":\"lin_gate\",\"chosen\":{\"wd\":m[\"wd\"],\"epochs\":m[\"epochs\"]},\"note\":\"radar_probe.py organ_gate on nod_any/nod_def\"},open(\"$R/radar_models/lin_gate/meta.json\",\"w\"),indent=1)"
echo LIN_GATE_DONE
for e in mlp_gate shared_mlp organ_attn; do $PY radar_models.py nn --exp $e --root $R; echo NN_DONE $e; done
if [ -x $N3/venv_xgb/bin/python ]; then nice -n 5 $N3/venv_xgb/bin/python radar_models.py xgb --root $R; echo XGB_DONE; fi
$PY radar_models.py stack --root $R
echo RADAR_ALL_DONE
touch $N3/logs/RADAR_DONE
