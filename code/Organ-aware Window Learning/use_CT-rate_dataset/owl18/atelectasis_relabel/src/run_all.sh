#!/bin/bash
# atelectasis relabel (v7_atel): retrain the stack_radar5_owl3 bases + opt6 heads + opt6 final on the v7_atel labels.
# Mirrors the v6.1 precedent (ctrate_owl18_v61: retrain_v61.py + runq_v61.sh + finish_v61.sh). Run with nohup.
set -e
A=/media/daikso/Tony/CT-rate/owl18/atelectasis_relabel
R=$A/root_v7atel
BK=/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18
export OWL_ROOT=$R OPT6_ROOT=$R OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 XGB_NTHREAD=4 PYTHONDONTWRITEBYTECODE=1
P="nice -n 10 /home/daikso/miniconda3/envs/radar/bin/python"
L=$A/logs
cd $R/opt6
echo "START $(date)" >> $L/pipeline.log
# GPU gate: the 3080 is shared; start GPU work only when no other process uses it (2 checks, 60 s apart)
gpu_free() { [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; }
gate() { while true; do if gpu_free; then sleep 60; gpu_free && break; else sleep 120; fi; done; echo "GPU_FREE $(date)" >> $L/pipeline.log; }
# A: GPU bases (OWL probes, then RADAR NN) | B: GPU opt6 heads, 2 lanes | C: CPU xgb atelectasis booster
( for i in $(seq 60); do /home/daikso/miniconda3/envs/radar/bin/python -c "import sys; sys.path.append('$A/pylib_xgb'); import xgboost" 2>/dev/null && break; sleep 30; done; $P retrain_v7atel.py xgb_atel > $L/xgb_atel.log 2>&1; echo "C_DONE rc=$? $(date)" >> $L/pipeline.log ) &
PC=$!
gate
( $P retrain_v7atel.py owl > $L/owl.log 2>&1 && $P retrain_v7atel.py radar > $L/radar_nn.log 2>&1; echo "A_DONE rc=$? $(date)" >> $L/pipeline.log ) &
PA=$!
( grep -v '^#' $A/src/queue_v7atel.txt | grep . | xargs -P 2 -I{} bash -c 'n=$(echo "{}" | awk "{print \$2}"); '"$P"' opt6.py head {} > '"$L"'/head_$n.log 2>&1'; echo "B_DONE rc=$? $(date)" >> $L/pipeline.log ) &
PB=$!
wait $PA $PB $PC
for d in E2__sel__stdunit E3_late__sel__stdunit E0__sel__stdunit; do test -f $R/owl_probe/full/runs/$d/meta.json; done
for d in lin_gate mlp_gate shared_mlp organ_attn xgb; do test -f $R/radar_models/$d/meta.json; done
for n in $(awk '{print $2}' $A/src/queue_v7atel.txt); do test -f $R/opt6/runs/$n/meta.json || { echo "MISSING head $n" >> $L/pipeline.log; exit 1; }; done
$P retrain_v7atel.py stack > $L/stack.log 2>&1
{
$P opt6.py avg --name ens3_mt11_w0 --runs mt11_w0,mt11_w0_s1,mt11_w0_s2
$P opt6.py avg --name ens3_mt11_age --runs mt11_age,mt11_age_s1,mt11_age_s2
$P opt6.py avg --name ens5_mt6_w0 --runs mt6_w0,mt6_w0_s1,mt6_w0_s2,mt6_w0_s3,mt6_w0_s4
$P opt6.py avg --name ens5_mt6_age --runs mt6_age,mt6_age_s1,mt6_age_s2,mt6_age_s3,mt6_age_s4
$P opt6.py avg --name ens8_mt_w0 --runs mt6_w0,mt6_w0_s1,mt6_w0_s2,mt6_w0_s3,mt6_w0_s4,mt11_w0,mt11_w0_s1,mt11_w0_s2
$P opt6.py avg --name ens8_mt_age --runs mt6_age,mt6_age_s1,mt6_age_s2,mt6_age_s3,mt6_age_s4,mt11_age,mt11_age_s1,mt11_age_s2
$P opt6.py final --choice $BK/opt6/stack_eval/choice_v1.json --tag v7_atel
} > $L/finish.log 2>&1
echo "FINISH_OK $(date)" >> $L/pipeline.log
