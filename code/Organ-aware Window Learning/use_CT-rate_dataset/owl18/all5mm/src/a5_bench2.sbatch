#!/bin/bash
#SBATCH -J a5_bench2
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=160G
#SBATCH -t 00:45:00
#SBATCH -o /work/james128333/Tony/all5mm/logs/slurm_%j.out
# all5mm benchmark 2: ts_lean check vs stock-API masks (20 cases), then full pipeline with ts_lean K=4 (8 min) and K=8 (8 min).
set -euo pipefail
R=/work/james128333/Tony/all5mm
PY=/work/james128333/Tony/envs/ctft/bin/python
export A5_ROOT=$R TOTALSEG_HOME_DIR=$R/ts_home nnUNet_raw=/tmp nnUNet_preprocessed=/tmp nnUNet_results=$R/ts_home/nnunet/results
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 BLOSC_NTHREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
J=$SLURM_JOB_ID; L=$R/logs
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $L/gpu_bench2_$J.csv &
GL=$!
( while true; do echo "$(date +%T) $(cat /proc/loadavg)"; sleep 30; done ) > $L/load_bench2_$J.txt &
LL=$!
phase() { echo "$(date +%T) PHASE $1" | tee -a $L/phases_$J.txt; }
runk() {
  local tag=$1 K=$2 ids=$3 secs=$4; shift 4; local pids=()
  rm -f $R/out/STOP_B2; ( sleep $secs; touch $R/out/STOP_B2 ) & local sp=$!
  for i in $(seq 0 $((K-1))); do
    $PY $R/src/a5_gpu.py --ids-file $ids --shard $i/$K --out $R/out --tag ${tag}_s$i --max-idle-hard 60 --stop-file $R/out/STOP_B2 "$@" > $L/${tag}_s${i}_$J.log 2>&1 &
    pids+=($!)
  done
  local rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
  kill $sp 2>/dev/null || true; rm -f $R/out/STOP_B2; return $rc
}
phase tscmp
A5_INPLANE_BIN=0 $PY $R/src/a5_tscmp.py $R/lists/ids_bench_k1.txt $R/out/masks $R/vol5 > $L/tscmp_$J.log 2>&1 || echo "tscmp rc!=0"
# fresh ids: arrived inputs that have no output yet
ls $R/vol5 > $R/lists/_v_$J.txt
sed -e 's/\.nii\.gz$//' -e 's/\.npz$//' $R/lists/_v_$J.txt | grep -v '^\.' | sort > $R/lists/_vs_$J.txt
ls $R/out/radar | sed 's/\.npz$//' | sort > $R/lists/_r_$J.txt
comm -23 $R/lists/_vs_$J.txt $R/lists/_r_$J.txt > $R/lists/_f_$J.txt
awk 'NR<=600' $R/lists/_f_$J.txt > $R/lists/ids_b2_$J.txt
phase "L4 n=$(wc -l < $R/lists/ids_b2_$J.txt)"; runk l4 4 $R/lists/ids_b2_$J.txt 480 || echo "L4 rc!=0"
phase L8; runk l8 8 $R/lists/ids_b2_$J.txt 480 || echo "L8 rc!=0"
phase END
kill $GL $LL 2>/dev/null || true
