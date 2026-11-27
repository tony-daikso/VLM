#!/bin/bash
#SBATCH -J a5_bench
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=160G
#SBATCH -t 01:10:00
#SBATCH -o /work/james128333/Tony/all5mm/logs/slurm_%j.out
# all5mm 1-GPU benchmark: A thin repro (4 raw CTs, K=1) | B 5mm K=1 (20) | C 5mm K=4 (100) | D 5mm K=8 (up to 12 min, cases present).
set -euo pipefail
R=/work/james128333/Tony/all5mm
PY=/work/james128333/Tony/envs/ctft/bin/python
export A5_ROOT=$R TOTALSEG_HOME_DIR=$R/ts_home nnUNet_raw=/tmp nnUNet_preprocessed=/tmp nnUNet_results=$R/ts_home/nnunet/results
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 BLOSC_NTHREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
J=$SLURM_JOB_ID; L=$R/logs
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $L/gpu_bench_$J.csv &
GL=$!
( while true; do echo "$(date +%T) $(cat /proc/loadavg)"; sleep 30; done ) > $L/load_bench_$J.txt &
LL=$!
phase() { echo "$(date +%T) PHASE $1" | tee -a $L/phases_$J.txt; }
runk() {  # tag K idsfile outdir extra...
  local tag=$1 K=$2 ids=$3 out=$4; shift 4; local pids=()
  for i in $(seq 0 $((K-1))); do
    $PY $R/src/a5_gpu.py --ids-file $ids --shard $i/$K --out $out --tag ${tag}_s$i --max-idle-hard 60 --stop-file $R/out/STOP_BENCH "$@" > $L/${tag}_s${i}_$J.log 2>&1 &
    pids+=($!)
  done
  local rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done; return $rc
}
phase A_thin; runk thin 1 $R/lists/ids_thin4.txt $R/out_thin --thin --in-dir $R/thin || echo "A rc!=0"
phase B_k1;   runk k1 1 $R/lists/ids_bench_k1.txt $R/out || echo "B rc!=0"
phase C_k4;   runk k4 4 $R/lists/ids_bench_k4.txt $R/out || echo "C rc!=0"
ls $R/vol5 > $R/lists/_v5_$J.txt
sed -e 's/\.nii\.gz$//' -e 's/\.npz$//' $R/lists/_v5_$J.txt | grep -v '^\.' | sort > $R/lists/_v5s_$J.txt
cat $R/lists/ids_bench_k1.txt $R/lists/ids_bench_k4.txt | sort > $R/lists/_b_$J.txt
comm -23 $R/lists/_v5s_$J.txt $R/lists/_b_$J.txt > $R/lists/_d_$J.txt
awk 'NR<=400' $R/lists/_d_$J.txt > $R/lists/ids_bench_k8_$J.txt
phase "D_k8 n=$(wc -l < $R/lists/ids_bench_k8_$J.txt)"
( sleep 720; touch $R/out/STOP_BENCH ) & SP=$!
runk k8 8 $R/lists/ids_bench_k8_$J.txt $R/out || echo "D rc!=0"
kill $SP 2>/dev/null || true
phase END; rm -f $R/out/STOP_BENCH
kill $GL $LL 2>/dev/null || true
