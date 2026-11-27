#!/bin/bash
#SBATCH -J fx_mil
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=200G
#SBATCH --exclude=hgpn05
#SBATCH -o /work/u3254574/Tony/fib_xres/logs/slurm_%j.out
# fib_xres (肺纖維化 thin vs 5 mm, MODEL level). usage: sbatch -t HH:MM:SS [--mem=..] fx_job.sbatch <purpose> <driver.sh under sbatch/>
# 1 GPU only. No preprocessing here: paired patch caches are loaded, then training / inference only.
# CUDA precheck first (1024x1024 matmul on the GPU; exit 1 on failure -> no NT wasted on a broken node).
# GPU logger is our own child; we wait ONLY on the driver pid (never a bare wait), then kill the logger.
W=/work/u3254574/Tony/fib_xres
export W PY=${FX_PY:-/work/u3254574/Tony/envs/bxmil/bin/python}
export OMP_NUM_THREADS=4
PURPOSE=$1
mkdir -p $W/logs $W/runs
echo "host $(hostname) job ${SLURM_JOB_ID} start $(date "+%F %T")"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
$PY - <<"PYEOF" || { echo "CUDA PRECHECK FAILED on $(hostname)"; exit 1; }
import torch, torchvision, pandas, numpy
assert torch.cuda.is_available(), "no CUDA"
a = torch.randn(1024, 1024, device="cuda"); b = (a @ a).sum().item(); torch.cuda.synchronize()
assert b == b, "NaN"
print("CUDA PRECHECK OK", torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))
PYEOF
T0=$(date +%s)
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used --format=csv,noheader,nounits -l ${SMI_INT:-30} > $W/logs/gpu_${SLURM_JOB_ID}.csv &
LOGPID=$!
bash $W/sbatch/$2 &
TRPID=$!
wait $TRPID; RC=$?
kill $LOGPID 2>/dev/null
EL=$(( $(date +%s) - T0 ))
GPUNAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
NG=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
RATE=25; case "$GPUNAME" in *H200*) RATE=30;; esac
UT=$(awk -F', ' '{s+=$4; n++} END {if(n) printf "%.1f%% (n=%d)", s/n, n}' $W/logs/gpu_${SLURM_JOB_ID}.csv)
UT2=$(awk -F', ' '$5>3000{s+=$4; n++} END {if(n) printf "%.1f%% (n=%d)", s/n, n}' $W/logs/gpu_${SLURM_JOB_ID}.csv)
GH=$(awk -v e=$EL -v g=$NG 'BEGIN{printf "%.3f", e*g/3600}'); NT=$(awk -v e=$EL -v r=$RATE -v g=$NG 'BEGIN{printf "%.1f", e*g/3600*r}')
echo "${SLURM_JOB_ID} | $PURPOSE | ${SLURM_JOB_PARTITION} | $(hostname) | $GPUNAME x$NG | ${EL}s | gpu_h $GH | NT $NT | util all $UT ; util after load $UT2 | rc=$RC" >> $W/logs/cost.txt
echo "JOBEND rc=$RC gpu_h=$GH nt=$NT util=$UT after_load=$UT2"
exit $RC
