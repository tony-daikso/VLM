#!/bin/bash
#SBATCH -J hh_mil
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=200G
#SBATCH -o /work/u3254574/Tony/hiatal_hernia_5mm/I_mil/logs/slurm_%j.out
# usage: sbatch -t HH:MM:SS i_b_job.sbatch <purpose> <driver.sh under src/>
# hiatal hernia 5 mm MIL. NO preprocessing in this job: bags (5 mm lineage) are loaded once, then training only.
# GPU logger is our own child; wait ONLY on the driver pid (never a bare wait), then kill the logger.
W=/work/u3254574/Tony/hiatal_hernia_5mm/I_mil
export PY=/work/u3254574/Tony/envs/bxmil/bin/python
export OMP_NUM_THREADS=4
PURPOSE=$1
T0=$(date +%s)
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $W/logs/gpu_${SLURM_JOB_ID}.csv &
LOGPID=$!
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
bash $W/src/$2 &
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
echo "${SLURM_JOB_ID} | $PURPOSE | ${SLURM_JOB_PARTITION} | $GPUNAME x$NG | ${EL}s | gpu_h $GH | NT $NT | util all $UT ; util after load $UT2 | rc=$RC" >> $W/logs/cost.txt
echo "JOBEND rc=$RC gpu_h=$GH nt=$NT util=$UT after_load=$UT2"
