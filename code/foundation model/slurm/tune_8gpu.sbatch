#!/bin/bash
#SBATCH --job-name=fm_tune
#SBATCH --partition=p01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:8
#SBATCH --exclusive
#SBATCH --cpus-per-task=224
#SBATCH --mem=900G
#SBATCH --time=00:10:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/slurm_%x_%j.log
#SBATCH --error=/mnt/shared/p01/Tony/foundation_model/_runs/slurm_%x_%j.log
# 8 GPU 資料吞吐調校作業（包裝 train_mae.sbatch，另記錄所有 rank 的 data_wait、節點 CPU user/sys/iowait、
# worker 執行緒數、8 卡 nvidia-smi dmon）。每個作業只改一個因素：
#   RUN=tune_A NUM_WORKERS=24 FM_K=1 FM_ALIGN=0 sbatch slurm/tune_8gpu.sbatch
# 輸出在 _runs/$RUN/：log.jsonl、log_rank{r}.jsonl、node_monitor.jsonl、dmon.txt、nvidia_smi_all.csv、env_info.txt、worker_threads.txt
source /usr/share/lmod/lmod/init/bash 2>/dev/null
module load slurm/slurm/26.05 2>/dev/null
BASE=/mnt/shared/p01/Tony/foundation_model
PY=/mnt/shared/p01/Tony/envs/ctft/bin
RUN=${RUN:-tune_x}
OUT=$BASE/_runs/$RUN
mkdir -p "$OUT"
cd "$BASE"
{ echo "== $(date) host=$(hostname) job=$SLURM_JOB_ID"; nproc; lscpu | grep -E "Model name|Socket|Thread|Core|NUMA|MHz"
  numactl -H 2>/dev/null | head -8; nvidia-smi topo -m 2>/dev/null | head -14
  CG=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup); echo "cgroup=$CG"
  for f in memory.max memory.high cpu.max cpuset.cpus.effective; do echo "$f=$(cat $CG/$f 2>/dev/null)"; done
  echo "ulimit -n=$(ulimit -n) -u=$(ulimit -u)"; grep -E "MemTotal|MemFree|^Cached" /proc/meminfo
  cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null; } > "$OUT/env_info.txt" 2>&1
: > "$OUT/worker_threads.txt"
export FM_WORKER_LOG="$OUT/worker_threads.txt" FM_PROF_LOG="$OUT/worker_prof.jsonl"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5 > "$OUT/nvidia_smi_all.csv" &
P1=$!
nvidia-smi dmon -s u -d 5 -o T > "$OUT/dmon.txt" 2>&1 &
P2=$!
$PY/python "$BASE/scripts/node_monitor.py" --out "$OUT/node_monitor.jsonl" --interval 5 &
P3=$!
NGPU=8 NUM_WORKERS=${NUM_WORKERS:-16} RUN_NAME=$RUN MARGIN_MIN=${MARGIN_MIN:-2} \
EXTRA_ARGS="--max-steps ${MAX_STEPS:-400} --set train.total_steps=${MAX_STEPS:-400} optim.warmup_steps=40 train.save_every=100000" \
  bash "$BASE/slurm/train_mae.sbatch"
RC=$?
kill $P1 $P2 $P3 2>/dev/null
echo "train rc=$RC"
exit $RC
