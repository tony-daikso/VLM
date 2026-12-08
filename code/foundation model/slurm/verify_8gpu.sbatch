#!/bin/bash
#SBATCH --job-name=fm_v8
#SBATCH --partition=p01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:8
#SBATCH --cpus-per-task=192
#SBATCH --mem=600G
#SBATCH --time=00:25:00
#SBATCH --output=/mnt/shared/p01/Tony/foundation_model/_runs/slurm_%x_%j.log
#SBATCH --error=/mnt/shared/p01/Tony/foundation_model/_runs/slurm_%x_%j.log
# 8 GPU 單節點 300 步驗證（包裝 train_mae.sbatch，另外記錄 8 卡 nvidia-smi、CPU／記憶體（cgroup）、Lustre 讀取計數）。
# 用法：sbatch slurm/verify_8gpu.sbatch   （run 名稱 verify_8gpu，輸出在 _runs/verify_8gpu/）
source /usr/share/lmod/lmod/init/bash 2>/dev/null
module load slurm/slurm/26.05 2>/dev/null
BASE=/mnt/shared/p01/Tony/foundation_model
RUN=${RUN:-verify_8gpu}
OUT=$BASE/_runs/$RUN
mkdir -p "$OUT"
cd "$BASE"
echo "cgroup: $(cat /proc/self/cgroup)"; nproc
CG=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
snap() {  # Lustre／NFS 讀取計數快照
  { date +%s; for f in /proc/fs/lustre/llite/*/stats; do echo "## $f"; cat "$f"; done 2>/dev/null
    echo "## mountstats"; grep -A12 "/mnt/shared" /proc/self/mountstats 2>/dev/null | grep -E "device|bytes:|READ" ; } > "$1"
}
snap "$OUT/fs_start.txt"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5 > "$OUT/nvidia_smi_all.csv" &
P1=$!
( while true; do echo "$(date +%s) mem=$(cat $CG/memory.current 2>/dev/null) cpu_usec=$(grep usage_usec $CG/cpu.stat 2>/dev/null | cut -d' ' -f2) shm=$(du -sk /dev/shm 2>/dev/null | cut -f1)" ; sleep 5; done ) > "$OUT/cgroup_usage.log" &
P2=$!
NGPU=8 NUM_WORKERS=${NUM_WORKERS:-16} RUN_NAME=$RUN \
EXTRA_ARGS="--max-steps 300 --set train.total_steps=300 optim.warmup_steps=30" \
  bash "$BASE/slurm/train_mae.sbatch"
RC=$?
snap "$OUT/fs_end.txt"
kill $P1 $P2 2>/dev/null
echo "train rc=$RC"
exit $RC
