#!/bin/bash
#SBATCH -J n5_smoke
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:20:00
#SBATCH -o /work/u3254574/Tony/nod5/logs/slurm_%j.out
# nod5 C group: env + weights smoke test on 1 H100 (dev partition): CUDA visible to torch, then n5_extract on the 5 pilot
# C5 cases (A group pilot, already_5mm) with Dataset913 and with the OLD det5mm checkpoint (format reference only).
source /work/u3254574/Tony/nod5/src/env.sh
gpu_log_start
export NE_CACHE=$D/ft_cache5_pilot
$PY -c "import torch, nnunetv2, totalsegmentator; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
precheck_cache $D/lists/pilot_ids.txt || { gpu_log_end "smoke: pilot cache missing" 0; exit 1; }
NE_TASK=$D913_TASK $PY $D/src/n5_extract.py --ids-file $D/lists/pilot_ids.txt --tag smoke_d913 --workers 4 --post-workers 2 \
  > $D/logs/smoke_d913_${SLURM_JOB_ID}.log 2>&1
echo "d913 rc=$?"; tail -2 $D/logs/smoke_d913_${SLURM_JOB_ID}.log
NE_TASK=$DET5OLD_TASK N5_TRAINER_FALLBACK=nnUNetTrainerNoMirroring $PY $D/src/n5_extract.py --ids-file $D/lists/pilot_ids.txt \
  --tag smoke_det5old --workers 4 --post-workers 2 > $D/logs/smoke_det5old_${SLURM_JOB_ID}.log 2>&1
echo "det5old rc=$?"; tail -2 $D/logs/smoke_det5old_${SLURM_JOB_ID}.log
# guard must refuse a 2nd boxcar (exit != 0, no GPU work)
NE_TASK=$D913_TASK $PY $D/src/n5_extract.py --ids-file $D/lists/pilot_ids.txt --tag smoke_guard --thick 5 2>&1 | tail -1
gpu_log_end "nod5 smoke（dev，5 例 × 2 偵測器）" 10
echo ALLDONE
