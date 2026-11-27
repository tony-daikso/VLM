#!/bin/bash
#SBATCH -J d5_tgpu
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:20:00
#SBATCH -o /work/james128333/Tony/det5mm/logs/slurm_%j.out
# GPU-resampling thin path on the 5 test cases vs the CPU-path outputs (labels15) + 40-case speed test
source /work/james128333/Tony/det5mm/src/env.sh
gpu_log_start
D5_GPU_PP=1 $PY $D/src/s1_thin.py --ids-file $D/lists/test5_ids.txt --out labels15_gputest --tag tgpu5 --workers 5 --post-workers 2
$PY - <<PYEOF
import numpy as np
for v in open("$D/lists/test5_ids.txt").read().split():
    a=np.load(f"$D/labels15/{v}.npz"); b=np.load(f"$D/labels15_gputest/{v}.npz")
    pa,pb=a["pnod"].astype(np.float32),b["pnod"].astype(np.float32)
    print(v, "max|dpnod|", float(np.abs(pa-pb).max()), "mask equal", bool((a["mask"]==b["mask"]).all()), "lung diff vox", int((a["lung"]!=b["lung"]).sum()), "comps", a["comps"].shape[0], b["comps"].shape[0])
PYEOF
sed -n 5001,5040p $D/lists/thin_ids_all.txt > $D/lists/speed40.txt
date; D5_GPU_PP=1 $PY $D/src/s1_thin.py --ids-file $D/lists/speed40.txt --out labels15_gputest --tag tgpu40 --workers 8 --post-workers 3 | tail -3; date
gpu_log_end "dev 測試：GPU 重取樣薄切片 5 例比對＋40 例測速"
rm -rf $D/labels15_gputest
echo ALLDONE
