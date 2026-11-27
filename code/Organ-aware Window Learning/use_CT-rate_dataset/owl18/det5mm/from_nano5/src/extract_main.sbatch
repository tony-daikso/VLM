#!/bin/bash
#SBATCH -J d5_extr
#SBATCH -A MST113181
#SBATCH -p normal
#SBATCH --gres=gpu:4
#SBATCH -c 48
#SBATCH -t 01:45:00
#SBATCH -o /work/james128333/Tony/det5mm/logs/slurm_%j.out
# step 6/7: NEW detector 5 mm features (nenc_extract format) for eval1k + dev + rest train (18,868); GPU-bound (GPU resampling)
source /work/james128333/Tony/det5mm/src/env.sh
gpu_log_start
R=$D/nnUNet_results/Dataset951_CTRATE5mmNod/nnUNetTrainer_D5FT__nnUNetResEncUNetLPlans__3d_fullres
M=$D/model_new/nnUNetTrainer_D5FT__nnUNetResEncUNetLPlans__3d_fullres
mkdir -p $M/fold_0
cp $nnUNet_preprocessed/Dataset951_CTRATE5mmNod/nnUNetResEncUNetLPlans.json $M/plans.json
cp $nnUNet_preprocessed/Dataset951_CTRATE5mmNod/dataset.json $M/dataset.json
# inference copy of the final checkpoint: trainer_name -> nnUNetTrainerNoMirroring (same network builder, importable)
$PY - <<PYEOF
import torch
ck = torch.load("$R/fold_0/checkpoint_final.pth", map_location="cpu", weights_only=False)
ck["trainer_name"] = "nnUNetTrainerNoMirroring"
torch.save(ck, "$M/fold_0/checkpoint_final.pth")
print("epoch", ck["current_epoch"])
PYEOF
export NE_TASK=$M
for g in 0 1 2 3; do awk -v g=$g 'NR % 4 == g' $D/lists/extract_ids.txt > $D/lists/extract_shard$g.txt; done
date
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g D5_GPU_PP=1 $PY $D/src/nenc_extract_d5.py --ids-file $D/lists/extract_shard$g.txt --tag new_g$g --thick 5 \
    --workers 8 --post-workers 3 > $D/logs/extract_g$g.log 2>&1 &
  PIDS="$PIDS $!"
done
wait $PIDS   # only the workers (a bare wait would also wait for the nvidia-smi logger -> job idles until the time limit)
date
gpu_log_end "新偵測器 5 mm 特徵萃取 18,868 例（GPU 重取樣）"
echo ALLDONE
