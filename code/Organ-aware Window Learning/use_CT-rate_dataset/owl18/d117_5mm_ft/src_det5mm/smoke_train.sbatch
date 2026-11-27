#!/bin/bash
#SBATCH -J d5_smoke
#SBATCH -A MST113181
#SBATCH -p dev
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH -t 00:45:00
#SBATCH -o /work/james128333/Tony/det5mm/logs/slurm_%j.out
# smoke test: build (clean + simulate + GPU preprocess) the 5 test cases, then 3 short-budget epochs of the fine-tune
source /work/james128333/Tony/det5mm/src/env.sh
S=$D/smoke; rm -rf $S; mkdir -p $S/logs $S/src $S/lists
cp $D/src/nnUNetResEncUNetLPlans.json $D/src/dataset951.json $S/src/; cp $D/lists/batch1_5k.csv $S/lists/
export DET5=$S nnUNet_preprocessed=$S/pre nnUNet_results=$S/res D5_LABELS=$D/labels15
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY $D/src/s4_setup.py
date; $PY $D/src/s2_build.py --ids-file $D/lists/test5_ids.txt --workers 5 --tag smoke; date
cat $S/logs/build_smoke.jsonl | cut -c1-400
du -sh $S/pre/Dataset951_CTRATE5mmNod/nnUNetPlans_3d_fullres
$PY - <<PYEOF
import json
ids=[l.strip() for l in open("$D/lists/test5_ids.txt")]
k=lambda v:[v+"_s5",v+"_rT"]
json.dump([dict(train=sum([k(v) for v in ids[:4]],[]),val=k(ids[4]))],open("$S/pre/Dataset951_CTRATE5mmNod/splits_final.json","w"))
PYEOF
export nnUNet_n_proc_DA=10 D5_MAX_EPOCHS=3 D5_MIN_EPOCHS=1 D5_DEADLINE=0 D5_JOB_START=$(date +%s)
date; $PY $D/src/s5_train.py; date
cat $S/logs/train_progress.csv
ls -la $S/res/Dataset951_CTRATE5mmNod/*/fold_0/
grep -E "D5:|Epoch time|Pseudo|compile" $S/res/Dataset951_CTRATE5mmNod/*/fold_0/training_log*.txt | head -30
echo ALLDONE
