#!/bin/bash
# 一鍵 CT-RATE 18 疾病多標籤線性探針：特徵抽取（1 GPU）-> 線性探針（CPU，afterok），並與隨機初始化比較。
# 在 taipei1 登入節點執行（需 slurm 模組，先 bash --login）：
#   bash scripts/eval_run_ctrate.sh /mnt/shared/p01/Tony/foundation_model/_runs/vitb_100k/encoder_final.pt vitb_100k
# 參數：$1 = encoder .pt 路徑；$2 = 名稱。環境變數：REBUILD_TABLE=1（重建任務表並稽核預訓練池，預設只在表不存在時建；
#   換預訓練池／manifest 後建議設 1）。只用 1 個 GPU 作業（<= 4 的限制內）；隨機初始化特徵存在則重用。
# 結果：_runs/eval_ctrate/probe_<name>.csv；彙整：python scripts/eval_ctrate_report.py --name <name>
set -eo pipefail
source /usr/share/lmod/lmod/init/bash 2>/dev/null; module load slurm/slurm/26.05 2>/dev/null
ENC=${1:?encoder .pt}; NAME=${2:?name}
[ -f "$ENC" ] || { echo "no such file: $ENC"; exit 1; }
BASE=/mnt/shared/p01/Tony/foundation_model; cd $BASE
OUT=$BASE/_runs/eval_ctrate; mkdir -p $OUT
PY=/mnt/shared/p01/Tony/envs/ctft/bin/python
if [ ! -f $OUT/ctrate_table.csv ] || [ "${REBUILD_TABLE:-0}" = 1 ]; then
  PYTHONPATH=$BASE:$BASE/_pylib $PY scripts/eval_ctrate_table.py --out-dir $OUT --audit-pool
fi
ENCS="$NAME=$ENC"
for s in 0 1 2; do [ -f $OUT/feat_rand$s.npz ] || ENCS="$ENCS rand$s=random:$s"; done
EX=$(ENCODERS="$ENCS" OUT_DIR=$OUT sbatch --parsable slurm/eval_ctrate_extract.sbatch)
echo "extract job $EX ($ENCS)"
PR=$(PRETRAINED=$NAME FEAT_DIR=$OUT sbatch --parsable --dependency=afterok:$EX slurm/eval_ctrate_probe.sbatch)
echo "probe job $PR (afterok $EX)"
echo "完成提交。彙整：PYTHONPATH=$BASE $PY scripts/eval_ctrate_report.py --name $NAME"
