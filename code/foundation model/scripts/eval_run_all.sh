#!/bin/bash
# 一鍵下游驗證：用指定的預訓練編碼器重跑 INSPECT 線性探針 + AMOS22 分割探針，並與隨機初始化比較。
# 在 taipei1 登入節點執行（需 slurm 模組）：
#   bash scripts/eval_run_all.sh /mnt/shared/p01/Tony/foundation_model/_runs/vitb_100k/encoder_final.pt vitb_100k
# 參數：$1 = encoder .pt 路徑；$2 = 名稱（輸出檔名標籤）。環境變數：SEEDS（分割種子，預設 "0 1 2"）、ITERS（預設 2000）。
# 規則：每個作業 1 GPU，同時在飛的 GPU 總數 <= 4（第 5 個起以 afterany 依賴前面某作業）；
#       隨機初始化的特徵／分割結果只在不存在時才跑（與預訓練版本無關，可重用）。
# 結果：_runs/eval_inspect_pe/probe_<name>.{csv,md}、_runs/eval_amos_seg/result_<name>_<mode>_s<seed>.json；彙整：scripts/eval_report.py
set -eo pipefail
source /usr/share/lmod/lmod/init/bash 2>/dev/null; module load slurm/slurm/26.05 2>/dev/null
ENC=${1:?encoder .pt}; NAME=${2:?name}
[ -f "$ENC" ] || { echo "no such file: $ENC"; exit 1; }
SEEDS=${SEEDS:-"0 1 2"}; export ITERS=${ITERS:-2000}
BASE=/mnt/shared/p01/Tony/foundation_model; cd $BASE
FEAT=$BASE/_runs/eval_inspect_pe; SEG=$BASE/_runs/eval_amos_seg
mkdir -p $FEAT $SEG
[ -f $SEG/masks/amos_table.csv ] || { echo "先跑 slurm/eval_masks.sbatch"; exit 1; }
GPU_JOBS=()
submit_gpu() {  # 參數：sbatch 其餘參數；job id 存到全域 LASTID（不可用 $(...)，否則 GPU_JOBS 記錄會丟失）
  local dep=""
  if [ ${#GPU_JOBS[@]} -ge 4 ]; then dep="--dependency=afterany:${GPU_JOBS[$(( ${#GPU_JOBS[@]} - 4 ))]}"; fi
  LASTID=$(sbatch --parsable $dep "$@"); GPU_JOBS+=($LASTID)
}
# 1) 特徵抽取（預訓練 + 缺少的隨機初始化，同一遍資料）
ENCS="$NAME=$ENC"
for s in 0 1 2; do [ -f $FEAT/feat_rand$s.npz ] || ENCS="$ENCS rand$s=random:$s"; done
ENCODERS="$ENCS" OUT_DIR=$FEAT submit_gpu slurm/eval_extract.sbatch; EX=$LASTID
echo "extract job $EX ($ENCS)"
PR=$(PRETRAINED=$NAME FEAT_DIR=$FEAT sbatch --parsable --dependency=afterok:$EX slurm/eval_probe.sbatch)
echo "probe job $PR (afterok $EX)"
# 2) 分割：預訓練 frozen / ft（各一個作業，依序跑種子）；隨機初始化缺的才補
mk() { local m=$1; local r=""; for s in $SEEDS; do r="$r $m:$s"; done; echo $r; }
for m in frozen ft; do
  ENC="$NAME=$ENC" RUNS="$(mk $m)" submit_gpu slurm/eval_seg.sbatch; J=$LASTID; echo "seg pretrained $m job $J"
  need=0; for s in $SEEDS; do [ -f $SEG/result_rand_${m}_s$s.json ] || need=1; done
  if [ $need = 1 ]; then
    # 隨機初始化：encoder spec 對每個種子不同（random:<seed>），名稱統一為 rand，故每個種子獨立作業
    for s in $SEEDS; do
      [ -f $SEG/result_rand_${m}_s$s.json ] && continue
      ENC="rand=random:$s" RUNS="$m:$s" submit_gpu slurm/eval_seg.sbatch; J=$LASTID; echo "seg random $m s$s job $J"
    done
  fi
done
echo "完成提交。彙整：python scripts/eval_report.py --name $NAME"
