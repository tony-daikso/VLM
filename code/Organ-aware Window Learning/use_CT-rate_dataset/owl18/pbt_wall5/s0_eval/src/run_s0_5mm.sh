#!/bin/bash
# pbt_wall5/s0_eval orchestration (CT-rate CPU only, nice 10, OMP 2). Read-only on airway_emb_5mm / pbt_wall / pbt3.
# usage: run_s0_5mm.sh emb                  S0 frozen embedding: emb5 vs thin (same ids), dev one-shot, 5mm-thin Δ, compare framework
#        run_s0_5mm.sh quant                explicit quant: quant5 vs quantthin (same ids) GBM stack + compare feature route
#        run_s0_5mm.sh hb5 CSV COL [BXCOL]  same S0/quant stacks on the 5 mm baseline (pbt_wall5/baseline) instead of thin H·B
set -u
R=/media/daikso/Tony/CT-rate/owl18/pbt_wall5/s0_eval
A5=/media/daikso/Tony/CT-rate/owl18/airway_emb_5mm
PY=/home/daikso/miniconda3/envs/radar/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
cd $R
run() { echo "$(date '+%F %T') >> $*"; nice -n 10 $PY -W ignore "$@" || { echo "FAILED: $*"; exit 1; }; }
ids_with() {  # dir ext out
  : > $3; for i in $(cat $A5/lists/ids_pilot.txt); do [ -f $1/$i.$2 ] && echo $i >> $3; done; wc -l < $3
}
reg_wide() {  # name role tagdir pbtcol bxcol primary
  echo -e "$1\t$2\twide\t$R/work/$3/oof_scores_thickening.csv;$R/work/$3/oof_scores_bronchiectasis.csv\t$4;$5\t1\t$6\t"
}
case "$1" in
emb)
  n=$(ids_with $A5/emb5 npz work/ids_emb5.txt); echo "emb5 ids $n"
  if [ "$n" = 3567 ]; then TT=embthin_all3567_hb; else TT=embthin_emb5ids_hb; fi
  run src/s0_eval5.py --feat emb5 --tag emb5_hb --ids work/ids_emb5.txt --dev
  [ -f work/$TT/dev.done ] || run src/s0_eval5.py --feat embthin --tag $TT --ids work/ids_emb5.txt --dev
  run src/s0_vs.py emb5_hb $TT
  { echo -e "#name\trole\tkind\tpath\tvariant\tfused\tprimary\tfeat_regex"
    reg_wide "S0 5mm 凍結嵌入（H·B＋嵌入・LR 主）" s0 emb5_hb "H·B＋嵌入・LR（主）" "現行最佳 opt6＋嵌入・LR（主）" 1
    reg_wide "S0 5mm（H·B＋嵌入・MLP）" other emb5_hb "H·B＋嵌入・MLP" "現行最佳 opt6＋嵌入・MLP" ""
    reg_wide "S0 薄切同病例（H·B＋嵌入・LR）" other $TT "H·B＋嵌入・LR（主）" "現行最佳 opt6＋嵌入・LR（主）" ""
  } > work/routes_emb.tsv
  run src/run_cmp5.py -- --tag cmp_emb_final --cases work/ids_emb5.txt --registry work/routes_emb.tsv --upper --final ;;
quant)
  n=$(ids_with $A5/quant5mm json work/ids_quant5.txt); echo "quant5 ids $n"
  run src/s0_eval5.py --feat quant5 --tag quant5_hb --ids work/ids_quant5.txt --dev
  run src/s0_eval5.py --feat quantthin --tag quantthin_hb --ids work/ids_quant5.txt --dev
  run src/s0_vs.py quant5_hb quantthin_hb
  { echo -e "#name\trole\tkind\tpath\tvariant\tfused\tprimary\tfeat_regex"
    reg_wide "定量 5mm GBM 堆疊（H·B＋定量・GBM 主）" s0 quant5_hb "H·B＋定量・GBM（主）" "現行最佳 opt6＋定量・GBM（主）" 1
    reg_wide "定量 薄切 GBM 堆疊（同病例）" other quantthin_hb "H·B＋定量・GBM（主）" "現行最佳 opt6＋定量・GBM（主）" ""
    echo -e "定量 5mm 特徵 LR（compare 特徵路線）\tother\tfeature\t$R/work/quant5_hb/quant_features.csv\t\t\t\t"
    echo -e "定量 薄切 特徵 LR（compare 特徵路線）\tother\tfeature\t$R/work/quantthin_hb/quant_features.csv\t\t\t\t"
  } > work/routes_quant.tsv
  run src/run_cmp5.py -- --tag cmp_quant_final --cases work/ids_quant5.txt --registry work/routes_quant.tsv --upper --final ;;
hb5)
  CSV=$2; COL=$3; BX=${4:-}
  BXA=(); [ -n "$BX" ] && BXA=(--base-bx-col $BX)
  run src/s0_eval5.py --feat emb5 --tag emb5_hb5 --ids work/ids_emb5.txt --base-csv $CSV --base-col $COL "${BXA[@]}" --dev
  run src/s0_eval5.py --feat embthin --tag embthin_hb5 --ids work/ids_emb5.txt --base-csv $CSV --base-col $COL "${BXA[@]}" --dev
  run src/s0_vs.py emb5_hb5 embthin_hb5
  BZ="H·B 5mm"; BB="現行最佳 opt6"; [ -n "$BX" ] && BB="支擴基準 5mm"
  { echo -e "#name\trole\tkind\tpath\tvariant\tfused\tprimary\tfeat_regex"
    reg_wide "S0 5mm 嵌入（5mm 基準＋嵌入・LR 主）" s0 emb5_hb5 "$BZ＋嵌入・LR（主）" "$BB＋嵌入・LR（主）" 1
    reg_wide "S0 薄切嵌入（5mm 基準＋嵌入・LR）" other embthin_hb5 "$BZ＋嵌入・LR（主）" "$BB＋嵌入・LR（主）" ""
  } > work/routes_hb5.tsv
  if [ -f work/ids_quant5.txt ] && [ "$(wc -l < work/ids_quant5.txt)" -ge 3000 ]; then
    run src/s0_eval5.py --feat quant5 --tag quant5_hb5 --ids work/ids_quant5.txt --base-csv $CSV --base-col $COL "${BXA[@]}" --dev
    reg_wide "定量 5mm GBM（5mm 基準＋定量・GBM）" other quant5_hb5 "$BZ＋定量・GBM（主）" "$BB＋定量・GBM（主）" "" >> work/routes_hb5.tsv
  fi
  BXS=(); [ -n "$BX" ] && BXS=($BX)
  run src/run_cmp5.py --hb5 $CSV $COL "${BXS[@]}" -- --tag cmp_hb5_final --cases work/ids_emb5.txt --registry work/routes_hb5.tsv --upper --final ;;
*) echo "usage: $0 emb|quant|hb5 CSV COL [BXCOL]"; exit 2 ;;
esac
echo "$(date '+%F %T') $1 ALL DONE"
