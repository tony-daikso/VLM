#!/bin/bash
# R arms: all CPU scoring (login node). Outputs logs/R/R_qa_{heldout,trained_types,trained_pairs}.{md,json} + R_rgap.{md,json}
# usage: bash run_score_r.sh "W1 R0 R1"   (arms whose QA outputs exist; W1 files come from the W eval)
W=/work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route; PY=/work/u3254574/Tony/envs/m4tr/bin/python
cd $W/code_R; Q=$W/infer/qa; O=$W/logs/R
ARMS=${1:-W1 R0 R1}
H() { echo "--ho $1=$Q/$2/heldout_val$3.jsonl"; }
HO=(); NC=(); CU=(); TS=(); PR=(); PT=()
for r in $ARMS; do
  HO+=($(H $r-cue $r _orig) $(H $r-nc $r _nocue) $(H $r-shufimg-nc $r _shufimg_nocue) $(H $r-shufall $r _shufall))
  NC+=($r-nc $r-shufimg-nc); CU+=($r-cue $r-shufall)
  TS+=(--test $r-nc:$r-shufimg-nc --test $r-cue:$r-shufall)
  PR+=(--presence $r-nc=$Q/$r/presence_val600_nocue.jsonl --presence $r-shufimg-nc=$Q/$r/presence_val600_shufimg_nocue.jsonl)
  PT+=(--ptest $r-nc:$r-shufimg-nc)
done
for r in $ARMS; do for b in $ARMS; do
  case "$r:$b" in R1:W1|R1:R0|R0:W1) TS+=(--test $r-nc:$b-nc --test $r-cue:$b-cue); PT+=(--ptest $r-nc:$b-nc);; esac
done; done
$PY score_w.py --stats $W/data_Z/qa_build_stats.json "${HO[@]}" \
  --table "無 cue（W／R 的問答訓練格式）=$(IFS=,; echo "${NC[*]}")" --table "有 cue（舊格式）=$(IFS=,; echo "${CU[*]}")" \
  "${TS[@]}" "${PR[@]}" "${PT[@]}" --out $O/R_qa_heldout.md --json $O/R_qa_heldout.json > $O/score_heldout.log 2>&1; echo "heldout rc $?"
T() { echo "--arm $1=$Q/$2/trained_val600$3.jsonl"; }
TA=(); for r in $ARMS; do TA+=($(T $r-nc $r _nocue) $(T $r-shufimg-nc $r _shufimg_nocue)); done
$PY score_qa_checkB.py "${TA[@]}" --out $O/R_qa_trained_types.md --json $O/R_qa_trained_types.json > $O/score_trained.log 2>&1; echo "trained types rc $?"
P_=(); for r in $ARMS; do P_+=(--pair $r=$Q/$r/trained_val600_nocue.jsonl:$Q/$r/trained_val600_shufimg_nocue.jsonl); done
$PY score_trained_w.py "${P_[@]}" --out $O/R_qa_trained_pairs.md --json $O/R_qa_trained_pairs.json > $O/score_pairs.log 2>&1; echo "pairs rc $?"
GA=(); GT=(); for r in $ARMS; do [ -s $O/rgap_$r.json ] && GA+=(--arm $r=$O/rgap_$r.json); done
for t in R1:W1 R1:R0 R0:W1; do [ -s $O/rgap_${t%%:*}.json ] && [ -s $O/rgap_${t##*:}.json ] && GT+=(--test $t); done
$PY rgap_table.py "${GA[@]}" "${GT[@]}" --out $O/R_rgap.md --json $O/R_rgap.json > $O/score_rgap.log 2>&1; echo "rgap rc $?"
