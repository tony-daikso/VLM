#!/bin/bash
# full pipeline: (1) after partial sweep chain finishes, queue flag sweep on Spark half; (2) wait pull -> embed CT half;
# (3) full-data 5-fold for encoder+flag grid; (4) OOF-only selection -> final refit + dev once + report.
E=$HOME/Desktop/Tony/lung_opacity_5mm/E_MIL; PY=$HOME/Desktop/Tony/radar_env/bin/python; cd $E
log(){ echo "$(date '+%F %T') $*" >> logs/driver.txt; }
while ! grep -qs "chain cv done" logs/chain.txt; do sleep 30; done
log "partial chain1 done; flag sweep on Spark half"
ALLOW_PARTIAL=1 SC_DIR=$E/work/partial src/chain.sh cv imnet+imnetggo_att-pos imnet+imnetggo_att-topk imnet+imnetggo_att-lobe imnet+imnetggo_att-hn imnet+imnetggo_att-pos-topk-lobe-hn bx+imnetggo_att-pos-topk-lobe-hn
log "partial flag sweep done"
while ! grep -qs patches_done logs/pull.log; do sleep 60; done
log "pull done; embed CT half"
PART=ct src/run_gpu.sh embed_ct src/lo_embed.py full
[ -f emb/part_ct/DONE ] || { log "embed_ct FAILED"; exit 1; }
# partial ranking -> full grid
$PY src/lo_select.py partial > logs/select_partial.txt 2>&1
FULL=$(tail -1 logs/select_partial.txt)
log "full grid: $FULL"
src/chain.sh cv $FULL
$PY src/lo_eval.py oof > logs/eval_oof.txt 2>&1
BEST=$($PY src/lo_select.py full | tail -1)
log "best (OOF only): $BEST"
src/chain.sh final $BEST
src/chain.sh dev $BEST
$PY src/lo_eval.py report $BEST > logs/eval_report.txt 2>&1
log "ALL DONE $BEST"
