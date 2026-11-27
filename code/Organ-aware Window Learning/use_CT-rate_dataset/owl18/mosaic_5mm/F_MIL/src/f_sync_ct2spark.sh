#!/bin/bash
# Mac-side relay (no landing on Mac): CT-rate F_MIL work/{patches,meta} -> Spark, chunks of 300 cases, each chunk read on CT-rate
# under flock(owl18/hdd.lock) (same disk as vol5).  Repeats until CT extraction .done exists and nothing is left.  Size-checked.
TMPD=${TMPD:-/private/tmp/claude-501/-Users-tony-tu-Desktop------VLM-code-Organ-aware-Window-Learning-use-CT-rate-dataset/555ab14e-6d61-4878-b3ab-21b4e67e6465/scratchpad}
CTW=/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/F_MIL/work
SPW=Desktop/Tony/mosaic_5mm/F_MIL/work
LOG=$TMPD/sync_log.txt
while true; do
  fin=$(ssh CT-rate "test -f $CTW/../logs/extract_ids_ct_ct.done && echo 1 || echo 0")
  ssh CT-rate "cd $CTW/meta && find . -name \"*.npz\" -mmin +1 | sed \"s|^./||; s/\\.npz$//\" " | sort > $TMPD/.f_ct_done.$$ 2>/dev/null
  ssh sparks "cd ~/$SPW/meta && ls | sed 's/\.npz$//'" | sort > $TMPD/.f_sp_have.$$
  comm -23 $TMPD/.f_ct_done.$$ $TMPD/.f_sp_have.$$ > $TMPD/.f_todo.$$
  n=$(wc -l < $TMPD/.f_todo.$$)
  echo "$(date '+%m-%d %H:%M:%S') fin=$fin todo=$n" >> "$LOG"
  if [ "$n" -eq 0 ]; then [ "$fin" = 1 ] && break; sleep 300; continue; fi
  head -300 $TMPD/.f_todo.$$ > $TMPD/.f_chunk.$$
  files=$(awk '{printf "patches/%s.npy meta/%s.npz ", $1, $1}' $TMPD/.f_chunk.$$)
  ssh CT-rate "cd $CTW && flock ../../../hdd.lock tar cf - $files" | ssh sparks "cd ~/$SPW && tar xf -" || { echo "tar fail" >> "$LOG"; sleep 60; }
done
rm -f $TMPD/.f_*.$$
echo "$(date '+%m-%d %H:%M:%S') SYNC DONE" >> "$LOG"
