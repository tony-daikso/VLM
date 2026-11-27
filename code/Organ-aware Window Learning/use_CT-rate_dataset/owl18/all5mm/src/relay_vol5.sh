#!/bin/bash
# Mac relay (all5mm): <host>:<root>/vol5/{*.nii.gz,*.npz} -> nano5:/work/james128333/Tony/all5mm/vol5/ ; nothing stored on the Mac.
# Based on airway_emb_5mm/src/relay5.sh.
# usage: relay_vol5.sh CT-rate /media/daikso/Tony/CT-rate/owl18/all5mm ct    [K N]
#        relay_vol5.sh sparks  /home/daikso_spark/Desktop/Tony/all5mm spark [K N]
# K/N: this stream handles only ids with (numeric id field) % N == K  (stable sharding; run N streams per source).
# Transferred lists on nano5: logs/transferred_<tag>.txt (pre-shard) + logs/transferred_<tag>_s<K>.txt  -> use transferred_<tag>*.txt.
#
# Done-list: a5_prep.py writes vol5/.<id>.tmp.nii.gz then os.replace() -> vol5/<id>.nii.gz, so every visible
#   <id>.nii.gz is complete; we additionally require mtime > 1 min. Hidden/tmp files are never sent.
# Per batch: ssh src tar cf - | ssh nano5 tar xf - into incoming_<tag>/, then each file's byte size is checked
#   against the source size; matches are mv'd into vol5/, mismatches deleted (retried next round).
# todo = (name size) on source  minus  [(name size) in nano5 vol5  UNION  nano5 logs/transferred_<tag>.txt]
#   -> restart-safe, size-verified, and files deleted on nano5 by a5_gpu --delete-input are not re-sent.
# 15:25 change: a5_prep now writes vol5/<id>.npz (blosc2); both .npz and .nii.gz are relayed.
# Transferred list (name size) appended on nano5 logs/ and on the source logs/.
# Ends when <root>/logs/DONE_prep5_<tag>.json exists and todo is empty; touches nano5 logs/TRANSFER_DONE_<tag>.
# nano5: only via the existing ControlMaster (BatchMode, ControlMaster=no) -> never a password/OTP login.
# No deletion of source copies (Spark deletion only on explicit request; never on CT-rate).
H=$1; SRC=$2; TAG=$3; K=${4:-0}; N=${5:-1}; BATCH=${BATCH:-60}
SID=${TAG}_s$K
DST=/work/james128333/Tony/all5mm
HERE=$(cd "$(dirname "$0")/.." && pwd)
ST=$HERE/relay_state/$SID
mkdir -p "$ST"
LOG=$ST/relay.log
SC="-c aes128-gcm@openssh.com -o Compression=no"
N5() { ssh $SC -o ControlMaster=no -o BatchMode=yes -o ConnectTimeout=20 nano5 "$@"; }
log() { echo "$(date '+%F %T') [$SID] $*" | tee -a "$LOG" | ssh $SC -o ConnectTimeout=20 $H "cat >> $SRC/logs/relay_vol5_$TAG.log" 2>/dev/null; }

log "start pid $$ host=$H src=$SRC batch=$BATCH shard=$K/$N"
N5 "mkdir -p $DST/vol5 $DST/logs $DST/incoming_$SID" || { log "nano5 mkdir failed -> stop"; exit 3; }
fails=0
while true; do
  if ! ssh -O check nano5 2>/dev/null; then log "nano5 control socket gone -> STOP (no password login attempted)"; exit 3; fi
  done_flag=$(ssh $SC $H "test -f $SRC/logs/DONE_prep5_$TAG.json && echo 1 || echo 0") || { log "source ssh failed"; fails=$((fails+1)); [ $fails -ge 10 ] && exit 4; sleep 60; continue; }
  ssh $SC $H "cd $SRC/vol5 && find . -maxdepth 1 -type f \( -name '*.nii.gz' -o -name '*.npz' \) ! -name '.*' ! -name '*.tmp.*' -mmin +1 -printf '%f %s\n' | LC_ALL=C sort" | awk -v k=$K -v n=$N '{split($1,a,"_"); if ((a[2]+0) % n == k) print}' > "$ST/src.lst" || { log "src listing failed"; sleep 60; continue; }
  N5 "cd $DST/vol5 && find . -maxdepth 1 -type f \\( -name '*.nii.gz' -o -name '*.npz' \\) -printf '%f %s\n'; cat $DST/logs/transferred_$TAG.txt $DST/logs/transferred_${TAG}_s*.txt 2>/dev/null; echo __LIST_OK__" > "$ST/dst.raw" && grep -q '^__LIST_OK__$' "$ST/dst.raw" && grep -v '^__LIST_OK__$' "$ST/dst.raw" | LC_ALL=C sort -u > "$ST/dst.lst" || { log "nano5 listing failed"; fails=$((fails+1)); [ $fails -ge 10 ] && exit 5; sleep 60; continue; }
  LC_ALL=C comm -23 "$ST/src.lst" "$ST/dst.lst" > "$ST/todo.lst"
  n=$(wc -l < "$ST/todo.lst" | tr -d ' ')
  if [ "$n" -gt 0 ]; then
    head -$BATCH "$ST/todo.lst" > "$ST/batch.lst"
    cut -d' ' -f1 "$ST/batch.lst" > "$ST/names.lst"
    bytes=$(awk '{s+=$2} END{print s+0}' "$ST/batch.lst")
    N5 "rm -f $DST/incoming_$SID/*.nii.gz"
    t0=$(date +%s)
    ssh $SC $H "cd $SRC/vol5 && tar cf - -T -" < "$ST/names.lst" | N5 "cd $DST/incoming_$SID && tar xf -"
    rc="${PIPESTATUS[0]}/${PIPESTATUS[1]}"
    dt=$(( $(date +%s) - t0 )); [ $dt -lt 1 ] && dt=1
    # verify size on nano5, move good ones into vol5, drop bad ones
    N5 "cd $DST/incoming_$SID && while read nm sz; do a=\$(stat -c %s \"\$nm\" 2>/dev/null); if [ \"\$a\" = \"\$sz\" ]; then mv -f \"\$nm\" ../vol5/ && echo \"OK \$nm \$sz\"; else rm -f \"\$nm\"; echo \"BAD \$nm \$sz \$a\"; fi; done" < "$ST/batch.lst" > "$ST/verify.lst"
    ok=$(grep -c '^OK ' "$ST/verify.lst"); bad=$(grep -c '^BAD ' "$ST/verify.lst")
    grep '^OK ' "$ST/verify.lst" | cut -d' ' -f2- > "$ST/ok.lst"
    if [ "$ok" -gt 0 ]; then
      for r in 1 2 3 4 5; do N5 "cat >> $DST/logs/transferred_$SID.txt" < "$ST/ok.lst" && break; log "append transferred list failed (try $r)"; sleep 20; done
      ssh $SC $H "cat >> $SRC/logs/relay_vol5_${TAG}_transferred.txt" < "$ST/ok.lst"
    fi
    [ "$bad" -gt 0 ] && grep '^BAD ' "$ST/verify.lst" | head -5 | while read l; do log "verify fail: $l"; done
    log "batch ok=$ok bad=$bad tar_rc=$rc $(awk -v b=$bytes 'BEGIN{printf "%.0f MB", b/1048576}') in ${dt}s = $(awk -v b=$bytes -v t=$dt 'BEGIN{printf "%.1f", b/1048576/t}') MB/s; todo_before=$n prep_done=$done_flag"
    if [ "$ok" -eq 0 ]; then fails=$((fails+1)); [ $fails -ge 10 ] && { log "10 consecutive empty batches -> stop"; exit 6; }; sleep 30; else fails=0; fi
  else
    if [ "$done_flag" = "1" ]; then
      tot=$(wc -l < "$ST/src.lst" | tr -d ' ')
      log "ALL TRANSFERRED: $tot files of shard $K/$N of source vol5 present on nano5 with matching size"
      N5 "touch $DST/logs/TRANSFER_DONE_$SID; rmdir $DST/incoming_$SID 2>/dev/null; cd $DST/logs && [ \$(ls TRANSFER_DONE_${TAG}_s* | wc -l) -ge $N ] && touch TRANSFER_DONE_$TAG; true"
      rm -f "$ST"/*.lst
      exit 0
    fi
    sleep 120
  fi
done
