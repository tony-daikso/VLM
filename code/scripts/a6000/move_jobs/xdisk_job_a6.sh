#!/bin/bash
# A6000 -> Passport (exFAT) move job, resumed after 13:02 reboot. One rsync at a time, bwlimit 60 MB/s, checksum verify.
H=/home/advantech; P=/media/advantech/Passport/Tony; OF=$H/Desktop/Tony/VLM/OWL/mw_exp/outputs_final
LOG=$H/Desktop/Tony/.move_jobs/a6_xdisk.log; FS=exfat; ALLOW_EXISTING=1; REPAIR_CHECKSUM=1; IO_GUARD=/media/advantech/Passport
RS=(-rt --modify-window=1 --bwlimit=60000); COPY_EXTRA=(--delete); VERIFY_EXTRA=(--checksum)
# Cross-disk move library. Caller sets: RS (rsync opts array), FS (exfat|ext4), LOG.
# move_item SRC DST : copy -> verify -> rename src -> symlink -> final sync -> verify -> delete renamed src.
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> "$LOG"; }

inuse() {  # $1 path; prints users; rc0 if in use
  local p="$1" rel out="" pid l r
  rel="$(basename "$(dirname "$p")")/$(basename "$p")"
  out=$(pgrep -af -- "$p" | grep -v -E '^[0-9]+ (bash -s|pgrep)' | grep -v -F 'xdisk_job' )
  for pid in /proc/[0-9]*; do
    [ "${pid#/proc/}" = "$$" ] && continue
    for l in $pid/cwd $pid/exe $pid/fd/*; do
      r=$(readlink "$l" 2>/dev/null) || continue
      case "$r" in "$p"|"$p"/*) out="$out
${pid#/proc/} $r";; esac
    done
    grep -q -F -- "$p/" $pid/maps 2>/dev/null && out="$out
${pid#/proc/} maps"
  done
  out=$(echo "$out" | sed '/^$/d' | sort -u | head -5)
  [ -n "$out" ] && { echo "$out"; return 0; }
  return 1
}

stats() {  # entries bytes
  if [ -d "$1" ]; then
    echo "$(find "$1" | wc -l) $(find "$1" -type f -printf '%s\n' | awk '{s+=$1} END{printf "%.0f", s}')"
  else
    echo "1 $(stat -L -c %s "$1")"
  fi
}

verify() {  # $1 src $2 dst ; rc0 if identical
  local a b d
  a=$(stats "$1"); b=$(stats "$2")
  [ "$a" = "$b" ] || { log "  verify stats mismatch src=[$a] dst=[$b]"; return 1; }
  if [ -d "$1" ]; then
    d=$(nice -n 19 ionice -c3 rsync "${RS[@]}" "${VERIFY_EXTRA[@]}" -n --itemize-changes "$1"/ "$2"/ | grep -v '^\.d' | wc -l)
  else
    cmp -s "$1" "$2" && d=0 || d=1
  fi
  [ "$d" = 0 ] || { log "  verify dry-run diff lines=$d"; return 1; }
  VSTATS="$a"; return 0
}

IO_BASE=""
io_count() { journalctl -k -b 0 --no-pager 2>/dev/null | grep -i -E 'exfat-fs.*(error|corrupt|fail)|I/O error|remount.*read-only|blk_update_request|uas.*(reset|abort)|usb.*reset' | grep -v -i 'not properly unmounted' | wc -l; }
io_ok() {  # no-op unless IO_GUARD set
  [ -z "$IO_GUARD" ] && return 0
  local c; c=$(io_count)
  [ -z "$IO_BASE" ] && IO_BASE=$c
  if [ "$c" -gt "$IO_BASE" ]; then log "IOERR new kernel I/O/exFAT error lines ($IO_BASE -> $c): $(journalctl -k -b 0 --no-pager | grep -i -E 'exfat-fs|I/O error|usb.*reset' | tail -2 | cut -c1-200)"; return 1; fi
  if ! awk -v m="$IO_GUARD" '$2==m && $4 ~ /^rw/' /proc/mounts | grep -q .; then log "IOERR $IO_GUARD not mounted rw"; return 1; fi
  return 0
}

precheck() {  # $1 src
  local s="$1"
  [ -L "$s" ] && { log "SKIP $s already symlink -> $(readlink "$s")"; return 1; }
  [ -e "$s" ] || { log "SKIP $s missing"; return 1; }
  if [ "$FS" = exfat ] && [ -d "$s" ]; then
    local nl; nl=$(find "$s" -type l | wc -l)
    [ "$nl" = 0 ] || { log "SKIP $s contains $nl symlinks (exFAT can't store)"; return 1; }
    local cc; cc=$(find "$s" -mindepth 1 -printf '%P\n' | tr 'A-Z' 'a-z' | sort | uniq -d | head -3)
    [ -z "$cc" ] || { log "SKIP $s has case-colliding names: $cc"; return 1; }
    local bad; bad=$(find "$s" -name '*[:*?"<>|\\]*' | head -3)
    [ -z "$bad" ] || { log "SKIP $s has exFAT-illegal names: $bad"; return 1; }
  fi
  return 0
}

move_item() {
  local s="$1" t="$2" u sz
  RESULT=SKIP
  precheck "$s" || return 0
  if [ -z "$ALLOW_EXISTING" ] && { [ -e "$t" ] || [ -L "$t" ]; }; then log "CONFLICT $t exists; skip $s"; return 0; fi
  if u=$(inuse "$s"); then RESULT=DEFER; log "DEFER $s in use: $(echo $u | cut -c1-200)"; return 0; fi
  RESULT=FAIL
  sz=$(du -sh -- "$s" | cut -f1)
  log "COPY $s -> $t ($sz)"
  mkdir -p "$(dirname "$t")"
  io_ok || { RESULT=IOERR; return 0; }
  if [ -d "$s" ]; then nice -n 19 ionice -c3 rsync "${RS[@]}" "${COPY_EXTRA[@]}" "$s"/ "$t"/ || { log "  rsync FAILED rc=$?; source kept"; io_ok || RESULT=IOERR; return 0; }
  else nice -n 19 ionice -c3 rsync "${RS[@]}" "$s" "$t" || { log "  rsync FAILED; source kept"; io_ok || RESULT=IOERR; return 0; }; fi
  io_ok || { RESULT=IOERR; return 0; }
  if ! verify "$s" "$t"; then
    if [ -n "$REPAIR_CHECKSUM" ] && [ -d "$s" ]; then
      log "  verify failed -> checksum repair pass"
      nice -n 19 ionice -c3 rsync "${RS[@]}" "${COPY_EXTRA[@]}" --checksum "$s"/ "$t"/
      io_ok || { RESULT=IOERR; return 0; }
      verify "$s" "$t" || { log "  VERIFY FAILED after repair; source kept"; return 0; }
    else log "  FIRST VERIFY FAILED; source kept"; return 0; fi
  fi
  # swap: atomic rename, symlink, final sync of anything written meanwhile
  if u=$(inuse "$s"); then RESULT=DEFER; log "  became busy during copy; source kept, copy left at $t: $(echo $u | cut -c1-200)"; return 0; fi
  mv -- "$s" "$s.__moving" || { log "  rename failed"; return 0; }
  ln -s -- "$t" "$s" || { mv -- "$s.__moving" "$s"; log "  symlink failed, rolled back"; return 0; }
  finish_swap "$s" "$t" "$sz"
}

finish_swap() {  # after rename: final sync (-u keeps newer files at target), verify, delete old
  local s="$1" t="$2" sz="$3" u
  local VERIFY_EXTRA=()   # data already checksum-verified in first pass; size+mtime suffices here
  if [ -d "$s.__moving" ]; then nice -n 19 ionice -c3 rsync "${RS[@]}" -u "$s.__moving"/ "$t"/; else rsync "${RS[@]}" -u "$s.__moving" "$t"; fi
  if u=$(inuse "$s.__moving"); then RESULT=OLDBUSY; log "  WARN old copy still open by: $(echo $u | cut -c1-200); kept $s.__moving"; return 0; fi
  if verify "$s.__moving" "$t"; then
    RESULT=MOVED
    rm -rf -- "$s.__moving"
    log "MOVED $s -> $t size=$sz entries/bytes=[$VSTATS] verify=OK symlink=$(readlink "$s")"
  else
    log "  FINAL VERIFY FAILED; kept $s.__moving (symlink already points to $t)"
  fi
}
log "RESTART job pid $$ (after reboot); root df: $(df -h / | tail -1)"
mountpoint -q /media/advantech/Passport || { log "Passport not mounted, abort"; exit 1; }
io_ok || exit 1
run() { move_item "$1" "$2"; [ "$RESULT" = IOERR ] && { log "ABORT on I/O error; remaining items untouched"; exit 2; }; }
for n in radar_tok_data ctrate_radar; do run $H/$n $P/$n; done
run $H/model_polyp $P/model_polyp_home
for n in radar_hu_work radar_tok_work radar_work radar_stress RADAR_ON_MERLIN ctrate_radar_bench ctrate_radar_bench_fast ctrate_par8 ctrate_prof CT-rate; do run $H/$n $P/$n; done
for r in focal_steatosis_cnn/crops gallstones_improve/gs5/crops gallstones_improve/gs5/emb gallstones_improve/gs6/post gallstones_improve/gs6/seg_spark biliary_improve/crops biliary_improve/emb_porta biliary_improve/bd15/crops; do run $OF/$r $P/VLM/OWL/mw_exp/outputs_final/$r; done
log "DONE; root df: $(df -h / | tail -1); Passport df: $(df -h /media/advantech/Passport | tail -1)"
