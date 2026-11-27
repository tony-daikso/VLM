#!/bin/bash
# usage: xfer_nano5b.sh <listname> [P=4]   (lists/<listname>.txt = ids). Sends C/MC/meta of those ids from Spark ft_cache5 to
# nano5b over the EXISTING ControlMaster only (src/ssh_n5.sh: BatchMode + fallback to 127.0.0.1:9, never authenticates to nano5),
# P parallel rsync streams (coordinator cap: A group <= 4), each retried; then md5 list copied + md5sum -c on nano5b (1 session).
set -u
cd ~/Desktop/Tony/nod5
L=$1; P=${2:-4}; R=/work/u3254574/Tony/nod5/ft_cache5; S=$HOME/Desktop/Tony/nod5/src/ssh_n5.sh
ssh -O check nano5b || { echo "NANO5B MASTER DOWN"; exit 3; }
awk "{print \"C/\"\$1\".b2\"; print \"MC/\"\$1\".b2\"; print \"meta/\"\$1\".json\"}" lists/$L.txt > lists/files_$L.txt
if [ ! -s ft_cache5/md5_$L.txt ] || [ $(wc -l < ft_cache5/md5_$L.txt) -ne $(wc -l < lists/files_$L.txt) ]; then
  date; echo "md5 $L"; (cd ft_cache5 && xargs -a ../lists/files_$L.txt -n 500 md5sum) > ft_cache5/md5_$L.txt
fi
echo "md5 lines $(wc -l < ft_cache5/md5_$L.txt)"; date
b=$(cd ft_cache5 && xargs -a ../lists/files_$L.txt -n 500 stat -c %s | awk "{s+=\$1}END{print s}")
for k in $(seq 0 $((P-1))); do awk -v k=$k -v P=$P "int((NR-1)/3)%P==k" lists/files_$L.txt > lists/files_${L}_p$k.txt; done
shard() {
  local k=$1
  for try in $(seq 1 120); do
    ssh -O check nano5b 2>/dev/null || { echo "NANO5B MASTER DOWN (shard $k)"; return 3; }
    rsync -a --partial --files-from=lists/files_${L}_p$k.txt -e "$S" ft_cache5/ nano5b:$R/ && { echo "shard $k ok $(date)"; return 0; }
    echo "shard $k try $try failed $(date)"; sleep 60
  done; return 1
}
t0=$(date +%s); pids=""
for k in $(seq 0 $((P-1))); do shard $k & pids="$pids $!"; done
rc=0; for p in $pids; do wait $p || rc=1; done
t1=$(date +%s)
echo "rsync rc=$rc bytes=$b secs=$((t1-t0)) MB/s=$(awk -v b=$b -v s=$((t1-t0)) "BEGIN{print b/1048576/(s>0?s:1)}")"
[ $rc -eq 0 ] || exit 1
for try in $(seq 1 30); do rsync -a -e "$S" ft_cache5/md5_$L.txt nano5b:$R/ && break; sleep 60; done
for try in $(seq 1 30); do
  out=$($S nano5b "cd $R && md5sum -c --quiet md5_$L.txt > md5check_$L.log 2>&1; echo md5check_rc=\$?; wc -l < md5check_$L.log") && { echo "$out"; break; }
  echo "md5 check try $try failed"; sleep 60
done
date
