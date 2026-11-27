#!/bin/bash
# CT-rate half: wait for build DONE on CT-rate -> md5 list at the source (CT-rate) -> pull C/MC/meta to Spark ft_cache5 over LAN
# -> md5sum -c on Spark (verifies the LAN hop) -> wait for the Spark-half transfer to finish (<= 4 nano5b streams) -> xfer_nano5b.sh ids_ctrate 4
set -u
cd ~/Desktop/Tony/nod5
CR=daikso@192.168.0.189; RC=/media/daikso/Tony/CT-rate/owl18/nod5/ft_cache5
awk "{print \"C/\"\$1\".b2\"; print \"MC/\"\$1\".b2\"; print \"meta/\"\$1\".json\"}" lists/ids_ctrate.txt > lists/files_ids_ctrate.txt
until ssh $CR "test -f $RC/logs/DONE_ctrate.json"; do sleep 120; done
date; echo "CT-rate build done"; ssh $CR "cat $RC/logs/DONE_ctrate.json"
rsync -a lists/files_ids_ctrate.txt $CR:/media/daikso/Tony/CT-rate/owl18/nod5/lists/
ssh $CR "cd $RC && xargs -a ../lists/files_ids_ctrate.txt -n 500 md5sum > md5_ids_ctrate.txt; wc -l < md5_ids_ctrate.txt"
date; echo "source md5 done"
t0=$(date +%s)
rsync -a --files-from=lists/files_ids_ctrate.txt $CR:$RC/ ft_cache5/ && rsync -a $CR:$RC/md5_ids_ctrate.txt ft_cache5/ && rsync -a $CR:$RC/logs/ ft_cache5/logs_ctrate/
echo "pull rc=$? secs=$(( $(date +%s)-t0 ))"
(cd ft_cache5 && md5sum -c --quiet md5_ids_ctrate.txt > ../logs/md5check_spark_ids_ctrate.log 2>&1; echo "spark md5check rc=$? bad=$(wc -l < ../logs/md5check_spark_ids_ctrate.log)")
while ps -eo args | grep -q "[x]fer_nano5b.sh ids_spark"; do sleep 60; done
date; echo "starting nano5b transfer of CT-rate half"
exec src/xfer_nano5b.sh ids_ctrate 4
