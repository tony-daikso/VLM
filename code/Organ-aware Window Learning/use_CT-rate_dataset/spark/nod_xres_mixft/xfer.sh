#!/bin/bash
# det5mix: CT-rate -> nano5b (via this Spark, existing ControlMaster only). 1) src + lists  2) thin C of batch1_5k (train only)
# 3) labels_thin (after DONE_labels_thin.json on CT-rate). Nothing is stored on Spark (streamed tar).
CT="ssh -o BatchMode=yes daikso@192.168.0.189"
SOCK=$HOME/.ssh/cm-u3254574@nano5.nchc.org.tw:22
NANO="ssh -o BatchMode=yes -o ControlMaster=no -S $SOCK -o HostName=127.0.0.1 -o Port=9 nano5b"
R=/work/u3254574/Tony/nod_xres/det_mixft
L=/media/daikso/Tony/CT-rate/owl18/nod_xres/det_mixft
O=/media/daikso/Tony/CT-rate/owl18
say() { echo "[$(date "+%F %T")] $*"; }
nano_ok() { ssh -S $SOCK -o BatchMode=yes -O check nano5b >/dev/null 2>&1; }
nano_ok || { say "nano5b ControlMaster NOT running -> abort"; exit 2; }
$NANO "mkdir -p $R/logs $R/thin_cache/C $R/labels_thin $R/lists"
say "1. src + lists"
$CT "cd $L && tar cf - src lists" | $NANO "cd $R && tar xf -" || exit 3
say "2. thin C ($($CT "wc -l < $L/lists/batch1_5k_ids.txt") ids)"
$CT "cd $O/ft_cache && grep ^train_ $L/lists/batch1_5k_ids.txt | sed -e s,^,C/, -e s,\$,.b2, | tar cf - -T -" | $NANO "cd $R/thin_cache && tar xf -" || { say "C transfer failed"; exit 4; }
say "C on nano5b: $($NANO "ls $R/thin_cache/C | grep -c b2\$")"
say "3. labels_thin (wait for DONE)"
until $CT "test -f $L/logs/DONE_labels_thin.json"; do sleep 120; done
$CT "cd $L && tar cf - labels_thin logs/DONE_labels_thin.json" | $NANO "cd $R && tar xf -" || { say "labels transfer failed"; exit 5; }
n=$($NANO "ls $R/labels_thin | grep -v tmp | grep -c npz\$")
say "labels_thin on nano5b: $n"
$NANO "echo \"{\\\"thin_C\\\": $($NANO "ls $R/thin_cache/C | grep -c b2\$"), \\\"labels_thin\\\": $n, \\\"time\\\": \\\"$(date "+%F %T")\\\"}\" > $R/logs/XFER_DONE.json"
say done
