#!/bin/bash
# stage the fib5 patch cache on nano5b (/work/u3254574/Tony/fib5/work/patches) through the EXISTING Spark master only (1 connection at a time).
D=$HOME/Desktop/Tony/fib5
E="ssh -o BatchMode=yes -o ControlMaster=no -S $HOME/.ssh/cm-u3254574@nano5.nchc.org.tw:22 -o HostName=127.0.0.1 -o Port=9"
T=nano5b:/work/u3254574/Tony/fib5/work/patches/
echo "start $(date)" >> $D/logs/push_nano.log
rsync -a --exclude "*.tmp.*" -e "$E" $D/work/patches/ $T
echo "round1 rc=$? $(date)" >> $D/logs/push_nano.log
until grep -q PULL_DONE $D/logs/pull_tar.log 2>/dev/null; do sleep 60; done
rsync -a --exclude "*.tmp.*" -e "$E" $D/work/patches/ $T
RC=$?
N=$($E nano5b "ls /work/u3254574/Tony/fib5/work/patches | wc -l")
echo "PUSH_NANO_DONE rc=$RC nano_files=$N spark_files=$(ls $D/work/patches | wc -l) $(date)" >> $D/logs/push_nano.log
