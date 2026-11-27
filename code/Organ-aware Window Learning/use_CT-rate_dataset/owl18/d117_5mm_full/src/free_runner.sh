#!/bin/bash
# d117_5mm_full: run f_extract on a FREE GPU only while nobody else uses it.
# Before each (re)start: wait until no foreign compute process is on the GPU. While running: every 30 s, if a foreign compute
# process appears -> touch STOP_<tag> (f_extract stops after the current case), then go back to waiting.
# usage: free_runner.sh <env file> <ids file> <tag>
source "$1"; LIST=$2; TAG=$3
cd "$SRC"
mkdir -p "$F_OUT/logs"
foreign() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -v -x -e "" -e "${1:-NONE}"; }
nvidia-smi --query-gpu=timestamp,utilization.gpu --format=csv,noheader,nounits -l 60 >> "$F_OUT/logs/gpu_$TAG.csv" &
GL=$!
trap 'kill $GL 2>/dev/null' EXIT
while true; do
  while o=$(foreign); [ -n "$o" ]; do echo "$(date '+%F %T') GPU in use by pid(s) $(echo $o) -> waiting"; sleep 120; done
  rm -f "$F_OUT/STOP_$TAG"
  echo "$(date '+%F %T') start f_extract $TAG"
  $PY -B f_extract.py --ids-file "$LIST" --tag "$TAG" --io-workers ${IOW:-2} &
  P=$!
  while kill -0 $P 2>/dev/null; do
    sleep 30
    # foreign = any compute pid that is not our python (child pids of P are threads, not separate GPU processes)
    o=$(foreign $P)
    if [ -n "$o" ] && [ ! -e "$F_OUT/STOP_$TAG" ]; then echo "$(date '+%F %T') foreign GPU pid(s) $(echo $o) -> yield"; touch "$F_OUT/STOP_$TAG"; fi
  done
  wait $P
  [ -e "$F_OUT/logs/DONE_$TAG.json" ] && { echo "$(date '+%F %T') DONE $TAG"; break; }
  [ -e "$F_OUT/STOP" ] && { echo "global STOP"; break; }
  sleep 60
done
