#!/bin/bash
# Runs on the Spark itself. At 2026-11-13 00:25 (+0800), or earlier if the client has exited by itself, kill only
# our run_disease18.py client, then write spark_leftover_ids.txt and the spark_stopped marker.
F=$HOME/Desktop/Tony/VLM/ctrate_disease18/full_v6
TARGET=$(date -d "2026-11-13 00:25:00 +0800" +%s)
echo "stopper started $(date), target epoch $TARGET" >> $F/stop.log
while [ "$(date +%s)" -lt "$TARGET" ] && [ ! -f $F/spark_client_exited ]; do sleep 15; done
echo "stopping at $(date)" >> $F/stop.log
pkill -f "[r]un_spark_full_v6.sh" >> $F/stop.log 2>&1
pkill -f "[r]un_disease18.py --version v2 --prompt prompt_CT-rate_v6.md" >> $F/stop.log 2>&1
sleep 5
pkill -9 -f "[r]un_disease18.py --version v2 --prompt prompt_CT-rate_v6.md" >> $F/stop.log 2>&1
sleep 2
python3 - "$F" >> $F/stop.log 2>&1 <<'PY'
import json, os, sys
F = sys.argv[1]
ids = [l.strip() for l in open(f"{F}/full_ids_spark.txt") if l.strip()]
done = set()
if os.path.exists(f"{F}/full_v6_spark.jsonl"):
    for l in open(f"{F}/full_v6_spark.jsonl", encoding="utf-8"):
        try:
            j = json.loads(l)
        except Exception:
            continue
        if isinstance(j, dict) and j.get("parse_ok"):
            done.add(j["text_id"])
left = [s for s in ids if s not in done]
with open(f"{F}/spark_leftover_ids.txt", "w") as f:
    f.write("".join(s + "\n" for s in left))
print(f"spark list {len(ids)}, done {len(done)}, leftover {len(left)}")
PY
echo "clients left: $(pgrep -fc '[r]un_disease18.py --version v2')" >> $F/stop.log
echo "container: $(docker ps --format '{{.Names}} {{.Status}}' | grep merlin-qwen-fp8)" >> $F/stop.log
echo "models http: $(curl -s -m 20 -o /dev/null -w '%{http_code}' http://127.0.0.1:8003/v1/models)" >> $F/stop.log
date > $F/spark_stopped
